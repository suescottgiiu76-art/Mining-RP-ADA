"""RP-ADA: Region-Prototype Active Domain Adaptation (100% Branchless GPU Ops).

Strict equal 2% pixel budget using non-overlapping 64x64 regions on 512x512 images
(8x8 = 64 regions per image). Zero `bool(cuda_tensor)` or `.item()` calls inside the
training step to eliminate implicit CPU-GPU synchronization stalls on RTX 5070.
"""
import torch
import torch.nn.functional as F

GRID = 8
PATCH = 64  # 512 // 8


def entropy(prob):
    return -(torch.xlogy(prob, prob) + torch.xlogy(1.0 - prob, 1.0 - prob))


@torch.no_grad()
def region_scores_and_protos(logits, features, neighborhood=31):
    """Compute per-64x64-region RIPU score and L2-normalized feature prototype.

    Args:
        logits: (B, 2, h, w) model logits from S0 image-only inference.
        features: (B, C, hf, wf) last hidden state from S0.

    Returns:
        region_ripu: (B, 64) float32 RIPU scores per 64x64 region.
        region_protos: (B, 64, C) float32 L2-normalized region prototypes.
    """
    p = F.interpolate(logits.float(), (512, 512), mode='bilinear', align_corners=False).softmax(1)[:, 1:2]
    h = entropy(p)

    def average(x):
        row = F.avg_pool2d(x, (1, neighborhood), 1, (0, neighborhood // 2), count_include_pad=False)
        return F.avg_pool2d(row, (neighborhood, 1), 1, (neighborhood // 2, 0), count_include_pad=False)

    impurity = entropy(average((p > 0.5).float()).clamp(0.0, 1.0))
    ripu_map = impurity * average(h)  # (B, 1, 512, 512)
    region_ripu = F.avg_pool2d(ripu_map, PATCH, PATCH).flatten(1)  # (B, 64)

    # Pool feature map onto the exact 8x8 region grid (zero extra forward cost)
    f_grid = F.adaptive_avg_pool2d(features.float(), (GRID, GRID))  # (B, C, 8, 8)
    region_protos = F.normalize(f_grid.flatten(2).transpose(1, 2), dim=-1)  # (B, 64, C)
    return region_ripu, region_protos


@torch.no_grad()
def acquire_regions(method, sample_ids, region_ripu, region_protos, budget_regions, max_per_image=8, device='cuda'):
    """Select exact `budget_regions` (sample_idx, region_idx) pairs using image-only S0 outputs.

    Args:
        method: 'RIPU-Region' or 'RP-ADA'.
        sample_ids: list[str] of length N.
        region_ripu: (N, 64) tensor of region RIPU scores.
        region_protos: (N, 64, C) tensor of normalized region prototypes.
        budget_regions: int = round(0.02 * N * 64).
        max_per_image: int cap per image for RP-ADA to force cross-image geographic diversity.

    Returns:
        list[tuple[int, int]] of (img_idx, grid_idx) with len == budget_regions.
    """
    n_imgs, n_grid = region_ripu.shape
    assert n_grid == GRID * GRID
    flat_scores = region_ripu.reshape(-1).cpu()
    # Deterministic tie-breaking by (img_idx, grid_idx)
    order = sorted(range(n_imgs * n_grid), key=lambda k: (-float(flat_scores[k]), sample_ids[k // n_grid], k % n_grid))

    if method == 'RIPU-Region':
        return [(k // n_grid, k % n_grid) for k in order[:budget_regions]]

    assert method == 'RP-ADA', f'Unsupported region method: {method}'
    # Candidate pool: top 2*budget_regions (GPU-accelerated greedy score-weighted diversity)
    pool_size = min(2 * budget_regions, len(order))
    pool = order[:pool_size]
    pool_imgs = torch.tensor([k // n_grid for k in pool], dtype=torch.long, device=device)
    s = torch.tensor([float(flat_scores[k]) for k in pool], dtype=torch.float32, device=device)
    s = s / (s.max() + 1e-12)
    v = region_protos.reshape(-1, region_protos.shape[-1])[pool].to(device=device, dtype=torch.float32)

    img_counts = torch.zeros(n_imgs, dtype=torch.long, device=device)
    selected = [0]
    img_counts[pool_imgs[0]] += 1
    max_sim = v @ v[0]
    used = torch.zeros(pool_size, dtype=torch.bool, device=device)
    used[0] = True

    while len(selected) < budget_regions:
        blocked = used | (img_counts[pool_imgs] >= max_per_image)
        if bool(blocked.all()):
            raise ValueError('top-2K violates the frozen per-image cap')
        crit = s * (1.0 - max_sim).clamp_min(0.0)
        crit = crit.masked_fill(blocked, -1e9)
        sel = int(crit.argmax())
        selected.append(sel)
        used[sel] = True
        img_counts[pool_imgs[sel]] += 1
        max_sim = torch.maximum(max_sim, v @ v[sel])

    return [(pool[i] // n_grid, pool[i] % n_grid) for i in selected]


def full_size(z):
    return F.interpolate(z.float(), (512, 512), mode='bilinear', align_corners=False)


def region_supervised_loss(z, y_sparse):
    """Branchless CE + Dice on queried target pixels (y_sparse in {0, 1}, unqueried == 255)."""
    valid = y_sparse != 255
    valid_count = valid.sum().clamp_min(1)
    ce = F.cross_entropy(z, y_sparse, ignore_index=255, reduction='sum') / valid_count

    prob = z.softmax(1)[:, 1]
    fg = (y_sparse == 1).float()
    v = valid.float()
    inter = (prob * fg * v).sum((1, 2))
    denom = ((prob + fg) * v).sum((1, 2))
    has_valid = (v.sum((1, 2)) > 0).float()
    dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)) * has_valid
    return ce + dice.sum() / has_valid.sum().clamp_min(1.0)


@torch.no_grad()
def region_anchor_mix(sx, sy, tx, ty_sparse, prob=0.5):
    """100% branchless GPU paste of queried target mine pixels (ty_sparse == 1) onto source batch."""
    bs = sx.shape[0]
    bt = tx.shape[0]
    # Cyclic index pairing + random permutation across target batch
    perm = torch.randint(0, bt, (bs,), device=sx.device)
    apply = (torch.rand(bs, device=sx.device) < prob)[:, None, None]  # (Bs, 1, 1)
    fg = (ty_sparse[perm] == 1) & apply  # (Bs, H, W)
    mx = torch.where(fg[:, None], tx[perm], sx)
    my = torch.where(fg, torch.ones_like(sy), sy)
    return mx, my


@torch.no_grad()
def update_protos_branchless(proto_fg, proto_bg, features, y_sparse, momentum=0.99):
    """100% branchless GPU EMA update of target class prototypes from queried pixels."""
    f = F.normalize(features.detach().float(), dim=1)
    y = F.interpolate(y_sparse[:, None].float(), f.shape[-2:], mode='nearest')
    out = []
    for cls, old in ((1, proto_fg), (0, proto_bg)):
        mask = (y == cls).float()
        count = mask.sum()
        has_cls = (count > 0).float()
        raw = (f * mask).sum((0, 2, 3)) / count.clamp_min(1.0)
        cur = F.normalize(raw, dim=0)
        if old is None:
            updated = torch.where(count > 0, cur, torch.zeros_like(cur))
            valid_flag = has_cls
        else:
            old_vec, old_valid = old
            blended = F.normalize(momentum * old_vec + (1.0 - momentum) * cur, dim=0)
            updated = torch.where(
                (old_valid > 0.5) & (count > 0),
                blended,
                torch.where(count > 0, cur, old_vec),
            )
            valid_flag = torch.maximum(old_valid, has_cls)
        out.append((updated, valid_flag))
    return tuple(out)


def proto_align_branchless(features, y_src, proto_fg, proto_bg):
    """100% branchless GPU cosine alignment of source features to target region-anchor prototypes."""
    if proto_fg is None or proto_bg is None:
        return features.new_zeros(())
    fg_vec, fg_ok = proto_fg
    bg_vec, bg_ok = proto_bg
    both_ok = fg_ok * bg_ok
    f = F.normalize(features.float(), dim=1)
    y = F.interpolate(y_src[:, None].float(), f.shape[-2:], mode='nearest')[:, 0]

    losses = []
    weights = []
    for cls, vec in ((1, fg_vec.detach()), (0, bg_vec.detach())):
        mask = (y == cls).float()
        cnt = mask.sum()
        sim = (f * vec[None, :, None, None]).sum(1)
        loss_c = ((1.0 - sim) * mask).sum() / cnt.clamp_min(1.0)
        has_c = (cnt > 0).float()
        losses.append(loss_c * has_c)
        weights.append(has_c)
    total_w = (weights[0] + weights[1]).clamp_min(1.0)
    return both_ok * (losses[0] + losses[1]) / total_w


@torch.no_grad()
def symmetric_proto_pseudo_branchless(z, features, y_sparse, proto_fg, proto_bg, conf_thresh=0.95):
    """100% branchless symmetric prototype-gated pseudo-labeling on UNQUERIED pixels (y_sparse == 255)."""
    conf, labels = z.softmax(1).max(1)
    # Only generate pseudo-labels on unqueried pixels with conf >= conf_thresh
    labels = labels.masked_fill((y_sparse != 255) | (conf < conf_thresh), 255)
    if proto_fg is not None and proto_bg is not None:
        fg_vec, fg_ok = proto_fg
        bg_vec, bg_ok = proto_bg
        both_ok = (fg_ok * bg_ok) > 0.5
        direction = (fg_vec - bg_vec).detach()
        low_margin = (features.float() * direction[None, :, None, None]).sum(1, keepdim=True)
        margin = F.interpolate(low_margin, z.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        discard = both_ok & (((labels == 1) & (margin <= 0.0)) | ((labels == 0) & (margin >= 0.0)))
        labels = labels.masked_fill(discard, 255)
    return labels


def safe_pseudo_loss_branchless(z, y_pseudo):
    """100% branchless standard pixel-averaged CE on accepted unqueried pseudo-labels."""
    valid = (y_pseudo != 255).sum()
    return F.cross_entropy(z, y_pseudo, ignore_index=255, reduction='sum') / valid.clamp_min(1)
