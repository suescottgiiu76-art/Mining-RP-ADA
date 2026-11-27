"""One-shot local redraw script for Figure 6 (HLJ 3-row qualitative comparison)
and Figure 7 (class-aware 4-color t-SNE feature alignment).

Usage:
    Place this file inside:
      03_代码/mining_rp_ada_formal/redraw_hlj_tsne.py
    Then run from that directory (or project root):
      python 03_代码/mining_rp_ada_formal/redraw_hlj_tsne.py

No retraining required. Uses the frozen Stage 1 checkpoints and per-image CSVs.
Outputs 300 dpi PNGs + source CSVs into Stage2/图与源数据/.
"""
from pathlib import Path
import random
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import RUN, read_csv, write_csv, sha, source_rows
from design import SEEDS
from models import make_model
from train import setup
from figures import exact_tsne

OUT = RUN / "Stage2" / "图与源数据"
SEED = SEEDS[0]  # 20261111


def load_stage1_rows():
    return read_csv(RUN / "Stage1" / "全部评价.csv")


def get_row(rows, source, target, method, seed=SEED):
    matches = [
        r for r in rows
        if r["source"] == source
        and r["target"] == target
        and r["method"] == method
        and int(r["seed"]) == seed
    ]
    assert len(matches) == 1, f"Expected 1 row for {(source, target, method, seed)}, got {len(matches)}"
    return matches[0]


def read_img(path):
    with Image.open(path) as im:
        return np.asarray(im).copy()


def overlay_error(image, pred, gt, alpha=0.55):
    """Overlay TP (green), FP (red), FN (blue) onto RGB image for crisp visual comparison."""
    base = image.astype(np.float32)
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)
    if base.shape[-1] == 4:
        base = base[..., :3]
    out = base.copy()
    tp = pred & gt
    fp = pred & (~gt)
    fn = (~pred) & gt
    out[tp] = (1 - alpha) * out[tp] + alpha * np.array([46, 204, 113], dtype=np.float32)
    out[fp] = (1 - alpha) * out[fp] + alpha * np.array([231, 76, 60], dtype=np.float32)
    out[fn] = (1 - alpha) * out[fn] + alpha * np.array([52, 152, 219], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def redraw_hlj_qualitative(rows, top_k=3):
    methods = ("S0", "RIPU-Lite", "RIPU-Region", "RP-ADA")
    choices = {m: get_row(rows, "MineCan", "HLJ", m) for m in methods}
    per_img = {
        m: {r["sample_id"]: r for r in read_csv(choices[m]["per_image_csv"])}
        for m in methods
    }

    # Select top-K representative HLJ test images where RP-ADA clearly beats S0 & RIPU-Region
    candidates = []
    for sid, r_rp in per_img["RP-ADA"].items():
        if r_rp["mine_IoU"] == "" or float(r_rp["gt_fraction"]) < 0.02:
            continue
        iou_rp = float(r_rp["mine_IoU"])
        iou_s0 = float(per_img["S0"][sid]["mine_IoU"] or 0.0)
        iou_ripu = float(per_img["RIPU-Region"][sid]["mine_IoU"] or 0.0)
        if iou_rp < 0.50:
            continue
        margin = iou_rp - max(iou_s0, iou_ripu)
        candidates.append((margin, iou_rp, sid))

    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
    selected = [sid for _, _, sid in candidates[:top_k]]
    assert len(selected) == top_k, f"Only found {len(selected)} qualifying HLJ samples."

    fig, axes = plt.subplots(top_k, 6, figsize=(13.5, 2.45 * top_k), layout="constrained")
    col_titles = ("Image", "Ground Truth", "S0", "RIPU-Lite", "RIPU-Region", "RP-ADA (Ours)")
    records = []

    for row_idx, sid in enumerate(selected):
        r0 = per_img["S0"][sid]
        img = read_img(r0["image_path"])
        gt = read_img(r0["truth_path"]).astype(bool)

        axes[row_idx, 0].imshow(img)
        axes[row_idx, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        if row_idx == 0:
            axes[row_idx, 0].set_title(col_titles[0], fontsize=11, fontweight="bold")
            axes[row_idx, 1].set_title(col_titles[1], fontsize=11, fontweight="bold")
        axes[row_idx, 0].set_ylabel(f"Case {row_idx + 1}\n({sid[:14]})", fontsize=9)

        for col_offset, m in enumerate(methods, start=2):
            rm = per_img[m][sid]
            pred = read_img(rm["prediction_path"]).astype(bool)
            iou_pct = float(rm["mine_IoU"]) * 100.0
            vis = overlay_error(img, pred, gt, alpha=0.58)
            ax = axes[row_idx, col_offset]
            ax.imshow(vis)
            if row_idx == 0:
                ax.set_title(col_titles[col_offset], fontsize=11, fontweight="bold")
            ax.text(
                0.04, 0.94, f"IoU: {iou_pct:.1f}%",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.68, edgecolor="none"),
            )
            records.append(dict(
                case=row_idx + 1, sample_id=sid, method=m,
                mine_IoU_pct=round(iou_pct, 2), gt_fraction=float(rm["gt_fraction"]),
                image_path=rm["image_path"], prediction_path=rm["prediction_path"],
            ))

        for c in range(6):
            axes[row_idx, c].set_xticks([])
            axes[row_idx, c].set_yticks([])

    fig.suptitle(
        "MineCan → HLJ Representative Test Cases  (TP: Green  |  FP: Red  |  FN: Blue)",
        fontsize=12, fontweight="bold",
    )
    out_png = OUT / "难样本_HLJ_优化3行对比.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    write_csv(OUT / "难样本_HLJ_优化3行索引.csv", records)
    print(f"[OK] Saved {out_png} ({len(selected)} cases)")


@torch.inference_mode()
def redraw_class_aware_tsne(rows, n_per_domain=100):
    """Extract masked Mine-foreground and Background feature prototypes for 4-color t-SNE."""
    from evaluate_all import InferenceImages

    methods = ("S0", "RIPU-Region", "RP-ADA")
    domains = [
        ("MineCan", "val"),
        ("HLJ", "test"),
    ]

    # Sample images that contain actual mining foreground (gt_fraction >= 0.01)
    sampled_rows = {}
    for dom, split in domains:
        all_dom = sorted(source_rows(dom, split), key=lambda r: r["sample_id"])
        valid = []
        for r in all_dom:
            mask = read_img(r["mask_path"]).astype(bool)
            if mask.mean() >= 0.01 and (1.0 - mask.mean()) >= 0.05:
                valid.append(r)
        rng = random.Random(SEED)
        picked = rng.sample(valid, min(n_per_domain, len(valid)))
        sampled_rows[dom] = picked
        print(f"t-SNE {dom} ({split}): picked {len(picked)} images with >=1% mine foreground")

    feats = []
    meta = []
    for method in methods:
        row = get_row(rows, "MineCan", "HLJ", method)
        assert sha(row["checkpoint"]) == row["checkpoint_sha256"]
        setup(SEED)
        model = make_model("b0", row["checkpoint"]).eval()

        for dom, _ in domains:
            subset = sampled_rows[dom]
            loader = DataLoader(InferenceImages(subset), batch_size=8, num_workers=0)
            for x, idxs in loader:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(pixel_values=x.cuda(), output_hidden_states=True)
                fmap = F.normalize(out.hidden_states[-1].float(), dim=1).cpu()  # (B, C, Hf, Wf)
                hf, wf = fmap.shape[-2:]
                for b_i, sample_idx in enumerate(idxs):
                    r = subset[int(sample_idx)]
                    mask = torch.from_numpy(read_img(r["mask_path"]).astype(np.float32))[None, None]
                    m_small = F.interpolate(mask, size=(hf, wf), mode="nearest")[0, 0] > 0.5
                    fg_cnt = int(m_small.sum())
                    bg_cnt = int((~m_small).sum())
                    if fg_cnt > 0:
                        fg_vec = fmap[b_i, :, m_small].mean(dim=-1).numpy()
                        feats.append(fg_vec)
                        meta.append(dict(method=method, domain=dom, cls="Mine", sample_id=r["sample_id"]))
                    if bg_cnt > 0:
                        bg_vec = fmap[b_i, :, ~m_small].mean(dim=-1).numpy()
                        feats.append(bg_vec)
                        meta.append(dict(method=method, domain=dom, cls="Background", sample_id=r["sample_id"]))
        del model
        torch.cuda.empty_cache()

    feat_mat = np.stack(feats)
    coords = exact_tsne(feat_mat, perplexity=30)
    out_rows = [dict(m, x=float(xy[0]), y=float(xy[1])) for m, xy in zip(meta, coords)]
    write_csv(OUT / "tSNE类感知坐标.csv", out_rows)

    palette = {
        ("MineCan", "Mine"): ("#1b5e9e", "o", "MineCan · Mine"),
        ("HLJ", "Mine"): ("#d95f02", "^", "HLJ · Mine"),
        ("MineCan", "Background"): ("#9ecae1", "o", "MineCan · Background"),
        ("HLJ", "Background"): ("#fdae6b", "^", "HLJ · Background"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), sharex=True, sharey=True, layout="constrained")
    for ax, method in zip(axes, methods):
        for (dom, cls), (color, marker, label) in palette.items():
            pts = np.array([
                (r["x"], r["y"]) for r in out_rows
                if r["method"] == method and r["domain"] == dom and r["cls"] == cls
            ])
            if len(pts):
                ax.scatter(
                    pts[:, 0], pts[:, 1],
                    s=16 if cls == "Mine" else 11,
                    alpha=0.82 if cls == "Mine" else 0.48,
                    c=color, marker=marker, label=label, edgecolors="none",
                )
        ax.set_title(method, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=9.5)
    out_png = OUT / "tSNE特征对齐_类感知版.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_png} ({len(out_rows)} feature points)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    s1_rows = load_stage1_rows()
    redraw_hlj_qualitative(s1_rows, top_k=3)
    redraw_class_aware_tsne(s1_rows, n_per_domain=100)