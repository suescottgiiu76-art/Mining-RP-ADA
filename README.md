# RP-ADA Reproducibility & Traceability Package (Computers & Geosciences)

This folder provides the complete source code (`src/`) and frozen evaluation records (`frozen_tables/`) supporting all tables and figures in:
*Region-Prototype Active Domain Adaptation for Lightweight Cross-Regional Open-Pit Mining Semantic Segmentation*.

## 1-to-1 Manuscript Table Mapping
- **Table 1 (Main 6-Direction Results):** `frozen_tables/Table1_Main_6Dir_3Seeds.csv` & `Table1_Pooled_18Pair_Wilcoxon.csv`
- **Table 2 (Multi-Budget & Hyperparameter Sensitivity):** `frozen_tables/Table2_MultiBudget_Sensitivity.csv`
- **Table 3 (Incremental Ablation Study):** `frozen_tables/Table3_Incremental_Ablation.csv`
- **Table 4 (Cross-Backbone Generalization):** `frozen_tables/Table4_CrossBackbone_Generalization.csv`
- **Table 5 (Computational Efficiency):** `frozen_tables/Table5_Computational_Efficiency.csv`

## Core Modules (`src/`)
- `acquire.py` & `region_algorithm.py`: Phase 1 one-shot 64x64 RIPU + L2 prototype greedy diversity acquisition (cap=8) and Phase 2 100% branchless GPU losses.
- `design.py`, `models.py`, `loaders.py`, `loader_fast.py`, `pipeline.py`: Unified BF16/TF32 training protocol across SegFormer-B0 and ResNet50.
- `evaluate.py`, `reports.py`, `figures.py`, `redraw_hlj_tsne.py`: Frozen epoch-20 evaluation, table aggregation, and 300 dpi publication figure generation.
