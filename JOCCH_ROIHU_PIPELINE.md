# ACM JOCCH (`JOCCH-26-0272`) — Personal A–Z Replication Pipeline on CSC Roihu HPC

> **Paper:** *Adapting CLIP to Long-Tail Distributions via Decoupled LLM-VLM Pseudo-Labeling: A Multi-Label PEFT Benchmark*  
> **HPC Profile:** CSC Roihu (`alijanif`, billing `--account=project_2009043`, storage `/scratch/project_2004072`)  
> **Code Repo:** `~/WS_Farid/ImACCESS` (both local workstation and Roihu)  
> **Overleaf Repo (local):** `~/WS_Farid/overleaf_papers/decoupled_llm_vlm`

---

## 0. Golden Rule & Directory Hierarchy

**ALL paper statistics, tables (Tables 1–8), and figures (Figures 2–4) come strictly from `HISTORY_X4/leak_free/`.**  
Do **not** read any results or plots from `HISTORY_X4/outputs/` (that folder is the old transductive pipeline and is **unused** in the revised JOCCH manuscript).

```text
/scratch/project_2004072/ImACCESS/
├── trash/logs/                                         # All Slurm logs (%x_%a.out)
└── WW_DATASETs/HISTORY_X4/
    ├── metadata_multi_label.csv                        # Raw collected corpus (122,283 rows, 4 archives)
    ├── metadata_multi_label_llm_keywords.csv           # Stage A raw LLM keywords (upstream input to Stage B)
    ├── metadata_multi_label_vlm_keywords.csv           # Stage A raw VLM keywords (upstream input to Stage B)
    ├── lr_grid_search/                                 # Stage C 90-job LR calibration sweep (isolated)
    ├── outputs/                                        # [LEGACY / UNUSED FOR JOCCH — IGNORE]
    └── leak_free/                                      # <<< SINGLE SOURCE OF TRUTH FOR JOCCH PAPER >>>
        ├── img_rgb_mean.gz, img_rgb_std.gz             # Train-only RGB normalization stats
        ├── metadata_multi_label_multimodal.csv         # Full retained leak-free corpus (120,845 rows; Fig. 2 & Tab. 2)
        ├── metadata_multi_label_multimodal_train.csv   # Train split (78,200 rows; K=5,476 canonicals)
        ├── metadata_multi_label_multimodal_val.csv     # Val split   (18,359 rows; early stopping & model selection)
        ├── metadata_multi_label_multimodal_test.csv    # Held-Out Test split (24,286 rows; ALL reported metrics)
        ├── expert_audit/                               # Stage G: 200-image 2-stage blind audit pack (E1)
        ├── rank_ablation/                              # Stage E: 23-job rank sensitivity runs (R2-1, Tab. 6)
        └── outputs/
            ├── leak_free_pipeline_audit.json           # Stage B audit (E3 grouping/split + E2 projection, Tab. 4)
            ├── efficiency_benchmark.json               # Stage F GH200 latency/VRAM profiler (R2-2, Tab. 7)
            ├── seed_{1,2,42}_performance.json          # Stage D Validation metrics (all 11 methods × 3 cols)
            ├── seed_{1,2,42}_test_performance.json     # Stage D Held-Out Test metrics (Tab. 5, Tab. 8, Fig. 3)
            ├── viz/                                    # Stage H-1: Fig. 2 (Radar + Lorenz curve, Gini=0.768)
            └── multimodal_canonical_labels/seed_42/
                ├── *.pth                               # Trained checkpoints (seed 42)
                └── inference/                          # Stage H-2: Fig. 3 (3-seed Test) + Fig. 4 (Test Tail)
```

---

## 1. Quick Roihu Shell Setup & Queue Cheatsheet

Paste once at the start of any Roihu SSH session:

```bash
export H4_RAW="/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4"
export H4_LF="${H4_RAW}/leak_free"
export LOG_DIR="/scratch/project_2004072/ImACCESS/trash/logs"
export REPO="$HOME/WS_Farid/ImACCESS"
```

Useful queue & limit checks (**note:** `gpumedium` caps you at `MaxJobs=50` running and `MaxSubmit=100` total queued tasks — avoid submitting >100 array tasks simultaneously!):

```bash
# Compact live queue view
squeue -u "$USER" -o "%.15i %.12P %.25j %.3t %.10M %.5D %.7Q %.20S %R"

# Exact number of array tasks currently in queue (must stay + new_jobs <= 100)
echo "Tasks in queue: $(($(squeue -u "$USER" -r | wc -l) - 1))"

# Check partition quotas
sacctmgr show assoc user="$USER" format=Account%15,Partition%12,QOS%18,MaxJobs%8,MaxSubmitJobs%14
```

---

## 2. Step-by-Step Pipeline (A → I)

### Stage A — Decoupled LLM + VLM Raw Keyword Extraction *(4× GH200, ~12–24h)*

Extracts decoupled LLM (metadata-only) and VLM (image-only) raw keyword lists using `misc/prompt_template_llm.txt` and `misc/prompt_template_vlm.txt`, writing `metadata_multi_label_llm_keywords.csv` and `metadata_multi_label_vlm_keywords.csv` into `$H4_RAW`.

```bash
cd "$REPO/misc"
sbatch --array=0 roihu_multimodal_annotation.sh
# Monitor:
# tail -f "$LOG_DIR/mm_annot_jccoh_0.out"
```

---

### Stage B — Leak-Free Split (E3) & Strictly Inductive Canonicalization (E2) *(1× GH200, ~1–2h)*

Runs 7-signal duplicate/container/title grouping (`35,779` atomic components, `0` cross-split overlap), splits `65/15/20` (`Train/Val/Test`), fits `Qwen3-VL-Embedding-8B` canonical clustering + $f \ge 4$ pruning **strictly on Train**, and inductively projects Val & Test into `$H4_LF`.

```bash
cd "$REPO/misc"
sbatch roihu_leak_free_prep.sh "$H4_RAW"
# Monitor:
# tail -f "$LOG_DIR/leak_free_prep.out"
```

**Verify Stage B audit numbers (`Table 2` & `Table 4`):**

```bash
python3 - <<'EOF'
import json
d = json.load(open("/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/outputs/leak_free_pipeline_audit.json"))
print("=== E3 GROUPING ==="); print(json.dumps(d["e3_grouping"], indent=2))
print("=== E3 SPLIT ==="); print(json.dumps(d["e3_split"], indent=2))
print("=== E2 PROJECTION ===")
for src, blk in d["e2_canonicalization"].items():
    print(f"[{src}] train_raw={blk['n_train_raw_unique']:,} | canon={blk['n_train_canonicals_before_freq']:,} -> {blk['n_train_canonicals_retained']:,}")
    for tag, st in [("VAL ", blk["val_projection"]), ("TEST", blk["test_projection"])]:
        print(f"  {tag}: retain={st['sample_retention_pct']}% | exact={st['exact_train_map_pct']}% | proj={st['centroid_projected_pct']}% (med={st['projected_sim_median']}) | oov={st['dropped_oov_pct']}% | obs={st['unique_canonicals_observed']:,}")
print("=== FULL RETAINED STATS ==="); print(json.dumps(d["full_retained_distribution_stats"], indent=2))
EOF
```

---

### Stage C — Equal-Budget LR Grid Search Calibration *(90 tasks, 1× GH200 each)*

Calibrates the per-strategy learning rate across 10 trainable methods × 9 log-spaced LRs (`5e-6` .. `5e-2`) in an isolated directory (`$H4_LF/lr_grid_search/`). *(Skip if reusing the calibrated `STRATEGY_LRS` already hardcoded in `historyCLIP/roihu_finetuner.sh`.)*

```bash
cd "$REPO/historyCLIP"
DATASET_DIR="$H4_LF" sbatch --array=0-89 roihu_lr_grid_search.sh

# After all 90 tasks finish (~2s on login node):
python3 summarize_lr_grid_search.py \
  --sweep_dir "$H4_LF/lr_grid_search/ViT-L-14-336px/multimodal_canonical_labels/seed_42"
```

---

### Stage D — 3-Seed Leak-Free Held-Out Test Benchmark *(99 tasks = 3 seeds × 33 tasks, 1× GH200 each)*

Evaluates all 11 strategies (`zero_shot`, `probe`, `full`, `lora`, `lora_plus`, `rslora`, `dora`, `vera`, `ia3`, `tip_adapter_f`, `clip_adapter_v`) × 3 label modalities (`llm`, `vlm`, `multimodal`) × 3 seeds (`42`, `1`, `2`), selecting checkpoints strictly on Val and evaluating once on Held-Out Test.

> **Queue-cap tip:** `3 × 33 = 99` tasks fits right under Roihu's `MaxSubmit=100` cap when the queue is empty. Wait until Stage D drains below ~75 tasks before submitting Stage E (23 tasks).

```bash
cd "$REPO/historyCLIP"

# Submit all 3 seeds against the leak-free dataset:
H4_DIR="$H4_LF" SEED=42 sbatch --job-name=ft_lf_seed_42 --array=0-32 roihu_finetuner.sh
H4_DIR="$H4_LF" SEED=1  sbatch --job-name=ft_lf_seed_01 --array=0-32 roihu_finetuner.sh
H4_DIR="$H4_LF" SEED=2  sbatch --job-name=ft_lf_seed_02 --array=0-32 roihu_finetuner.sh
```

**Verify zero errors across all 99 logs:**

```bash
for f in "$LOG_DIR"/ft_lf_seed_*.out; do
    if grep -qE "Traceback|CUDA out of memory|CANCELLED|TIMEOUT|\[ERROR\]" "$f"; then
        echo "[ISSUE] $(basename "$f")"
        grep -E "STRATEGY\[|COLUMN\[|Traceback|CUDA out of memory|ERROR" "$f" | tail -n 5
    fi
done
echo "Checked $(ls "$LOG_DIR"/ft_lf_seed_*.out | wc -l) ft_lf logs."
```

**Aggregate 3-seed Held-Out Test tables (`Table 5` Modality Ablation & `Table 8` Main Benchmark):**

```bash
cd "$REPO/misc"
python3 aggregate_metrics.py \
  "$H4_LF/outputs/seed_1_test_performance.json" \
  "$H4_LF/outputs/seed_2_test_performance.json" \
  "$H4_LF/outputs/seed_42_test_performance.json"
```

---

### Stage E — R2-1 Rank Sensitivity Ablation *(23 tasks, 1× GH200 each)*

Sweeps $r \in \{4, 8, 16, 32, 64\}$ for `lora`, `lora_plus`, `rslora`, `dora` ($\alpha=16$) and $r \in \{64, 256, 1024\}$ for `vera` in isolated `$H4_LF/rank_ablation/` directories.

```bash
cd "$REPO/historyCLIP"
H4_DIR="$H4_LF" SEED=42 sbatch --array=0-22 roihu_rank_ablation.sh

# After all 23 tasks finish, print Table 6 (plain + LaTeX rows):
cd "$REPO/misc"
python3 summarize_rank_ablation.py \
  --ablation_dir "$H4_LF/rank_ablation" \
  --split test_standard
```

---

### Stage F — R2-2 Computational Efficiency & Inference Latency Profiler *(1× GH200, ~10 min)*

Measures exact trainable parameters, checkpoint size (MB), step time (ms), peak step VRAM (GiB), single-image latency (`bs=1`), batched throughput (`bs=64`), and zero-overhead mergeability across all 11 strategies (`Table 7`).

```bash
cd "$REPO/historyCLIP"
H4_DIR="$H4_LF" sbatch roihu_benchmark_efficiency.sh

# Inspect results:
cat "$LOG_DIR/bench_eff.out"
cat "$H4_LF/outputs/efficiency_benchmark.json"
```

*(Note: verify `--num_classes` in `roihu_benchmark_efficiency.sh` matches the retained Train class count `K` — `5476` for the final Dec 15 corpus.)*

---

### Stage G — E1 Two-Stage Blind Expert Audit *(~30s on Roihu + local browser annotation)*

#### 1) Build the deterministic 200-image stratified Test audit pack on Roihu:

```bash
cd "$REPO/misc"
python3 expert_audit_sampler.py \
  --csv_file  "$H4_LF/metadata_multi_label_multimodal_test.csv" \
  --train_csv "$H4_LF/metadata_multi_label_multimodal_train.csv" \
  --out_dir   "$H4_LF/expert_audit" \
  --n_samples 200 \
  --seed 42
```

#### 2) Download to local workstation, annotate in browser, and score (`Table 3`):

Run these commands on your **local machine** (not Roihu):

```bash
# Transfer audit pack to local machine
mkdir -p "$HOME/datasets/WW_DATASETs/annotation_audit"
rsync -avzh --progress \
  roihu-gpu:/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/expert_audit \
  "$HOME/datasets/WW_DATASETs/annotation_audit/"

# Open annotate_x_200_samples_embedded.html in browser, complete Stage 1 + Stage 2,
# export JSON as audit_Farid.json into the same folder, then compute metrics:
cd "$HOME/WS_Farid/ImACCESS/misc"
python3 expert_audit_metrics.py \
  --annotations "$HOME/datasets/WW_DATASETs/annotation_audit/expert_audit/audit_Farid.json"
```

---

### Stage H — Regenerate ALL Paper Figures (Fig. 2, Fig. 3, Fig. 4)

#### H-1) Figure 2 — Dataset Characteristics (Radar Chart + Lorenz Curve, `Gini = 0.768`) *(~15s on Roihu login node)*

```bash
cd "$REPO/misc"
python3 - <<'EOF'
import ast, os
from collections import Counter
import numpy as np
import pandas as pd
import scipy.stats
import visualize as viz

H4_LF = "/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free"
out_dir = os.path.join(H4_LF, "outputs", "viz")
os.makedirs(out_dir, exist_ok=True)

col = "multimodal_canonical_labels"
df = pd.read_csv(os.path.join(H4_LF, "metadata_multi_label_multimodal.csv"), low_memory=False)
parsed = [ast.literal_eval(x) if isinstance(x, str) else list(x) for x in df[col]]
all_labels = [lbl for row in parsed for lbl in row]
counts = Counter(all_labels)
freq_values = np.array(sorted(counts.values(), reverse=True), dtype=float)
sorted_counts = np.sort(freq_values)
n = len(sorted_counts)

probs = freq_values / freq_values.sum()
H = float(scipy.stats.entropy(probs, base=2))
H_norm = H / np.log2(n)
gini = float((2 * np.sum(np.arange(1, n + 1) * sorted_counts)) / (n * np.sum(sorted_counts)) - (n + 1) / n)
eff_labels = float(2 ** H)
card = np.array([len(row) for row in parsed], dtype=float)
ranks = np.arange(1, n + 1)
alpha = float(-np.polyfit(np.log(ranks), np.log(freq_values), 1)[0])

summary = {
    "Dataset Name": "HISTORY_X4",
    "Total Samples": len(df),
    "Unique Labels": n,
    "Unique Label Combinations": len({tuple(sorted(r)) for r in parsed}),
    "Mean Label Cardinality": float(card.mean()),
    "Median Label Cardinality": float(np.median(card)),
    "Max Label Cardinality": int(card.max()),
    "Shannon Entropy": H,
    "Normalized Entropy": H_norm,
    "Gini Coefficient": gini,
    "Imbalance Ratio": float(freq_values.max() / freq_values.min()),
    "Power Law Exponent (α)": alpha,
    "Effective # of Labels": eff_labels,
    "freqs": freq_values,
}

viz.plot_comparative_lorenz_curve(
    sorted_counts=sorted_counts,
    gini=gini,
    dataset_name="HISTORY_X4",
    label_column=col,
    output_dir=out_dir,
    dpi=300,
)
viz.plot_comparative_radar_chart(
    summary_stats_dict=summary,
    label_col=col,
    output_dir=out_dir,
)
print(f"[SAVED] Gini={gini:.4f}, K={n}, N={len(df)} -> {out_dir}")
EOF
```

#### H-2) Figures 3 & 4 — 3-Seed Held-Out Test Quantitative Curves + Qualitative Tail Retrieval *(1× GH200, ~15–25 min)*

Automatically wipes `inference/` (`CLEAN_INFERENCE_DIR=1`) and generates **both** Figure 3 (`quantitative_*_{map,recall}.{png,pdf}` with 3-seed mean ± std bands) **and** Figure 4 (`qualitative_i2t_tail.png`, `qualitative_t2i_tail.png`, KDE score plots, probe drift CSV/plot) in one GPU job:

```bash
cd "$REPO/historyCLIP"
sbatch roihu_multi_label_inference.sh

# Monitor:
# tail -f "$LOG_DIR/infer_lf_2.out"
```

---

### Stage I — Sync Figures to Local Overleaf Repo & Compile LaTeX

Run on your **local workstation**:

```bash
PAPER="$HOME/WS_Farid/overleaf_papers/decoupled_llm_vlm"
ROIHU_LF="roihu-gpu:/scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free"

# 1) Fig. 2 (Radar Chart + Lorenz Curve from leak_free)
rsync -avzh --progress \
  "${ROIHU_LF}/outputs/viz/multimodal_canonical_labels_comparative_radar_chart.png" \
  "${PAPER}/plots/general/comparative_radar_chart.png"
rsync -avzh --progress \
  "${ROIHU_LF}/outputs/viz/multimodal_canonical_labels_diversity_metrics.png" \
  "${PAPER}/plots/general/diversity_metrics.png"

# 2) Fig. 3 (3-seed Held-Out Test mAP@K & Recall@K plots)
rsync -avzh --progress \
  "${ROIHU_LF}/outputs/multimodal_canonical_labels/seed_42/inference/quantitative_"* \
  "${PAPER}/plots/quantitative/"

# 3) Fig. 4 (Held-Out Test Qualitative Tail Retrieval plots)
rsync -avzh --progress \
  "${ROIHU_LF}/outputs/multimodal_canonical_labels/seed_42/inference/qualitative_"*.png \
  "${PAPER}/plots/qualitative/"

# 4) Compile manuscript & title page cleanly
cd "$PAPER"
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode title_page.tex
```

---

## 3. Paper Artifact → Script & Source File Map

| Paper Element | Generating Stage / Script | Exact Source File(s) in `$H4_LF` |
|---|---|---|
| **Table 1** (Archives) & **Table 2** (Label Sources) | Stage B (`misc/roihu_leak_free_prep.sh`) | `outputs/leak_free_pipeline_audit.json`, `metadata_multi_label_multimodal*.csv` |
| **Table 3** (E1 Expert Audit) | Stage G (`misc/expert_audit_sampler.py` + `expert_audit_metrics.py`) | `expert_audit/` → local `expert_audit_results_x_200_samples.json` |
| **Table 4** (E2/E3 Leakage Audit) | Stage B (`misc/roihu_leak_free_prep.sh`) | `outputs/leak_free_pipeline_audit.json` |
| **Table 5** (Modality Ablation, Shared `K=810`) | Stage D (`historyCLIP/roihu_finetuner.sh` + `misc/aggregate_metrics.py`) | `outputs/seed_{1,2,42}_test_performance.json` |
| **Table 6** (R2-1 Rank Sensitivity, 23 runs) | Stage E (`historyCLIP/roihu_rank_ablation.sh` + `misc/summarize_rank_ablation.py`) | `rank_ablation/*/seed_42_test_performance.json` |
| **Table 7** (R2-2 Efficiency & Latency) | Stage F (`historyCLIP/roihu_benchmark_efficiency.sh`) | `outputs/efficiency_benchmark.json` + `seed_*_test_performance.json` |
| **Table 8** (Main 11-Strategy Benchmark) | Stage D (`historyCLIP/roihu_finetuner.sh` + `misc/aggregate_metrics.py`) | `outputs/seed_{1,2,42}_test_performance.json` |
| **Fig. 1** (Method Overview) | Hand-crafted diagram | `plots/general/method_overview.pdf` |
| **Fig. 2** (Radar Chart + Lorenz Curve) | Stage H-1 (inline EDA script on `$H4_LF`) | `outputs/viz/multimodal_canonical_labels_{comparative_radar_chart,diversity_metrics}.png` |
| **Fig. 3** (3-Seed `mAP@K` Curves) | Stage H-2 (`historyCLIP/roihu_multi_label_inference.sh`) | `outputs/multimodal_canonical_labels/seed_42/inference/quantitative_*_map.{png,pdf}` |
| **Fig. 4** (Qualitative Tail Retrieval) | Stage H-2 (`historyCLIP/roihu_multi_label_inference.sh`) | `outputs/multimodal_canonical_labels/seed_42/inference/qualitative_{t2i,i2t}_tail.png` |
