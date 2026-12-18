"""
Expert Pseudo-Label Quality Metrics & Inter-Annotator Agreement (JOCCH E1)
===========================================================================

Supports the 2-stage blind protocol (`protocol == '2stage_blind_v2'`) AND
legacy single-stage exports.

Computes and prints comprehensive debugging diagnostics:
	1. Per-annotator completion audit & individual precision/recall summaries
	2. Inter-Annotator Agreement (IAA):
		 - Pairwise Cohen's kappa (binary Correct vs. Error, and 5-class taxonomy)
		 - Multi-annotator Fleiss' kappa & Krippendorff's alpha (nominal)
		 - Concrete disagreement examples (for optional adjudication)
	3. Micro & macro Precision (with 95% bootstrap CIs), stratified by:
		 - Overall, Frequency Tier (Head/Body/Tail), Source (LLM/VLM/LLM+VLM), Archive
	4. Unanchored Blind Recall & F1 (from locked Stage-1 independent concepts:
		 `covered / (covered + missed)` per annotator & aggregated, with 95% CIs)
	5. Evidence provenance breakdown (Image-visible vs. Metadata-only vs. Both)
	6. Residual Error Taxonomy counts, percentages, concrete examples, & LaTeX table

Usage:
	python expert_audit_metrics.py --annotations /home/farid/datasets/WW_DATASETs/annotation_audit/expert_audit/audit_Farid.json
	python expert_audit_metrics.py --annotations /home/farid/datasets/WW_DATASETs/annotation_audit/expert_audit/audit_Farid.json --plot_out ~/WS_Farid/overleaf_papers/decoupled_llm_vlm/plots/general/expert_audit_summary
	python expert_audit_metrics.py --from_results_json /home/farid/datasets/WW_DATASETs/annotation_audit/expert_audit/expert_audit_results_x_200_samples.json --plot_out ~/WS_Farid/overleaf_papers/decoupled_llm_vlm/plots/general/expert_audit_summary
	python expert_audit_metrics.py --annotations expert_audit/audit_farid.json expert_audit/audit_elina.json expert_audit/audit_sanna.json
	python expert_audit_metrics.py --manifest expert_audit/sample_manifest.json --annotations ~/Downloads/audit_farid.json
"""

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ERROR_CLASSES = [
	"correct",
	"err_granularity_mismatch",
	"err_metonymic_drift",
	"err_canonical_overreach",
	"err_hallucination_artifact",
]

def cohens_kappa(y1: List[str], y2: List[str]) -> float:
	assert len(y1) == len(y2)
	n = len(y1)
	if n == 0:
		return float("nan")
	cats = sorted(set(y1) | set(y2))
	po = sum(a == b for a, b in zip(y1, y2)) / n
	c1, c2 = Counter(y1), Counter(y2)
	pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
	if abs(1.0 - pe) < 1e-12:
		return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
	return (po - pe) / (1.0 - pe)

def fleiss_kappa(ratings_matrix: List[List[str]]) -> float:
	N = len(ratings_matrix)
	if N == 0:
		return float("nan")
	m = len(ratings_matrix[0])
	if m < 2:
		return float("nan")
	cats = sorted({c for row in ratings_matrix for c in row})
	cat_idx = {c: i for i, c in enumerate(cats)}
	K = len(cats)
	M = np.zeros((N, K), dtype=np.float64)
	for i, row in enumerate(ratings_matrix):
		for c in row:
			M[i, cat_idx[c]] += 1.0
	p_j = M.sum(axis=0) / (N * m)
	P_i = (np.sum(M * M, axis=1) - m) / (m * (m - 1))
	P_bar = float(np.mean(P_i))
	P_e = float(np.sum(p_j * p_j))
	if abs(1.0 - P_e) < 1e-12:
		return 1.0 if abs(1.0 - P_bar) < 1e-12 else 0.0
	return (P_bar - P_e) / (1.0 - P_e)

def krippendorff_alpha_nominal(ratings_matrix: List[List[str]]) -> float:
	coincidence = defaultdict(float)
	total_pairs = 0.0
	for row in ratings_matrix:
		valid = [x for x in row if x]
		m_u = len(valid)
		if m_u < 2:
			continue
		for i in range(m_u):
			for j in range(m_u):
				if i != j:
					coincidence[(valid[i], valid[j])] += 1.0 / (m_u - 1)
					total_pairs += 1.0 / (m_u - 1)
	if total_pairs <= 0:
		return float("nan")
	do = sum(v for (a, b), v in coincidence.items() if a != b) / total_pairs
	marg = defaultdict(float)
	for (a, _), v in coincidence.items():
		marg[a] += v
	n_tot = sum(marg.values())
	if n_tot <= 1:
		return float("nan")
	de = 1.0 - sum(v * (v - 1.0) for v in marg.values()) / (n_tot * (n_tot - 1.0))
	if abs(de) < 1e-12:
		return 1.0 if abs(do) < 1e-12 else 0.0
	return 1.0 - (do / de)

def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
	if len(values) == 0:
		return float("nan"), float("nan"), float("nan")
	rng = np.random.RandomState(seed)
	mean = float(np.mean(values))
	boots = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(n_boot)]
	lo, hi = np.percentile(boots, [2.5, 97.5])
	return mean, float(lo), float(hi)

def parse_missing_count(text: str) -> int:
	if not text or not str(text).strip():
		return 0
	return len([x.strip() for x in str(text).replace(";", ",").split(",") if x.strip()])

def _safe_round(val: float, ndigits: int = 4) -> Optional[float]:
	if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
		return None
	return round(float(val), ndigits)

def _resolve_manifest_path(manifest_arg: Optional[str], annotation_paths: List[str]) -> str:
	if manifest_arg:
		manifest_path = os.path.abspath(manifest_arg)
		if not os.path.isfile(manifest_path):
			raise FileNotFoundError(f"Manifest not found: {manifest_path}")
		return manifest_path

	checked = []
	for p in annotation_paths:
		ann_dir = os.path.dirname(os.path.abspath(p))
		candidate = os.path.join(ann_dir, "sample_manifest.json")
		checked.append(candidate)
		if os.path.isfile(candidate):
			print(f"[AUTO-DISCOVER] Resolved manifest from annotation directory: {candidate}")
			return candidate

	raise FileNotFoundError(
		"Could not auto-discover sample_manifest.json alongside --annotations "
		f"(checked: {checked}). Pass --manifest explicitly."
	)

def _apply_pub_rcparams(plt_module: Any) -> None:
	"""Configure consistent, ACM-JOCCH-friendly publication typography."""
	plt_module.rcParams.update({
		"font.family": "sans-serif",
		"font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
		"font.size": 10.0,
		"axes.titlesize": 11.2,
		"axes.labelsize": 10.0,
		"xtick.labelsize": 9.2,
		"ytick.labelsize": 9.2,
		"legend.fontsize": 8.8,
		"pdf.fonttype": 42,
		"ps.fonttype": 42,
	})


def _style_axis(ax: Any, grid_axis: str = "x") -> None:
	"""Apply clean publication styling (subtle grid, no top/right spines)."""
	ax.grid(axis=grid_axis, linestyle=":", alpha=0.55, zorder=0)
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)


def _save_figure(fig: Any, out_prefix: str, suffix: str, dpi: int = 300) -> Tuple[str, str]:
	"""Save a figure as both vector PDF and high-DPI PNG under <out_prefix>_<suffix>."""
	import matplotlib.pyplot as plt

	out_dir = os.path.dirname(os.path.abspath(out_prefix))
	if out_dir:
		os.makedirs(out_dir, exist_ok=True)
	stem = f"{out_prefix}_{suffix}"
	pdf_path = f"{stem}.pdf"
	png_path = f"{stem}.png"
	fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
	fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
	plt.close(fig)
	return pdf_path, png_path


def _plot_stratified_precision(
	results: Dict[str, Any],
	out_prefix: str,
	figsize: Tuple[float, float],
	dpi: int,
) -> Tuple[str, str]:
	"""Plot (1/4): Stratified Precision forest plot with 95% bootstrap CIs."""
	import matplotlib.pyplot as plt

	prec = results["precision_breakdown"]
	micro_p = float(results["precision_recall_f1"]["micro"]["precision"]) * 100.0

	tier_order = [("head", "Head"), ("body", "Body"), ("tail", "Tail")]
	source_order = [
		("VLM", "VLM-Only"),
		("LLM+VLM", "LLM + VLM"),
		("Canonical", "Canonical"),
		("LLM", "LLM-Only"),
	]
	archive_order = [
		("EUROPEANA", "Europeana"),
		("SMU", "SMU"),
		("NATIONAL", "NARA"),
		("WWII", "WWII"),
	]
	group_specs = [
		("By Frequency Tier", prec.get("by_tier", {}), tier_order, "#0072B2"),
		("By Extraction Source", prec.get("by_source", {}), source_order, "#009E73"),
		("By Source Archive", prec.get("by_archive", {}), archive_order, "#E69F00"),
	]

	rows = []  # (y_pos, label, mean_pct, lo_pct, hi_pct, color, is_header)
	y_cursor = 0.0
	dividers = []
	for g_idx, (g_title, g_dict, g_items, g_color) in enumerate(group_specs):
		if g_idx > 0:
			dividers.append(y_cursor - 0.12)
			y_cursor += 0.48
		rows.append((y_cursor, g_title, None, None, None, g_color, True))
		y_cursor += 0.85
		for raw_k, disp_k in g_items:
			if raw_k not in g_dict:
				continue
			blk = g_dict[raw_k]
			rows.append((
				y_cursor,
				f"{disp_k} (n={blk['n_labels']})",
				float(blk["precision"]) * 100.0,
				float(blk["ci95"][0]) * 100.0,
				float(blk["ci95"][1]) * 100.0,
				g_color,
				False,
			))
			y_cursor += 0.85

	fig, ax = plt.subplots(figsize=figsize)
	ax.axvline(micro_p, color="#444444", linestyle="--", linewidth=1.2, zorder=1, alpha=0.85)
	ax.text(
		micro_p - 1.2,
		-0.55,
		f"Overall Micro: {micro_p:.1f}%",
		ha="right",
		va="bottom",
		fontsize=8.6,
		fontweight="bold",
		color="#333333",
	)

	for d_y in dividers:
		ax.axhline(d_y, color="#DDDDDD", linestyle="-", linewidth=0.8, zorder=0)

	ytick_pos, ytick_lbls = [], []
	for y, lbl, mean_p, lo_p, hi_p, col, is_hdr in rows:
		if is_hdr:
			ax.text(25.5, y, lbl, ha="left", va="center", fontsize=9.0, fontweight="bold", color=col)
			continue
		ytick_pos.append(y)
		ytick_lbls.append(lbl)
		ax.errorbar(
			mean_p,
			y,
			xerr=[[mean_p - lo_p], [hi_p - mean_p]],
			fmt="o",
			color=col,
			ecolor=col,
			elinewidth=1.8,
			capsize=3.2,
			capthick=1.3,
			markersize=5.8,
			markeredgecolor="white",
			markeredgewidth=0.6,
			zorder=3,
		)
		ax.text(
			hi_p + 1.5,
			y,
			f"{mean_p:.1f}%",
			ha="left",
			va="center",
			fontsize=8.6,
			fontweight="semibold",
			color="#222222",
			bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.6},
			zorder=4,
		)

	ax.set_yticks(ytick_pos)
	ax.set_yticklabels(ytick_lbls)
	ax.set_ylim(y_cursor - 0.1, -1.25)
	ax.set_xlim(24.0, 111.5)
	xticks = [30, 40, 50, 60, 70, 80, 90, 100]
	ax.set_xticks(xticks)
	ax.set_xticklabels([f"{x}%" for x in xticks])
	ax.set_xlabel("Expert-Validated Precision (%, 95% Bootstrap CI)")
	# ax.set_title("Stratified Precision Breakdown", fontweight="bold", pad=10)
	_style_axis(ax, grid_axis="x")
	fig.tight_layout()
	return _save_figure(fig, out_prefix, "precision", dpi=dpi)


def _plot_error_taxonomy(
	results: Dict[str, Any],
	out_prefix: str,
	figsize: Tuple[float, float],
	dpi: int,
) -> Tuple[str, str]:
	"""Plot (2/4): Residual Error Taxonomy breakdown (% of errors, count, % of all)."""
	import matplotlib.pyplot as plt

	err_tax = results["error_taxonomy"]
	err_meta = [
		("err_metonymic_drift", "Metonymic Drift\n(text-only)", "#D55E00"),
		("err_hallucination_artifact", "Hallucination /\nArtifact", "#CC79A7"),
		("err_granularity_mismatch", "Granularity\nMismatch", "#56B4E9"),
		("err_canonical_overreach", "Canonicalization\nOverreach", "#888888"),
	]
	err_rows = []
	for key, disp, col in err_meta:
		blk = err_tax.get(key, {"count": 0, "pct_of_errors": 0.0, "pct_of_all_labels": 0.0})
		err_rows.append((disp, int(blk["count"]), float(blk["pct_of_errors"]), float(blk["pct_of_all_labels"]), col))
	err_rows.sort(key=lambda x: x[2], reverse=True)
	total_errors = sum(r[1] for r in err_rows)

	fig, ax = plt.subplots(figsize=figsize)
	yb = np.arange(len(err_rows))
	bars = ax.barh(
		yb,
		[r[2] for r in err_rows],
		height=0.54,
		color=[r[4] for r in err_rows],
		edgecolor="white",
		linewidth=0.8,
		zorder=3,
	)
	for bar, (_, cnt, pct_e, pct_all, _) in zip(bars, err_rows):
		ax.text(
			bar.get_width() + 1.4,
			bar.get_y() + bar.get_height() / 2.0,
			f"{pct_e:.1f}% ({cnt})\n[{pct_all:.1f}% all]",
			ha="left",
			va="center",
			fontsize=8.6,
			color="#222222",
		)

	ax.set_yticks(yb)
	ax.set_yticklabels([r[0] for r in err_rows])
	ax.invert_yaxis()
	max_err_pct = max((r[2] for r in err_rows), default=50.0)
	ax.set_xlim(0.0, max(78.0, max_err_pct + 28.0))
	ax.set_xlabel("Share of Residual Errors (%)")
	# ax.set_title(f"Residual Error Taxonomy (n={total_errors})", fontweight="bold", pad=10)
	_style_axis(ax, grid_axis="x")
	fig.tight_layout()
	return _save_figure(fig, out_prefix, "error_taxonomy", dpi=dpi)


def _plot_evidence_provenance(
	results: Dict[str, Any],
	out_prefix: str,
	figsize: Tuple[float, float],
	dpi: int,
) -> Tuple[str, str]:
	"""Plot (3/4): Evidence Provenance of tagged valid labels."""
	import matplotlib.pyplot as plt

	ev_counts = results.get("evidence_provenance_counts") or {}
	ev_meta = [
		("image", "Photo Only\n(VLM-grounded)", "#009E73"),
		("both", "Photo & Caption", "#0072B2"),
		("metadata", "Metadata Only\n(archival context)", "#E69F00"),
	]
	total_ev = sum(int(ev_counts.get(k, 0)) for k, _, _ in ev_meta)
	ev_rows = []
	for key, disp, col in ev_meta:
		cnt = int(ev_counts.get(key, 0))
		pct = (cnt / total_ev * 100.0) if total_ev > 0 else 0.0
		ev_rows.append((disp, cnt, pct, col))

	fig, ax = plt.subplots(figsize=figsize)
	yc = np.arange(len(ev_rows))
	bars = ax.barh(
		yc,
		[r[2] for r in ev_rows],
		height=0.48,
		color=[r[3] for r in ev_rows],
		edgecolor="white",
		linewidth=0.8,
		zorder=3,
	)
	for bar, (_, cnt, pct, _) in zip(bars, ev_rows):
		ax.text(
			bar.get_width() + 1.5,
			bar.get_y() + bar.get_height() / 2.0,
			f"{pct:.1f}% ({cnt})",
			ha="left",
			va="center",
			fontsize=8.8,
			fontweight="semibold",
			color="#222222",
		)

	ax.set_yticks(yc)
	ax.set_yticklabels([r[0] for r in ev_rows])
	ax.invert_yaxis()
	max_ev_pct = max((r[2] for r in ev_rows), default=60.0)
	ax.set_xlim(0.0, max(88.0, max_ev_pct + 26.0))
	ax.set_xlabel("Share of Tagged Valid Labels (%)")
	# ax.set_title(f"Evidence Provenance (n={total_ev})", fontweight="bold", pad=10)
	_style_axis(ax, grid_axis="x")
	fig.tight_layout()
	return _save_figure(fig, out_prefix, "evidence_provenance", dpi=dpi)


def _plot_prf_summary(
	results: Dict[str, Any],
	out_prefix: str,
	figsize: Tuple[float, float],
	dpi: int,
) -> Tuple[str, str]:
	"""Plot (4/4): Overall Precision, Blind Recall & F1 (Micro vs. Macro with 95% CIs)."""
	import matplotlib.pyplot as plt

	prf = results["precision_recall_f1"]
	micro = prf.get("micro", {})
	macro = prf.get("macro_per_image", {})
	n_images = int(prf.get("n_images", results.get("n_manifest_samples", 0)))
	tp = int(round(float(micro.get("precision_tp", 0))))
	fp = int(round(float(micro.get("precision_fp", 0))))
	cov = int(round(float(micro.get("recall_covered_sum", 0))))
	miss = int(round(float(micro.get("recall_missed_sum", 0))))

	metric_specs = [
		("precision", f"Precision\n({tp:,}/{tp + fp:,} labels)"),
		("recall", f"Blind Recall\n({cov:,}/{cov + miss:,} concepts)" if (cov + miss) > 0 else "Blind Recall"),
		("f1", "F1 Score\n(harmonic mean)"),
	]

	micro_vals, macro_vals, macro_err_lo, macro_err_hi, x_labels = [], [], [], [], []
	for key, disp in metric_specs:
		m_val = micro.get(key)
		mac_blk = macro.get(key, {})
		mac_mean = mac_blk.get("mean")
		if m_val is None or mac_mean is None:
			continue
		m_pct = float(m_val) * 100.0
		mac_pct = float(mac_mean) * 100.0
		ci = mac_blk.get("ci95") or [mac_mean, mac_mean]
		lo_pct = float(ci[0]) * 100.0
		hi_pct = float(ci[1]) * 100.0
		micro_vals.append(m_pct)
		macro_vals.append(mac_pct)
		macro_err_lo.append(max(0.0, mac_pct - lo_pct))
		macro_err_hi.append(max(0.0, hi_pct - mac_pct))
		x_labels.append(disp)

	fig, ax = plt.subplots(figsize=figsize)
	x = np.arange(len(x_labels))
	width = 0.34

	bars_micro = ax.bar(
		x - width / 2.0,
		micro_vals,
		width=width,
		color="#0072B2",
		edgecolor="white",
		linewidth=0.8,
		label="Micro (Pooled)",
		zorder=3,
	)
	bars_macro = ax.bar(
		x + width / 2.0,
		macro_vals,
		width=width,
		color="#009E73",
		edgecolor="white",
		linewidth=0.8,
		yerr=[macro_err_lo, macro_err_hi],
		capsize=3.5,
		error_kw={"elinewidth": 1.5, "ecolor": "#222222", "capthick": 1.2, "zorder": 4},
		label="Macro (Per-Image, 95% CI)",
		zorder=3,
	)

	for bar, val in zip(bars_micro, micro_vals):
		ax.text(
			bar.get_x() + bar.get_width() / 2.0,
			val + 1.8,
			f"{val:.1f}%",
			ha="center",
			va="bottom",
			fontsize=8.6,
			fontweight="semibold",
			color="#222222",
		)
	for bar, val, err_hi in zip(bars_macro, macro_vals, macro_err_hi):
		ax.text(
			bar.get_x() + bar.get_width() / 2.0,
			val + err_hi + 1.8,
			f"{val:.1f}%",
			ha="center",
			va="bottom",
			fontsize=8.6,
			fontweight="semibold",
			color="#222222",
		)

	ax.set_xticks(x)
	ax.set_xticklabels(x_labels)
	ax.set_ylim(0.0, 108.0)
	ax.set_yticks([0, 20, 40, 60, 80, 100])
	ax.set_yticklabels([f"{v}%" for v in [0, 20, 40, 60, 80, 100]])
	ax.set_ylabel("Score (%)")
	# ax.set_title(f"Audit Precision, Blind Recall & F1 (n={n_images} Images)", fontweight="bold", pad=10)
	ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
	_style_axis(ax, grid_axis="y")
	fig.tight_layout()
	return _save_figure(fig, out_prefix, "prf_summary", dpi=dpi)


def plot_expert_audit_summary(
	results: Dict[str, Any],
	out_prefix: str,
	dpi: int = 300,
) -> Dict[str, Tuple[str, str]]:
	"""
	Generate four individual publication-ready figures suited for a 2x2 ACM JOCCH grid:
	  1. <out_prefix>_precision.{pdf,png}           - Stratified Precision (95% bootstrap CIs)
	  2. <out_prefix>_error_taxonomy.{pdf,png}      - Residual Error Taxonomy breakdown
	  3. <out_prefix>_evidence_provenance.{pdf,png} - Evidence Provenance of valid labels
	  4. <out_prefix>_prf_summary.{pdf,png}         - Overall Precision, Blind Recall & F1 (Micro vs. Macro)
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt

	_apply_pub_rcparams(plt)
	figsize = (5.4, 4.05)

	outputs = {
		"precision": _plot_stratified_precision(results, out_prefix, figsize=figsize, dpi=dpi),
		"error_taxonomy": _plot_error_taxonomy(results, out_prefix, figsize=figsize, dpi=dpi),
		"evidence_provenance": _plot_evidence_provenance(results, out_prefix, figsize=figsize, dpi=dpi),
		"prf_summary": _plot_prf_summary(results, out_prefix, figsize=figsize, dpi=dpi),
	}
	for name, (pdf_path, png_path) in outputs.items():
		print(f"[PLOT:{name}] Saved -> {pdf_path} & {png_path}")
	return outputs


def main():
	parser = argparse.ArgumentParser(description="Compute E1 expert pseudo-label quality, Blind Recall, and IAA metrics")
	parser.add_argument("--annotations", nargs="+", default=None, help="Path(s) to 1 or more annotator JSON exports")
	parser.add_argument("--manifest", type=str, default=None, help="Optional path to sample_manifest.json (auto-discovered from --annotations directory if omitted)")
	parser.add_argument("--from_results_json", type=str, default=None, help="Plot directly from an already-computed expert_audit_results_*.json without re-bootstrapping")
	parser.add_argument("--plot_out", type=str, default=None, help="Output file prefix (without extension) for the 4 individual .pdf/.png figures (default: <manifest_dir>/expert_audit_summary)")
	parser.add_argument("--no_plot", action="store_true", help="Skip generating the 4 individual summary figures")
	args = parser.parse_args()

	if args.from_results_json:
		res_path = os.path.abspath(args.from_results_json)
		with open(res_path, "r", encoding="utf-8") as f:
			results = json.load(f)
		plot_prefix = os.path.abspath(args.plot_out) if args.plot_out else os.path.join(os.path.dirname(res_path), "expert_audit_summary")
		plot_expert_audit_summary(results=results, out_prefix=plot_prefix, dpi=300)
		return

	if not args.annotations:
		parser.error("Provide --annotations (or --from_results_json to plot from existing results JSON).")

	manifest_path = _resolve_manifest_path(args.manifest, args.annotations)
	manifest_dir = os.path.dirname(manifest_path)

	with open(manifest_path, "r", encoding="utf-8") as f:
		manifest = json.load(f)

	out_json_path = os.path.join(manifest_dir, f"expert_audit_results_x_{len(manifest)}_samples.json")

	ann_data = []
	for path in args.annotations:
		ann_path = os.path.abspath(path)
		if not os.path.isfile(ann_path):
			raise FileNotFoundError(f"Annotation JSON not found: {ann_path}")
		with open(ann_path, "r", encoding="utf-8") as f:
			d = json.load(f)
			if "items" not in d or not isinstance(d["items"], dict):
				raise ValueError(f"Invalid annotation JSON (missing 'items' dict): {ann_path}")
			exp_n = d.get("n_samples")
			if exp_n is not None and exp_n != len(manifest):
				print(
					f"[WARN] Sample count mismatch in {os.path.basename(ann_path)}: "
					f"annotation n_samples={exp_n} vs manifest={len(manifest)}"
				)
			ann_data.append((d.get("annotator_id", os.path.basename(ann_path)), d.get("protocol", "legacy_v1"), d["items"]))

	n_ann = len(ann_data)
	print("=" * 92)
	print(f"[E1 AUDIT DIAGNOSTIC] Manifest: {len(manifest)} images | Annotators: {n_ann}")
	print(f"  ├─ Manifest path : {manifest_path}")
	print(f"  └─ Output JSON   : {out_json_path}")
	print("=" * 92)

	# 0. Per-annotator completion audit
	total_expected_units = sum(len(s["canonical_labels"]) for s in manifest)
	for aid, proto, items in ann_data:
		n_rated = 0
		n_correct = 0
		n_locked = 0
		n_blind_concepts = 0
		n_blind_cov = 0
		n_blind_miss = 0
		for s in manifest:
			st = items.get(s["sample_id"], {})
			if st.get("stage1_locked"):
				n_locked += 1
			n_blind_concepts += len(st.get("blind_concepts") or [])
			for c, m in (st.get("blind_matches") or {}).items():
				if m == "covered":
					n_blind_cov += 1
				elif m == "missed":
					n_blind_miss += 1
			for linfo in s["canonical_labels"]:
				v = (st.get("verdicts") or {}).get(linfo["label"], "")
				if v in ERROR_CLASSES:
					n_rated += 1
					if v == "correct":
						n_correct += 1
		prec_a = n_correct / max(n_rated, 1)
		rec_a = n_blind_cov / max(n_blind_cov + n_blind_miss, 1) if (n_blind_cov + n_blind_miss) > 0 else float("nan")
		rec_str = f"{rec_a:.4f}" if not math.isnan(rec_a) else "N/A"
		print(
			f"  ├─ Annotator '{aid}' ({proto}): rated={n_rated}/{total_expected_units} "
			f"({n_rated/max(total_expected_units,1)*100:.1f}%) | "
			f"indiv_prec={prec_a:.4f} | stage1_locked={n_locked}/{len(manifest)} | "
			f"blind_concepts={n_blind_concepts} (cov={n_blind_cov}, miss={n_blind_miss}, indiv_blind_rec={rec_str})"
		)

	# 1. Build per-(sample, label) rating table (only units rated by ALL annotators)
	unit_records = []
	skipped_units = []
	evidence_counts = Counter()
	disagreements = []

	for s in manifest:
		sid = s["sample_id"]
		doc_id = s.get("doc_id", "")
		for linfo in s["canonical_labels"]:
			lbl = linfo["label"]
			verdicts = []
			for _, _, items in ann_data:
				st = items.get(sid, {})
				v = (st.get("verdicts") or {}).get(lbl, "")
				verdicts.append(v)
				ev = (st.get("evidence") or {}).get(lbl, "")
				if v == "correct" and ev:
					evidence_counts[ev] += 1

			if all(v in ERROR_CLASSES for v in verdicts):
				bin_votes = [1 if v == "correct" else 0 for v in verdicts]
				consensus_correct = 1 if sum(bin_votes) > (len(bin_votes) / 2.0) else 0
				if consensus_correct:
					consensus_class = "correct"
				else:
					err_votes = [v for v in verdicts if v != "correct"]
					consensus_class = Counter(err_votes).most_common(1)[0][0]
				rec = {
					"sample_id": sid,
					"doc_id": doc_id,
					"archive": s["archive_short"],
					"label": lbl,
					"tier": linfo["tier"],
					"source_hint": linfo["source_hint"],
					"verdicts": verdicts,
					"binary_verdicts": ["correct" if v == "correct" else "error" for v in verdicts],
					"consensus_correct": consensus_correct,
					"consensus_class": consensus_class,
				}
				unit_records.append(rec)
				if len(set(rec["binary_verdicts"])) > 1:
					disagreements.append(rec)
			else:
				skipped_units.append((sid, lbl))

	if skipped_units:
		print(
			f"[WARN] Skipped {len(skipped_units)}/{total_expected_units} unrated (sample, label) units "
			f"(first 5: {skipped_units[:5]})"
		)

	if not unit_records:
		raise RuntimeError("No fully-annotated (sample, label) units found across the provided files.")

	# 2. Inter-Annotator Agreement
	iaa: Dict[str, Any] = {"n_units": len(unit_records), "n_annotators": n_ann, "iaa_computed": n_ann >= 2}
	if n_ann >= 2:
		bin_matrix = [r["binary_verdicts"] for r in unit_records]
		cls_matrix = [r["verdicts"] for r in unit_records]
		iaa["binary_fleiss_kappa"] = _safe_round(fleiss_kappa(bin_matrix), 4)
		iaa["binary_krippendorff_alpha"] = _safe_round(krippendorff_alpha_nominal(bin_matrix), 4)
		iaa["taxonomy_fleiss_kappa"] = _safe_round(fleiss_kappa(cls_matrix), 4)
		iaa["taxonomy_krippendorff_alpha"] = _safe_round(krippendorff_alpha_nominal(cls_matrix), 4)
		iaa["n_binary_disagreements"] = len(disagreements)

		pairwise = {}
		for (i, (n1, _, _)), (j, (n2, _, _)) in combinations(enumerate(ann_data), 2):
			y1_b = [r["binary_verdicts"][i] for r in unit_records]
			y2_b = [r["binary_verdicts"][j] for r in unit_records]
			y1_c = [r["verdicts"][i] for r in unit_records]
			y2_c = [r["verdicts"][j] for r in unit_records]
			pairwise[f"{n1}__vs__{n2}"] = {
				"binary_raw_agreement": round(sum(a == b for a, b in zip(y1_b, y2_b)) / len(y1_b), 4),
				"binary_cohens_kappa": _safe_round(cohens_kappa(y1_b, y2_b), 4),
				"taxonomy_raw_agreement": round(sum(a == b for a, b in zip(y1_c, y2_c)) / len(y1_c), 4),
				"taxonomy_cohens_kappa": _safe_round(cohens_kappa(y1_c, y2_c), 4),
			}
		iaa["pairwise"] = pairwise
	else:
		iaa["note"] = "Single-annotator mode (n_annotators=1); IAA metrics require >= 2 annotators."

	# 3. Precision breakdown
	def _prec_block(recs: List[dict]) -> dict:
		arr = np.array([r["consensus_correct"] for r in recs], dtype=np.float64)
		m, lo, hi = bootstrap_ci(arr)
		return {
			"n_labels": len(recs),
			"n_correct": int(arr.sum()),
			"precision": _safe_round(m, 4),
			"ci95": [_safe_round(lo, 4), _safe_round(hi, 4)],
		}

	precision_summary = {
		"overall_micro": _prec_block(unit_records),
		"by_tier": {
			t: _prec_block([r for r in unit_records if r["tier"] == t])
			for t in ("head", "body", "tail")
			if any(r["tier"] == t for r in unit_records)
		},
		"by_source": {
			src: _prec_block([r for r in unit_records if r["source_hint"] == src])
			for src in sorted({r["source_hint"] for r in unit_records})
		},
		"by_archive": {
			arch: _prec_block([r for r in unit_records if r["archive"] == arch])
			for arch in sorted({r["archive"] for r in unit_records})
		},
	}

	# 4. Blind Recall & F1 (supports 2-stage blind protocol AND legacy missing_concepts fallback)
	by_sample = defaultdict(list)
	for r in unit_records:
		by_sample[r["sample_id"]].append(r)

	macro_p, macro_r, macro_f1 = [], [], []
	total_tp_prec = 0.0
	total_fp_prec = 0.0
	blind_cov_total = 0.0
	blind_miss_total = 0.0
	images_without_blind = []
	missed_concept_examples = Counter()
	is_blind_protocol = any(
		str(proto).startswith("2stage_")
		or any(bool((st.get("blind_matches") or {})) for st in items.values())
		for _, proto, items in ann_data
	)

	for sid, recs in by_sample.items():
		tp = sum(r["consensus_correct"] for r in recs)
		fp = len(recs) - tp
		total_tp_prec += tp
		total_fp_prec += fp
		p = tp / max(tp + fp, 1)
		macro_p.append(p)

		if is_blind_protocol:
			# Average annotator-level blind recall on this image: covered / (covered + missed)
			per_ann_r = []
			for _, _, items in ann_data:
				st = items.get(sid, {})
				bm = st.get("blind_matches") or {}
				cov = sum(1 for v in bm.values() if v == "covered")
				miss = sum(1 for v in bm.values() if v == "missed")
				for c, v in bm.items():
					if v == "missed":
						missed_concept_examples[c.lower().strip()] += 1
				blind_cov_total += cov
				blind_miss_total += miss
				if (cov + miss) > 0:
					per_ann_r.append(cov / (cov + miss))
			if per_ann_r:
				r = float(np.mean(per_ann_r))
				macro_r.append(r)
				macro_f1.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
			else:
				images_without_blind.append(sid)
		else:
			fn_counts = [
				parse_missing_count(items.get(sid, {}).get("missing_concepts", ""))
				for _, _, items in ann_data
			]
			fn = float(np.median(fn_counts)) if fn_counts else 0.0
			blind_cov_total += tp
			blind_miss_total += fn
			r = tp / max(tp + fn, 1e-9) if (tp + fn) > 0 else 1.0
			macro_r.append(r)
			macro_f1.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)

	if images_without_blind:
		print(
			f"[WARN] {len(images_without_blind)}/{len(by_sample)} images had 0 Stage-1 blind concepts matched "
			f"(excluded from macro Recall/F1; first 5: {images_without_blind[:5]})"
		)

	micro_p = total_tp_prec / max(total_tp_prec + total_fp_prec, 1.0)
	micro_r = (blind_cov_total / (blind_cov_total + blind_miss_total)) if (blind_cov_total + blind_miss_total) > 0 else float("nan")
	micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (not math.isnan(micro_r) and (micro_p + micro_r) > 0) else float("nan")

	mp_m, mp_lo, mp_hi = bootstrap_ci(np.array(macro_p))
	mr_m, mr_lo, mr_hi = bootstrap_ci(np.array(macro_r))
	mf_m, mf_lo, mf_hi = bootstrap_ci(np.array(macro_f1))

	prf_summary = {
		"recall_protocol": "2stage_blind_unanchored" if is_blind_protocol else "legacy_missing_concepts",
		"n_images": len(by_sample),
		"n_images_with_blind_recall": len(macro_r),
		"micro": {
			"precision_tp": total_tp_prec,
			"precision_fp": total_fp_prec,
			"recall_covered_sum": blind_cov_total,
			"recall_missed_sum": blind_miss_total,
			"precision": _safe_round(micro_p, 4),
			"recall": _safe_round(micro_r, 4),
			"f1": _safe_round(micro_f1, 4),
		},
		"macro_per_image": {
			"precision": {"mean": _safe_round(mp_m, 4), "ci95": [_safe_round(mp_lo, 4), _safe_round(mp_hi, 4)]},
			"recall": {"mean": _safe_round(mr_m, 4), "ci95": [_safe_round(mr_lo, 4), _safe_round(mr_hi, 4)]},
			"f1": {"mean": _safe_round(mf_m, 4), "ci95": [_safe_round(mf_lo, 4), _safe_round(mf_hi, 4)]},
		},
		"top_missed_blind_concepts": missed_concept_examples.most_common(20),
	}

	# 5. Residual Error Taxonomy + concrete examples per error type
	cls_counts = Counter(r["consensus_class"] for r in unit_records)
	cls_examples = defaultdict(list)
	for r in unit_records:
		if r["consensus_class"] != "correct" and len(cls_examples[r["consensus_class"]]) < 10:
			id_tag = f"{r['sample_id']}({r['doc_id']})" if r.get("doc_id") else r["sample_id"]
			cls_examples[r["consensus_class"]].append(f"{id_tag}:{r['label']}({r['archive']})")

	n_tot = len(unit_records)
	n_err = n_tot - cls_counts.get("correct", 0)
	error_taxonomy = {}
	for c in ERROR_CLASSES:
		cnt = cls_counts.get(c, 0)
		error_taxonomy[c] = {
			"count": cnt,
			"pct_of_all_labels": round(cnt / n_tot * 100.0, 2),
			"pct_of_errors": round(cnt / max(n_err, 1) * 100.0, 2) if c != "correct" else 0.0,
			"examples": cls_examples.get(c, []),
		}

	results = {
		"manifest_path": manifest_path,
		"n_manifest_samples": len(manifest),
		"n_unrated_units_skipped": len(skipped_units),
		"iaa": iaa,
		"precision_breakdown": precision_summary,
		"precision_recall_f1": prf_summary,
		"evidence_provenance_counts": dict(evidence_counts),
		"error_taxonomy": error_taxonomy,
	}

	with open(out_json_path, "w", encoding="utf-8") as f:
		json.dump(results, f, indent=2, ensure_ascii=False)

	def _fmt_val(v: float) -> str:
		return f"{v:.4f}" if not math.isnan(v) else "N/A"

	print("\n" + "=" * 92)
	print("[E1 SUMMARY]")
	print(f"  ├─ Units evaluated        : {len(unit_records)}/{total_expected_units} labels across {len(by_sample)}/{len(manifest)} images")
	print(f"  ├─ Micro P / R / F1       : P={_fmt_val(micro_p)} | R={_fmt_val(micro_r)} ({prf_summary['recall_protocol']}) | F1={_fmt_val(micro_f1)}")
	print(f"  ├─ Macro P / R / F1 (95%) : P={_fmt_val(mp_m)} [{_fmt_val(mp_lo)},{_fmt_val(mp_hi)}] | R={_fmt_val(mr_m)} [{_fmt_val(mr_lo)},{_fmt_val(mr_hi)}] | F1={_fmt_val(mf_m)}")
	print("  ├─ Precision by Tier:")
	for t, blk in precision_summary["by_tier"].items():
		print(f"  │     {t:12s}: P={blk['precision']:.4f} {blk['ci95']} ({blk['n_correct']}/{blk['n_labels']})")
	print("  ├─ Precision by Source:")
	for src, blk in precision_summary["by_source"].items():
		print(f"  │     {src:12s}: P={blk['precision']:.4f} {blk['ci95']} ({blk['n_correct']}/{blk['n_labels']})")
	print("  ├─ Precision by Archive:")
	for arch, blk in precision_summary["by_archive"].items():
		print(f"  │     {arch:12s}: P={blk['precision']:.4f} {blk['ci95']} ({blk['n_correct']}/{blk['n_labels']})")
	if n_ann >= 2:
		print(f"  ├─ IAA (Binary)           : Fleiss κ={iaa['binary_fleiss_kappa']:.4f} | Krippendorff α={iaa['binary_krippendorff_alpha']:.4f}")
		print(f"  ├─ IAA (5-class Taxonomy) : Fleiss κ={iaa['taxonomy_fleiss_kappa']:.4f} | Krippendorff α={iaa['taxonomy_krippendorff_alpha']:.4f}")
		if disagreements:
			print(f"  ├─ Sample disagreements ({len(disagreements)} total):")
			for d in disagreements[:10]:
				print(f"  │     {d['sample_id']} | {d['label']!r} ({d['archive']}, {d['tier']}) -> {d['verdicts']}")
	else:
		print("  ├─ IAA                    : Skipped (single-annotator run; >= 2 annotators required)")
	print("  ├─ Error Taxonomy:")
	for c in ERROR_CLASSES:
		et = error_taxonomy[c]
		print(f"  │     {c:28s}: {et['count']:4d} ({et['pct_of_all_labels']:5.2f}% all | {et['pct_of_errors']:5.2f}% err) ex={et['examples'][:3]}")
	if evidence_counts:
		print(f"  ├─ Evidence provenance    : {dict(evidence_counts)}")
	if missed_concept_examples:
		print(f"  └─ Top missed blind terms : {missed_concept_examples.most_common(10)}")
	print("=" * 92)
	print(f"[SAVED] {out_json_path}")

	if not args.no_plot:
		plot_prefix = (
			os.path.abspath(args.plot_out)
			if args.plot_out
			else os.path.join(manifest_dir, "expert_audit_summary")
		)
		plot_expert_audit_summary(results=results, out_prefix=plot_prefix, dpi=300)

if __name__ == "__main__":
	main()