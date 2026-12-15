"""
Expert Pseudo-Label Quality Audit Sampler & 2-Stage Blind Offline UI (JOCCH E1)
================================================================================

Generates a compact, self-contained annotation package (`expert_audit_pack/`)
stratified across all 4 historical archives (NARA, WWII, Europeana, SMU) and
label frequency tiers (Head / Body / Tail).

Implements a strict 2-STAGE BLIND PROTOCOL to eliminate anchoring bias on Recall:
	- STAGE 1 (BLIND): Shows ONLY the image + original archival title & description.
		Raw LLM/VLM and canonical labels are HIDDEN. The expert independently lists
		salient visual/archival concepts and clicks "Lock Blind Concepts & Reveal".
	- STAGE 2 (VERIFICATION): Once Stage 1 is locked (read-only), the canonical
		pseudo-labels and raw LLM/VLM extractions are revealed. The expert:
			(a) Judges each canonical label for Precision + 5-class error taxonomy, and
			(b) Marks each of their locked Stage-1 concepts as "Covered" vs. "Missed (FN)"
					against the revealed canonical label set.

Outputs inside `--out_dir`:
	- images/H4_001_<doc_id>.jpg ...     (resized thumbnails, ~15 MB total for 200 images)
	- annotate_x_<N>_samples.html        (zero-server offline 2-stage blind annotation UI
	                                      with localStorage auto-save and 1-click JSON/CSV export)
	- visualize_x_<N>_samples.html       (zero-server offline visualization UI with image,
	                                      title/description, raw LLM/VLM, and canonical labels)
	- annotator_template.csv             (spreadsheet fallback)
	- sample_manifest.json               (full provenance, tier, and source attribution)

Usage (Roihu):
	# Remove old pack cleanly
	rm -rfv /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/expert_audit_pack

	# Build/Rebuild fresh 200-image pack (identical deterministic sample with --seed 42)
	python expert_audit_sampler.py \
		--csv_file  /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/metadata_multi_label_multimodal_test.csv \
		--train_csv /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/metadata_multi_label_multimodal_train.csv \
		--out_dir   /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/expert_audit_pack \
		--n_samples 200 \
		--seed 42	
"""

import argparse
import ast
import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

def _extract_safe_doc_id(row: pd.Series) -> str:
	"""Extract a filesystem-safe document ID suffix for audit image filenames."""
	raw = ""
	for col in ("doc_id", "id"):
		val = row.get(col)
		if val is not None and not (isinstance(val, float) and math.isnan(val)):
			s = str(val).strip()
			if s and s.lower() != "nan":
				raw = s
				break
	if not raw:
		doc_url = str(row.get("doc_url", "") or "").strip().rstrip("/")
		if doc_url and doc_url.lower() != "nan":
			raw = doc_url.split("/")[-1]
	if not raw:
		img_path = str(row.get("img_path", "") or "").strip()
		if img_path and img_path.lower() != "nan":
			raw = os.path.splitext(os.path.basename(img_path))[0]
	safe = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip("/"))
	safe = re.sub(r"_+", "_", safe).strip("._-")
	return safe[:64]

def _clean_text(val: Any) -> str:
	if val is None or (isinstance(val, float) and math.isnan(val)):
		return ""
	s = str(val).strip()
	return "" if s.lower() == "nan" else s

def parse_list(val: Any) -> List[str]:
	if isinstance(val, list):
		return [str(x).strip() for x in val if x is not None and str(x).strip()]
	if val is None or (isinstance(val, float) and math.isnan(val)):
		return []
	if isinstance(val, str):
		s = val.strip()
		if not s or s.lower() == "nan":
			return []
		try:
			p = ast.literal_eval(s)
			if isinstance(p, list):
				return [str(x).strip() for x in p if x is not None and str(x).strip()]
		except (ValueError, SyntaxError):
			return []
	return []

def compute_label_tiers(train_df: pd.DataFrame, col: str = "multimodal_canonical_labels") -> Dict[str, str]:
	"""Assign each Train canonical label to 'head' (Pareto 80%), 'tail' (bottom 20%), or 'body'."""
	counts = Counter(l for s in train_df[col] for l in parse_list(s))
	if not counts:
		return {}
	ordered = counts.most_common()
	total = sum(c for _, c in ordered)
	cum = 0
	head_set = set()
	for lbl, c in ordered:
		head_set.add(lbl)
		cum += c
		if cum / total >= 0.80:
			break
	non_head = [lbl for lbl, _ in ordered if lbl not in head_set]
	n_tail = max(1, int(round(0.20 * len(ordered))))
	tail_set = set(non_head[-n_tail:])
	tiers = {}
	for lbl, _ in ordered:
		if lbl in head_set:
			tiers[lbl] = "head"
		elif lbl in tail_set:
			tiers[lbl] = "tail"
		else:
			tiers[lbl] = "body"
	print(
		f"[E1:TIERS] Computed strictly from Train ({len(train_df):,} rows, {len(ordered):,} classes): "
		f"head={len(head_set):,} (Pareto 80%), body={len(ordered)-len(head_set)-len(tail_set):,}, "
		f"tail={len(tail_set):,} (bottom 20%)"
	)
	return tiers

def sample_stratified(
	df: pd.DataFrame,
	tiers: Dict[str, str],
	n_samples: int = 200,
	seed: int = 42,
) -> pd.DataFrame:
	"""
	Stratify across all 4 archives (with scaled minimum floors for SMU and Europeana)
	AND across samples containing Tail, Body, and Head-only labels.
	"""
	rng = np.random.RandomState(seed)
	df = df.copy().reset_index(drop=True)
	df["_mm"] = df["multimodal_canonical_labels"].apply(parse_list)
	n_before = len(df)
	df = df[df["_mm"].apply(len) > 0].reset_index(drop=True)
	if len(df) != n_before:
		print(f"[E1:SAMPLE] Filtered {n_before - len(df)} empty-label rows before sampling.")

	def _sample_tier(lbls: List[str]) -> str:
		tset = {tiers.get(l, "tail") for l in lbls}
		if "tail" in tset:
			return "has_tail"
		if "body" in tset:
			return "has_body"
		return "head_only"

	df["_tier_bucket"] = df["_mm"].apply(_sample_tier)

	if "dataset" not in df.columns:
		df["dataset"] = "HISTORY_X4"

	ds_counts = df["dataset"].value_counts().to_dict()
	print(f"[E1:POOL] Available pool ({len(df):,} rows) by archive: {ds_counts}")
	print(f"[E1:POOL] Available pool by tier bucket: {df['_tier_bucket'].value_counts().to_dict()}")

	quotas: Dict[str, int] = {}
	floors = {
		"SMU": min(max(1, int(round(n_samples * 0.10))), sum(v for k, v in ds_counts.items() if "SMU" in k.upper())),
		"EUROPEANA": min(max(1, int(round(n_samples * 0.175))), sum(v for k, v in ds_counts.items() if "EUROPEANA" in k.upper())),
	}
	assigned_floor = 0
	for ds in sorted(ds_counts.keys()):
		fl = 0
		for tag, val in floors.items():
			if tag in ds.upper():
				fl = val
		quotas[ds] = fl
		assigned_floor += fl

	remaining_budget = max(0, n_samples - assigned_floor)
	rem_pool = {ds: max(0, ds_counts[ds] - quotas[ds]) for ds in ds_counts}
	total_rem_pool = max(1, sum(rem_pool.values()))
	for ds in sorted(ds_counts.keys()):
		extra = int(round(remaining_budget * (rem_pool[ds] / total_rem_pool)))
		quotas[ds] = min(ds_counts[ds], quotas[ds] + extra)

	largest_ds = max(ds_counts.keys(), key=lambda k: ds_counts[k])
	drift = n_samples - sum(quotas.values())
	quotas[largest_ds] = max(0, min(ds_counts[largest_ds], quotas[largest_ds] + drift))
	print(f"[E1:QUOTAS] Target archive quotas (sum={sum(quotas.values())}): {quotas}")

	selected_indices = []
	for ds, q in quotas.items():
		sub = df[df["dataset"] == ds]
		t_targets = {
			"has_tail": int(round(q * 0.40)),
			"has_body": int(round(q * 0.35)),
			"head_only": q - int(round(q * 0.40)) - int(round(q * 0.35)),
		}
		picked_ds = []
		for tb, tq in t_targets.items():
			pool = sub[sub["_tier_bucket"] == tb].index.tolist()
			rng.shuffle(pool)
			picked_ds.extend(pool[:tq])
		if len(picked_ds) < q:
			leftover = [i for i in sub.index.tolist() if i not in set(picked_ds)]
			rng.shuffle(leftover)
			picked_ds.extend(leftover[: q - len(picked_ds)])
		selected_indices.extend(picked_ds[:q])

	rng.shuffle(selected_indices)
	return df.loc[selected_indices].reset_index(drop=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANNOTATE_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "expert_audit_annotate_template.html")
VISUALIZE_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "expert_audit_visualize_template.html")

def _load_template(path: str) -> str:
	if not os.path.exists(path):
		raise FileNotFoundError(f"HTML template not found: {path}")
	with open(path, "r", encoding="utf-8") as f:
		return f.read()

def _write_html_files(out_dir: str, manifest_items: List[Dict[str, Any]]) -> Tuple[str, str]:
	n_samples = len(manifest_items)
	samples_json = json.dumps(manifest_items, ensure_ascii=False)

	annotate_template = _load_template(ANNOTATE_TEMPLATE_PATH)
	annotate_path = os.path.join(out_dir, f"annotate_x_{n_samples}_samples.html")
	with open(annotate_path, "w", encoding="utf-8") as f:
		f.write(annotate_template.replace("__SAMPLES_JSON__", samples_json))

	viz_template = _load_template(VISUALIZE_TEMPLATE_PATH)
	viz_path = os.path.join(out_dir, f"visualize_x_{n_samples}_samples.html")
	with open(viz_path, "w", encoding="utf-8") as f:
		f.write(viz_template.replace("__SAMPLES_JSON__", samples_json))

	return annotate_path, viz_path

def main():
	parser = argparse.ArgumentParser(description="Build 2-stage blind stratified expert audit package for JOCCH E1")
	parser.add_argument("--csv_file", "-csv", type=str, default=None, help="Split CSV to sample from (e.g. ..._test.csv)")
	parser.add_argument("--train_csv", type=str, default=None, help="Train CSV used strictly to compute Head/Body/Tail tiers")
	parser.add_argument("--out_dir", "-o", type=str, required=True, help="Output directory for self-contained audit pack")
	parser.add_argument("--rebuild_html_only", action="store_true", help="Rebuild annotation & visualization HTML files from existing <out_dir>/sample_manifest.json without re-sampling")
	parser.add_argument("--n_samples", "-n", type=int, default=200)
	parser.add_argument("--thumb_max_side", type=int, default=768)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	if args.rebuild_html_only:
		manifest_path = os.path.join(args.out_dir, "sample_manifest.json")
		assert os.path.exists(manifest_path), f"Manifest not found: {manifest_path}"
		with open(manifest_path, "r", encoding="utf-8") as f:
			manifest_items = json.load(f)
		annotate_path, viz_path = _write_html_files(args.out_dir, manifest_items)
		print(f"[OK] Rebuilt {annotate_path} and {viz_path} ({len(manifest_items)} samples) from {manifest_path}")
		return

	assert args.csv_file and args.train_csv, "--csv_file and --train_csv are required unless --rebuild_html_only is set."

	os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
	train_df = pd.read_csv(args.train_csv, usecols=["multimodal_canonical_labels"], low_memory=False)
	tiers = compute_label_tiers(train_df)

	df = pd.read_csv(args.csv_file, low_memory=False)
	sampled = sample_stratified(df, tiers=tiers, n_samples=args.n_samples, seed=args.seed)

	manifest_items = []
	csv_rows = []
	n_thumb_ok = 0
	n_thumb_miss = 0

	for i, row in sampled.iterrows():
		sid = f"H4_{i+1:03d}"
		safe_doc_id = _extract_safe_doc_id(row)
		img_stem = f"{sid}_{safe_doc_id}" if safe_doc_id else sid
		img_path = str(row.get("img_path", ""))
		rel_img = f"images/{img_stem}.jpg"
		dst_img = os.path.join(args.out_dir, rel_img)

		if os.path.exists(img_path):
			try:
				with Image.open(img_path) as im:
					im = im.convert("RGB")
					_resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
					im.thumbnail((args.thumb_max_side, args.thumb_max_side), _resample_lanczos)
					im.save(dst_img, format="JPEG", quality=85)
					n_thumb_ok += 1
			except Exception as e:
				print(f"[WARN] Could not thumbnail {img_path}: {e}")
				n_thumb_miss += 1
		else:
			n_thumb_miss += 1

		ds = str(row.get("dataset", "HISTORY_X4"))
		ds_short = ds.split("_")[0]
		mm_canon = parse_list(row.get("multimodal_canonical_labels"))
		llm_canon = set(parse_list(row.get("llm_canonical_labels")))
		vlm_canon = set(parse_list(row.get("vlm_canonical_labels")))
		raw_llm = parse_list(row.get("llm_based_labels"))
		raw_vlm = parse_list(row.get("vlm_based_labels"))

		lbl_entries = []
		for lbl in mm_canon:
			in_l = lbl in llm_canon or lbl.lower() in {x.lower() for x in raw_llm}
			in_v = lbl in vlm_canon or lbl.lower() in {x.lower() for x in raw_vlm}
			if in_l and in_v:
				src = "LLM+VLM"
			elif in_l:
				src = "LLM"
			elif in_v:
				src = "VLM"
			else:
				src = "Canonical"
			tier = tiers.get(lbl, "tail")
			lbl_entries.append({"label": lbl, "tier": tier, "source_hint": src})
			csv_rows.append({
				"sample_id": sid,
				"archive": ds_short,
				"doc_url": row.get("doc_url", ""),
				"rel_image_path": rel_img,
				"title": _clean_text(row.get("title")),
				"label": lbl,
				"tier": tier,
				"source_hint": src,
				"verdict": "",
				"evidence": "",
				"blind_concepts": "",
				"missed_blind_concepts": "",
				"notes": "",
			})

		manifest_items.append({
			"sample_id": sid,
			"doc_id": safe_doc_id,
			"archive": ds,
			"archive_short": ds_short,
			"tier_bucket": row["_tier_bucket"],
			"doc_url": str(row.get("doc_url", "") or ""),
			"img_path": img_path,
			"rel_image_path": rel_img,
			"title": _clean_text(row.get("title")),
			"description": _clean_text(row.get("description")),
			"raw_llm": raw_llm,
			"raw_vlm": raw_vlm,
			"canonical_labels": lbl_entries,
		})

	with open(os.path.join(args.out_dir, "sample_manifest.json"), "w") as f:
		json.dump(manifest_items, f, indent=2, ensure_ascii=False)

	pd.DataFrame(csv_rows).to_csv(os.path.join(args.out_dir, "annotator_template.csv"), index=False)

	annotate_path, viz_path = _write_html_files(args.out_dir, manifest_items)

	ds_summary = Counter(x["archive_short"] for x in manifest_items)
	tb_summary = Counter(x["tier_bucket"] for x in manifest_items)
	lbl_tier_summary = Counter(l["tier"] for x in manifest_items for l in x["canonical_labels"])
	lbl_src_summary = Counter(l["source_hint"] for x in manifest_items for l in x["canonical_labels"])
	n_total_lbls = sum(len(x["canonical_labels"]) for x in manifest_items)
	print("\n" + "=" * 88)
	print(f"[E1: 2-STAGE BLIND AUDIT PACK CREATED] -> {args.out_dir}")
	print("=" * 88)
	print(f"  ├─ Samples                 : {len(manifest_items)} (thumbnails ok={n_thumb_ok}, missing={n_thumb_miss})")
	print(f"  ├─ Total canonical labels  : {n_total_lbls} (avg {n_total_lbls/max(len(manifest_items),1):.2f}/image)")
	print(f"  ├─ Samples by archive      : {dict(ds_summary)}")
	print(f"  ├─ Samples by tier bucket  : {dict(tb_summary)}")
	print(f"  ├─ Labels by tier          : {dict(lbl_tier_summary)}")
	print(f"  ├─ Labels by source hint   : {dict(lbl_src_summary)}")
	print(f"  ├─ Annotate UI             : {annotate_path}")
	print(f"  └─ Visualize UI            : {viz_path}")
	print("=" * 88)

if __name__ == "__main__":
	main()