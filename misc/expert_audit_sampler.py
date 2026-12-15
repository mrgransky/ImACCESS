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
	- images/H4_001_<doc_id>.jpg ...        (resized thumbnails, ~15 MB total for 200 images)
	- annotate_x_<N>_samples.html           (zero-server offline 2-stage blind annotation UI
	                                         with localStorage auto-save and 1-click JSON/CSV export)
	- annotate_x_<N>_samples_embedded.html  (fully self-contained single-file annotation UI with
	                                         base64-embedded images for easy sharing/agent access)
	- visualize_x_<N>_samples.html          (zero-server offline visualization UI with image,
	                                         title/description, raw LLM/VLM, and canonical labels)
	- annotator_template.csv                (spreadsheet fallback)
	- sample_manifest.json                  (full provenance, tier, and source attribution)

Usage (Roihu):
	# Remove old pack cleanly
	rm -rfv /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/expert_audit

	# Build/Rebuild fresh 200-image pack (identical deterministic sample with --seed 42)
	python expert_audit_sampler.py \
		--csv_file  /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/metadata_multi_label_multimodal_test.csv \
		--train_csv /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/metadata_multi_label_multimodal_train.csv \
		--out_dir   /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/expert_audit \
		--n_samples 200 \
		--seed 42	
"""

import argparse
import ast
import base64
import copy
import json
import math
import mimetypes
import os
import re
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from collections import Counter
from typing import Any, Dict, List, Tuple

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
	t0 = time.time()
	if col not in train_df.columns:
		raise KeyError(f"[E1:TIERS] Required column '{col}' missing from train_df. Columns: {list(train_df.columns)}")
	counts = Counter(l for s in train_df[col] for l in parse_list(s))
	if not counts:
		print(f"[E1:TIERS][WARN] No canonical labels parsed from {len(train_df):,} rows in column '{col}'. Returning empty tiers.")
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
		f"[E1:TIERS] Computed strictly from Train ({len(train_df):,} rows, {total:,} label occurrences, {len(ordered):,} classes) "
		f"in {time.time() - t0:.2f}s:"
	)
	print(f"  ├─ head={len(head_set):,} (Pareto >=80% mass; top5={ordered[:5]})")
	print(f"  ├─ body={len(ordered)-len(head_set)-len(tail_set):,}")
	print(f"  └─ tail={len(tail_set):,} (bottom 20%; sample={ordered[-3:]})")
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
	t0 = time.time()
	print(f"[E1:SAMPLE] Starting stratified sampling: pool_rows={len(df):,}, target_n_samples={n_samples}, seed={seed}")
	rng = np.random.RandomState(seed)
	df = df.copy().reset_index(drop=True)
	df["_mm"] = df["multimodal_canonical_labels"].apply(parse_list)
	n_before = len(df)
	df = df[df["_mm"].apply(len) > 0].reset_index(drop=True)
	if len(df) != n_before:
		print(f"[E1:SAMPLE] Filtered {n_before - len(df)} empty-label rows before sampling (remaining={len(df):,}).")

	def _sample_tier(lbls: List[str]) -> str:
		tset = {tiers.get(l, "tail") for l in lbls}
		if "tail" in tset:
			return "has_tail"
		if "body" in tset:
			return "has_body"
		return "head_only"

	df["_tier_bucket"] = df["_mm"].apply(_sample_tier)

	if "dataset" not in df.columns:
		print("[E1:SAMPLE][WARN] 'dataset' column not found; defaulting all rows to 'HISTORY_X4'.")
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
	print(f"[E1:QUOTAS] Target archive quotas (sum={sum(quotas.values())}, floors={floors}): {quotas}")

	selected_indices = []
	for ds, q in quotas.items():
		sub = df[df["dataset"] == ds]
		t_targets = {
			"has_tail": int(round(q * 0.40)),
			"has_body": int(round(q * 0.35)),
			"head_only": q - int(round(q * 0.40)) - int(round(q * 0.35)),
		}
		picked_ds = []
		picked_counts = {}
		for tb, tq in t_targets.items():
			pool = sub[sub["_tier_bucket"] == tb].index.tolist()
			rng.shuffle(pool)
			take = pool[:tq]
			picked_ds.extend(take)
			picked_counts[tb] = len(take)
		n_fallback = 0
		if len(picked_ds) < q:
			leftover = [i for i in sub.index.tolist() if i not in set(picked_ds)]
			rng.shuffle(leftover)
			fallback_take = leftover[: q - len(picked_ds)]
			picked_ds.extend(fallback_take)
			n_fallback = len(fallback_take)
		print(
			f"  ├─ [{ds}] quota={q} | picked={len(picked_ds[:q])} "
			f"| tier_counts={picked_counts} | fallback_fill={n_fallback}"
		)
		selected_indices.extend(picked_ds[:q])

	rng.shuffle(selected_indices)
	print(f"[E1:SAMPLE] Completed selection of {len(selected_indices)} samples in {time.time() - t0:.2f}s.")
	return df.loc[selected_indices].reset_index(drop=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ANNOTATE_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "expert_audit_annotate_template.html")
VISUALIZE_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "expert_audit_visualize_template.html")

def _load_template(path: str) -> str:
	if not os.path.exists(path):
		raise FileNotFoundError(f"HTML template not found: {path}")
	with open(path, "r", encoding="utf-8") as f:
		content = f.read()
	print(f"[TEMPLATE] Loaded {path} ({len(content):,} chars / {len(content.encode('utf-8')) / 1024:.1f} KiB)")
	return content

def _write_embedded_annotate_html(
	out_dir: str,
	manifest_items: List[Dict[str, Any]],
	annotate_template: str,
	verbose: bool = True,
) -> str:
	"""
	Create a fully self-contained single-file annotation HTML (`annotate_x_<N>_samples_embedded.html`)
	by base64-encoding each sample's image directly as a data URI into `SAMPLES`.
	Preserves `original_rel_image_path` on each embedded sample record without mutating `manifest_items`.
	"""
	t0 = time.time()
	n_samples = len(manifest_items)
	embedded_path = os.path.join(out_dir, f"annotate_x_{n_samples}_samples_embedded.html")

	if verbose:
		print("\n" + "-" * 88)
		print(f"[EMBED] Building self-contained embedded annotation HTML for {n_samples} samples...")
		print(f"[EMBED] Image root directory : {out_dir}")
		print(f"[EMBED] Target output file   : {embedded_path}")

	embedded_samples = copy.deepcopy(manifest_items)
	missing: List[Tuple[str, str, str]] = []
	embedded_count = 0
	total_raw_bytes = 0
	total_b64_bytes = 0
	mime_counts: Counter = Counter()

	for i, sample in enumerate(embedded_samples, start=1):
		sample_id = sample.get("sample_id", f"idx_{i}")
		relative_path = sample.get("rel_image_path", "")
		image_path = os.path.join(out_dir, relative_path) if relative_path else ""

		if not relative_path or not os.path.isfile(image_path):
			missing.append((sample_id, relative_path, image_path))
			if verbose:
				print(f"[EMBED][MISS] [{i:03d}/{n_samples}] {sample_id}: missing file '{image_path}' (rel='{relative_path}')")
			continue

		mime_type, _ = mimetypes.guess_type(image_path)
		if not mime_type or not mime_type.startswith("image/"):
			raise ValueError(
				f"[EMBED][ERROR] Unknown or non-image MIME type ({mime_type!r}) for {sample_id}: {image_path}"
			)

		with open(image_path, "rb") as img_f:
			image_bytes = img_f.read()

		encoded = base64.b64encode(image_bytes).decode("ascii")
		total_raw_bytes += len(image_bytes)
		total_b64_bytes += len(encoded)
		mime_counts[mime_type] += 1

		# Preserve the original relative path for reproducibility.
		sample["original_rel_image_path"] = relative_path
		# Embed the image bytes directly as a data URI without recompression.
		sample["rel_image_path"] = f"data:{mime_type};base64,{encoded}"
		embedded_count += 1

		if verbose and (i == 1 or i % 25 == 0 or i == n_samples):
			print(
				f"[EMBED] [{i:03d}/{n_samples}] Embedded {sample_id} "
				f"({mime_type}, raw={len(image_bytes)/1024:.1f} KiB, b64={len(encoded)/1024:.1f} KiB)"
			)

	if missing:
		print(f"\n[EMBED][ERROR] Missing {len(missing)}/{n_samples} image(s) required for embedding:")
		for sample_id, rel_path, abs_path in missing:
			print(f"  ├─ {sample_id}: rel='{rel_path}' | resolved='{abs_path}'")
		raise FileNotFoundError(
			f"Aborted embedded HTML generation: {len(missing)} image(s) missing under {out_dir}"
		)

	assert embedded_count == n_samples, f"Expected {n_samples} embedded images, got {embedded_count}"

	embedded_json = json.dumps(
		embedded_samples,
		ensure_ascii=False,
		separators=(",", ":"),
	).replace("</", "<\\/")
	output_html = annotate_template.replace("__SAMPLES_JSON__", embedded_json)

	with open(embedded_path, "w", encoding="utf-8") as f:
		f.write(output_html)

	out_size_bytes = os.path.getsize(embedded_path)
	out_size_mib = out_size_bytes / (1024 ** 2)

	if verbose:
		print("-" * 88)
		print(f"[EMBED] Completed in {time.time() - t0:.2f}s")
		print(f"  ├─ Samples embedded  : {embedded_count}/{n_samples}")
		print(f"  ├─ MIME breakdown    : {dict(mime_counts)}")
		print(f"  ├─ Raw image payload : {total_raw_bytes / (1024 ** 2):.2f} MiB ({total_raw_bytes:,} bytes)")
		print(f"  ├─ Base64 payload    : {total_b64_bytes / (1024 ** 2):.2f} MiB ({total_b64_bytes:,} chars)")
		print(f"  └─ Output file       : {embedded_path} ({out_size_mib:.2f} MiB)")
		print("-" * 88)

	return embedded_path

def _write_html_files(out_dir: str, manifest_items: List[Dict[str, Any]], verbose: bool = True) -> Tuple[str, str, str]:
	n_samples = len(manifest_items)
	samples_json = json.dumps(manifest_items, ensure_ascii=False).replace("</", "<\\/")

	annotate_template = _load_template(ANNOTATE_TEMPLATE_PATH)
	annotate_path = os.path.join(out_dir, f"annotate_x_{n_samples}_samples.html")
	with open(annotate_path, "w", encoding="utf-8") as f:
		f.write(annotate_template.replace("__SAMPLES_JSON__", samples_json))
	if verbose:
		print(f"[HTML] Wrote {annotate_path} ({os.path.getsize(annotate_path) / 1024:.1f} KiB)")

	viz_template = _load_template(VISUALIZE_TEMPLATE_PATH)
	viz_path = os.path.join(out_dir, f"visualize_x_{n_samples}_samples.html")
	with open(viz_path, "w", encoding="utf-8") as f:
		f.write(viz_template.replace("__SAMPLES_JSON__", samples_json))
	if verbose:
		print(f"[HTML] Wrote {viz_path} ({os.path.getsize(viz_path) / 1024:.1f} KiB)")

	embedded_path = _write_embedded_annotate_html(
		out_dir=out_dir,
		manifest_items=manifest_items,
		annotate_template=annotate_template,
		verbose=verbose,
	)

	return annotate_path, viz_path, embedded_path

def main():
	t_start = time.time()
	parser = argparse.ArgumentParser(description="Build 2-stage blind stratified expert audit package for JOCCH E1")
	parser.add_argument("--csv_file", "-csv", type=str, default=None, help="Split CSV to sample from (e.g. ..._test.csv)")
	parser.add_argument("--train_csv", type=str, default=None, help="Train CSV used strictly to compute Head/Body/Tail tiers")
	parser.add_argument("--out_dir", "-o", type=str, required=True, help="Output directory for self-contained audit pack")
	parser.add_argument("--rebuild_html_only", action="store_true", help="Rebuild HTML files (annotate, embedded, visualize) from existing <out_dir>/sample_manifest.json without re-sampling")
	parser.add_argument("--n_samples", "-n", type=int, default=200)
	parser.add_argument("--thumb_max_side", type=int, default=768)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	print("=" * 88)
	print("[E1: EXPERT AUDIT SAMPLER — RUN CONFIG]")
	print(f"  ├─ Mode              : {'rebuild_html_only' if args.rebuild_html_only else 'full_build'}")
	print(f"  ├─ Output dir        : {args.out_dir}")
	print(f"  ├─ CSV file          : {args.csv_file}")
	print(f"  ├─ Train CSV         : {args.train_csv}")
	print(f"  ├─ n_samples         : {args.n_samples} | thumb_max_side={args.thumb_max_side} | seed={args.seed}")
	print(f"  ├─ Annotate template : {ANNOTATE_TEMPLATE_PATH} (exists={os.path.exists(ANNOTATE_TEMPLATE_PATH)})")
	print(f"  └─ Viz template      : {VISUALIZE_TEMPLATE_PATH} (exists={os.path.exists(VISUALIZE_TEMPLATE_PATH)})")
	print("=" * 88)

	if args.rebuild_html_only:
		manifest_path = os.path.join(args.out_dir, "sample_manifest.json")
		assert os.path.exists(manifest_path), f"Manifest not found: {manifest_path}"
		with open(manifest_path, "r", encoding="utf-8") as f:
			manifest_items = json.load(f)
		print(f"[REBUILD] Loaded {len(manifest_items)} samples from {manifest_path}")
		annotate_path, viz_path, embedded_path = _write_html_files(args.out_dir, manifest_items, verbose=True)
		print(
			f"[OK] Rebuilt {annotate_path}, {embedded_path}, and {viz_path} "
			f"({len(manifest_items)} samples) in {time.time() - t_start:.2f}s"
		)
		return

	assert args.csv_file and args.train_csv, "--csv_file and --train_csv are required unless --rebuild_html_only is set."

	os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
	print(f"[LOAD] Reading train CSV for tier computation: {args.train_csv}")
	train_df = pd.read_csv(args.train_csv, usecols=["multimodal_canonical_labels"], low_memory=False)
	tiers = compute_label_tiers(train_df)

	print(f"[LOAD] Reading split CSV for sampling: {args.csv_file}")
	df = pd.read_csv(args.csv_file, low_memory=False)
	print(f"[LOAD] Split CSV loaded: shape={df.shape}, columns={list(df.columns)}")
	sampled = sample_stratified(df, tiers=tiers, n_samples=args.n_samples, seed=args.seed)

	manifest_items = []
	csv_rows = []
	n_thumb_ok = 0
	n_thumb_miss = 0
	total_thumb_bytes = 0

	print(f"\n[THUMBS] Generating thumbnails (max_side={args.thumb_max_side}px) into {os.path.join(args.out_dir, 'images')}...")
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
					total_thumb_bytes += os.path.getsize(dst_img)
			except Exception as e:
				print(f"[WARN] [{sid}] Could not thumbnail {img_path}: {e}")
				n_thumb_miss += 1
		else:
			print(f"[WARN] [{sid}] Source image path missing: {img_path!r}")
			n_thumb_miss += 1

		if (i + 1) % 25 == 0 or (i + 1) == len(sampled):
			print(f"[THUMBS] Progress {i + 1}/{len(sampled)} | ok={n_thumb_ok} | miss={n_thumb_miss}")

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

	manifest_path = os.path.join(args.out_dir, "sample_manifest.json")
	with open(manifest_path, "w", encoding="utf-8") as f:
		json.dump(manifest_items, f, indent=2, ensure_ascii=False)
	print(f"[MANIFEST] Wrote {manifest_path} ({len(manifest_items)} samples, {os.path.getsize(manifest_path) / 1024:.1f} KiB)")

	template_csv_path = os.path.join(args.out_dir, "annotator_template.csv")
	pd.DataFrame(csv_rows).to_csv(template_csv_path, index=False)
	print(f"[CSV] Wrote {template_csv_path} ({len(csv_rows)} rows, {os.path.getsize(template_csv_path) / 1024:.1f} KiB)")

	annotate_path, viz_path, embedded_path = _write_html_files(args.out_dir, manifest_items, verbose=True)

	ds_summary = Counter(x["archive_short"] for x in manifest_items)
	tb_summary = Counter(x["tier_bucket"] for x in manifest_items)
	lbl_tier_summary = Counter(l["tier"] for x in manifest_items for l in x["canonical_labels"])
	lbl_src_summary = Counter(l["source_hint"] for x in manifest_items for l in x["canonical_labels"])
	n_total_lbls = sum(len(x["canonical_labels"]) for x in manifest_items)
	print("\n" + "=" * 88)
	print(f"[E1: 2-STAGE BLIND AUDIT PACK CREATED] -> {args.out_dir} (elapsed {time.time() - t_start:.2f}s)")
	print("=" * 88)
	print(f"  ├─ Samples                 : {len(manifest_items)} (thumbnails ok={n_thumb_ok}, missing={n_thumb_miss}, {total_thumb_bytes/(1024**2):.2f} MiB)")
	print(f"  ├─ Total canonical labels  : {n_total_lbls} (avg {n_total_lbls/max(len(manifest_items),1):.2f}/image)")
	print(f"  ├─ Samples by archive      : {dict(ds_summary)}")
	print(f"  ├─ Samples by tier bucket  : {dict(tb_summary)}")
	print(f"  ├─ Labels by tier          : {dict(lbl_tier_summary)}")
	print(f"  ├─ Labels by source hint   : {dict(lbl_src_summary)}")
	print(f"  ├─ Annotate UI             : {annotate_path}")
	print(f"  ├─ Annotate UI (Embedded)  : {embedded_path}")
	print(f"  └─ Visualize UI            : {viz_path}")
	print("=" * 88)

if __name__ == "__main__":
	main()