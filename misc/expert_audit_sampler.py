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

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HISTORY-X4 2-Stage Blind Expert Pseudo-Label Audit (JOCCH E1)</title>
<style>
	:root { --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --accent: #38bdf8; --ok: #22c55e; --err: #ef4444; --warn: #f59e0b; }
	* { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
	body { margin: 0; background: var(--bg); color: var(--text); }
	header { position: sticky; top: 0; z-index: 10; background: #020617; border-bottom: 1px solid #334155; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
	.brand { font-weight: 700; font-size: 16px; color: var(--accent); }
	.controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
	input[type="text"], textarea, select { background: #0f172a; color: var(--text); border: 1px solid #475569; border-radius: 6px; padding: 7px 10px; font-size: 13px; }
	button { background: #334155; color: var(--text); border: 1px solid #475569; border-radius: 6px; padding: 7px 12px; cursor: pointer; font-size: 13px; font-weight: 600; }
	button:hover { background: #475569; }
	button.primary { background: #0284c7; border-color: #0ea5e9; }
	button.primary:hover { background: #0369a1; }
	button.lockbtn { background: #7c3aed; border-color: #a78bfa; width: 100%; margin-top: 10px; padding: 10px; font-size: 14px; }
	button.lockbtn:hover { background: #6d28d9; }
	main { width: min(1760px, 96vw); margin: 20px auto; padding: 0 12px 60px; display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 22px; align-items: start; }
	@media (max-width: 960px) { main { width: 100%; grid-template-columns: 1fr; padding: 0 14px 48px; } }
	.panel { background: var(--card); border: 1px solid #334155; border-radius: 10px; padding: 18px; min-width: 0; }
	.img-wrap { text-align: center; background: #020617; border-radius: 8px; padding: 10px; min-height: clamp(300px, 48vh, 520px); display: flex; align-items: center; justify-content: center; }
	.img-wrap img { max-width: 100%; max-height: 68vh; border-radius: 4px; object-fit: contain; }
	.meta { margin-top: 12px; font-size: 13px; line-height: 1.5; color: #cbd5e1; }
	.meta b { color: var(--text); }
	.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: #334155; color: #e2e8f0; margin-right: 6px; }
	.badge.tail { background: #7c2d12; color: #fed7aa; }
	.badge.body { background: #713f12; color: #fef08a; }
	.badge.head { background: #14532d; color: #bbf7d0; }
	.badge.stage1 { background: #4c1d95; color: #ddd6fe; }
	.badge.stage2 { background: #065f46; color: #a7f3d0; }
	.stage-box { background: #0f172a; border: 1px solid #475569; border-radius: 8px; padding: 12px; margin-bottom: 14px; }
	.lbl-row { background: #0f172a; border: 1px solid #334155; border-radius: 7px; padding: 8px 10px; margin-bottom: 7px; }
	.lbl-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; gap: 8px; }
	.lbl-name { font-size: 14.5px; font-weight: 700; color: #f8fafc; }
	.canon-pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px; padding: 8px 10px; background: #020617; border: 1px solid #1e40af; border-radius: 7px; }
	.canon-pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12.5px; font-weight: 700; background: #1e3a8a; color: #e0f2fe; border: 1px solid #3b82f6; }
	.canon-pill.pill-err { background: #450a0a; color: #fecaca; border-color: #991b1b; text-decoration: line-through; opacity: 0.75; }
	.verdict-group { display: flex; flex-wrap: wrap; gap: 6px; }
	.vbtn { padding: 6px 10px; font-size: 12px; border-radius: 6px; border: 1px solid #475569; background: #1e293b; color: #cbd5e1; cursor: pointer; transition: all 0.1s ease; }
	.vbtn:hover { border-color: #94a3b8; color: #fff; }
	.vbtn.active-correct { background: #166534; border-color: #22c55e; color: #fff; box-shadow: 0 0 0 1px #22c55e; }
	.vbtn.active-err { background: #991b1b; border-color: #ef4444; color: #fff; box-shadow: 0 0 0 1px #ef4444; }
	.vbtn.active-info { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
	.lbl-row.unrated { border-left: 3px solid #f59e0b; }
	.lbl-row.rated-ok { border-left: 3px solid #22c55e; }
	.lbl-row.rated-err { border-left: 3px solid #ef4444; }
	.guide-box { background: #0c1a2e; border: 1px solid #1e40af; border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; font-size: 12.5px; line-height: 1.5; color: #dbeafe; }
	.next-done-btn { width: 100%; margin-top: 12px; padding: 11px; font-size: 14px; border-radius: 8px; font-weight: 700; }
	.next-done-btn.ready { background: #15803d; border-color: #22c55e; color: #fff; }
	.next-done-btn.ready:hover { background: #166534; }
	.next-done-btn.incomplete { background: #334155; border-color: #64748b; color: #cbd5e1; }
	.small-link { background: transparent; border: 1px solid #475569; color: #94a3b8; font-size: 11px; padding: 3px 8px; }
	.small-link:hover { color: #fff; border-color: #94a3b8; background: #1e293b; }
	.progress { font-size: 13px; color: var(--muted); }
	.rubric { font-size: 12px; color: var(--muted); margin-top: 12px; line-height: 1.5; background: #0f172a; padding: 10px; border-radius: 8px; border: 1px solid #334155; }
	.hidden { display: none; }
</style>
</head>
<body>
<header>
	<div>
		<div class="brand">HISTORY-X4 2-Stage Blind Expert Audit (JOCCH E1)</div>
		<div class="progress" id="progressText">Loading...</div>
	</div>
	<div class="controls">
		<label style="font-size:13px;">Annotator ID: <input type="text" id="annotatorId" autocomplete="off" placeholder="e.g. farid / elina / sanna" style="width:160px;" /></label>
		<button onclick="prevItem()">&larr; Prev</button>
		<select id="jumpSelect" onchange="jumpTo(this.value)"></select>
		<button onclick="nextItem()">Next &rarr;</button>
		<button class="primary" onclick="exportJSON()">Export JSON</button>
		<button onclick="exportCSV()">Export CSV</button>
		<button class="small-link" onclick="resetAll()" title="Delete all saved annotations in this browser and start from scratch">Reset all</button>
	</div>
</header>

<main>
	<section class="panel">
		<div class="img-wrap"><img id="sampleImg" src="" alt="Historical sample" /></div>
		<div class="meta" id="metaBox"></div>
	</section>

	<section class="panel">
		<!-- STAGE 1: BLIND ELICITATION -->
		<div class="stage-box" id="stage1Box">
			<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:8px;">
				<span style="font-weight:700; font-size:14px;">Stage 1: Independent Blind Concept Elicitation</span>
				<span style="display:flex; align-items:center; gap:6px;">
					<span class="badge stage1" id="stage1Badge">BLIND (Labels Hidden)</span>
					<button type="button" class="small-link hidden" id="unlockBtn" onclick="unlockStage1()">Edit</button>
				</span>
			</div>
			<div style="font-size:12px; color:#94a3b8; margin-bottom:8px;">
				Before seeing any model-generated labels, list the 2–6 most salient, reusable visual/archival concepts
				(objects, scenes, occupations, vehicles, infrastructure) supported by the image and metadata, separated by commas.
			</div>
			<textarea id="blindInput" autocomplete="off" style="width:100%; min-height:66px;" placeholder="e.g. dump truck, construction site, mud, road construction" oninput="saveBlindDraft()"></textarea>
			<button type="button" class="lockbtn" id="lockBtn" onclick="lockAndReveal()">
				Lock Blind Concepts &amp; Reveal Pseudo-Labels &rarr;
			</button>
		</div>

		<!-- STAGE 2: REVEALED PSEUDO-LABELS + BLIND RECALL MATCHING -->
		<div id="stage2Box" class="hidden">
			<div class="guide-box">
				<b>Quick Guide (hover any button for details):</b><br/>
				<b>Step 2A — Check the model's labels (Precision):</b> Is each model label accurate for this photo? Click <b>✓ Correct</b> or pick the <b>1 best error reason</b>.<br/>
				<b>Step 2B — Check your Stage 1 list (Recall):</b> Compare each concept <i>you</i> wrote against the blue model-label pills shown right next to it — did the model capture your idea (synonyms count) or miss it?
			</div>

			<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; gap:8px; flex-wrap:wrap;">
				<h3 style="margin:0; font-size:15px;">Step 2A: Rate Each Model Label</h3>
				<span style="display:flex; align-items:center; gap:6px;">
					<button type="button" class="small-link" onclick="markRemainingCorrect()">✓ Mark Unrated as Correct</button>
					<span class="badge stage2" id="stage2StatusBadge">REVEALED</span>
				</span>
			</div>
			<div id="rawProvBox" style="font-size:11.5px; color:#94a3b8; margin-bottom:8px; background:#0f172a; padding:6px 9px; border-radius:6px; border:1px solid #334155;"></div>
			<div id="labelsBox"></div>

			<h3 style="margin:14px 0 4px; font-size:15px;">Step 2B: Did the Model Capture Your Stage 1 Concepts?</h3>
			<div style="font-size:12px; color:#94a3b8; margin-bottom:6px;">
				Look at the model's labels in the blue box below. For each concept you wrote in Stage 1, click <b>✓ Yes, captured</b> if any model label means roughly the same thing (e.g. <i>"plane wreck"</i> &rarr; <i>"crashed airplane"</i>), or <b>✗ No, model missed it</b> if none covers it.
			</div>
			<div id="canonRefBox" class="canon-pills"></div>
			<div id="blindMatchBox"></div>

			<div style="margin-top:10px;">
				<label style="font-size:12px; color:#94a3b8;">Optional notes:</label>
				<input type="text" id="notesInput" autocomplete="off" style="width:100%; margin-top:4px;" placeholder="Optional note (leave blank if straightforward)" oninput="saveNotes()" />
			</div>

			<button type="button" id="nextDoneBtn" class="next-done-btn incomplete" onclick="nextItem()">
				Next Image &rarr;
			</button>
		</div>

		<div class="rubric">
			<b>Error Button Guide (maps 1-to-1 to Section 3.2.3 Error Taxonomy):</b><br/>
			• <b>✓ Correct</b>: Accurately describes something visible in the photo (or a concrete visual object/role unambiguously named in the caption).<br/>
			• <b>Too broad / narrow</b> (<i>Granularity Mismatch</i>): Right topic, but noticeably too generic or too specific compared to the image/metadata.<br/>
			• <b>In text only (not in photo)</b> (<i>Metonymic Drift</i>): Mentioned in the caption/biography/event, but <u>not</u> depicted in the photograph (e.g., "factory" in a plane-wreck photo).<br/>
			• <b>Wrong cluster rename</b> (<i>Canonicalization Overreach</i>): Check <i>Raw LLM / Raw VLM</i> above — the raw word was fine, but clustering renamed it into a different/wrong canonical label.<br/>
			• <b>Hallucination / junk</b> (<i>Hallucination / Artifact</i>): Neither in the photo nor supported by metadata, or an OCR/code/proper-name/non-English artifact.
		</div>
	</section>
</main>

<script>
const SAMPLES = __SAMPLES_JSON__;
const VERDICTS = [
	{ key: "correct", label: "✓ Correct", cls: "active-correct", tip: "Accurately describes the photo (or concrete visual concept supported by caption)" },
	{ key: "err_granularity_mismatch", label: "Too broad / narrow", cls: "active-err", tip: "Granularity mismatch: right topic, but noticeably too generic or too narrow" },
	{ key: "err_metonymic_drift", label: "In text only (not in photo)", cls: "active-err", tip: "Metonymic drift: mentioned in caption/biography/event, NOT visible in the photo" },
	{ key: "err_canonical_overreach", label: "Wrong cluster rename", cls: "active-err", tip: "Canonicalization overreach: raw LLM/VLM label was okay, but clustering renamed it into a different/wrong canonical label" },
	{ key: "err_hallucination_artifact", label: "Hallucination / junk", cls: "active-err", tip: "Unsupported by both photo & text, OCR artifact, named person, or non-English string" }
];
const EVIDENCES = [
	{ key: "image", label: "Photo only (not in text)" },
	{ key: "metadata", label: "Caption only (grounded)" },
	{ key: "both", label: "Both photo & text" }
];

const STORAGE_KEY = "history_x4_expert_audit_v2_blind";
// Open annotate.html?fresh=1 (or #fresh) to wipe any saved session before the UI loads.
if (new URLSearchParams(location.search).get("fresh") === "1" || location.hash === "#fresh") {
	localStorage.removeItem(STORAGE_KEY);
	try { history.replaceState(null, "", location.pathname); } catch (e) { /* file:// may refuse */ }
}
let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{"annotator_id":"","items":{}}');
let idx = 0;

function resetAll() {
	if (!confirm("Delete ALL saved annotations in this browser and start from scratch?\n\nExport JSON/CSV first if you need the current data.")) return;
	localStorage.removeItem(STORAGE_KEY);
	state = { annotator_id: "", items: {} };
	idx = 0;
	document.getElementById("annotatorId").value = "";
	document.getElementById("blindInput").value = "";
	document.getElementById("notesInput").value = "";
	render();
}

function persist() {
	state.annotator_id = document.getElementById("annotatorId").value.trim();
	localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
	updateProgress();
}

function getItemState(sid) {
	if (!state.items[sid]) {
		state.items[sid] = {
			stage1_locked: false,
			stage1_locked_at: null,
			blind_draft: "",
			blind_concepts: [],
			blind_matches: {},
			verdicts: {},
			evidence: {},
			notes: ""
		};
	}
	return state.items[sid];
}

function isComplete(sample) {
	const st = state.items[sample.sample_id];
	if (!st || !st.stage1_locked) return false;
	const allVerdicts = sample.canonical_labels.every(l => Boolean(st.verdicts[l.label]));
	const allBlindMatched = (st.blind_concepts || []).every(c => Boolean(st.blind_matches[c]));
	return allVerdicts && allBlindMatched;
}

function updateProgress() {
	const done = SAMPLES.filter(isComplete).length;
	document.getElementById("progressText").textContent =
		`Sample ${idx + 1} / ${SAMPLES.length}  |  Completed: ${done} / ${SAMPLES.length} (${(100 * done / SAMPLES.length).toFixed(1)}%)`;
	const sel = document.getElementById("jumpSelect");
	if (sel.options.length === SAMPLES.length) {
		SAMPLES.forEach((s, i) => {
			sel.options[i].textContent = `${isComplete(s) ? "✓ " : "○ "}#${i + 1} (${s.archive_short})`;
		});
		sel.selectedIndex = idx;
	}
}

function escapeHtml(str) {
	return String(str).replace(/[&<>"']/g, m => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[m]));
}

function render() {
	const s = SAMPLES[idx];
	const st = getItemState(s.sample_id);
	document.getElementById("sampleImg").src = s.rel_image_path;
	document.getElementById("metaBox").innerHTML = `
		<div style="margin-bottom:8px;">
			<span class="badge">${s.archive_short}</span>
			<span class="badge">${s.sample_id}</span>
		</div>
		<div><b>Title:</b> ${escapeHtml(s.title || "(none)")}</div>
		<div style="margin-top:6px;"><b>Description:</b> ${escapeHtml(s.description || "(none)")}</div>
	`;

	// Stage 1 UI
	const blindEl = document.getElementById("blindInput");
	const lockBtn = document.getElementById("lockBtn");
	const unlockBtn = document.getElementById("unlockBtn");
	const stage1Badge = document.getElementById("stage1Badge");
	const stage2Box = document.getElementById("stage2Box");

	if (!st.stage1_locked) {
		blindEl.disabled = false;
		blindEl.value = st.blind_draft || "";
		lockBtn.classList.remove("hidden");
		unlockBtn.classList.add("hidden");
		stage1Badge.textContent = "BLIND (Labels Hidden)";
		stage2Box.classList.add("hidden");
	} else {
		blindEl.disabled = true;
		blindEl.value = (st.blind_concepts || []).join(", ");
		lockBtn.classList.add("hidden");
		unlockBtn.classList.remove("hidden");
		stage1Badge.textContent = `LOCKED (${st.blind_concepts.length} concepts)`;
		stage2Box.classList.remove("hidden");

		document.getElementById("rawProvBox").innerHTML = `
			<b>Raw LLM:</b> ${escapeHtml((s.raw_llm || []).join(", ") || "(none)")}<br/>
			<b>Raw VLM:</b> ${escapeHtml((s.raw_vlm || []).join(", ") || "(none)")}
		`;

		// Stage 2A: Canonical label verdicts (DOM addEventListener — safe for any quotes/characters)
		const box = document.getElementById("labelsBox");
		box.innerHTML = "";
		let nLblDone = 0;
		s.canonical_labels.forEach(item => {
			const cur = st.verdicts[item.label] || "";
			const curEv = st.evidence[item.label] || "";
			if (cur) nLblDone += 1;
			const row = document.createElement("div");
			row.className = "lbl-row " + (!cur ? "unrated" : (cur === "correct" ? "rated-ok" : "rated-err"));

			const hdr = document.createElement("div");
			hdr.className = "lbl-header";
			hdr.innerHTML = `
				<span class="lbl-name">${escapeHtml(item.label)}</span>
				<span>
					<span class="badge ${item.tier}">${item.tier}</span>
					<span class="badge">${item.source_hint}</span>
				</span>
			`;
			row.appendChild(hdr);

			const vgrp = document.createElement("div");
			vgrp.className = "verdict-group";
			VERDICTS.forEach(v => {
				const btn = document.createElement("button");
				btn.type = "button";
				btn.className = "vbtn" + (cur === v.key ? (" " + v.cls) : "");
				btn.textContent = v.label;
				if (v.tip) btn.title = v.tip;
				btn.addEventListener("click", () => setVerdict(s.sample_id, item.label, v.key));
				vgrp.appendChild(btn);
			});
			row.appendChild(vgrp);

			if (cur === "correct") {
				const evWrap = document.createElement("div");
				evWrap.style.cssText = "margin-top:7px; display:flex; align-items:center; gap:6px; font-size:11px; color:#94a3b8;";
				const evLbl = document.createElement("span");
				evLbl.textContent = "Evidence (optional):";
				evWrap.appendChild(evLbl);
				EVIDENCES.forEach(e => {
					const ebtn = document.createElement("button");
					ebtn.type = "button";
					ebtn.className = "vbtn" + (curEv === e.key ? " active-info" : "");
					ebtn.style.cssText = "padding:2px 7px; font-size:11px;";
					ebtn.textContent = e.label;
					ebtn.addEventListener("click", () => setEvidence(s.sample_id, item.label, e.key));
					evWrap.appendChild(ebtn);
				});
				row.appendChild(evWrap);
			}

			box.appendChild(row);
		});

		// Stage 2B: Show canonical labels right here as visible blue pills so annotator never has to scroll up
		const refBox = document.getElementById("canonRefBox");
		refBox.innerHTML = "";
		const refTitle = document.createElement("span");
		refTitle.style.cssText = "font-size:12px; color:#93c5fd; font-weight:600; align-self:center; margin-right:4px;";
		refTitle.textContent = "Model's canonical labels:";
		refBox.appendChild(refTitle);
		s.canonical_labels.forEach(item => {
			const pill = document.createElement("span");
			const v = st.verdicts[item.label] || "";
			pill.className = "canon-pill" + (v && v !== "correct" ? " pill-err" : "");
			pill.textContent = item.label;
			if (v && v !== "correct") pill.title = "Marked as error in Step 2A";
			refBox.appendChild(pill);
		});

		// Stage 2B: Match locked blind concepts (DOM addEventListener — safe for any quotes/characters)
		const bmBox = document.getElementById("blindMatchBox");
		bmBox.innerHTML = "";
		let nBlindDone = 0;
		const totalBlind = (st.blind_concepts || []).length;
		if (totalBlind === 0) {
			bmBox.innerHTML = `<div style="font-size:12px; color:#94a3b8;">(No blind concepts entered in Stage 1.)</div>`;
		} else {
			st.blind_concepts.forEach(c => {
				const curM = st.blind_matches[c] || "";
				if (curM) nBlindDone += 1;
				const row = document.createElement("div");
				row.className = "lbl-row " + (!curM ? "unrated" : (curM === "covered" ? "rated-ok" : "rated-err"));
				row.style.cssText = "display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;";

				const cSpan = document.createElement("span");
				cSpan.style.cssText = "font-weight:600; font-size:13.5px;";
				cSpan.textContent = `“${c}”`;
				row.appendChild(cSpan);

				const mgrp = document.createElement("div");
				mgrp.className = "verdict-group";

				const covBtn = document.createElement("button");
				covBtn.type = "button";
				covBtn.className = "vbtn" + (curM === "covered" ? " active-correct" : "");
				covBtn.textContent = "✓ Yes, captured above";
				covBtn.title = "One of the blue model canonical labels above conveys this concept (synonyms count)";
				covBtn.addEventListener("click", () => setBlindMatch(s.sample_id, c, "covered"));
				mgrp.appendChild(covBtn);

				const misBtn = document.createElement("button");
				misBtn.type = "button";
				misBtn.className = "vbtn" + (curM === "missed" ? " active-err" : "");
				misBtn.textContent = "✗ No, model missed it";
				misBtn.title = "None of the model canonical labels above captures this concept (False Negative)";
				misBtn.addEventListener("click", () => setBlindMatch(s.sample_id, c, "missed"));
				mgrp.appendChild(misBtn);

				row.appendChild(mgrp);
				bmBox.appendChild(row);
			});
		}

		const totalLbl = s.canonical_labels.length;
		const remLbl = totalLbl - nLblDone;
		const remBlind = totalBlind - nBlindDone;
		const statusBadge = document.getElementById("stage2StatusBadge");
		statusBadge.textContent = `Labels ${nLblDone}/${totalLbl} · Blind ${nBlindDone}/${totalBlind}`;

		const nextDoneBtn = document.getElementById("nextDoneBtn");
		if (remLbl === 0 && remBlind === 0) {
			nextDoneBtn.className = "next-done-btn ready";
			nextDoneBtn.textContent = idx < SAMPLES.length - 1
				? "✓ Sample Complete — Go to Next Image →"
				: "✓ Final Sample Complete! Click Export JSON above";
		} else {
			nextDoneBtn.className = "next-done-btn incomplete";
			nextDoneBtn.textContent = `Remaining on this image: ${remLbl} label(s), ${remBlind} blind concept(s)  (or click to skip →)`;
		}

		document.getElementById("notesInput").value = st.notes || "";
	}
	updateProgress();
}

function unlockStage1() {
	const s = SAMPLES[idx];
	const st = getItemState(s.sample_id);
	st.blind_draft = (st.blind_concepts || []).join(", ");
	st.stage1_locked = false;
	persist();
	render();
}

function markRemainingCorrect() {
	const s = SAMPLES[idx];
	const st = getItemState(s.sample_id);
	s.canonical_labels.forEach(item => {
		if (!st.verdicts[item.label]) {
			st.verdicts[item.label] = "correct";
		}
	});
	persist();
	render();
}

function saveBlindDraft() {
	getItemState(SAMPLES[idx].sample_id).blind_draft = document.getElementById("blindInput").value;
	persist();
}

function lockAndReveal() {
	const s = SAMPLES[idx];
	const st = getItemState(s.sample_id);
	const raw = (document.getElementById("blindInput").value || "").trim();
	const parsed = raw ? raw.replace(/;/g, ",").split(",").map(x => x.trim()).filter(Boolean) : [];
	if (parsed.length === 0) {
		if (!confirm("You did not enter any blind concepts in Stage 1. Lock anyway with 0 blind concepts?")) return;
	}
	// Deduplicate case-insensitively preserving order
	const seen = new Set();
	const uniq = [];
	parsed.forEach(c => { const k = c.toLowerCase(); if (!seen.has(k)) { seen.add(k); uniq.push(c); } });
	st.blind_concepts = uniq;
	st.stage1_locked = true;
	st.stage1_locked_at = new Date().toISOString();
	// Auto-pre-mark exact case-insensitive matches as 'covered' (annotator can override)
	const canonLower = new Set(s.canonical_labels.map(x => x.label.toLowerCase()));
	uniq.forEach(c => { if (canonLower.has(c.toLowerCase())) st.blind_matches[c] = "covered"; });
	persist();
	render();
}

function setVerdict(sid, label, verdict) {
	getItemState(sid).verdicts[label] = verdict;
	persist();
	render();
}
function setEvidence(sid, label, ev) {
	getItemState(sid).evidence[label] = ev;
	persist();
	render();
}
function setBlindMatch(sid, concept, status) {
	getItemState(sid).blind_matches[concept] = status;
	persist();
	render();
}
function saveNotes() {
	getItemState(SAMPLES[idx].sample_id).notes = document.getElementById("notesInput").value;
	persist();
}
function prevItem() { if (idx > 0) { idx--; render(); } }
function nextItem() { if (idx < SAMPLES.length - 1) { idx++; render(); } }
function jumpTo(v) { idx = parseInt(v, 10); render(); }

function downloadFile(content, filename, mime) {
	const blob = new Blob([content], { type: mime });
	const a = document.createElement("a");
	a.href = URL.createObjectURL(blob);
	a.download = filename;
	a.click();
}

function exportJSON() {
	persist();
	const aid = state.annotator_id || "annotator_unnamed";
	const payload = {
		protocol: "2stage_blind_v2",
		annotator_id: aid,
		exported_at: new Date().toISOString(),
		n_samples: SAMPLES.length,
		items: state.items
	};
	downloadFile(JSON.stringify(payload, null, 2), `audit_${aid}.json`, "application/json");
}

function exportCSV() {
	persist();
	const aid = state.annotator_id || "annotator_unnamed";
	const rows = [["annotator_id","sample_id","archive","label","tier","source_hint","verdict","evidence","blind_concepts","missed_blind_concepts","notes"]];
	SAMPLES.forEach(s => {
		const st = getItemState(s.sample_id);
		const missed = (st.blind_concepts || []).filter(c => st.blind_matches[c] === "missed").join("; ");
		const allB = (st.blind_concepts || []).join("; ");
		s.canonical_labels.forEach(item => {
			rows.push([
				aid, s.sample_id, s.archive_short, item.label, item.tier, item.source_hint,
				st.verdicts[item.label] || "", st.evidence[item.label] || "", allB, missed, st.notes || ""
			].map(x => `"${String(x).replace(/"/g, '""')}"`));
		});
	});
	downloadFile(rows.map(r => r.join(",")).join("\n"), `audit_${aid}.csv`, "text/csv");
}

window.addEventListener("DOMContentLoaded", () => {
	document.getElementById("annotatorId").value = state.annotator_id || "";
	document.getElementById("annotatorId").addEventListener("input", persist);
	const sel = document.getElementById("jumpSelect");
	SAMPLES.forEach((s, i) => {
		const opt = document.createElement("option");
		opt.value = i;
		opt.textContent = `#${i + 1}`;
		sel.appendChild(opt);
	});
	render();
});
</script>
</body>
</html>
"""

VIZ_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HISTORY-X4 Pseudo-Label Visualizer</title>
<style>
	:root { --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f1f5f9; --accent: #38bdf8; }
	* { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
	body { margin: 0; background: var(--bg); color: var(--text); }
	header { position: sticky; top: 0; z-index: 10; background: #020617; border-bottom: 1px solid #334155; padding: 12px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
	.brand { font-weight: 700; font-size: 16px; color: var(--accent); }
	.progress { font-size: 13px; color: var(--muted); }
	.controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
	select, button { background: #334155; color: var(--text); border: 1px solid #475569; border-radius: 6px; padding: 7px 12px; font-size: 13px; font-weight: 600; cursor: pointer; }
	select { background: #0f172a; font-weight: 500; }
	button:hover:not(:disabled) { background: #475569; }
	button:disabled { opacity: 0.45; cursor: not-allowed; }
	main { width: min(1760px, 96vw); margin: 20px auto; padding: 0 12px 60px; display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 22px; align-items: start; }
	@media (max-width: 960px) { main { width: 100%; grid-template-columns: 1fr; padding: 0 14px 48px; } }
	.panel { background: var(--card); border: 1px solid #334155; border-radius: 10px; padding: 18px; min-width: 0; }
	.img-wrap { text-align: center; background: #020617; border-radius: 8px; padding: 10px; min-height: clamp(300px, 48vh, 520px); display: flex; align-items: center; justify-content: center; }
	.img-wrap img { max-width: 100%; max-height: 68vh; border-radius: 4px; object-fit: contain; }
	.meta { margin-top: 14px; font-size: 14px; line-height: 1.6; color: #cbd5e1; }
	.meta b { color: var(--text); }
	.meta a { color: var(--accent); text-decoration: none; font-size: 12px; }
	.meta a:hover { text-decoration: underline; }
	.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; background: #334155; color: #e2e8f0; margin-right: 6px; }
	.badge.src-llm { background: #1e3a8a; color: #bfdbfe; }
	.badge.src-vlm { background: #4c1d95; color: #ddd6fe; }
	.badge.src-both { background: #065f46; color: #a7f3d0; }
	.badge.tail { background: #7c2d12; color: #fed7aa; }
	.badge.body { background: #713f12; color: #fef08a; }
	.badge.head { background: #14532d; color: #bbf7d0; }
	.section-card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 16px 18px; margin-bottom: 18px; }
	.section-title { display: flex; justify-content: space-between; align-items: center; font-size: 17px; font-weight: 700; color: #f8fafc; margin-bottom: 14px; }
	.raw-subrows { display: flex; flex-direction: column; gap: 12px; }
	.raw-subrow { display: flex; align-items: flex-start; gap: 10px; flex-wrap: wrap; background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }
	.raw-subrow-hdr { min-width: 96px; padding-top: 4px; }
	.raw-subrow-hdr .badge { font-size: 12px; padding: 4px 10px; margin-right: 0; }
	.raw-union-list { display: flex; flex-wrap: wrap; gap: 8px; flex: 1; }
	.raw-union-pill { display: inline-block; padding: 6px 12px; border-radius: 999px; font-size: 15px; font-weight: 500; background: #0f172a; color: #f1f5f9; border: 1px solid #475569; }
	.canon-list { display: flex; flex-wrap: wrap; gap: 10px; }
	.canon-pill { display: inline-flex; align-items: center; gap: 8px; padding: 8px 14px; border-radius: 8px; font-size: 16px; font-weight: 600; background: #1e293b; color: #f8fafc; border: 1px solid #334155; }
	.canon-pill .badge { margin-right: 0; font-size: 11px; padding: 2px 8px; }
	.raw-union-pill.in-text-both { border-color: #10b981; box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.45); }
	.raw-union-pill.in-text-llm { border-color: #3b82f6; box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.45); }
	.raw-union-pill.in-text-vlm { border-color: #8b5cf6; box-shadow: 0 0 0 1px rgba(139, 92, 246, 0.45); }
	.canon-pill.in-text-canon { border-color: #22d3ee; box-shadow: 0 0 0 1px rgba(34, 211, 238, 0.5); }
	mark.hl { background: transparent; color: inherit; padding: 1px 4px; border-radius: 4px; font-weight: 600; }
	mark.hl-both { background: #065f46; color: #a7f3d0; border: 1px solid #10b981; }
	mark.hl-llm { background: #1e3a8a; color: #bfdbfe; border: 1px solid #3b82f6; }
	mark.hl-vlm { background: #4c1d95; color: #ddd6fe; border: 1px solid #8b5cf6; }
	mark.tier-head { border-bottom: 3px solid #22c55e; }
	mark.tier-body { border-bottom: 3px solid #facc15; }
	mark.tier-tail { border-bottom: 3px solid #f97316; }
	.empty-msg { font-size: 14px; color: var(--muted); font-style: italic; }
	.hint { font-size: 13px; color: var(--muted); margin-top: 8px; }
</style>
</head>
<body>
<header>
	<div>
		<div class="brand">HISTORY-X4 Sample &amp; Pseudo-Label Visualizer</div>
		<div class="progress" id="progressText">Loading...</div>
	</div>
	<div class="controls">
		<select id="archiveFilter" onchange="applyFilters()" title="Filter by archive">
			<option value="ALL">Archive: All</option>
		</select>
		<select id="tierFilter" onchange="applyFilters()" title="Filter by sample tier bucket">
			<option value="ALL">Tier Bucket: All</option>
		</select>
		<button id="prevBtn" onclick="prevItem()">&larr; Prev</button>
		<select id="jumpSelect" onchange="jumpTo(this.value)"></select>
		<button id="nextBtn" onclick="nextItem()">Next &rarr;</button>
	</div>
</header>

<main>
	<section class="panel">
		<div class="img-wrap"><img id="sampleImg" src="" alt="Historical sample" /></div>
		<div class="meta" id="metaBox"></div>
	</section>

	<section class="panel">
		<div class="section-card">
			<div class="section-title">
				<span>Multimodal Raw Union</span>
				<span class="badge" id="rawUnionCount">0</span>
			</div>
			<div class="raw-subrows" id="rawUnionBox"></div>
		</div>

		<div class="section-card">
			<div class="section-title">
				<span>Multimodal Canonical</span>
				<span class="badge" id="canonCount">0</span>
			</div>
			<div class="canon-list" id="canonBox"></div>
		</div>

		<div class="hint">Tip: Use keyboard Left (&larr;) and Right (&rarr;) arrow keys to navigate between samples.</div>
	</section>
</main>

<script>
const SAMPLES = __SAMPLES_JSON__;
let filteredIndices = SAMPLES.map((_, i) => i);
let pos = 0;

function escapeHtml(str) {
	return String(str).replace(/[&<>"']/g, m => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[m]));
}

function initFilters() {
	const archSel = document.getElementById("archiveFilter");
	const archives = [...new Set(SAMPLES.map(s => s.archive_short))].sort();
	archives.forEach(a => {
		const opt = document.createElement("option");
		opt.value = a;
		opt.textContent = `Archive: ${a}`;
		archSel.appendChild(opt);
	});

	const tierSel = document.getElementById("tierFilter");
	const tiers = [...new Set(SAMPLES.map(s => s.tier_bucket))].sort();
	tiers.forEach(t => {
		const opt = document.createElement("option");
		opt.value = t;
		opt.textContent = `Tier Bucket: ${t}`;
		tierSel.appendChild(opt);
	});
}

function rebuildJumpSelect() {
	const sel = document.getElementById("jumpSelect");
	sel.innerHTML = "";
	filteredIndices.forEach((sampleIdx, i) => {
		const s = SAMPLES[sampleIdx];
		const opt = document.createElement("option");
		opt.value = i;
		opt.textContent = `#${sampleIdx + 1} ${s.sample_id} (${s.archive_short})`;
		sel.appendChild(opt);
	});
	if (filteredIndices.length > 0) {
		sel.selectedIndex = pos;
	}
}

function applyFilters() {
	const arch = document.getElementById("archiveFilter").value;
	const tier = document.getElementById("tierFilter").value;
	filteredIndices = [];
	SAMPLES.forEach((s, i) => {
		if ((arch === "ALL" || s.archive_short === arch) && (tier === "ALL" || s.tier_bucket === tier)) {
			filteredIndices.push(i);
		}
	});
	pos = 0;
	rebuildJumpSelect();
	render();
}

function escapeRegex(str) {
	return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildRawUnionItems(rawLlm, rawVlm) {
	const merged = new Map();
	(rawLlm || []).forEach(lbl => {
		const clean = String(lbl).trim();
		const key = clean.toLowerCase();
		if (!key) return;
		if (!merged.has(key)) merged.set(key, { key, label: clean, inLlm: true, inVlm: false });
		else merged.get(key).inLlm = true;
	});
	(rawVlm || []).forEach(lbl => {
		const clean = String(lbl).trim();
		const key = clean.toLowerCase();
		if (!key) return;
		if (!merged.has(key)) merged.set(key, { key, label: clean, inLlm: false, inVlm: true });
		else merged.get(key).inVlm = true;
	});
	return Array.from(merged.values());
}

function findVerbatimMatches(text, candidates) {
	if (!text || !candidates.length) return [];
	const spans = [];
	candidates.forEach(cand => {
		const re = new RegExp(`(^|[^A-Za-z0-9])(${escapeRegex(cand.label)})(?=$|[^A-Za-z0-9])`, "gi");
		let m;
		while ((m = re.exec(text)) !== null) {
			const start = m.index + m[1].length;
			const end = start + m[2].length;
			spans.push({ start, end, len: m[2].length, priority: cand.priority, cls: cand.cls, key: cand.key });
			if (re.lastIndex === m.index) re.lastIndex += 1;
		}
	});
	spans.sort((a, b) => (a.start - b.start) || (b.len - a.len) || (b.priority - a.priority));
	const chosen = [];
	let cursor = 0;
	for (const sp of spans) {
		if (sp.start >= cursor) {
			chosen.push(sp);
			cursor = sp.end;
		}
	}
	return chosen;
}

function highlightTextWithLabels(text, candidates, matchedKeysOut) {
	if (!text) return escapeHtml("(none)");
	const chosen = findVerbatimMatches(text, candidates);
	if (!chosen.length) return escapeHtml(text);
	let out = "";
	let cursor = 0;
	for (const sp of chosen) {
		if (sp.start > cursor) out += escapeHtml(text.slice(cursor, sp.start));
		out += `<mark class="hl ${sp.cls}">${escapeHtml(text.slice(sp.start, sp.end))}</mark>`;
		matchedKeysOut.add(sp.key);
		cursor = sp.end;
	}
	if (cursor < text.length) out += escapeHtml(text.slice(cursor));
	return out;
}

function renderRawUnion(items, matchedKeys) {
	const box = document.getElementById("rawUnionBox");
	document.getElementById("rawUnionCount").textContent = items.length;
	if (!items.length) {
		box.innerHTML = `<span class="empty-msg">(none)</span>`;
		return;
	}
	const groups = [
		{ label: "LLM & VLM", cls: "src-both", inTextCls: "in-text-both", items: items.filter(it => it.inLlm && it.inVlm) },
		{ label: "LLM",       cls: "src-llm",  inTextCls: "in-text-llm",  items: items.filter(it => it.inLlm && !it.inVlm) },
		{ label: "VLM",       cls: "src-vlm",  inTextCls: "in-text-vlm",  items: items.filter(it => !it.inLlm && it.inVlm) },
	];
	box.innerHTML = groups
		.filter(g => g.items.length > 0)
		.map(g => `
			<div class="raw-subrow">
				<div class="raw-subrow-hdr"><span class="badge ${g.cls}">${g.label}</span></div>
				<div class="raw-union-list">
					${g.items.map(it => {
						const hitCls = matchedKeys.has(it.key) ? ` ${g.inTextCls}` : "";
						return `<span class="raw-union-pill${hitCls}">${escapeHtml(it.label)}</span>`;
					}).join("")}
				</div>
			</div>
		`).join("");
}

function render() {
	const prevBtn = document.getElementById("prevBtn");
	const nextBtn = document.getElementById("nextBtn");
	const sel = document.getElementById("jumpSelect");

	if (!filteredIndices.length) {
		document.getElementById("progressText").textContent = "0 matching samples";
		document.getElementById("sampleImg").src = "";
		document.getElementById("metaBox").innerHTML = `<span class="empty-msg">No samples match the selected filters.</span>`;
		renderRawUnion([], new Set());
		document.getElementById("canonCount").textContent = "0";
		document.getElementById("canonBox").innerHTML = `<span class="empty-msg">(none)</span>`;
		prevBtn.disabled = true;
		nextBtn.disabled = true;
		return;
	}

	const sampleIdx = filteredIndices[pos];
	const s = SAMPLES[sampleIdx];

	document.getElementById("progressText").textContent =
		`Showing ${pos + 1} / ${filteredIndices.length}  (Global #${sampleIdx + 1} of ${SAMPLES.length})`;
	if (sel.options.length === filteredIndices.length) {
		sel.selectedIndex = pos;
	}
	prevBtn.disabled = pos === 0;
	nextBtn.disabled = pos === filteredIndices.length - 1;

	const rawItems = buildRawUnionItems(s.raw_llm, s.raw_vlm);
	const canonList = s.canonical_labels || [];

	// Highlight fill comes strictly from Raw Union (LLM / VLM / LLM & VLM);
	// Underline color comes strictly from Canonical tier (head / body / tail) if available.
	const candMap = new Map();
	rawItems.forEach(it => {
		const rawCls = (it.inLlm && it.inVlm) ? "hl-both" : (it.inLlm ? "hl-llm" : "hl-vlm");
		candMap.set(it.key, { label: it.label, key: it.key, rawCls, tierCls: "", priority: 2 });
	});
	canonList.forEach(item => {
		const clean = String(item.label || "").trim();
		const key = clean.toLowerCase();
		const tier = String(item.tier || "tail").toLowerCase();
		if (!key) return;
		if (candMap.has(key)) {
			candMap.get(key).tierCls = `tier-${tier}`;
		} else {
			candMap.set(key, { label: clean, key, rawCls: "", tierCls: `tier-${tier}`, priority: 1 });
		}
	});
	const candidates = Array.from(candMap.values()).map(c => ({
		label: c.label,
		key: c.key,
		cls: [c.rawCls, c.tierCls].filter(Boolean).join(" "),
		priority: c.priority,
	}));
	const matchedKeys = new Set();

	const titleHtml = highlightTextWithLabels(s.title || "", candidates, matchedKeys);
	const descHtml = highlightTextWithLabels(s.description || "", candidates, matchedKeys);

	document.getElementById("sampleImg").src = s.rel_image_path;
	const docLink = s.doc_url ? ` <a href="${escapeHtml(s.doc_url)}" target="_blank" rel="noopener noreferrer">[Source Record &nearr;]</a>` : "";
	document.getElementById("metaBox").innerHTML = `
		<div style="margin-bottom:8px;">
			<span class="badge">${escapeHtml(s.archive_short)}</span>
			<span class="badge">${escapeHtml(s.sample_id)}</span>${docLink}
		</div>
		<div><b>Title:</b> ${titleHtml}</div>
		<div style="margin-top:6px;"><b>Description:</b> ${descHtml}</div>
	`;

	renderRawUnion(rawItems, matchedKeys);

	document.getElementById("canonCount").textContent = canonList.length;
	const canonBox = document.getElementById("canonBox");
	if (!canonList.length) {
		canonBox.innerHTML = `<span class="empty-msg">(none)</span>`;
	} else {
		canonBox.innerHTML = canonList.map(item => {
			const key = String(item.label || "").trim().toLowerCase();
			const tier = String(item.tier || "tail").toLowerCase();
			const hitCls = matchedKeys.has(key) ? " in-text-canon" : "";
			return `
				<span class="canon-pill${hitCls}">
					<span>${escapeHtml(item.label)}</span>
					<span class="badge ${escapeHtml(tier)}">${escapeHtml(tier)}</span>
				</span>
			`;
		}).join("");
	}
}

function prevItem() {
	if (pos > 0) { pos -= 1; render(); }
}

function nextItem() {
	if (pos < filteredIndices.length - 1) { pos += 1; render(); }
}

function jumpTo(v) {
	pos = parseInt(v, 10) || 0;
	render();
}

document.addEventListener("keydown", e => {
	const tag = (document.activeElement && document.activeElement.tagName) || "";
	if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
	if (e.key === "ArrowLeft") prevItem();
	if (e.key === "ArrowRight") nextItem();
});

window.addEventListener("DOMContentLoaded", () => {
	initFilters();
	rebuildJumpSelect();
	render();
});
</script>
</body>
</html>
"""

def _write_html_files(out_dir: str, manifest_items: List[Dict[str, Any]]) -> Tuple[str, str]:
	n_samples = len(manifest_items)
	samples_json = json.dumps(manifest_items, ensure_ascii=False)

	annotate_path = os.path.join(out_dir, f"annotate_x_{n_samples}_samples.html")
	with open(annotate_path, "w", encoding="utf-8") as f:
		f.write(HTML_TEMPLATE.replace("__SAMPLES_JSON__", samples_json))

	viz_path = os.path.join(out_dir, f"visualize_x_{n_samples}_samples.html")
	with open(viz_path, "w", encoding="utf-8") as f:
		f.write(VIZ_HTML_TEMPLATE.replace("__SAMPLES_JSON__", samples_json))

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