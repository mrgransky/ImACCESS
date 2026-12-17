"""
Leak-Free Split & Train-Only Canonicalization Pipeline (JOCCH Revision: E2 + E3)
================================================================================

Addresses Editor-in-Chief requirements:
	E2: Eliminates train -> val/test information leakage in semantic consolidation,
			vocabulary construction, canonical selection, quality purging, and frequency
			filtering by fitting ALL corpus-level operations strictly on the Training
			split and projecting Validation and Test raw per-sample extractions onto
			the frozen Training canonical ontology.
	E3: Replaces the 2-way train/val split with a leakage-controlled 3-way
			Train / Val / Test split (default 65% / 15% / 20%) that blocks:
				(A) Exact duplicate image paths and SHA-256 file hashes
				(B) Visual near-duplicates via 64-bit dHash (Hamming <= 6) and
						mutual-kNN frozen CLIP image embeddings (cosine >= 0.95)
				(C) Per-archive provenance groups (NARA record-group/box/folder,
						WWII campaign/event gallery, Europeana collection+title,
						SMU collection+title)
				(D) Cross-archive identical descriptive titles

Preserves all existing files in HISTORY_X4/ untouched by writing outputs to a
dedicated output directory (default: <dataset_dir>/leak_free).

Usage (Roihu):
		python -u misc/leak_free_split_and_canonicalize.py \
				--csv_file /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/metadata_multi_label.csv \
				--out_dir  /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free \
				--embedding_model_id Qwen/Qwen3-VL-Embedding-8B \
				--clip_architecture ViT-L/14@336px \
				--intra_similarity 0.79 \
				--min_consolidation 6.0 \
				--max_consolidation 10.0 \
				--min_train_freq 4 \
				--oov_proj_threshold 0.75 \
				--verbose
"""

import argparse
import ast
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
CLIP_DIR = os.path.join(REPO_ROOT, "clip")
for p in (SCRIPT_DIR, CLIP_DIR):
	if p not in sys.path:
		sys.path.insert(0, p)

from utils import set_seeds, save_pickle, dtypes
from nlp_utils import _post_process_, load_spacy_cache, save_spacy_cache
from clustering import (
	get_canonical_labels,
	CUSTOM_ENCODE_INSTRUCTION,
	_encode_,
	get_model_kwargs,
	cache_directory,
)
from data_prep import build_shared_vocab_tier_spec
from sentence_transformers import SentenceTransformer
import clip


# =============================================================================
# Union-Find (Disjoint Set Union)
# =============================================================================

class UnionFind:
	def __init__(self, n: int):
		self.parent = list(range(n))
		self.size = [1] * n

	def find(self, x: int) -> int:
		while self.parent[x] != x:
			self.parent[x] = self.parent[self.parent[x]]
			x = self.parent[x]
		return x

	def union(self, a: int, b: int) -> bool:
		ra, rb = self.find(a), self.find(b)
		if ra == rb:
			return False
		if self.size[ra] < self.size[rb]:
			ra, rb = rb, ra
		self.parent[rb] = ra
		self.size[ra] += self.size[rb]
		return True

	def components(self) -> Dict[int, List[int]]:
		comps = defaultdict(list)
		for i in range(len(self.parent)):
			comps[self.find(i)].append(i)
		return dict(comps)


# =============================================================================
# Parsing & Normalization Helpers
# =============================================================================

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_GENERIC_TITLES = {
	"", "untitled", "no title", "unknown", "photograph", "photo",
	"image", "portrait", "street", "building", "soldiers", "soldier",
	"military", "war", "world war ii", "world war i", "wwii", "wwi",
	"none", "nan", "n/a",
}


def parse_label_list(val: Any) -> List[str]:
	if isinstance(val, list):
		return [str(x).strip() for x in val if x is not None and str(x).strip()]
	if val is None or (isinstance(val, float) and math.isnan(val)):
		return []
	if isinstance(val, str):
		s = val.strip()
		if not s or s.lower() == "nan":
			return []
		try:
			parsed = ast.literal_eval(s)
			if isinstance(parsed, list):
				return [str(x).strip() for x in parsed if x is not None and str(x).strip()]
		except (ValueError, SyntaxError):
			return []
	return []

def normalize_title(title: Any) -> str:
	if title is None or (isinstance(title, float) and math.isnan(title)):
		return ""
	s = str(title).strip().lower()
	s = _NON_ALNUM_RE.sub(" ", s)
	s = _WHITESPACE_RE.sub(" ", s).strip()
	return s

def is_descriptive_title(norm_title: str, min_chars: int = 20, min_tokens: int = 3) -> bool:
	if not norm_title or norm_title in _GENERIC_TITLES:
		return False
	if len(norm_title) < min_chars:
		return False
	if len(norm_title.split()) < min_tokens:
		return False
	return True

def extract_archival_provenance_keys(row: pd.Series) -> Tuple[Optional[str], Optional[str]]:
	"""
	Extract (container_key, title_key) using each repository's native archival hierarchy.
		- NARA: stillpix/<record_group>/<series_or_box>/<folder_or_installment> from img_url
		- WWII Photos: gallery/<country>/<theater>/<campaign_event> from doc_url
		- Europeana: collection ID from doc_id (/282/gab3755 -> 282) + title
		- SMU: collection code from doc_url (.../collection/jhv/id/22 -> jhv) + title
	"""
	ds = str(row.get("dataset", "") or "").upper()
	doc_url = str(row.get("doc_url", "") or "")
	img_url = str(row.get("img_url", "") or "")
	doc_id = str(row.get("doc_id", "") or "")
	norm_t = normalize_title(row.get("title", ""))

	container_key = None
	title_key = None

	if "NATIONAL_ARCHIVE" in ds:
		# Example: .../stillpix/095-gp/801-900/Box0882/5196/95-GP-5196-Box0882_061_001_AC.jpg
		# Example: .../stillpix/434-lb/Installment_5/434-LB-5-XBD201208-00620.jpg
		m = re.search(r"/stillpix/(.+)/[^/]+$", img_url)
		if m:
			container_key = f"NARA_CONTAINER::{m.group(1).lower()}"
		if is_descriptive_title(norm_t, min_chars=18, min_tokens=3):
			title_key = f"NARA_TITLE::{norm_t}"

	elif "WWII" in ds:
		# Example: https://www.worldwarphotos.info/gallery/usa/pacific/kwajalein/1st-battalion-.../
		m = re.search(r"/gallery/(.+?)/[^/]+/?$", doc_url)
		if m:
			container_key = f"WWII_GALLERY::{m.group(1).lower()}"
		if is_descriptive_title(norm_t, min_chars=20, min_tokens=3):
			title_key = f"WWII_TITLE::{norm_t}"

	elif "EUROPEANA" in ds:
		# Example: doc_id = '/282/gab3755' -> collection = '282'
		m = re.match(r"^/?([^/]+)/", doc_id)
		coll = m.group(1).lower() if m else "unknown"
		if is_descriptive_title(norm_t, min_chars=15, min_tokens=2):
			title_key = f"EU_COLL_TITLE::{coll}::{norm_t}"

	elif "SMU" in ds:
		# Example: .../digital/collection/jhv/id/22 -> coll = 'jhv'
		m = re.search(r"/collection/([^/]+)/", doc_url)
		coll = m.group(1).lower() if m else "unknown"
		if is_descriptive_title(norm_t, min_chars=15, min_tokens=2):
			title_key = f"SMU_COLL_TITLE::{coll}::{norm_t}"

	return container_key, title_key

# =============================================================================
# Visual Hashing (SHA-256 + 64-bit dHash) & Frozen CLIP Near-Duplicate Graph
# =============================================================================

def _hash_single_image(path: str) -> Tuple[Optional[str], Optional[int]]:
	"""Return (sha256_hex, dhash_64bit_int) for an image file."""
	if not path or not os.path.exists(path):
		return None, None
	try:
		h = hashlib.sha256()
		with open(path, "rb") as f:
			for chunk in iter(lambda: f.read(65536), b""):
				h.update(chunk)
		sha = h.hexdigest()

		with Image.open(path) as img:
			_resample_bilinear = getattr(Image, "Resampling", Image).BILINEAR
			gray = img.convert("L").resize((9, 8), _resample_bilinear)
			arr = np.asarray(gray, dtype=np.int16)
			diff = arr[:, 1:] > arr[:, :-1]  # (8, 8) bool
			bits = diff.flatten()
			dhash_val = 0
			for b in bits:
				dhash_val = (dhash_val << 1) | int(b)
		return sha, dhash_val
	except Exception:
		return None, None

def compute_image_hashes(
	img_paths: List[str],
	num_workers: int = 20,
	verbose: bool = True,
) -> Tuple[List[Optional[str]], np.ndarray]:
	t0 = time.time()
	if verbose:
		print(f"[E3:HASH] Computing SHA-256 + 64-bit dHash for {len(img_paths):,} images ({num_workers} workers)...")
	shas: List[Optional[str]] = [None] * len(img_paths)
	dhashes = np.zeros(len(img_paths), dtype=np.uint64)
	valid_dhash = np.zeros(len(img_paths), dtype=bool)

	with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
		for idx, (sha, dh) in enumerate(ex.map(_hash_single_image, img_paths)):
			shas[idx] = sha
			if dh is not None:
				dhashes[idx] = np.uint64(dh)
				valid_dhash[idx] = True

	if verbose:
		n_valid = int(valid_dhash.sum())
		n_unique_sha = len({s for s in shas if s is not None})
		print(
			f"[E3:HASH] Done in {time.time() - t0:.1f}s | valid={n_valid:,}/{len(img_paths):,} "
			f"| unique_sha256={n_unique_sha:,} (exact byte dups={n_valid - n_unique_sha:,})"
		)
	return shas, (dhashes, valid_dhash)

def find_dhash_near_duplicates(
	dhashes: np.ndarray,
	valid_mask: np.ndarray,
	max_hamming: int = 4,
	min_entropy_bits: int = 8,
	verbose: bool = True,
) -> List[Tuple[int, int, int]]:
	"""
	Exact multi-index hashing (MIH) for 64-bit dHash with Hamming <= max_hamming.
	Filters out low-entropy/near-constant hashes (popcount < min_entropy_bits or
	> 64 - min_entropy_bits, e.g., blank or heavily bordered archival scans) that
	otherwise act as super-hubs causing transitive Union-Find percolation.
	Returns list of (idx_a, idx_b, hamming_dist).
	"""
	t0 = time.time()
	valid_idx = np.where(valid_mask)[0]
	vals = dhashes[valid_idx]

	# Popcount lookup table for 16-bit chunks
	pop16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)

	def popcount_vec(arr: np.ndarray) -> np.ndarray:
		return (
			pop16[arr & np.uint64(0xFFFF)]
			+ pop16[(arr >> np.uint64(16)) & np.uint64(0xFFFF)]
			+ pop16[(arr >> np.uint64(32)) & np.uint64(0xFFFF)]
			+ pop16[(arr >> np.uint64(48)) & np.uint64(0xFFFF)]
		)

	def hamming_vec(a: np.uint64, b_arr: np.ndarray) -> np.ndarray:
		return popcount_vec(np.bitwise_xor(a, b_arr))

	# Drop low-entropy / near-constant dHashes (e.g. flat scans, thick borders)
	n_low_entropy = 0
	if min_entropy_bits > 0 and len(vals) > 0:
		pcs = popcount_vec(vals)
		hi_ent = (pcs >= min_entropy_bits) & (pcs <= (64 - min_entropy_bits))
		n_low_entropy = int((~hi_ent).sum())
		valid_idx = valid_idx[hi_ent]
		vals = vals[hi_ent]

	# 7 disjoint 9-bit bands cover bits [0..62] (pigeonhole: Hamming <= 6 => >=1 identical band!)
	band_mask = np.uint64((1 << 9) - 1)

	# First group exact dHash matches (Hamming == 0)
	exact_buckets: Dict[int, List[int]] = defaultdict(list)
	for pos, v in enumerate(vals.tolist()):
		exact_buckets[v].append(int(valid_idx[pos]))

	# Unique dHashes -> representative index list
	uniq_vals = np.array(list(exact_buckets.keys()), dtype=np.uint64)
	uniq_groups = list(exact_buckets.values())
	edges: Dict[Tuple[int, int], int] = {}

	# Add exact dHash edges (skip pathological exact buckets > 50 identical hashes)
	n_exact_edges = 0
	for v, grp in zip(uniq_vals.tolist(), uniq_groups):
		if len(grp) > 1:
			if len(grp) > 50:
				continue
			root = grp[0]
			for other in grp[1:]:
				a, b = (root, other) if root < other else (other, root)
				edges[(a, b)] = 0
				n_exact_edges += 1

	# Banded search over unique dHashes (fast even for 120K images)
	u_n = len(uniq_vals)
	if max_hamming > 0 and u_n > 1:
		# Use 4 bands of 16 bits for fast exact lookup of Hamming <= 3,
		# and if max_hamming > 3 use 7 bands of 9 bits (pigeonhole-exact up to Hamming <= 6).
		band_defs = [(i * 16, np.uint64(0xFFFF)) for i in range(4)]
		if max_hamming > 3:
			band_defs = [(i * 9, band_mask) for i in range(7)]

		checked_pairs: Set[Tuple[int, int]] = set()
		for shift, mask in band_defs:
			buckets: Dict[int, List[int]] = defaultdict(list)
			keys = ((uniq_vals >> np.uint64(shift)) & mask).tolist()
			for ui, k in enumerate(keys):
				buckets[k].append(ui)
			for b_indices in buckets.values():
				m = len(b_indices)
				if m < 2 or m > 4000:
					continue
				b_arr = uniq_vals[b_indices]
				for i in range(m - 1):
					dists = hamming_vec(b_arr[i], b_arr[i + 1:])
					hits = np.where(dists <= max_hamming)[0]
					if hits.size > 0:
						u1 = b_indices[i]
						r1 = uniq_groups[u1][0]
						for h_off in hits:
							u2 = b_indices[i + 1 + int(h_off)]
							pair = (u1, u2) if u1 < u2 else (u2, u1)
							if pair in checked_pairs:
								continue
							checked_pairs.add(pair)
							r2 = uniq_groups[u2][0]
							a, b = (r1, r2) if r1 < r2 else (r2, r1)
							d_val = int(dists[int(h_off)])
							if (a, b) not in edges or d_val < edges[(a, b)]:
								edges[(a, b)] = d_val

	edge_list = [(a, b, d) for (a, b), d in edges.items()]
	if verbose:
		print(
			f"[E3:DHASH] Found {len(edge_list):,} dHash candidate edges "
			f"(exact={n_exact_edges:,}, max_hamming={max_hamming}, "
			f"low_entropy_skipped={n_low_entropy:,}) in {time.time() - t0:.1f}s"
		)
	return edge_list

class _SimpleImagePathDataset(torch.utils.data.Dataset):
	def __init__(self, img_paths: List[str], preprocess):
		self.img_paths = img_paths
		self.preprocess = preprocess

	def __len__(self) -> int:
		return len(self.img_paths)

	def __getitem__(self, idx: int):
		p = self.img_paths[idx]
		try:
			with Image.open(p) as img:
				return idx, self.preprocess(img.convert("RGB")), True
		except Exception:
			return idx, torch.zeros(3, 224, 224), False

def compute_clip_visual_near_duplicates(
	img_paths: List[str],
	clip_architecture: str,
	device: torch.device,
	cache_path: str,
	cos_threshold: float = 0.96,
	topk: int = 10,
	batch_size: int = 256,
	num_workers: int = 16,
	download_root: Optional[str] = None,
	verbose: bool = True,
) -> Tuple[List[Tuple[int, int, float]], np.ndarray]:
	"""
	Extract frozen CLIP image embeddings (cached to .npy) and find visual
	near-duplicate pairs via GPU mutual-kNN with cosine >= cos_threshold.
	Mutual-kNN prevents transitive snowballing across unrelated images.
	"""
	t0 = time.time()
	n = len(img_paths)

	if os.path.exists(cache_path):
		if verbose:
			print(f"[E3:CLIP-DUP] Loading cached visual embeddings: {cache_path}")
		embs = np.load(cache_path)
		if embs.shape[0] != n:
			if verbose:
				print(f"[E3:CLIP-DUP] Cache shape mismatch ({embs.shape[0]} vs {n}); recomputing.")
			embs = None
	else:
		embs = None

	if embs is None:
		if verbose:
			print(f"[E3:CLIP-DUP] Extracting frozen {clip_architecture} embeddings for {n:,} images...")
		model, preprocess = clip.load(
			name=clip_architecture,
			device=device,
			jit=False,
			download_root=download_root,
		)
		model.eval()
		ds = _SimpleImagePathDataset(img_paths, preprocess)
		loader = torch.utils.data.DataLoader(
			ds,
			batch_size=batch_size,
			shuffle=False,
			num_workers=num_workers,
			pin_memory=(device.type == "cuda"),
		)
		emb_list = None
		with torch.no_grad():
			for idxs, imgs, valids in loader:
				imgs = imgs.to(device, non_blocking=True)
				with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
					feats = model.encode_image(imgs)
				feats = feats.float()
				feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
				feats_np = feats.cpu().numpy().astype(np.float16)
				if emb_list is None:
					emb_list = np.zeros((n, feats_np.shape[1]), dtype=np.float16)
				idx_np = idxs.numpy()
				v_np = valids.numpy().astype(bool)
				feats_np[~v_np] = 0.0
				emb_list[idx_np] = feats_np

		embs = emb_list
		os.makedirs(os.path.dirname(cache_path), exist_ok=True)
		np.save(cache_path, embs)
		del model
		if device.type == "cuda":
			torch.cuda.empty_cache()
		if verbose:
			print(f"[E3:CLIP-DUP] Extracted & cached embeddings {embs.shape} in {time.time() - t0:.1f}s")

	# GPU mutual-kNN search (fast chunked matmul in fp16)
	t1 = time.time()
	if verbose:
		print(
			f"[E3:CLIP-DUP] Running GPU mutual-kNN search (cos >= {cos_threshold}, topk={topk})..."
		)
	E = torch.from_numpy(embs).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
	k_eff = min(topk + 1, n)
	nbr_indices = np.empty((n, topk), dtype=np.int32)
	nbr_sims = np.empty((n, topk), dtype=np.float32)

	chunk = 2048
	with torch.no_grad():
		for start in range(0, n, chunk):
			end = min(start + chunk, n)
			sim = E[start:end] @ E.T  # (chunk, n)
			# Mask self-similarity
			row_ids = torch.arange(start, end, device=device)
			sim[torch.arange(end - start, device=device), row_ids] = -2.0
			vals, idxs = torch.topk(sim, k=topk, dim=1, largest=True, sorted=True)
			nbr_indices[start:end] = idxs.cpu().numpy().astype(np.int32)
			nbr_sims[start:end] = vals.float().cpu().numpy()

	del E
	if device.type == "cuda":
		torch.cuda.empty_cache()

	# Build directed adjacency above threshold, then keep mutual edges (and ultra-high >= 0.985)
	adj: Dict[int, Dict[int, float]] = defaultdict(dict)
	edge_scores: Dict[Tuple[int, int], float] = {}
	for i in range(n):
		for j_pos in range(topk):
			s = float(nbr_sims[i, j_pos])
			if s < cos_threshold:
				break
			j = int(nbr_indices[i, j_pos])
			adj[i][j] = s
			if s >= 0.985:
				a, b = (i, j) if i < j else (j, i)
				if (a, b) not in edge_scores or s > edge_scores[(a, b)]:
					edge_scores[(a, b)] = s

	for i, nbrs in adj.items():
		for j, s_ij in nbrs.items():
			if i < j and i in adj.get(j, ()):
				s_pair = max(s_ij, adj[j][i])
				if (i, j) not in edge_scores or s_pair > edge_scores[(i, j)]:
					edge_scores[(i, j)] = s_pair

	# Sort strongest visual similarity edges first for greedy merging
	edges_sorted = sorted(
		((a, b, s) for (a, b), s in edge_scores.items()),
		key=lambda x: x[2],
		reverse=True,
	)

	if verbose:
		print(
			f"[E3:CLIP-DUP] Found {len(edges_sorted):,} CLIP visual near-duplicate edges "
			f"(mutual cos >= {cos_threshold} or cos >= 0.985) in {time.time() - t1:.1f}s"
		)
	return edges_sorted, embs

# =============================================================================
# E3: Multi-Signal Leakage-Control Grouping + Group-Aware Stratified 3-Way Split
# =============================================================================

def build_leakage_control_groups(
	df: pd.DataFrame,
	clip_architecture: str,
	device: torch.device,
	cache_dir: str,
	cos_threshold: float = 0.96,
	dhash_max_hamming: int = 4,
	dhash_clip_verify_cos: float = 0.85,
	max_container_group_size: int = 250,
	max_atomic_group_size: int = 500,
	num_workers: int = 20,
	download_root: Optional[str] = None,
	skip_clip_dups: bool = False,
	skip_image_hashes: bool = False,
	verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
	"""
	Build atomic connected-component group IDs so no near-duplicate image,
	identical archival record, box/folder container, event gallery, or shared
	descriptive title crosses Train / Val / Test partitions.

	Anti-percolation safeguards prevent false transitive chaining into giant
	connected components:
		1. Exact signals (img_path, SHA-256, and CLIP cos >= 0.985) ALWAYS merge.
		2. dHash near-duplicate candidates (low-entropy hashes excluded) are
			 cross-verified against frozen CLIP embeddings (cos >= dhash_clip_verify_cos)
			 when available, eliminating false-positive B&W scan/border bridges.
		3. Heuristic edges (dHash, CLIP < 0.985, archival containers, titles) are
			 merged strongest-first with a component-size ceiling (max_atomic_group_size)
			 so unrelated containers never transitively percolate into mega-components.
	"""
	n = len(df)
	uf = UnionFind(n)
	audit: Dict[str, Any] = {"n_samples": n}

	def _guarded_union(a: int, b: int, max_size: Optional[int]) -> Tuple[bool, bool]:
		"""Return (merged, blocked_by_size_guard)."""
		ra, rb = uf.find(a), uf.find(b)
		if ra == rb:
			return False, False
		if max_size is not None and (uf.size[ra] + uf.size[rb]) > max_size:
			return False, True
		return uf.union(ra, rb), False

	def _log_stage(stage_label: str, n_merges: int, n_blocked: int = 0) -> None:
		if not verbose:
			return
		roots = {uf.find(i) for i in range(n)}
		max_sz = max(uf.size[r] for r in roots)
		print(
			f"[E3:STAGE] {stage_label:30s} | merges={n_merges:6,} | "
			f"blocked={n_blocked:5,} | groups={len(roots):7,} | max_group={max_sz:6,}"
		)

	# Signal A1: Exact img_path duplicates (UNCONDITIONAL)
	path_groups: Dict[str, List[int]] = defaultdict(list)
	for i, p in enumerate(df["img_path"].astype(str).tolist()):
		path_groups[p].append(i)
	n_path_edges = 0
	for idxs in path_groups.values():
		if len(idxs) > 1:
			for j in idxs[1:]:
				if uf.union(idxs[0], j):
					n_path_edges += 1
	audit["exact_img_path_merges"] = n_path_edges
	_log_stage("A1 exact img_path", n_path_edges)

	# Compute / load frozen CLIP embeddings FIRST so dHash candidates can be CLIP-verified
	clip_edges: List[Tuple[int, int, float]] = []
	clip_embs: Optional[np.ndarray] = None
	if not skip_clip_dups:
		arch_tag = clip_architecture.replace("/", "_").replace("@", "_")
		emb_cache = os.path.join(cache_dir, f"clip_visual_embs_{arch_tag}_{n}.npy")
		clip_edges, clip_embs = compute_clip_visual_near_duplicates(
			img_paths=df["img_path"].astype(str).tolist(),
			clip_architecture=clip_architecture,
			device=device,
			cache_path=emb_cache,
			cos_threshold=cos_threshold,
			num_workers=num_workers,
			download_root=download_root,
			verbose=verbose,
		)

	# Signal A2 + B1: SHA-256 exact byte duplicates (UNCONDITIONAL) + CLIP-verified dHash near-dups
	n_sha_edges = 0
	n_dhash_edges = 0
	n_dhash_rejected_clip = 0
	n_dhash_blocked_size = 0
	if not skip_image_hashes:
		shas, (dhashes, valid_dhash) = compute_image_hashes(
			df["img_path"].astype(str).tolist(),
			num_workers=num_workers,
			verbose=verbose,
		)
		sha_groups: Dict[str, List[int]] = defaultdict(list)
		for i, s in enumerate(shas):
			if s is not None:
				sha_groups[s].append(i)
		for idxs in sha_groups.values():
			if len(idxs) > 1:
				for j in idxs[1:]:
					if uf.union(idxs[0], j):
						n_sha_edges += 1
		_log_stage("A2 exact SHA-256", n_sha_edges)

		dhash_candidates = find_dhash_near_duplicates(
			dhashes, valid_dhash, max_hamming=dhash_max_hamming, verbose=verbose
		)
		# Verify dHash candidates with frozen CLIP embeddings to eliminate B&W scan/border false positives
		verified_dhash: List[Tuple[int, int, int, float]] = []
		if clip_embs is not None and dhash_clip_verify_cos > 0:
			emb_norms = np.linalg.norm(clip_embs.astype(np.float32), axis=1)
			for a, b, hdist in dhash_candidates:
				if emb_norms[a] > 0.5 and emb_norms[b] > 0.5:
					c_sim = float(np.dot(clip_embs[a].astype(np.float32), clip_embs[b].astype(np.float32)))
					if c_sim >= dhash_clip_verify_cos:
						verified_dhash.append((a, b, hdist, c_sim))
					else:
						n_dhash_rejected_clip += 1
				elif hdist <= 2:
					verified_dhash.append((a, b, hdist, 1.0))
				else:
					n_dhash_rejected_clip += 1
		else:
			verified_dhash = [(a, b, hdist, 1.0) for a, b, hdist in dhash_candidates]

		# Merge lowest Hamming distance / highest CLIP cosine first
		verified_dhash.sort(key=lambda x: (x[2], -x[3]))
		for a, b, hdist, c_sim in verified_dhash:
			# Exact dHash + very high CLIP similarity merges unconditionally; softer edges respect ceiling
			cap = None if (hdist == 0 and c_sim >= 0.92) else max_atomic_group_size
			merged, blocked = _guarded_union(a, b, cap)
			if merged:
				n_dhash_edges += 1
			elif blocked:
				n_dhash_blocked_size += 1
		_log_stage(
			f"B1 dHash (rej_clip={n_dhash_rejected_clip:,})",
			n_dhash_edges,
			n_dhash_blocked_size,
		)
	audit["exact_sha256_merges"] = n_sha_edges
	audit["dhash_near_dup_merges"] = n_dhash_edges
	audit["dhash_rejected_by_clip_verify"] = n_dhash_rejected_clip
	audit["dhash_blocked_by_size_guard"] = n_dhash_blocked_size

	# Signal B2: Frozen CLIP visual near-duplicates (sorted strongest-first)
	n_clip_edges = 0
	n_clip_blocked_size = 0
	if not skip_clip_dups:
		for a, b, s_val in clip_edges:
			cap = None if s_val >= 0.985 else max_atomic_group_size
			merged, blocked = _guarded_union(a, b, cap)
			if merged:
				n_clip_edges += 1
			elif blocked:
				n_clip_blocked_size += 1
		_log_stage("B2 CLIP mutual-kNN", n_clip_edges, n_clip_blocked_size)
	audit["clip_visual_near_dup_merges"] = n_clip_edges
	audit["clip_blocked_by_size_guard"] = n_clip_blocked_size

	# Signal C: Archival provenance containers + per-archive descriptive titles
	container_buckets: Dict[str, List[int]] = defaultdict(list)
	title_buckets: Dict[str, List[int]] = defaultdict(list)
	cross_title_buckets: Dict[str, List[int]] = defaultdict(list)

	for i, (_, row) in enumerate(df.iterrows()):
		ckey, tkey = extract_archival_provenance_keys(row)
		if ckey is not None:
			container_buckets[ckey].append(i)
		if tkey is not None:
			title_buckets[tkey].append(i)
		norm_t = normalize_title(row.get("title", ""))
		if is_descriptive_title(norm_t, min_chars=25, min_tokens=4):
			cross_title_buckets[norm_t].append(i)

	n_container_merges = 0
	n_container_blocked = 0
	n_oversized_containers = 0
	n_oversized_items = 0
	for ckey, idxs in container_buckets.items():
		if len(idxs) <= 1:
			continue
		if len(idxs) <= max_container_group_size:
			for j in idxs[1:]:
				merged, blocked = _guarded_union(idxs[0], j, max_atomic_group_size)
				if merged:
					n_container_merges += 1
				elif blocked:
					n_container_blocked += 1
		else:
			# Oversized archival bucket (e.g., mega-gallery): sub-group by first 4 title tokens
			# so event/series clusters stay atomic without creating 5,000-image super-blocks.
			n_oversized_containers += 1
			n_oversized_items += len(idxs)
			sub_buckets: Dict[str, List[int]] = defaultdict(list)
			for idx in idxs:
				nt = normalize_title(df.iloc[idx].get("title", ""))
				toks = nt.split()[:4]
				if len(toks) >= 2:
					sub_buckets[" ".join(toks)].append(idx)
			for sub_idxs in sub_buckets.values():
				if 1 < len(sub_idxs) <= max_container_group_size:
					for j in sub_idxs[1:]:
						merged, blocked = _guarded_union(sub_idxs[0], j, max_atomic_group_size)
						if merged:
							n_container_merges += 1
						elif blocked:
							n_container_blocked += 1
	_log_stage("C archival containers", n_container_merges, n_container_blocked)

	n_title_merges = 0
	n_title_blocked = 0
	for tkey, idxs in title_buckets.items():
		if 1 < len(idxs) <= max_container_group_size * 2:
			for j in idxs[1:]:
				merged, blocked = _guarded_union(idxs[0], j, max_atomic_group_size)
				if merged:
					n_title_merges += 1
				elif blocked:
					n_title_blocked += 1

	n_cross_title_merges = 0
	n_cross_title_blocked = 0
	for tkey, idxs in cross_title_buckets.items():
		if 1 < len(idxs) <= max_container_group_size * 2:
			for j in idxs[1:]:
				merged, blocked = _guarded_union(idxs[0], j, max_atomic_group_size)
				if merged:
					n_cross_title_merges += 1
				elif blocked:
					n_cross_title_blocked += 1
	_log_stage("D titles (per+cross)", n_title_merges + n_cross_title_merges, n_title_blocked + n_cross_title_blocked)

	audit["archival_container_merges"] = n_container_merges
	audit["archival_container_blocked_size"] = n_container_blocked
	audit["oversized_containers_subgrouped"] = n_oversized_containers
	audit["oversized_container_items"] = n_oversized_items
	audit["per_archive_title_merges"] = n_title_merges
	audit["cross_archive_title_merges"] = n_cross_title_merges
	audit["title_blocked_size"] = n_title_blocked + n_cross_title_blocked

	comps = uf.components()
	comp_sizes = np.array([len(v) for v in comps.values()], dtype=np.int64)
	group_ids = np.empty(n, dtype=np.int64)
	for gid, idxs in enumerate(comps.values()):
		group_ids[idxs] = gid

	audit["num_atomic_groups"] = int(len(comps))
	audit["num_singleton_groups"] = int((comp_sizes == 1).sum())
	audit["num_multi_item_groups"] = int((comp_sizes > 1).sum())
	audit["items_in_multi_item_groups"] = int(comp_sizes[comp_sizes > 1].sum())
	audit["group_size_median"] = float(np.median(comp_sizes))
	audit["group_size_p95"] = float(np.percentile(comp_sizes, 95))
	audit["group_size_p99"] = float(np.percentile(comp_sizes, 99))
	audit["group_size_max"] = int(comp_sizes.max())

	if verbose:
		print("\n" + "=" * 88)
		print("[E3: LEAKAGE-CONTROL GROUPING SUMMARY]")
		print("=" * 88)
		for k, v in audit.items():
			print(f"  ├─ {k:34s}: {v:,}" if isinstance(v, int) else f"  ├─ {k:34s}: {v:.3f}")
		# Debug print: inspect top-10 largest connected components to verify no bad transitive chaining
		top_comps = sorted(comps.values(), key=len, reverse=True)[:10]
		print("  ├─ [DEBUG] Top-10 largest atomic connected components:")
		for rank_c, idxs in enumerate(top_comps, 1):
			ds_mix = Counter(df.iloc[i]["dataset"].split("_")[0] for i in idxs)
			sample_titles = [str(df.iloc[i].get("title", ""))[:55] for i in idxs[:3]]
			print(f"  │   #{rank_c:2d} size={len(idxs):4d} archives={dict(ds_mix)} | titles={sample_titles}")
		print("=" * 88)

	return group_ids, audit

def group_aware_multilabel_stratified_split(
	df: pd.DataFrame,
	group_ids: np.ndarray,
	raw_labels: List[List[str]],
	train_ratio: float = 0.65,
	val_ratio: float = 0.15,
	test_ratio: float = 0.20,
	seed: int = 42,
	verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
	"""
	Group-aware multi-label + archive stratified 3-way split (Train / Val / Test).
	Treats every connected component in `group_ids` as an indivisible atomic unit,
	preserving:
		1. Exact split ratios (65 / 15 / 20),
		2. Per-archive proportions across NARA, WWII, Europeana, SMU,
		3. Multi-label concept distribution across rare and head raw labels.

	Returns:
		split_names: np.ndarray of shape (N,) with values in {'train', 'val', 'test'}
		split_audit: dict of split balance & zero-leakage checks
	"""
	assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6
	rng = np.random.RandomState(seed)
	n = len(df)
	ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=np.float64)
	split_labels = ["train", "val", "test"]

	# Build per-group aggregates
	groups: Dict[int, List[int]] = defaultdict(list)
	for idx, gid in enumerate(group_ids):
		groups[int(gid)].append(idx)

	datasets_arr = df["dataset"].astype(str).tolist()
	all_datasets = sorted(set(datasets_arr))
	ds_to_idx = {d: i for i, d in enumerate(all_datasets)}

	# Global raw label frequencies (only labels with count >= 3 guide stratification;
	# ultra-rare singletons don't create noisy tie-breaks)
	raw_counts = Counter(l for lbls in raw_labels if lbls for l in lbls)
	strat_vocab = {l for l, c in raw_counts.items() if c >= 3}

	# Target capacities
	target_total = ratios * n
	remaining_total = target_total.copy()

	ds_counts = Counter(datasets_arr)
	remaining_ds = {d: ratios * c for d, c in ds_counts.items()}

	remaining_lbl: Dict[str, np.ndarray] = {
		l: ratios * raw_counts[l] for l in strat_vocab
	}

	# Order groups: larger groups first, then groups bearing rarer labels, with seeded jitter
	group_meta = []
	for gid, idxs in groups.items():
		g_size = len(idxs)
		g_ds = Counter(datasets_arr[i] for i in idxs)
		g_lbls = Counter(
			l for i in idxs if raw_labels[i] for l in raw_labels[i] if l in strat_vocab
		)
		rarest_freq = min((raw_counts[l] for l in g_lbls), default=10**9)
		# Primary bucket: large groups (>5) placed first so they never overshoot budgets;
		# then rare-label-bearing groups so rare concepts get balanced across splits.
		is_large = 1 if g_size > 5 else 0
		group_meta.append((
			-is_large,
			-g_size if is_large else 0,
			rarest_freq,
			-len(g_lbls),
			float(rng.rand()),
			gid,
			idxs,
			g_ds,
			g_lbls,
		))
	group_meta.sort()

	assigned = np.empty(n, dtype=object)
	split_group_sets = [set(), set(), set()]

	for _, _, _, _, _, gid, idxs, g_ds, g_lbls in group_meta:
		g_size = len(idxs)
		# Score each split by normalized remaining deficit across:
		# (1) multi-label demand, (2) archive demand, (3) total sample capacity.
		scores = np.zeros(3, dtype=np.float64)

		# Global capacity pressure (keeps split sizes close to 65/15/20)
		cap_term = remaining_total / np.maximum(target_total, 1.0)
		scores += 2.0 * cap_term

		# Per-archive stratification pressure
		for d, cnt in g_ds.items():
			scores += 1.5 * (cnt / g_size) * (remaining_ds[d] / max(ds_counts[d] * ratios.min(), 1.0))

		# Multi-label rare-weighted deficit pressure
		if g_lbls:
			lbl_score = np.zeros(3, dtype=np.float64)
			w_sum = 0.0
			for l, cnt in g_lbls.items():
				# Inverse-sqrt weight prioritizes rarer labels
				w = cnt / math.sqrt(max(raw_counts[l], 1))
				lbl_score += w * (remaining_lbl[l] / (raw_counts[l] * ratios + 1e-9))
				w_sum += w
			if w_sum > 0:
				scores += 1.5 * (lbl_score / w_sum)

		# Hard guard: strongly penalize splits that are already >1% over target capacity
		overfull = remaining_total < (-0.005 * n)
		scores[overfull] -= 10.0

		best_s = int(np.argmax(scores))
		for i in idxs:
			assigned[i] = split_labels[best_s]
		split_group_sets[best_s].add(gid)

		# Update remaining deficits
		remaining_total[best_s] -= g_size
		for d, cnt in g_ds.items():
			remaining_ds[d][best_s] -= cnt
		for l, cnt in g_lbls.items():
			remaining_lbl[l][best_s] -= cnt

	# Zero-leakage assertion across atomic groups
	assert len(split_group_sets[0] & split_group_sets[1]) == 0, "Train/Val group overlap!"
	assert len(split_group_sets[0] & split_group_sets[2]) == 0, "Train/Test group overlap!"
	assert len(split_group_sets[1] & split_group_sets[2]) == 0, "Val/Test group overlap!"

	# Build audit summary
	split_audit: Dict[str, Any] = {
		"ratios_target": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
		"counts": {},
		"archive_distribution": {},
		"cross_split_group_overlap": 0,
		"cross_split_img_path_overlap": 0,
	}
	path_sets = {}
	for sname in split_labels:
		mask = (assigned == sname)
		cnt = int(mask.sum())
		split_audit["counts"][sname] = {"n": cnt, "pct": round(cnt / n * 100.0, 2)}
		ds_dist = df.loc[mask, "dataset"].value_counts().to_dict()
		split_audit["archive_distribution"][sname] = {
			k: {"n": int(v), "pct": round(v / cnt * 100.0, 2)} for k, v in ds_dist.items()
		}
		path_sets[sname] = set(df.loc[mask, "img_path"].astype(str).tolist())

	path_overlap = (
		len(path_sets["train"] & path_sets["val"])
		+ len(path_sets["train"] & path_sets["test"])
		+ len(path_sets["val"] & path_sets["test"])
	)
	split_audit["cross_split_img_path_overlap"] = path_overlap
	assert path_overlap == 0, f"Detected {path_overlap} img_path overlaps across splits!"

	if verbose:
		print("\n" + "=" * 88)
		print("[E3: GROUP-AWARE 3-WAY STRATIFIED SPLIT SUMMARY]")
		print("=" * 88)
		for sname in split_labels:
			cinfo = split_audit["counts"][sname]
			print(f"  ├─ {sname.upper():5s}: {cinfo['n']:7,} samples ({cinfo['pct']:5.2f}%)")
			for ds_k, dv in split_audit["archive_distribution"][sname].items():
				print(f"  │     ├─ {ds_k:40s}: {dv['n']:6,} ({dv['pct']:5.2f}%)")
		print(f"  └─ Cross-split group overlap: 0 | Cross-split img_path overlap: {path_overlap}")
		print("=" * 88)

	return assigned, split_audit

# =============================================================================
# E2: Train-Only Canonicalization + Frozen Centroid Projection for Val/Test
# =============================================================================

def fit_train_and_project_heldout(
	train_raw: List[List[str]],
	val_raw: List[List[str]],
	test_raw: List[List[str]],
	label_source: str,
	output_dir: str,
	embedding_model_id: str,
	batch_size: int,
	device: torch.device,
	intra_sim: float,
	min_consolidation: float,
	max_consolidation: float,
	min_train_freq: int,
	oov_proj_threshold: float,
	nc: Optional[int] = None,
	verbose: bool = True,
) -> Tuple[List[List[str]], List[List[str]], List[List[str]], Dict[str, Any]]:
	"""
	Strictly leak-free E2 canonicalization:
		1. Fit clustering, canonical naming, singleton merging, and quality purging
			 EXCLUSIVELY on `train_raw`.
		2. Filter rare canonical concepts EXCLUSIVELY using `train_raw` frequencies
			 (`count_train >= min_train_freq`).
		3. Compute frozen L2-normalized cluster centroids for each retained Train
			 canonical concept from Train member embeddings (encoded with frozen
			 `embedding_model_id`).
		4. Project `val_raw` and `test_raw` onto the frozen Train ontology:
				 - Exact or case-insensitive match in Train `canonical_map` (if retained),
				 - Else nearest Train cluster centroid if cosine >= `oov_proj_threshold`,
				 - Else dropped as OOV (never expands vocabulary!).
	"""
	t0 = time.time()
	if verbose:
		print("\n" + "#" * 88)
		print(f"[E2: TRAIN-ONLY CANONICALIZATION] source={label_source}")
		print(f"  ├─ Train samples: {len(train_raw):,} | Val: {len(val_raw):,} | Test: {len(test_raw):,}")
		print(f"  ├─ min_train_freq={min_train_freq} | oov_proj_threshold={oov_proj_threshold}")
		print("#" * 88)

	# 1. Fit clustering & canonical map STRICTLY ON TRAIN
	train_canon_unfiltered, train_canonical_map = get_canonical_labels(
		labels=train_raw,
		label_source=f"{label_source}_train_only",
		output_dir=output_dir,
		model_id=embedding_model_id,
		batch_size=batch_size,
		device=device,
		cluster_intra_similarity_threshold=intra_sim,
		min_consolidation=min_consolidation,
		max_consolidation=max_consolidation,
		nc=nc,
		encode_prompt=CUSTOM_ENCODE_INSTRUCTION,
		verbose=verbose,
	)

	# Deduplicate per sample
	train_canon_unfiltered = [
		list(dict.fromkeys(lbls)) if lbls else []
		for lbls in train_canon_unfiltered
	]

	# 2. Frequency filtering STRICTLY ON TRAIN
	train_counts = Counter(l for lbls in train_canon_unfiltered for l in lbls)
	n_canon_before_freq = len(train_counts)
	retained_vocab = sorted(l for l, c in train_counts.items() if c >= min_train_freq)
	retained_set = set(retained_vocab)

	train_canon = [
		[l for l in lbls if l in retained_set]
		for lbls in train_canon_unfiltered
	]

	# Build frozen Train raw -> retained canonical map
	exact_map = {k: v for k, v in train_canonical_map.items() if v in retained_set}
	lower_map = {k.lower(): v for k, v in exact_map.items()}
	# Also allow direct match to canonical string itself
	for c in retained_vocab:
		exact_map.setdefault(c, c)
		lower_map.setdefault(c.lower(), c)

	# Group Train raw members by retained canonical for centroid computation
	canon_to_members: Dict[str, List[str]] = defaultdict(list)
	for raw_l, canon_l in train_canonical_map.items():
		if canon_l in retained_set:
			canon_to_members[canon_l].append(raw_l)
	for c in retained_vocab:
		if not canon_to_members[c]:
			canon_to_members[c].append(c)

	# Collect unseen raw labels in Val and Test (strictly for read-only projection!)
	unseen_raw_set: Set[str] = set()
	for split_raw in (val_raw, test_raw):
		for lbls in split_raw:
			if not lbls:
				continue
			for l in lbls:
				if l not in exact_map and l.lower() not in lower_map:
					unseen_raw_set.add(l)
	unseen_raw_list = sorted(unseen_raw_set)

	# 3. Compute frozen Train cluster centroids + project unseen Val/Test raw labels
	oov_proj_map: Dict[str, Tuple[str, float]] = {}
	if unseen_raw_list and retained_vocab:
		attention, dtype = get_model_kwargs(verbose=False)
		emb_model = SentenceTransformer(
			model_name_or_path=embedding_model_id,
			model_kwargs={"attn_implementation": attention, "dtype": dtype},
			trust_remote_code=True,
			device=str(device),
			cache_folder=cache_directory,
			token=os.getenv("HUGGINGFACE_TOKEN"),
			processor_kwargs={"padding_side": "left"},
		)

		# Encode all unique Train member strings belonging to retained canonicals
		all_train_members = sorted({m for ms in canon_to_members.values() for m in ms})
		if verbose:
			print(
				f"[E2:PROJECT] Encoding {len(all_train_members):,} Train members for "
				f"{len(retained_vocab):,} frozen centroids + {len(unseen_raw_list):,} unseen Val/Test raw labels..."
			)
		member_embs = _encode_(
			model=emb_model,
			texts=all_train_members,
			batch_size=min(batch_size, 512),
			prompt=CUSTOM_ENCODE_INSTRUCTION,
			show_progress_bar=False,
			normalize=True,
		)
		m_to_idx = {m: i for i, m in enumerate(all_train_members)}

		# Compute L2-normalized centroid per retained Train canonical
		centroids = np.zeros((len(retained_vocab), member_embs.shape[1]), dtype=np.float32)
		for ci, cname in enumerate(retained_vocab):
			m_idxs = [m_to_idx[m] for m in canon_to_members[cname]]
			cvec = member_embs[m_idxs].mean(axis=0)
			norm = float(np.linalg.norm(cvec))
			if norm > 1e-8:
				cvec = cvec / norm
			centroids[ci] = cvec

		# Encode unseen Val/Test raw labels
		unseen_embs = _encode_(
			model=emb_model,
			texts=unseen_raw_list,
			batch_size=min(batch_size, 512),
			prompt=CUSTOM_ENCODE_INSTRUCTION,
			show_progress_bar=False,
			normalize=True,
		)

		del emb_model
		if device.type == "cuda":
			torch.cuda.empty_cache()

		# Nearest-centroid similarity on GPU
		C_t = torch.from_numpy(centroids).to(device=device, dtype=torch.float32)
		U_t = torch.from_numpy(unseen_embs).to(device=device, dtype=torch.float32)
		chunk = 2048
		with torch.no_grad():
			for start in range(0, len(unseen_raw_list), chunk):
				end = min(start + chunk, len(unseen_raw_list))
				sims = U_t[start:end] @ C_t.T  # (chunk, K)
				best_sims, best_idxs = sims.max(dim=1)
				for off, (s_val, c_idx) in enumerate(zip(best_sims.cpu().tolist(), best_idxs.cpu().tolist())):
					if s_val >= oov_proj_threshold:
						oov_proj_map[unseen_raw_list[start + off]] = (retained_vocab[c_idx], float(s_val))
		del C_t, U_t
		if device.type == "cuda":
			torch.cuda.empty_cache()

	# 4. Apply frozen mapping to Val and Test with full accounting
	train_canonical_lower_set = {k.lower() for k in train_canonical_map}

	def _project_split(split_raw: List[List[str]], split_name: str):
		out = []
		n_exact = 0
		n_proj = 0
		n_dropped_oov = 0
		n_dropped_rare_train = 0
		proj_sims = []
		sample_oov_examples = []

		for lbls in split_raw:
			mapped = []
			for l in (lbls or []):
				if l in exact_map:
					mapped.append(exact_map[l])
					n_exact += 1
				elif l.lower() in lower_map:
					mapped.append(lower_map[l.lower()])
					n_exact += 1
				elif l in train_canonical_map or l.lower() in train_canonical_lower_set:
					# Seen in Train but belonged to a rare/purged Train cluster
					n_dropped_rare_train += 1
				elif l in oov_proj_map:
					c_name, sim_v = oov_proj_map[l]
					mapped.append(c_name)
					n_proj += 1
					proj_sims.append(sim_v)
				else:
					n_dropped_oov += 1
					if len(sample_oov_examples) < 25:
						sample_oov_examples.append(l)
			out.append(list(dict.fromkeys(mapped)))

		total_mentions = n_exact + n_proj + n_dropped_oov + n_dropped_rare_train
		non_empty = sum(1 for x in out if len(x) > 0)
		stats = {
			"split": split_name,
			"total_samples": len(split_raw),
			"non_empty_samples": non_empty,
			"sample_retention_pct": round(non_empty / max(len(split_raw), 1) * 100.0, 2),
			"total_raw_mentions": total_mentions,
			"exact_train_map_hits": n_exact,
			"exact_train_map_pct": round(n_exact / max(total_mentions, 1) * 100.0, 2),
			"centroid_projected_hits": n_proj,
			"centroid_projected_pct": round(n_proj / max(total_mentions, 1) * 100.0, 2),
			"dropped_train_rare_mentions": n_dropped_rare_train,
			"dropped_oov_mentions": n_dropped_oov,
			"dropped_oov_pct": round(n_dropped_oov / max(total_mentions, 1) * 100.0, 2),
			"projected_sim_mean": round(float(np.mean(proj_sims)), 4) if proj_sims else None,
			"projected_sim_median": round(float(np.median(proj_sims)), 4) if proj_sims else None,
			"sample_oov_dropped": sample_oov_examples,
			"unique_canonicals_observed": len({l for x in out for l in x}),
		}
		return out, stats

	val_canon, val_stats = _project_split(val_raw, "val")
	test_canon, test_stats = _project_split(test_raw, "test")

	# Save frozen projection lookup for reproducibility
	proj_artifact_path = os.path.join(output_dir, f"e2_frozen_train_map_{label_source}.json")
	with open(proj_artifact_path, "w") as f:
		json.dump(
			{
				"label_source": label_source,
				"min_train_freq": min_train_freq,
				"oov_proj_threshold": oov_proj_threshold,
				"n_train_canonicals_before_freq": n_canon_before_freq,
				"n_train_canonicals_retained": len(retained_vocab),
				"n_unseen_heldout_raw_labels": len(unseen_raw_list),
				"n_unseen_projected": len(oov_proj_map),
				"oov_projected_examples": [
					{"raw": k, "canonical": v[0], "sim": round(v[1], 4)}
					for k, v in list(oov_proj_map.items())[:50]
				],
			},
			f,
			indent=2,
			ensure_ascii=False,
		)

	source_audit = {
		"label_source": label_source,
		"elapsed_sec": round(time.time() - t0, 1),
		"n_train_raw_unique": len({l for x in train_raw if x for l in x}),
		"n_train_canonicals_before_freq": n_canon_before_freq,
		"n_train_canonicals_retained": len(retained_vocab),
		"train_non_empty_samples": sum(1 for x in train_canon if len(x) > 0),
		"val_projection": val_stats,
		"test_projection": test_stats,
	}

	if verbose:
		print(f"\n[E2 SUMMARY: {label_source}] elapsed={source_audit['elapsed_sec']}s")
		print(f"  ├─ Train raw unique           : {source_audit['n_train_raw_unique']:,}")
		print(f"  ├─ Train canonicals (raw/kept): {n_canon_before_freq:,} -> {len(retained_vocab):,} (min_train_freq={min_train_freq})")
		print(f"  ├─ Unseen Val+Test raw labels : {len(unseen_raw_list):,} -> {len(oov_proj_map):,} projected (cos >= {oov_proj_threshold})")
		for st in (val_stats, test_stats):
			print(
				f"  ├─ {st['split'].upper():4s} retention={st['sample_retention_pct']:5.2f}% | "
				f"exact={st['exact_train_map_pct']:5.2f}% | centroid_proj={st['centroid_projected_pct']:5.2f}% | "
				f"OOV_drop={st['dropped_oov_pct']:5.2f}% | obs_classes={st['unique_canonicals_observed']:,}/{len(retained_vocab):,}"
			)
		if oov_proj_map:
			top_proj = sorted(oov_proj_map.items(), key=lambda kv: kv[1][1], reverse=True)
			print("  ├─ [DEBUG] Highest-sim OOV projections (top 8):")
			for raw_l, (can_l, s_v) in top_proj[:8]:
				print(f"  │     '{raw_l}' -> '{can_l}' (cos={s_v:.4f})")
			print("  ├─ [DEBUG] Lowest-sim OOV projections near threshold (bottom 8):")
			for raw_l, (can_l, s_v) in top_proj[-8:]:
				print(f"  │     '{raw_l}' -> '{can_l}' (cos={s_v:.4f})")
		if test_stats["sample_oov_dropped"]:
			print(f"  └─ [DEBUG] Sample dropped OOV raw labels (Test): {test_stats['sample_oov_dropped'][:15]}")

	return train_canon, val_canon, test_canon, source_audit

# =============================================================================
# Train-Only RGB Normalization Stats (Strictly Zero Leakage)
# =============================================================================

def compute_train_rgb_stats(
	img_paths: List[str],
	out_dir: str,
	sample_size: int = 10000,
	seed: int = 42,
	num_workers: int = 16,
	verbose: bool = True,
) -> Tuple[List[float], List[float]]:
	rng = np.random.RandomState(seed)
	if len(img_paths) > sample_size:
		chosen = [img_paths[i] for i in rng.choice(len(img_paths), size=sample_size, replace=False)]
	else:
		chosen = list(img_paths)

	def _img_moments(p: str):
		try:
			with Image.open(p) as im:
				arr = np.asarray(im.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
				return arr.mean(axis=(0, 1)), (arr ** 2).mean(axis=(0, 1))
		except Exception:
			return None

	means, sqs = [], []
	with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
		for res in ex.map(_img_moments, chosen):
			if res is not None:
				means.append(res[0])
				sqs.append(res[1])

	if not means:
		mean_l, std_l = [0.52, 0.50, 0.48], [0.27, 0.27, 0.26]
	else:
		m = np.mean(means, axis=0)
		s = np.sqrt(np.maximum(np.mean(sqs, axis=0) - m ** 2, 1e-6))
		mean_l = [round(float(x), 6) for x in m]
		std_l = [round(float(x), 6) for x in s]

	save_pickle(mean_l, os.path.join(out_dir, "img_rgb_mean.gz"))
	save_pickle(std_l, os.path.join(out_dir, "img_rgb_std.gz"))
	if verbose:
		print(f"[E2:RGB] Train-only RGB stats (n={len(means):,}): mean={mean_l}, std={std_l}")
	return mean_l, std_l

def generate_dataset_characteristic_plots(
	df: pd.DataFrame,
	outputs_dir: str,
	dataset_name: str = "HISTORY_X4",
	label_col: str = "multimodal_canonical_labels",
	dpi: int = 300,
) -> str:
	"""
	Generate Figure 2 dataset characteristic plots (comparative Lorenz curve &
	comparative 6-axis radar chart) directly from the retained leak-free corpus
	and save into <outputs_dir>/viz/.
	"""
	import scipy.stats
	import visualize as viz

	viz_dir = os.path.join(outputs_dir, "viz")
	os.makedirs(viz_dir, exist_ok=True)

	parsed = [parse_label_list(x) for x in df[label_col].tolist()]
	all_labels = [lbl for row in parsed for lbl in row]
	counts = Counter(all_labels)
	if not counts:
		print(f"[VIZ] WARNING: No labels found in '{label_col}'; skipping dataset characteristic plots.")
		return viz_dir

	freq_values = np.array(sorted(counts.values(), reverse=True), dtype=float)
	sorted_counts = np.sort(freq_values)
	n = len(sorted_counts)

	probs = freq_values / freq_values.sum()
	shannon_h = float(scipy.stats.entropy(probs, base=2))
	h_norm = shannon_h / math.log2(max(n, 2))
	gini = float(
		(2.0 * np.sum(np.arange(1, n + 1, dtype=float) * sorted_counts))
		/ (n * np.sum(sorted_counts))
		- (n + 1.0) / n
	)
	eff_labels = float(2.0 ** shannon_h)
	card = np.array([len(row) for row in parsed], dtype=float)
	ranks = np.arange(1, n + 1, dtype=float)
	alpha = float(-np.polyfit(np.log(ranks), np.log(freq_values), 1)[0]) if n > 1 else 0.0

	summary = {
		"Dataset Name": dataset_name,
		"Total Samples": len(df),
		"Unique Labels": n,
		"Unique Label Combinations": len({tuple(sorted(set(r))) for r in parsed if r}),
		"Mean Label Cardinality": float(card.mean()),
		"Median Label Cardinality": float(np.median(card)),
		"Max Label Cardinality": int(card.max()),
		"Shannon Entropy": shannon_h,
		"Normalized Entropy": h_norm,
		"Gini Coefficient": gini,
		"Imbalance Ratio": float(freq_values.max() / max(freq_values.min(), 1.0)),
		"Power Law Exponent (α)": alpha,
		"Effective # of Labels": eff_labels,
		"freqs": freq_values,
	}

	viz.plot_comparative_lorenz_curve(
		sorted_counts=sorted_counts,
		gini=gini,
		dataset_name=dataset_name,
		label_column=label_col,
		output_dir=viz_dir,
		dpi=dpi,
	)
	viz.plot_comparative_radar_chart(
		summary_stats_dict=summary,
		label_col=label_col,
		output_dir=viz_dir,
	)
	print(f"[VIZ] Saved dataset characteristic plots (Gini={gini:.4f}, K={n:,}, N={len(df):,}) -> {viz_dir}")
	return viz_dir


def main():
	parser = argparse.ArgumentParser(
		description="Leak-Free E3 Group-Aware Train/Val/Test Split + E2 Train-Only Canonicalization"
	)
	parser.add_argument("--csv_file", "-csv", type=str, required=True, help="Path to metadata_multi_label.csv")
	parser.add_argument("--out_dir", "-o", type=str, default=None, help="Output directory (default: <dataset_dir>/leak_free)")
	parser.add_argument("--embedding_model_id", "-emb_id", type=str, default="Qwen/Qwen3-VL-Embedding-8B")
	parser.add_argument("--clip_architecture", "-clip_arch", type=str, default="ViT-L/14@336px")
	parser.add_argument("--digit_filtering", type=str, default="aggressive")
	parser.add_argument("--intra_similarity", type=float, default=0.79)
	parser.add_argument("--min_consolidation", type=float, default=6.0)
	parser.add_argument("--max_consolidation", type=float, default=10.0)
	parser.add_argument("--num_clusters", type=int, default=None)
	parser.add_argument("--min_train_freq", type=int, default=4, help="Min canonical frequency in TRAIN split only")
	parser.add_argument("--oov_proj_threshold", type=float, default=0.75, help="Min cosine similarity to project unseen Val/Test raw labels to frozen Train centroids")
	parser.add_argument("--train_ratio", type=float, default=0.65)
	parser.add_argument("--val_ratio", type=float, default=0.15)
	parser.add_argument("--test_ratio", type=float, default=0.20)
	parser.add_argument("--clip_dup_threshold", type=float, default=0.96)
	parser.add_argument("--dhash_max_hamming", type=int, default=4)
	parser.add_argument("--dhash_clip_verify_cos", type=float, default=0.85, help="Min frozen CLIP cosine to accept a dHash near-duplicate edge")
	parser.add_argument("--max_container_group_size", type=int, default=250)
	parser.add_argument("--max_atomic_group_size", type=int, default=500, help="Percolation guard ceiling for heuristic Union-Find merges")
	parser.add_argument("--batch_size", type=int, default=2048)
	parser.add_argument("--num_workers", type=int, default=20)
	parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--skip_clip_dups", action="store_true", help="Debug flag: skip CLIP visual near-duplicate scan")
	parser.add_argument("--skip_image_hashes", action="store_true", help="Debug flag: skip SHA-256/dHash scan")
	parser.add_argument("--viz_only", action="store_true", help="CPU-fast mode: only regenerate Fig. 2 radar & Lorenz plots from existing <out_dir>/metadata_multi_label_multimodal.csv")
	parser.add_argument("--verbose", "-v", action="store_true")
	args = parser.parse_args()

	t_global = time.time()
	set_seeds(args.seed)
	device = torch.device(args.device)

	dataset_dir = os.path.dirname(os.path.abspath(args.csv_file))
	out_dir = args.out_dir or os.path.join(dataset_dir, "leak_free")
	outputs_dir = os.path.join(out_dir, "outputs")
	os.makedirs(outputs_dir, exist_ok=True)

	if args.viz_only:
		base_csv = os.path.join(out_dir, "metadata_multi_label_multimodal.csv")
		if not os.path.exists(base_csv):
			raise FileNotFoundError(f"--viz_only requires existing leak-free CSV: {base_csv}")
		df_retained = pd.read_csv(base_csv, low_memory=False)
		generate_dataset_characteristic_plots(
			df=df_retained,
			outputs_dir=outputs_dir,
			dataset_name=os.path.basename(dataset_dir) or "HISTORY_X4",
			label_col="multimodal_canonical_labels",
			dpi=300,
		)
		return

	# -------------------------------------------------------------------------
	# STAGE 1: Load Provenance Metadata + Cached Per-Sample LLM/VLM Extractions
	# -------------------------------------------------------------------------
	print(f"[STAGE 1] Loading metadata & cached per-sample LLM/VLM keywords from {dataset_dir}...")
	df_meta = pd.read_csv(args.csv_file, on_bad_lines="skip", low_memory=False)
	llm_csv = args.csv_file.replace(".csv", "_llm_keywords.csv")
	vlm_csv = args.csv_file.replace(".csv", "_vlm_keywords.csv")

	if not (os.path.exists(llm_csv) and os.path.exists(vlm_csv)):
		raise FileNotFoundError(
			f"Expected cached per-sample keyword CSVs:\n  {llm_csv}\n  {vlm_csv}\n"
			"Run per-sample extraction first (zero cross-sample leakage)."
		)

	df_llm = pd.read_csv(llm_csv, usecols=["doc_url", "llm_keywords"], low_memory=False)
	df_vlm = pd.read_csv(vlm_csv, usecols=["doc_url", "vlm_keywords"], low_memory=False)

	# Align strictly on row order if same length and doc_url matches, else merge on doc_url
	if (
		len(df_meta) == len(df_llm) == len(df_vlm)
		and (df_meta["doc_url"].astype(str).values == df_llm["doc_url"].astype(str).values).all()
		and (df_meta["doc_url"].astype(str).values == df_vlm["doc_url"].astype(str).values).all()
	):
		llm_raw = [parse_label_list(x) for x in df_llm["llm_keywords"].tolist()]
		vlm_raw = [parse_label_list(x) for x in df_vlm["vlm_keywords"].tolist()]
	else:
		print("[STAGE 1] Aligning keyword CSVs via doc_url merge...")
		df_llm = df_llm.drop_duplicates(subset=["doc_url"])
		df_vlm = df_vlm.drop_duplicates(subset=["doc_url"])
		df_meta = df_meta.merge(df_llm, on="doc_url", how="left").merge(df_vlm, on="doc_url", how="left")
		llm_raw = [parse_label_list(x) for x in df_meta["llm_keywords"].tolist()]
		vlm_raw = [parse_label_list(x) for x in df_meta["vlm_keywords"].tolist()]

	mm_raw = [sorted(set(a + b)) for a, b in zip(llm_raw, vlm_raw)]
	print(f"[STAGE 1] Loaded {len(df_meta):,} samples with strictly per-sample LLM & VLM extractions.")

	# Per-sample deterministic lexical cleaning (zero cross-sample statistics!)
	orig_spacy_cache = os.path.join(dataset_dir, "outputs", "spacy_ner_cache.json")
	local_spacy_cache = os.path.join(outputs_dir, "spacy_ner_cache.json")
	if os.path.exists(orig_spacy_cache) and not os.path.exists(local_spacy_cache):
		shutil.copy2(orig_spacy_cache, local_spacy_cache)
	load_spacy_cache(local_spacy_cache)
	try:
		mm_raw = _post_process_(
			mm_raw,
			col="multimodal_labels",
			digit_filtering=args.digit_filtering,
			apply_global_harmonization=False,
			verbose=args.verbose,
		)
		llm_raw = _post_process_(
			llm_raw,
			col="llm_based_labels",
			digit_filtering=args.digit_filtering,
			apply_global_harmonization=False,
			verbose=False,
		)
		vlm_raw = _post_process_(
			vlm_raw,
			col="vlm_based_labels",
			digit_filtering=args.digit_filtering,
			apply_global_harmonization=False,
			verbose=False,
		)
	finally:
		save_spacy_cache(local_spacy_cache)

	# _post_process_ returns None for samples with 0 surviving keywords; coerce to []
	mm_raw = [x if x is not None else [] for x in mm_raw]
	llm_raw = [x if x is not None else [] for x in llm_raw]
	vlm_raw = [x if x is not None else [] for x in vlm_raw]

	# Keep core provenance columns (preserve dataset, id, doc_id, doc_url, img_url, img_path, title, description, doc_year, country)
	keep_cols = [
		c for c in [
			"dataset", "id", "doc_id", "doc_url", "img_url", "img_path",
			"title", "description", "doc_year", "country", "user_query",
		]
		if c in df_meta.columns
	]
	df = df_meta[keep_cols].copy().reset_index(drop=True)
	df["llm_based_labels"] = llm_raw
	df["vlm_based_labels"] = vlm_raw
	df["multimodal_labels"] = mm_raw

	# -------------------------------------------------------------------------
	# STAGE 2: E3 Multi-Signal Leakage-Controlled Grouping (BEFORE Splitting!)
	# -------------------------------------------------------------------------
	group_ids, group_audit = build_leakage_control_groups(
		df=df,
		clip_architecture=args.clip_architecture,
		device=device,
		cache_dir=outputs_dir,
		cos_threshold=args.clip_dup_threshold,
		dhash_max_hamming=args.dhash_max_hamming,
		dhash_clip_verify_cos=args.dhash_clip_verify_cos,
		max_container_group_size=args.max_container_group_size,
		max_atomic_group_size=args.max_atomic_group_size,
		num_workers=args.num_workers,
		download_root=os.path.join(dataset_dir, "models") if os.path.exists(os.path.join(dataset_dir, "models")) else None,
		skip_clip_dups=args.skip_clip_dups,
		skip_image_hashes=args.skip_image_hashes,
		verbose=args.verbose,
	)
	df["leakage_group_id"] = group_ids

	# -------------------------------------------------------------------------
	# STAGE 3: E3 Group-Aware 3-Way Stratified Split (Train / Val / Test)
	# -------------------------------------------------------------------------
	split_arr, split_audit = group_aware_multilabel_stratified_split(
		df=df,
		group_ids=group_ids,
		raw_labels=mm_raw,
		train_ratio=args.train_ratio,
		val_ratio=args.val_ratio,
		test_ratio=args.test_ratio,
		seed=args.seed,
		verbose=args.verbose,
	)
	df["split"] = split_arr

	train_mask = (df["split"] == "train").values
	val_mask = (df["split"] == "val").values
	test_mask = (df["split"] == "test").values

	train_df = df.loc[train_mask].reset_index(drop=True)
	val_df = df.loc[val_mask].reset_index(drop=True)
	test_df = df.loc[test_mask].reset_index(drop=True)

	# Compute RGB normalization stats strictly on Train split
	if not args.skip_image_hashes:
		compute_train_rgb_stats(
			train_df["img_path"].astype(str).tolist(),
			out_dir=out_dir,
			seed=args.seed,
			num_workers=args.num_workers,
			verbose=args.verbose,
		)

	# -------------------------------------------------------------------------
	# STAGE 4: E2 Train-Only Canonicalization & Projection for All 3 Sources
	# -------------------------------------------------------------------------
	e2_audits = {}
	source_specs = [
		("multimodal_labels", "multimodal_canonical_labels"),
		("llm_based_labels", "llm_canonical_labels"),
		("vlm_based_labels", "vlm_canonical_labels"),
	]
	for raw_col, canon_col in source_specs:
		tr_c, va_c, te_c, s_audit = fit_train_and_project_heldout(
			train_raw=train_df[raw_col].tolist(),
			val_raw=val_df[raw_col].tolist(),
			test_raw=test_df[raw_col].tolist(),
			label_source=raw_col,
			output_dir=outputs_dir,
			embedding_model_id=args.embedding_model_id,
			batch_size=args.batch_size,
			device=device,
			intra_sim=args.intra_similarity,
			min_consolidation=args.min_consolidation,
			max_consolidation=args.max_consolidation,
			min_train_freq=args.min_train_freq,
			oov_proj_threshold=args.oov_proj_threshold,
			nc=args.num_clusters,
			verbose=args.verbose,
		)
		train_df[canon_col] = tr_c
		val_df[canon_col] = va_c
		test_df[canon_col] = te_c
		e2_audits[raw_col] = s_audit
		gc.collect()
		if device.type == "cuda":
			torch.cuda.empty_cache()

	# Filter out rows with empty multimodal_canonical_labels independently per split
	before_counts = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
	train_df = train_df[train_df["multimodal_canonical_labels"].apply(len) > 0].reset_index(drop=True)
	val_df = val_df[val_df["multimodal_canonical_labels"].apply(len) > 0].reset_index(drop=True)
	test_df = test_df[test_df["multimodal_canonical_labels"].apply(len) > 0].reset_index(drop=True)
	after_counts = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}

	# Final cross-split leakage assertion
	assert set(train_df["leakage_group_id"]).isdisjoint(set(val_df["leakage_group_id"]))
	assert set(train_df["leakage_group_id"]).isdisjoint(set(test_df["leakage_group_id"]))
	assert set(val_df["leakage_group_id"]).isdisjoint(set(test_df["leakage_group_id"]))

	# Save split CSVs and combined CSV (matching trainer.py naming convention)
	base_csv = os.path.join(out_dir, "metadata_multi_label_multimodal.csv")
	train_csv = base_csv.replace(".csv", "_train.csv")
	val_csv = base_csv.replace(".csv", "_val.csv")
	test_csv = base_csv.replace(".csv", "_test.csv")

	train_df.to_csv(train_csv, index=False)
	val_df.to_csv(val_csv, index=False)
	test_df.to_csv(test_csv, index=False)
	pd.concat([train_df, val_df, test_df], ignore_index=True).to_csv(base_csv, index=False)

	# Build shared_vocab_tier_spec.json STRICTLY from train_df
	build_shared_vocab_tier_spec(
		train_df=train_df,
		output_dir=outputs_dir,
		verbose=args.verbose,
	)

	# Save Train-only distribution metrics (Gini, Imbalance Ratio, Entropy, Vocab sizes)
	def _dist_stats(df_part: pd.DataFrame, col: str) -> Dict[str, Any]:
		counts = Counter(l for lbls in df_part[col] for l in lbls)
		if not counts:
			return {}
		freqs = np.sort(np.array(list(counts.values()), dtype=np.float64))
		k = len(freqs)
		total = float(freqs.sum())
		idx = np.arange(1, k + 1, dtype=np.float64)
		gini = float((2.0 * np.sum(idx * freqs)) / (k * total) - (k + 1.0) / k)
		p = freqs / total
		entropy = float(-np.sum(p * np.log2(p)))
		combos = {tuple(sorted(set(lbls))) for lbls in df_part[col] if lbls}
		rare_lt_1pct = int((freqs < (0.01 * freqs[-1])).sum())
		return {
			"n_samples": len(df_part),
			"n_unique_labels": k,
			"total_occurrences": int(total),
			"avg_labels_per_sample": round(total / max(len(df_part), 1), 3),
			"unique_label_combinations": len(combos),
			"combination_uniqueness_pct": round(len(combos) / max(len(df_part), 1) * 100.0, 2),
			"singletons": int((freqs == 1).sum()),
			"singleton_pct": round(float((freqs == 1).sum()) / k * 100.0, 3),
			"rare_lt_1pct_max_count": rare_lt_1pct,
			"rare_lt_1pct_max_pct": round(rare_lt_1pct / k * 100.0, 2),
			"max_freq": int(freqs[-1]),
			"min_freq": int(freqs[0]),
			"imbalance_ratio": round(float(freqs[-1] / max(freqs[0], 1.0)), 1),
			"gini": round(gini, 4),
			"entropy_bits": round(entropy, 3),
			"entropy_norm": round(entropy / math.log2(max(k, 2)), 4),
			"effective_num_labels": round(2.0 ** entropy, 1),
		}

	combined_retained_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
	per_archive_retained = {}
	if "dataset" in combined_retained_df.columns:
		for ds_name in sorted(combined_retained_df["dataset"].unique()):
			per_archive_retained[ds_name] = {
				"train": int((train_df["dataset"] == ds_name).sum()),
				"val": int((val_df["dataset"] == ds_name).sum()),
				"test": int((test_df["dataset"] == ds_name).sum()),
				"total_retained": int((combined_retained_df["dataset"] == ds_name).sum()),
			}

	full_audit = {
		"args": vars(args),
		"elapsed_sec": round(time.time() - t_global, 1),
		"e3_grouping": group_audit,
		"e3_split": split_audit,
		"post_empty_filter_counts": {"before": before_counts, "after": after_counts},
		"per_archive_retained_table1": per_archive_retained,
		"e2_canonicalization": e2_audits,
		"full_retained_distribution_stats": {
			col: _dist_stats(combined_retained_df, col)
			for col in ("multimodal_canonical_labels", "llm_canonical_labels", "vlm_canonical_labels")
		},
		"train_distribution_stats": {
			col: _dist_stats(train_df, col)
			for col in ("multimodal_canonical_labels", "llm_canonical_labels", "vlm_canonical_labels")
		},
		"test_distribution_stats": {
			col: _dist_stats(test_df, col)
			for col in ("multimodal_canonical_labels", "llm_canonical_labels", "vlm_canonical_labels")
		},
	}

	audit_path = os.path.join(outputs_dir, "leak_free_pipeline_audit.json")
	with open(audit_path, "w") as f:
		json.dump(full_audit, f, indent=2, ensure_ascii=False)

	# Automatically generate Fig. 2 (comparative radar chart + Lorenz curve) in outputs/viz/
	try:
		generate_dataset_characteristic_plots(
			df=combined_retained_df,
			outputs_dir=outputs_dir,
			dataset_name=os.path.basename(dataset_dir) or "HISTORY_X4",
			label_col="multimodal_canonical_labels",
			dpi=300,
		)
	except Exception as e:
		print(f"[VIZ] WARNING: Failed to generate dataset characteristic plots: {e}")

	print("\n" + "=" * 88)
	print("[TABLE 1 & SECTION 3.3 READY STATS]")
	for ds_name, dcounts in per_archive_retained.items():
		print(f"  ├─ {ds_name:40s}: total={dcounts['total_retained']:6,} (tr={dcounts['train']:6,}, va={dcounts['val']:5,}, te={dcounts['test']:5,})")
	mm_full_st = full_audit["full_retained_distribution_stats"]["multimodal_canonical_labels"]
	print(f"  ├─ Multimodal (Full Retained) : N={mm_full_st.get('n_samples', 0):,} | K={mm_full_st.get('n_unique_labels', 0):,} | avg_lbls={mm_full_st.get('avg_labels_per_sample')} | combos={mm_full_st.get('unique_label_combinations', 0):,} ({mm_full_st.get('combination_uniqueness_pct')}%)")
	print(f"  └─ Imbalance (Full Retained)  : Gini={mm_full_st.get('gini')} | IR={mm_full_st.get('imbalance_ratio')}:1 | H={mm_full_st.get('entropy_bits')} (norm={mm_full_st.get('entropy_norm')}, Neff={mm_full_st.get('effective_num_labels')}) | rare(<1%)={mm_full_st.get('rare_lt_1pct_max_pct')}%")
	print("=" * 88)

	print("\n" + "=" * 88)
	print(f"[DONE] Leak-free Train/Val/Test dataset written to: {out_dir}")
	print(f"  ├─ Train: {len(train_df):,} -> {train_csv}")
	print(f"  ├─ Val  : {len(val_df):,} -> {val_csv}")
	print(f"  ├─ Test : {len(test_df):,} -> {test_csv}")
	print(f"  ├─ Audit: {audit_path}")
	print(f"  └─ Total elapsed: {full_audit['elapsed_sec']:.1f}s")
	print("=" * 88)

if __name__ == "__main__":
	main()