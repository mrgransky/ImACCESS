from utils import *
import visualize as viz

try:
	import fastcluster
	use_fastcluster = True
	print("[FASTCLUSTER] Using fastcluster for O(n² log n) performance")
except ImportError:
	use_fastcluster = False
	print("[SCIPY] Using scipy (slower for large n)")

try:
	from sentence_transformers.sentence_transformer.modules import Normalize
except ImportError:
	try:
		from sentence_transformers.base.modules import Normalize
	except ImportError:
		from sentence_transformers.models import Normalize

if not getattr(Normalize, "_rogue_kwargs_patched", False):
	_orig_norm_init = Normalize.__init__
	def _patched_norm_init(self, *args, **kwargs):
		kwargs.pop("normalize_embeddings", None)
		return _orig_norm_init(self, *args, **kwargs)
	Normalize.__init__ = _patched_norm_init
	Normalize._rogue_kwargs_patched = True

CUSTOM_ENCODE_INSTRUCTION = (
	"Instruct: Represent the historical archival keyword focusing on its entity category "
	"rather than its geographic affinity.\nQuery: "
)

def summarize_canonical_selection(
	path,
	benign=("building", "room", "flag", "station", "plant", "sign", "camera", "suit", "cap", "camp", "debris", "hospital"),
	homonyms=("tank", "float", "race", "gear", "party", "arm", "press", "ward"),
	detail=("building", "tank"),
	detail_rows=8,
	print_summary=True,
	return_text=False,
):
	path = pathlib.Path(path)
	with path.open(encoding="utf-8") as f:
		data = json.load(f)

	clusters = data["clusters"]
	meta = data.get("meta", {})
	lines = []

	def emit(text=""):
		lines.append(text)

	def section(title):
		emit("\n" + title)

	def pct(a, b):
		return f"{a / max(b, 1) * 100:.1f}%"

	def instances(cluster):
		return sum(
			(candidate.get("corpus_freq") or 0)
			for candidate in cluster.get("candidates", [])
			if not candidate.get("is_virtual", False)
		)

	n = len(clusters)
	labels = sum(c.get("size", 0) for c in clusters)
	total_instances = sum(instances(c) for c in clusters)
	emit(f"RUN SUMMARY  {path.name}")
	emit(
		f"clusters {n:,} | labels {labels:,} "
		f"({labels / max(n, 1):.2f} per cluster) | label instances {total_instances:,}"
	)
	aug_meta = meta.get("feature_space_augmentation")
	if aug_meta and aug_meta.get("enabled"):
		n_uheads = aug_meta.get("head_extraction", {}).get("n_unique_normalized_heads", 0)
		emit(
			f"feature_space_augmentation: {aug_meta.get('method')} | "
			f"alpha={aug_meta.get('full_weight')} beta={aug_meta.get('head_weight')} | "
			f"dims={aug_meta.get('base_dim')}+{aug_meta.get('head_subspace_dim')}="
			f"{aug_meta.get('augmented_dim')} | "
			f"unique_heads={n_uheads:,} "
			f"(SVD energy={aug_meta.get('svd_explained_energy_pct', 0.0):.2f}%)"
		)

	section("1. cluster sizes")
	if clusters:
		sizes = Counter(min(c.get("size", 0), 11) for c in clusters)
		emit("   " + " | ".join(
			f"{'11+' if k == 11 else k}: {sizes[k]}" for k in sorted(sizes)
		) + f" | max {max(c.get('size', 0) for c in clusters)}")
	else:
		emit("   (no clusters)")

	section("2. how canonicals were chosen")
	for method, count in meta.get("selection_method_counts", {}).items():
		emit(f"   {method:<34} {count:6d} ({pct(count, n)})")
	route_counts = meta.get("virtual_route_counts", {})
	winner_routes = meta.get("virtual_winner_route_counts", {})
	if route_counts:
		emit("   virtual candidates entering pool by route:")
		for r, count in route_counts.items():
			won = winner_routes.get(r, 0)
			emit(f"     {r:<16} {count:6d} entered, {won:6d} won")
	virtual_gates = meta.get("virtual_gates")
	if virtual_gates:
		emit(
			"   virtual gates: "
			f"min_sim_ratio={virtual_gates.get('min_sim_ratio')} "
			f"min_distinct={virtual_gates.get('min_distinct_concepts')} "
			f"rejections={virtual_gates.get('rejections')}"
		)

	def is_degenerate_virtual(label):
		return bool(
			re.fullmatch(r"[\d.,/\- ]+", label)
			or re.fullmatch(r"(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})", label.lower())
			or (len(re.sub(r"[^A-Za-z]", "", label)) < 2
				and not any(ch.isdigit() for ch in label))
			or label.lower() in {
				"co", "corp", "company", "inc", "ltd", "limited", "corporation"
			}
		)

	degenerate = [
		c.get("canonical", "") for c in clusters
		if c.get("is_virtual") and is_degenerate_virtual(c.get("canonical", ""))
	]
	emit(
		"   degenerate virtual canonicals (numerals / single letters / "
		f"corporate suffixes): {len(degenerate)} {degenerate[:8]}"
	)

	section("3. vocabulary and tail")
	class_instances = Counter()
	for c in clusters:
		class_instances[c.get("canonical", "")] += instances(c)
	values = sorted(class_instances.values(), reverse=True)
	total = sum(values)
	if values:
		tail = " | ".join(
			f"<{k}: {sum(v < k for v in values) / len(values) * 100:.0f}%"
			for k in (5, 10, 20, 50)
		)
		top_share = sum(values[:len(values) // 10]) / max(total, 1) * 100
		largest_share = values[0] / max(total, 1) * 100
		emit(
			f"   classes {len(values):,} | {tail} | top 10% hold {top_share:.0f}% "
			f"| largest {values[0]:,} ({largest_share:.1f}%)"
		)
		emit("   largest classes: " + ", ".join(
			f"{name!r} {count:,}" for name, count in class_instances.most_common(8)
		))
	else:
		emit("   (no class data)")

	# 4. shared names and the shared-name resolver
	section("4. names shared by several clusters and the shared-name resolver")
	by_name = Counter(c.get("canonical", "") for c in clusters)
	shared = {name: count for name, count in by_name.items() if count > 1}
	emit(
		f"   {len(shared)} names cover {sum(shared.values())} clusters | top: "
		+ ", ".join(f"{name!r}x{count}" for name, count in by_name.most_common(8))
	)
	resolver_counts = meta.get("shared_resolution_counts")
	if resolver_counts:
		emit(f"   resolver outcomes: {resolver_counts}")

	# a cluster in a shared group is KEPT when its centroid is within `threshold` of the group's anchor,
	# otherwise DEMOTED to a real member; groups are keyed by the ORIGINAL shared name
	groups = defaultdict(list)
	for c in clusters:
		s = c.get("shared_canonical") or {}
		if s.get("group_size") is None or s.get("anchor_similarity") is None:
			continue
		groups[(s.get("demoted_from") or c.get("canonical", "")).lower()].append(c)

	def anchor(c):
		return c["shared_canonical"]["anchor_similarity"]

	def demoted_flag(c):
		return c["shared_canonical"].get("resolution") == "demoted"

	if groups:
		in_groups = [c for g in groups.values() for c in g]
		demoted = [c for c in in_groups if demoted_flag(c)]
		kept = [c for c in in_groups if not demoted_flag(c)]
		thresholds = sorted({
			(c.get("shared_canonical") or {}).get("threshold") for c in clusters
		} - {None})
		emit(
			f"   threshold used {thresholds} | groups {len(groups)} | clusters in groups {len(in_groups)} "
			f"| kept {len(kept)} | demoted {len(demoted)} ({pct(len(demoted), len(in_groups))})"
		)
		if demoted:
			emit("   anchor similarity of DEMOTED clusters: " + " ".join(
				f"p{p} {np.percentile([anchor(c) for c in demoted], p):.3f}" for p in (10, 50, 90)
			))
		if kept:
			emit("   anchor similarity of KEPT clusters   : " + " ".join(
				f"p{p} {np.percentile([anchor(c) for c in kept], p):.3f}" for p in (1, 5, 10, 50)
			))
		most_demoted = Counter({
			name: sum(demoted_flag(c) for c in g) for name, g in groups.items()
		}).most_common(10)
		emit("   names with the most demotions: " + ", ".join(
			f"{name!r} {count}" for name, count in most_demoted if count
		))

		def group_line(name):
			g = groups.get(name)
			if not g:
				return f"   {name!r:12} (no shared group)"
			sims = [anchor(c) for c in g]
			d = sum(demoted_flag(c) for c in g)
			return (
				f"   {name!r:12} clusters {len(g):3d} | kept {len(g) - d:3d} demoted {d:3d} "
				f"| anchor sim min {min(sims):.3f} median {np.median(sims):.3f}"
			)

		emit("   benign names (should stay together):")
		for name in benign:
			emit(group_line(name))
		emit("   homonyms (should split):")
		for name in homonyms:
			emit(group_line(name))
	else:
		emit("   (no shared-name diagnostics in this schema)")
		for name in homonyms:
			if by_name.get(name):
				emit(f"   homonym watch {name!r}: {by_name[name]} clusters;")

	section("5. harmonization (lowercase -> Capitalised renames can cross word senses)")
	harmonized = [c for c in clusters if c.get("harmonize", {}).get("changed")]
	if harmonized:
		flips = [
			(c["harmonize"].get("from", ""), c.get("canonical", ""))
			for c in harmonized
			if c["harmonize"].get("from", "")[:1].islower()
			and c.get("canonical", "")[:1].isupper()
		]
		emit(
			f"   clusters renamed {len(harmonized)} | lowercase->Capitalised "
			f"flips {len(flips)}: {sorted(set(flips))[:14]}"
		)
	else:
		emit("   (no harmonize field in this schema)")

	def punctuation_key(text):
		return re.sub(r"[^a-z0-9]", "", text.lower())

	normalized = defaultdict(set)
	for name in by_name:
		normalized[punctuation_key(name)].add(name)
	duplicates = [sorted(names) for names in normalized.values() if len(names) > 1]
	emit(
		"   names that differ only by case / spacing / punctuation: "
		f"{len(duplicates)} groups {duplicates[:8]}"
	)

	# synonym variants of one concept under different names ('fighter aircraft' / 'fighter airplane')
	synonym_map = {"airplane": "aircraft", "aeroplane": "aircraft", "plane": "aircraft", "automobile": "car"}
	synonym_targets = set(synonym_map.values())

	def synonym_tokens(name):
		out = []
		for token in re.findall(r"[a-z0-9]+", name.lower()):
			base = token[:-1] if token.endswith("s") and (token[:-1] in synonym_map or token[:-1] in synonym_targets) else token
			out.append(synonym_map.get(base, base))
		return " ".join(out)

	synonym_groups = defaultdict(set)
	for name in by_name:
		synonym_groups[synonym_tokens(name)].add(name)
	synonym_variants = [
		sorted(names) for names in synonym_groups.values()
		if len({punctuation_key(x) for x in names}) > 1
	]
	synonym_variants.sort(key=lambda names: -sum(class_instances[x] for x in names))
	emit(
		"   synonym variants (aircraft/airplane/plane, car/automobile) under different names: "
		f"{len(synonym_variants)} groups, {sum(class_instances[x] for names in synonym_variants for x in names):,} instances | top: "
		+ "; ".join(
			f"{names} {sum(class_instances[x] for x in names):,}" for names in synonym_variants[:5]
		)
	)

	section("6. literal labels displaced by a virtual's name")
	home = {
		label: c for c in clusters for label in c.get("members", [])
	}
	frequencies = {
		candidate.get("label", ""): candidate.get("corpus_freq") or 0
		for c in clusters for candidate in c.get("candidates", [])
		if not candidate.get("is_virtual", False)
	}
	displaced = {}
	for c in clusters:
		canonical = c.get("canonical", "")
		if (c.get("is_virtual") and canonical in home
				and home[canonical].get("canonical", "").lower() != canonical.lower()):
			displaced[canonical] = home[canonical].get("canonical", "")
	virtual_count = sum(bool(c.get("is_virtual")) for c in clusters)
	displaced_instances = sum(frequencies.get(label, 0) for label in displaced)
	top_displaced = sorted(
		((label, frequencies.get(label, 0), target)
		 for label, target in displaced.items()),
		key=lambda item: -item[1],
	)[:5]
	emit(
		f"   virtuals: {virtual_count} ({pct(virtual_count, n)}) | literal labels "
		"that map to a different class than their own text: "
		f"{len(displaced)} ({displaced_instances:,} instances) | top: {top_displaced}"
	)

	section("7. designation labels (B-17, Ki-46, Bf 109 ...): is the canonical the same family?")

	def family(text):
		match = re.search(
			r"\b((?:Bf|Fw|Ju|He|Me|Do|Ar)[- ]?\d{2,3}|[A-Z]{1,3}[- ]?\d{1,4})",
			text,
		)
		return re.sub(r"[- ]", "", match.group(1)).upper() if match else None

	categories = Counter()
	for c in clusters:
		canonical_family = family(c.get("canonical", ""))
		for label in c.get("members", []):
			member_family = family(label)
			if not member_family:
				continue
			weight = frequencies.get(label, 1)
			categories[
				"same family" if canonical_family == member_family
				else "generic / named" if canonical_family is None
				else "DIFFERENT family"
			] += weight
	category_total = sum(categories.values())
	category_summary = " | ".join(
		f"{name} {count / max(category_total, 1) * 100:.1f}%"
		for name, count in categories.most_common()
	)
	mixed_families = sum(
		len({family(label) for label in c.get("members", [])} - {None}) >= 2
		for c in clusters
	)
	emit(f"   {category_summary} | clusters mixing >=2 families: {mixed_families}")

	section("8. nearest-cluster structure")
	nearest = meta.get("nearest_cluster_similarity")
	if nearest:
		emit(
			f"   median {nearest.get('median_nearest_similarity')} "
			f"p90 {nearest.get('p90_nearest_similarity')} | "
			f"nearest at/above level: {nearest.get('nearest_at_or_above')}"
		)
		emit(
			"   ... with a DIFFERENT name: "
			f"{nearest.get('nearest_at_or_above_different_name')}"
		)
		mutual = sum(
			bool(c.get("nearest_cluster", {}).get("mutual")) for c in clusters
		)
		emit(f"   mutual nearest neighbours {pct(mutual, n)}")
	else:
		emit("   (no neighbour diagnostics in this schema)")

	if groups and detail:
		section("9. shared-name resolver: lowest anchor similarities (the decision boundary)")
		for name in detail:
			g = sorted(groups.get(name, []), key=anchor)
			emit(f"   {name!r}:")
			for c in g[:detail_rows]:
				emit(
					f"      {anchor(c):.3f} {c['shared_canonical'].get('resolution', ''):8} "
					f"-> {c.get('canonical', '')!r:30} {c.get('members', [])[:7]}"
				)

	summary = "\n".join(lines) + "\n"
	if print_summary:
		print(summary)
	return summary if return_text else None

def _encode_(
	model,
	texts: List[str],
	batch_size: int = 128,
	prompt: Optional[str] = None,
	show_progress_bar: bool = False,
	normalize: bool = True,
) -> np.ndarray:
	"""
	The single place where label text becomes a vector.
	
	Guarantees unit-norm float32 embeddings across standard models,
	BF16 models (e.g., Nemotron), and models with internal Normalize layers (e.g., Octen).
	"""
	def _has_internal_normalize(m) -> bool:
		if hasattr(m, "modules"):
			return any(isinstance(mod, Normalize) for mod in m.modules())
		return False

	kw = {
		"batch_size": batch_size,
		"show_progress_bar": show_progress_bar,
		"convert_to_numpy": True,
		"precision": "float32",
	}
	
	if prompt is not None:
		kw["prompt"] = prompt
	
	# Only request external normalization if the model pipeline doesn't already do it
	if normalize and not _has_internal_normalize(model):
		kw["normalize_embeddings"] = True

	embeddings = model.encode(list(texts), **kw)
	
	return np.asarray(embeddings, dtype=np.float32)

def _nearest_cluster_neighbors(
	centroids: np.ndarray, 
	chunk: int = 2048
) -> Tuple[np.ndarray, np.ndarray]:
	"""
	For every row of `centroids` (0..n_clusters-1): find the index and cosine
	similarity of the most similar OTHER cluster centroid. Chunked to ensure
	memory stays bounded at O(chunk * n_clusters).

	Geometric Workflow:
	-------------------
	Cluster A: [a₁, a₂, ..., aₘ] ───> Average & Normalize ───> Unit Centroid Û_A
	                                                               │
	                                               cosine similarity = Û_A • Û_B
	                                                               │
	Cluster B: [b₁, b₂, ..., bₙ] ───> Average & Normalize ───> Unit Centroid Û_B
	"""
	unit_centroids = np.asarray(centroids, dtype=np.float32)
	unit_centroids = unit_centroids / (np.linalg.norm(unit_centroids, axis=1, keepdims=True) + 1e-12)

	n_clusters = unit_centroids.shape[0]
	nearest_cluster_indices = np.zeros(n_clusters, dtype=np.int64)
	nearest_similarities = np.full(n_clusters, -1.0, dtype=np.float32)

	if n_clusters < 2:
		return nearest_cluster_indices, nearest_similarities

	for chunk_start in range(0, n_clusters, chunk):
		chunk_end = min(chunk_start + chunk, n_clusters)
		centroid_chunk = unit_centroids[chunk_start:chunk_end]
		sim_matrix = centroid_chunk @ unit_centroids.T

		chunk_rows = np.arange(chunk_end - chunk_start)
		global_diagonal_cols = chunk_rows + chunk_start
		sim_matrix[chunk_rows, global_diagonal_cols] = -np.inf # exclude self-comparison

		best_neighbor_indices = sim_matrix.argmax(axis=1)
		nearest_cluster_indices[chunk_start:chunk_end] = best_neighbor_indices
		nearest_similarities[chunk_start:chunk_end] = np.clip(
			sim_matrix[chunk_rows, best_neighbor_indices], -1.0, 1.0
		)

	return nearest_cluster_indices, nearest_similarities

def _json_default(obj):
	if isinstance(obj, np.generic):
		return obj.item()
	if isinstance(obj, np.ndarray):
		return obj.tolist()
	raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def _estimate_dynamic_neighbor_thresholds(
	sims: np.ndarray,
	mutual_mask: np.ndarray,
	verbose: bool = False,
) -> Dict[str, Any]:
	"""
	Data‑driven heuristic that turns a distribution of pairwise similarity scores into a handful 
	of threshold values that are later used to decide whether two clusters 
	(or two “member centroids”) should be merged.

	Derive data-driven similarity thresholds from the intrinsic 1-NN cluster distribution
	(prior to canonical selection, directly on member centroids):
	  1. t_mad        : Robust upper dispersion fence = median(sims) + 1.0 * sigma_MAD,
	                    where sigma_MAD = 1.4826 * median(|sims - median(sims)|).
	  2. t_elbow      : Kneedle maximum-curvature inflection point on the sorted upper tail
	                    (sims >= median), separating background concept spacing from split duplicates.
	  3. t_mutual_p75 : 75th percentile of mutual 1-NN similarities (reciprocal closest pairs).
	  4. threshold    : Consensus median of the active estimators (used for review & Step 4b merge).

	
	Full Algorithmic Pipeline (Step‑by‑Step):

	INPUT: sims (array of similarity scores), mutual_mask (bool mask)

	IF len(sims) < 2:
			RETURN constant fallback dict

	# 1️⃣ Robust statistics
	med   = median(sims)
	mad   = median(|sims - med|)
	sigma = 1.4826 * mad
	t_mad = clip(med + sigma, lower=med, upper=max(sims))

	# 2️⃣ Upper‑tail elbow (Kneedle)
	upper = sort(sims where sims >= med)
	IF len(upper) >= 3 AND upper[-1] > upper[0]:
			x = linspace(0, 1, len(upper))
			y = (upper - upper[0]) / (upper[-1] - upper[0])
			idx_elbow = argmax(x - y)
			t_elbow = upper[idx_elbow]
	ELSE:
			t_elbow = percentile(sims, 90)

	# 3️⃣ Mutual 1‑NN 75th percentile (if enough data)
	n_mut = sum(mutual_mask)
	IF n_mut >= 5:
			t_mut_p75 = percentile(sims[mutual_mask], 75)
	ELSE:
			t_mut_p75 = None

	# 4️⃣ Consensus threshold
	estimators = [t_mad, t_elbow]
	IF t_mut_p75 is not None:
			estimators.append(t_mut_p75)

	threshold = median(estimators)   # robust aggregation
	ROUND all numbers to 4 decimals

	RETURN {
			"threshold": threshold,
			"t_mad": t_mad,
			"t_elbow": t_elbow,
			"t_mutual_p75": t_mut_p75,
			"sigma_mad": sigma,
	}
	"""

	n = len(sims)
	if n < 2:
		return {
			'threshold': 0.88,
			't_mad': None,
			't_elbow': None,
			't_mutual_p75': None,
			'sigma_mad': 0.0,
		}

	if verbose:
		print(f"[DYNAMIC] threshold estimation")
		print(f"  ├─ sims        {type(sims)} {sims.shape}")
		print(f"  ├─ mutual_mask {type(mutual_mask)} {mutual_mask.shape} True: {mutual_mask.sum()}")

	# Stage 1: Estimator 1 — Robust Statistical Dispersion Fence (t_mad)
	med = float(np.median(sims))
	mad = float(np.median(np.abs(sims - med))) # Median Absolute Deviation (MAD)
	sigma_mad = 1.4826 * mad
	t_mad = float(np.clip(med + 1.0 * sigma_mad, med, float(np.max(sims))))

	# Stage 2: Estimator 2 — Kneedle Maximum-Curvature Elbow (t_elbow)
	upper = np.sort(sims[sims >= med])
	if len(upper) >= 3 and (upper[-1] > upper[0]):
		x = np.linspace(0.0, 1.0, len(upper))
		y = (upper - upper[0]) / (upper[-1] - upper[0])
		t_elbow = float(upper[int(np.argmax(x - y))])
	else:
		t_elbow = float(np.percentile(sims, 90))

	# Stage 3: Estimator 3 — Topological Mutual 1-NN Quartile (t_mutual_p75)
	n_mut = int(mutual_mask.sum())
	t_mut_p75 = float(np.percentile(sims[mutual_mask], 75)) if n_mut >= 5 else None

	# Stage 4: Consensus Ensemble Aggregation (threshold)
	estimators = [t_mad, t_elbow] + ([t_mut_p75] if t_mut_p75 is not None else [])
	dynamic_threshold = float(np.median(estimators))

	result = {
		'threshold': dynamic_threshold,
		't_mad': t_mad,
		't_elbow': t_elbow,
		't_mutual_p75': t_mut_p75 if t_mut_p75 is not None else None,
		'sigma_mad': sigma_mad,
	}

	if verbose:
		print(f"  └─ {result}")

	return result

def get_cluster_medoid_nearest_neighbor(
	embedding_model_id: str,
	X: np.ndarray,
	labels: np.ndarray,
	label_texts: List[str],
	max_merged_size: Optional[int] = None,
	threshold: Optional[float] = None,
	review_path: Optional[str] = None,
	verbose: bool = False,
) -> Tuple[Dict[int, Dict], Dict]:
	"""
	Pre-merge cluster proximity diagnostics computed directly on member centroids.

	If `threshold` is None (default), it is derived dynamically from the
	clusters via three intrinsic signals 
	(robust MAD fence, Kneedle upper-tail elbow, 
	and the 75th percentile of mutual 1-NN similarities).

	Returns
	-------
	info : {cid: {cluster_id, similarity, mutual, merge_eligible, medoid, members}}
		describing each cluster's nearest other cluster.
	summary : distribution quantiles, counts at similarity levels (overall, mutual,
		one-way, and merge-eligible mutual pairs), and resolved threshold.
	"""
	if verbose:
		print("\n" + "=" * 120)
		print("[CLUSTER medoid NEAREST NEIGHBOURS]\nPre-Merge 1-Nearest-Neighbor Centroid Cosine Similarity Diagnostics")

	ids = [int(c) for c in np.unique(labels)]
	n_clusters = len(ids)

	cluster_members: Dict[int, List[str]] = {}
	cluster_medoids: Dict[int, str] = {}
	cluster_medoid_sims: Dict[int, float] = {}
	sizes = np.zeros(n_clusters, dtype=np.int64)
	centroid_list = []

	for pos, c in enumerate(ids):
		m_idx = np.where(labels == c)[0]
		members_c = [label_texts[i] for i in m_idx]
		cluster_members[c] = members_c
		sizes[pos] = len(m_idx)

		emb_c = X[m_idx]

		# 1. Compute the synthetic centroid
		centroid = emb_c.mean(axis=0).astype(np.float32)
		unit_c = centroid / (np.linalg.norm(centroid) + 1e-12)
		centroid_list.append(centroid)

		# 2. Find the medoid: member with highest cosine similarity to the centroid
		sims_to_centroid = emb_c @ unit_c
		medoid_local = int(np.argmax(sims_to_centroid))
		cluster_medoids[c] = members_c[medoid_local]

		# 3. Compute its average similarity to all OTHER members (excluding self-similarity of 1.0)
		if len(m_idx) > 1:
			medoid_emb = emb_c[medoid_local]
			medoid_sims_to_others = emb_c @ medoid_emb
			# Exclude self-similarity (which equals 1.0)
			avg_medoid_sim = float((medoid_sims_to_others.sum() - 1.0) / (len(m_idx) - 1))
		else:
			avg_medoid_sim = 1.0
		
		cluster_medoid_sims[c] = avg_medoid_sim

	centroids = np.vstack(centroid_list) if n_clusters > 0 else np.empty((0, X.shape[1]), dtype=np.float32)
	nn_idx, nn_sim = _nearest_cluster_neighbors(centroids=centroids, chunk=4096)

	info: Dict[int, Dict] = {}
	for pos, c in enumerate(ids):
		npos = int(nn_idx[pos])
		n = ids[npos]
		sim = float(nn_sim[pos])
		is_mutual = bool(int(nn_idx[npos]) == pos)
		comb_size = int(sizes[pos] + sizes[npos])
		merge_ok = bool(is_mutual and (max_merged_size is None or comb_size <= max_merged_size))
		info[c] = {
			'cluster_id': int(n),
			'similarity': sim,
			'mutual': is_mutual,
			'combined_size': comb_size,
			'merge_eligible': merge_ok,
			'medoid': cluster_medoids[n],
			'medoid_similarity': cluster_medoid_sims[n],
			'members': cluster_members[n][:4],
		}

	sims = nn_sim.astype(float)
	mutual_mask = np.array([bool(info[c]['mutual']) for c in ids], dtype=bool)
	oneway_mask = ~mutual_mask
	eligible_mask = np.array([bool(info[c]['merge_eligible']) for c in ids], dtype=bool)

	dyn = _estimate_dynamic_neighbor_thresholds(sims, mutual_mask, verbose=verbose)
	is_dynamic_thresh = threshold is None
	active_threshold = float(dyn['threshold'] if is_dynamic_thresh else threshold)

	pairs = {}
	for pos, c in enumerate(ids):
		n = info[c]['cluster_id']
		sim = float(nn_sim[pos])
		if sim >= active_threshold:
			pairs[(min(c, n), max(c, n))] = sim

	levels = [0.98, 0.95, 0.92, 0.90, 0.88, 0.85, 0.80]
	summary = {
		'n_clusters': n_clusters,
		'threshold': round(active_threshold, 4),
		'threshold_mode': 'dynamic' if is_dynamic_thresh else 'manual',
		'max_merged_size': int(max_merged_size) if max_merged_size is not None else None,
		'dynamic_thresholds': dyn,
		'min_nearest_similarity': round(float(np.min(sims)), 4) if n_clusters else 0.0,
		'p25_nearest_similarity': round(float(np.percentile(sims, 25)), 4) if n_clusters else 0.0,
		'median_nearest_similarity': round(float(np.median(sims)), 4) if n_clusters else 0.0,
		'p75_nearest_similarity': round(float(np.percentile(sims, 75)), 4) if n_clusters else 0.0,
		'p90_nearest_similarity': round(float(np.percentile(sims, 90)), 4) if n_clusters else 0.0,
		'p95_nearest_similarity': round(float(np.percentile(sims, 95)), 4) if n_clusters else 0.0,
		'max_nearest_similarity': round(float(np.max(sims)), 4) if n_clusters else 0.0,
		'nearest_at_or_above': {f'{t:.2f}': int((sims >= t).sum()) for t in levels},
		'nearest_at_or_above_mutual': {f'{t:.2f}': int(((sims >= t) & mutual_mask).sum()) for t in levels},
		'nearest_at_or_above_oneway': {f'{t:.2f}': int(((sims >= t) & oneway_mask).sum()) for t in levels},
		'mergeable_pairs_at_or_above': {f'{t:.2f}': int(((sims >= t) & eligible_mask).sum()) // 2 for t in levels},
	}

	if review_path:
		def _side(c):
			return {
				'cluster_id': int(c),
				'size': len(cluster_members[c]),
				'medoid': cluster_medoids[c],
				'medoid_similarity': cluster_medoid_sims[c],
				'members': cluster_members[c]
			}

		review = []
		for (a, b), s in sorted(pairs.items(), key=lambda kv: -kv[1]):
			a_to_b = bool(info[a]['cluster_id'] == b)
			b_to_a = bool(info[b]['cluster_id'] == a)
			is_mutual = bool(a_to_b and b_to_a)
			comb_sz = int(len(cluster_members[a]) + len(cluster_members[b]))
			merge_ok = bool(is_mutual and (max_merged_size is None or comb_sz <= max_merged_size))

			pref_id_a = int(info[a]['cluster_id'])
			pref_sim_a = float(info[a]['similarity'])
			pref_id_b = int(info[b]['cluster_id'])
			pref_sim_b = float(info[b]['similarity'])

			record = {
				'similarity': float(s),
				'mutual': is_mutual,
				'a_to_b': a_to_b,
				'b_to_a': b_to_a,
				'a_to_b_sim': round(float(s), 6),
				'b_to_a_sim': round(float(s), 6),
				'a_1nn_target': pref_id_a,
				'a_1nn_sim': round(pref_sim_a, 6),
				'b_1nn_target': pref_id_b,
				'b_1nn_sim': round(pref_sim_b, 6),
			}

			if not a_to_b:
				record['a_prefers'] = {
					'cluster_id': pref_id_a,
					'medoid': cluster_medoids[pref_id_a],
					'similarity': pref_sim_a,
					'pair_similarity': round(float(s), 6),
					'margin_over_b': float(round(pref_sim_a - float(s), 6)),
				}

			if not b_to_a:
				record['b_prefers'] = {
					'cluster_id': pref_id_b,
					'medoid': cluster_medoids[pref_id_b],
					'similarity': pref_sim_b,
					'pair_similarity': round(float(s), 6),
					'margin_over_a': float(round(pref_sim_b - float(s), 6)),
				}

			record.update({
				'merge_eligible': merge_ok,
				'combined_size': comb_sz,
				'a': _side(a),
				'b': _side(b),
			})
			review.append(record)

		with open(review_path, 'w', encoding='utf-8') as f:
			pairs_results = {
				'embedding': embedding_model_id,
				'threshold': float(active_threshold),
				'threshold_mode': summary['threshold_mode'],
				'max_merged_size': summary['max_merged_size'],
				'dynamic_thresholds': dyn,
				'n_pairs': len(review),
				'n_merge_eligible_pairs': sum(1 for r in review if r['merge_eligible']),
				'pairs': review,
			}
			json.dump(pairs_results, f, indent=2, ensure_ascii=False, default=_json_default)

	if verbose:
		n_mutual_total = int(mutual_mask.sum())
		n_eligible_total = int(eligible_mask.sum()) // 2
		size_limit_str = f"<= max_merged_size={max_merged_size}" if max_merged_size is not None else "no size limit"
		size_header_str = f"Mergeable Pairs (<={max_merged_size})" if max_merged_size is not None else "Mergeable Pairs (all mutual)"
		print(
			f"Total Clusters: {n_clusters:,} | "
			f"Mutual 1-NN: {n_mutual_total:,}/{n_clusters:,} ({100.0 * n_mutual_total / max(n_clusters, 1):.1f}%) "
			f"[{n_mutual_total // 2:,} mutual pairs, {n_eligible_total:,} pairs ({size_limit_str})]"
		)
		if n_clusters > 1:
			print(
				f"Distribution: min={summary['min_nearest_similarity']:.3f} | "
				f"p25={summary['p25_nearest_similarity']:.3f} | "
				f"median={summary['median_nearest_similarity']:.3f} | "
				f"p75={summary['p75_nearest_similarity']:.3f} | "
				f"p90={summary['p90_nearest_similarity']:.3f} | "
				f"p95={summary['p95_nearest_similarity']:.3f} | "
				f"max={summary['max_nearest_similarity']:.3f}"
			)
			t_mut_str = f"{dyn['t_mutual_p75']:.4f}" if dyn['t_mutual_p75'] is not None else "N/A (<5 mutual)"
			print(
				f"Intrinsic Estimators: "
				f"MAD fence={dyn['t_mad']:.4f} (med+1.0*MAD, σ={dyn['sigma_mad']:.4f}) | "
				f"Kneedle elbow={dyn['t_elbow']:.4f} | "
				f"Mutual 1-NN p75={t_mut_str}"
			)
			print(f"Active Threshold: {active_threshold:.4f} ({summary['threshold_mode']})")
		print("-" * 120)
		print(
			f"  {'>= Sim':<8} {'All Clusters':>16} {'Mutual 1-NN':>18} {'One-Way 1-NN':>18} "
			f"{size_header_str:>28}  {'Intrinsic Landmark / Role'}"
		)
		print(f"  {'-'*8:<8} {'-'*16:>16} {'-'*18:>18} {'-'*18:>18} {'-'*28:>28}  {'-'*32}")

		raw_rows = [(t, None) for t in levels]
		if n_clusters > 1:
			raw_rows.extend([
				(summary['p95_nearest_similarity'], 'p95 (top 5% tail)'),
				(dyn['t_elbow'], 'kneedle elbow'),
				(summary['p90_nearest_similarity'], 'p90 (top 10% tail)'),
				(active_threshold, f"ACTIVE threshold ({summary['threshold_mode']})"),
				(dyn['t_mad'], 'median + 1.0*MAD'),
				(summary['p75_nearest_similarity'], 'p75 (upper quartile)'),
				(summary['median_nearest_similarity'], 'p50 (median)'),
			])
			if dyn['t_mutual_p75'] is not None:
				raw_rows.append((dyn['t_mutual_p75'], 'mutual 1-NN p75'))

		merged_rows = []
		for val, tag in sorted(raw_rows, key=lambda r: -r[0]):
			if val is None:
				continue
			val_r = round(float(val), 4)
			if merged_rows and abs(merged_rows[-1][0] - val_r) < 1e-6:
				if tag and tag not in merged_rows[-1][1]:
					merged_rows[-1][1].append(tag)
			else:
				merged_rows.append((val_r, [tag] if tag else []))

		for val_r, tags in merged_rows:
			n_all = int((sims >= val_r).sum())
			n_mut = int(((sims >= val_r) & mutual_mask).sum())
			n_one = int(((sims >= val_r) & oneway_mask).sum())
			n_mrg_pairs = int(((sims >= val_r) & eligible_mask).sum()) // 2
			pct_all = 100.0 * n_all / max(n_clusters, 1)
			pct_mut = 100.0 * n_mut / max(n_clusters, 1)
			pct_one = 100.0 * n_one / max(n_clusters, 1)
			tag_str = f"<- {', '.join(tags)}" if tags else ""
			print(
				f"  {val_r:<8.4f} {f'{n_all:,} ({pct_all:5.1f}%)':>16} "
				f"{f'{n_mut:,} ({pct_mut:5.1f}%)':>18} {f'{n_one:,} ({pct_one:5.1f}%)':>18} "
				f"{f'{n_mrg_pairs:,} pairs':>28}  {tag_str}"
			)

		print("-" * 120)

		if pairs:
			n_cand_clusters = int((sims >= active_threshold).sum())
			n_mut_pairs = sum(1 for (a, b) in pairs if info[a]['cluster_id'] == b and info[b]['cluster_id'] == a)

			n_mrg_pairs = sum(
				1 for (a, b) in pairs
				if info[a]['cluster_id'] == b
				and info[b]['cluster_id'] == a
				and (max_merged_size is None or len(cluster_members[a]) + len(cluster_members[b]) <= max_merged_size)
			)

			n_size_blocked = n_mut_pairs - n_mrg_pairs
			n_asym_pairs = len(pairs) - n_mut_pairs
			size_note = f" (all {n_mut_pairs:,} mutual pairs mergeable; no size limit)" if max_merged_size is None else f" ({n_size_blocked:,} mutual pairs blocked by size > {max_merged_size})"
			
			print(f"  Candidate Pairs at Active Threshold (similarity >= {active_threshold:.4f} [{summary['threshold_mode']}]):")
			print(f"    • Unique pairs extracted {len(pairs):,} ({n_mut_pairs:,} mutual 1-NN, {n_asym_pairs:,} one-way 1-NN)")
			print(f"    • Step 4b merge-eligible {n_mrg_pairs:,} mutual pairs{size_note}")
			print(f"    • Individual clusters    {n_cand_clusters:,} ({100.0 * n_cand_clusters / max(n_clusters, 1):.1f}% of total clusters)")

			top_k = min(5, len(pairs))
			sorted_pairs = sorted(pairs.items(), key=lambda kv: -kv[1])[:top_k]
			print(f"\n  Top {top_k} Closest Neighbor Pairs:")
			for rank, ((a, b), s) in enumerate(sorted_pairs, start=1):
				is_mut = info[a]['cluster_id'] == b and info[b]['cluster_id'] == a
				comb_sz = len(cluster_members[a]) + len(cluster_members[b])

				if is_mut and (max_merged_size is None or comb_sz <= max_merged_size):
					limit_desc = f"<={max_merged_size}" if max_merged_size is not None else "no limit"
					status_tag = f"mutual (A<->B, a_to_b_sim={s:.4f}, b_to_a_sim={s:.4f}), merge-eligible (combined={comb_sz}, {limit_desc})"
				elif is_mut:
					status_tag = f"mutual (A<->B, a_to_b_sim={s:.4f}, b_to_a_sim={s:.4f}), size-blocked (combined={comb_sz}>{max_merged_size})"
				elif info[a]['cluster_id'] == b:
					pref_b = int(info[b]['cluster_id'])
					pref_sim_b = float(info[b]['similarity'])
					margin_b = pref_sim_b - s
					status_tag = (
						f"one-way (A->B: a_to_b_sim={s:.4f}; "
						f"B prefers C{pref_b} '{cluster_medoids[pref_b]}': b_1nn_sim={pref_sim_b:.4f} vs b_to_a_sim={s:.4f}, margin=+{margin_b:.4f})"
					)
				elif info[b]['cluster_id'] == a:
					pref_a = int(info[a]['cluster_id'])
					pref_sim_a = float(info[a]['similarity'])
					margin_a = pref_sim_a - s
					status_tag = (
						f"one-way (B->A: b_to_a_sim={s:.4f}; "
						f"A prefers C{pref_a} '{cluster_medoids[pref_a]}': a_1nn_sim={pref_sim_a:.4f} vs a_to_b_sim={s:.4f}, margin=+{margin_a:.4f})"
					)
				else:
					pref_a = int(info[a]['cluster_id'])
					pref_b = int(info[b]['cluster_id'])
					status_tag = f"neither (a_to_b_sim={s:.4f}, A prefers C{pref_a}, B prefers C{pref_b})"
				
				print(f"    {rank}. sim={s:.4f} {status_tag}")
				print(f"       Cluster {a:5d} ({len(cluster_members[a]):3d} labels, medoid: {repr(cluster_medoids[a]):<35} sim={cluster_medoid_sims[a]:.4f}) {cluster_members[a][:7]}")
				print(f"       Cluster {b:5d} ({len(cluster_members[b]):3d} labels, medoid: {repr(cluster_medoids[b]):<35} sim={cluster_medoid_sims[b]:.4f}) {cluster_members[b][:7]}")
				print()

		if review_path:
			print(f"\n[SAVED] {review_path}")
		print("=" * 120 + "\n")

	return summary

def merge_cluster_medoid_nearest_neighbor(
	X: np.ndarray,
	labels: np.ndarray,
	label_texts: List[str],
	threshold: Optional[float] = None,
	max_merged_size: Optional[int] = None,
	max_rounds: int = 10,
	report_path: Optional[str] = None,
	verbose: bool = False,
) -> np.ndarray:

	"""
	Second, conservative pass over the clusters produced by the tree cut.

	Why: the tree is cut into a fixed number of clusters (about one per five
	labels), so a concept with 11 labels ('reconnaissance aircraft', 'recon
	plane', ...) can be split along its cheapest line and end up as two
	clusters with two different names. Two clusters are merged only when

		* they are mutual nearest neighbours (each is the other's closest cluster),
		* their centroid cosine similarity is >= threshold, and
		* (if max_merged_size is given) the merged cluster would hold at most max_merged_size labels.

	If `threshold` is None (default), it is derived dynamically from the
	clusters via _estimate_dynamic_neighbor_thresholds().

	Merged centroids are recomputed (size-weighted) and the process repeats for
	up to max_rounds rounds. Because each round compares the RECOMPUTED centroid,
	chains (A~B, B~C, A far from C) cannot form: after A+B merge, the merged
	centroid must itself be close to C.

	Returns new labels (contiguous, same row order).
	"""
	if verbose:
		print("=" * 120)
		print(f"[MERGE CLUSTERS (medoid similarity)]\nConservative Multi-Round 1-NN Mutual Pair Merging Diagnostics")

	ids = np.unique(labels)
	cluster_ids = [int(c) for c in ids]
	members = [np.where(labels == c)[0] for c in ids]
	initial_sizes = np.array([len(m) for m in members])
	sums = np.vstack([X[m].sum(axis=0) for m in members]).astype(np.float32)
	sizes = np.array([len(m) for m in members])
	n_before = len(members)
	merges = []
	round_progression = []
	termination_reason = "max_rounds_reached"

	is_dynamic_thresh = threshold is None
	dyn = None
	nn_idx_init, nn_sim_init = None, None
	if is_dynamic_thresh:
		if len(members) < 2:
			dyn = _estimate_dynamic_neighbor_thresholds(
				sims=np.array([], dtype=float),
				mutual_mask=np.array([], dtype=bool),
				verbose=verbose,
			)
			threshold = float(dyn['threshold'])
		else:
			nn_idx_init, nn_sim_init = _nearest_cluster_neighbors(centroids=sums, chunk=4096)
			sims = nn_sim_init.astype(float)
			mutual_mask = np.array([int(nn_idx_init[int(nn_idx_init[i])]) == i for i in range(len(members))], dtype=bool)
			dyn = _estimate_dynamic_neighbor_thresholds(
				sims=sims,
				mutual_mask=mutual_mask,
				verbose=verbose,
			)
			threshold = float(dyn['threshold'])
	else:
		threshold = float(threshold)

	def _get_medoid_info(m_indices: np.ndarray, sum_vec: np.ndarray) -> Tuple[str, float]:
		if len(m_indices) == 0:
			return "", 0.0
		emb = X[m_indices]
		norm = np.linalg.norm(sum_vec)
		unit = sum_vec / (norm + 1e-12)
		sims = emb @ unit
		local_idx = int(np.argmax(sims))
		medoid_text = label_texts[m_indices[local_idx]]
		if len(m_indices) > 1:
			med_emb = emb[local_idx]
			med_sims = emb @ med_emb
			avg_sim = float((med_sims.sum() - 1.0) / (len(m_indices) - 1))
		else:
			avg_sim = 1.0
		return medoid_text, round(avg_sim, 4)

	for rnd in range(1, max_rounds + 1):
		if len(members) < 2:
			termination_reason = "insufficient_clusters"
			break

		if rnd == 1 and nn_idx_init is not None:
			nn_idx, nn_sim = nn_idx_init, nn_sim_init
		else:
			nn_idx, nn_sim = _nearest_cluster_neighbors(centroids=sums, chunk=4096)
		drop = set()
		round_merges = 0
		round_sims = []
		clusters_in_round = len(members)

		for i in range(len(members)):
			j = int(nn_idx[i])
			
			if not (i < j and int(nn_idx[j]) == i):
				continue # mutual pairs only: each cluster is in at most one pair
			
			if nn_sim[i] < threshold:
				continue
			if max_merged_size is not None and sizes[i] + sizes[j] > max_merged_size:
				continue

			sim_val = float(nn_sim[i])
			round_sims.append(sim_val)
			round_merges += 1

			# Compute medoids for cluster A, cluster B, and the merged cluster
			merged_indices = np.concatenate([members[i], members[j]])
			merged_sum = sums[i] + sums[j]
			med_a, med_a_sim = _get_medoid_info(members[i], sums[i])
			med_b, med_b_sim = _get_medoid_info(members[j], sums[j])
			med_merged, med_merged_sim = _get_medoid_info(merged_indices, merged_sum)

			members_a_texts = [label_texts[k] for k in members[i]]
			members_b_texts = [label_texts[k] for k in members[j]]

			merge = {
				'merge_id': len(merges) + 1,
				'round': rnd,
				'similarity': round(sim_val, 6),
				'cluster_a': {
					'id': cluster_ids[i],
					'size': int(sizes[i]),
					'medoid': med_a,
					'medoid_similarity': med_a_sim,
					'members': members_a_texts,
				},
				'cluster_b': {
					'id': cluster_ids[j],
					'size': int(sizes[j]),
					'medoid': med_b,
					'medoid_similarity': med_b_sim,
					'members': members_b_texts,
				},
				'merged': {
					'size': int(sizes[i] + sizes[j]),
					'medoid': med_merged,
					'medoid_similarity': med_merged_sim,
					'members': members_a_texts + members_b_texts,
				},
			}

			merges.append(merge)
			
			members[i] = merged_indices
			sums[i] = merged_sum
			sizes[i] += sizes[j]
			# cluster_ids[i] remains the target cluster id
			drop.add(j)
		
		if not drop:
			termination_reason = "converged_no_more_pairs"
			break

		round_progression.append({
			'round': rnd,
			'clusters_in': clusters_in_round,
			'merges': round_merges,
			'clusters_out': clusters_in_round - round_merges,
			'min_similarity': round(float(min(round_sims)), 6) if round_sims else None,
			'median_similarity': round(float(np.median(round_sims)), 6) if round_sims else None,
			'max_similarity': round(float(max(round_sims)), 6) if round_sims else None,
		})
		
		keep = [k for k in range(len(members)) if k not in drop]
		members = [members[k] for k in keep]
		cluster_ids = [cluster_ids[k] for k in keep]
		sums = sums[keep]
		sizes = sizes[keep]

	new_labels = np.empty_like(labels)
	for new_id, m in enumerate(members):
		new_labels[m] = new_id

	rounds_completed = len(round_progression)
	final_sizes = np.array([len(m) for m in members])
	all_sims = [m['similarity'] for m in merges]

	if all_sims:
		merge_sim_stats = {
			'count': len(all_sims),
			'min': round(float(np.min(all_sims)), 4),
			'p25': round(float(np.percentile(all_sims, 25)), 4),
			'median': round(float(np.median(all_sims)), 4),
			'mean': round(float(np.mean(all_sims)), 4),
			'p75': round(float(np.percentile(all_sims, 75)), 4),
			'p90': round(float(np.percentile(all_sims, 90)), 4),
			'max': round(float(np.max(all_sims)), 4),
		}
	else:
		merge_sim_stats = {}

	size_stats = {
		'before': {
			'min': int(np.min(initial_sizes)) if len(initial_sizes) > 0 else 0,
			'median': float(np.median(initial_sizes)) if len(initial_sizes) > 0 else 0.0,
			'mean': round(float(np.mean(initial_sizes)), 2) if len(initial_sizes) > 0 else 0.0,
			'p75': float(np.percentile(initial_sizes, 75)) if len(initial_sizes) > 0 else 0.0,
			'p90': float(np.percentile(initial_sizes, 90)) if len(initial_sizes) > 0 else 0.0,
			'max': int(np.max(initial_sizes)) if len(initial_sizes) > 0 else 0,
		},
		'after': {
			'min': int(np.min(final_sizes)) if len(final_sizes) > 0 else 0,
			'median': float(np.median(final_sizes)) if len(final_sizes) > 0 else 0.0,
			'mean': round(float(np.mean(final_sizes)), 2) if len(final_sizes) > 0 else 0.0,
			'p75': float(np.percentile(final_sizes, 75)) if len(final_sizes) > 0 else 0.0,
			'p90': float(np.percentile(final_sizes, 90)) if len(final_sizes) > 0 else 0.0,
			'max': int(np.max(final_sizes)) if len(final_sizes) > 0 else 0,
		}
	}

	if verbose:
		size_limit_str = f"max_size={max_merged_size}" if max_merged_size is not None else "no size limit"
		reduction_count = n_before - len(members)
		reduction_pct = (1.0 - len(members) / max(1, n_before)) * 100.0

		mode_str = f" ({'dynamic' if is_dynamic_thresh else 'manual'})"
		print(f"Policy: threshold >= {threshold:.5f}{mode_str} | Size Limit: {size_limit_str} | Max Rounds: {max_rounds}")
		print(
			f"Reduction: {n_before:,} -> {len(members):,} clusters "
			f"(-{reduction_count:,} clusters, -{reduction_pct:.2f}%) "
			f"across {rounds_completed} round(s) (status: {termination_reason})"
		)
		print("-" * 120)

		if round_progression:
			print("Round-by-Round Progression:")
			print(
				f"  {'Round':<9} {'Clusters In':>13} {'Merges Done':>13} {'Clusters Out':>14} "
				f"{'Sim Min':>12} {'Sim Med':>12} {'Sim Max':>12}"
			)
			print(
				f"  {'-'*9} {'-'*13} {'-'*13} {'-'*14} {'-'*12} {'-'*12} {'-'*12}"
			)
			for rp in round_progression:
				sim_min_s = f"{rp['min_similarity']:.4f}" if rp['min_similarity'] is not None else "-"
				sim_med_s = f"{rp['median_similarity']:.4f}" if rp['median_similarity'] is not None else "-"
				sim_max_s = f"{rp['max_similarity']:.4f}" if rp['max_similarity'] is not None else "-"
				print(
					f"  Round {rp['round']:<3} {rp['clusters_in']:>13,} {rp['merges']:>13,} {rp['clusters_out']:>14,} "
					f"{sim_min_s:>12} {sim_med_s:>12} {sim_max_s:>12}"
				)
			print("-" * 120)

		print("Cluster Size Distributions:")
		print(
			f"  Before Merge: min={size_stats['before']['min']} | median={size_stats['before']['median']:.1f} | "
			f"mean={size_stats['before']['mean']:.2f} | p75={size_stats['before']['p75']:.1f} | "
			f"p90={size_stats['before']['p90']:.1f} | max={size_stats['before']['max']}"
		)
		print(
			f"  After Merge : min={size_stats['after']['min']} | median={size_stats['after']['median']:.1f} | "
			f"mean={size_stats['after']['mean']:.2f} | p75={size_stats['after']['p75']:.1f} | "
			f"p90={size_stats['after']['p90']:.1f} | max={size_stats['after']['max']}"
		)

		if merge_sim_stats:
			print(
				f"\nMerge Similarity Percentiles (N={merge_sim_stats['count']:,}):\n"
				f"  min={merge_sim_stats['min']:.4f} "
				f"p25={merge_sim_stats['p25']:.4f} "
				f"median={merge_sim_stats['median']:.4f} "
				f"mean={merge_sim_stats['mean']:.4f} "
				f"p75={merge_sim_stats['p75']:.4f} "
				f"p90={merge_sim_stats['p90']:.4f} "
				f"max={merge_sim_stats['max']:.4f}"
			)

		if merges:
			topk = min(5, len(merges))
			topk_confident_merges = sorted(merges, key=lambda m: m['similarity'], reverse=True)[:topk]
			topk_borderline_merges = sorted(merges, key=lambda m: m['similarity'], reverse=False)[:topk]
			
			print(f"\nTop-{topk} Closest Merges (Highest Similarity / Highest Confidence):")
			for rank, m in enumerate(topk_confident_merges, 1):
				comb_sz = m['merged']['size']
				ca, cb = m['cluster_a'], m['cluster_b']
				print(
					f"  {rank}. sim={m['similarity']:.4f} (Rnd {m['round']}) | Combined size: {comb_sz} ({ca['size']} + {cb['size']})\n"
					f"     Cluster {ca['id']:5d} medoid: {ca['medoid']:<35} {ca['members'][:3]}\n"
					f"     Cluster {cb['id']:5d} medoid: {cb['medoid']:<35} {cb['members'][:3]}\n"
					f"     -> Merged medoid: {m['merged']['medoid']}\n"
				)

			print(f"\nTop-{topk} Borderline Merges (Near Cutoff Threshold):")
			for rank, m in enumerate(topk_borderline_merges, 1):
				comb_sz = m['merged']['size']
				ca, cb = m['cluster_a'], m['cluster_b']
				print(
					f"  {rank}. sim={m['similarity']:.4f} (Rnd {m['round']}) | Combined size: {comb_sz} ({ca['size']} + {cb['size']})\n"
					f"     Cluster {ca['id']:5d} medoid: {ca['medoid']:<35} {ca['members'][:3]}\n"
					f"     Cluster {cb['id']:5d} medoid: {cb['medoid']:<35} {cb['members'][:3]}\n"
					f"     -> Merged medoid: {m['merged']['medoid']}\n"
				)

			print(f"  (lowest-similarity merges shown; borderline merges to review) cutoff threshold: {threshold:.6f}")

		if report_path:
			print(f"\n[SAVED] {report_path}")
		print("=" * 120 + "\n")

	if report_path:
		with open(report_path, 'w', encoding='utf-8') as f:
			new_result = {
				'meta': {
					'threshold': threshold,
					'threshold_mode': 'dynamic' if is_dynamic_thresh else 'manual',
					'dynamic_thresholds': dyn,
					'max_merged_size': max_merged_size,
					'max_rounds': max_rounds,
					'rounds_completed': rounds_completed,
					'termination_reason': termination_reason,
					'clusters_before': n_before,
					'clusters_after': len(members),
					'total_merges': len(merges),
					'reduction_pct': round((1.0 - len(members) / max(1, n_before)) * 100, 2),
					'round_progression': round_progression,
					'cluster_size_stats': size_stats,
					'merge_similarity_stats': merge_sim_stats,
				},
				'threshold': threshold,
				'threshold_mode': 'dynamic' if is_dynamic_thresh else 'manual',
				'dynamic_thresholds': dyn,
				'max_merged_size': max_merged_size,
				'clusters_before': n_before,
				'clusters_after': len(members),
				'rounds': rounds_completed,
				'merges': merges,
			}

			json.dump(new_result, f, indent=2, ensure_ascii=False, default=_json_default)
	
	return new_labels

def _build_canonical_embedding_lookup(
	cluster_canonicals: Dict[int, Dict],
	label_texts: List[str],
	X: np.ndarray,
	model,
	batch_size: int = 128,
	encode_prompt: Optional[str] = None,
	verbose: bool = False,
) -> Dict[str, np.ndarray]:
	"""
	Build a unit-normalized embedding lookup dictionary for all canonical labels
	(both internal 'canonical' and display 'canonical_harmonized').
	Real canonicals present in `label_texts` slice their vector directly from `X`;
	virtual or harmonized canonicals absent from `label_texts` are batch-encoded once.
	"""
	label_to_idx = {lbl: idx for idx, lbl in enumerate(label_texts)}
	needed: set = set()
	for meta in cluster_canonicals.values():
		c_int = meta.get("canonical")
		c_har = meta.get("canonical_harmonized", c_int)
		if c_int:
			needed.add(c_int)
		if c_har:
			needed.add(c_har)

	unique_canonicals = sorted(needed)
	canonical_emb_map: Dict[str, np.ndarray] = {}
	missing_texts: List[str] = []

	for c_str in unique_canonicals:
		idx = label_to_idx.get(c_str)
		if idx is not None:
			vec = np.asarray(X[idx], dtype=np.float32)
			canonical_emb_map[c_str] = vec / (np.linalg.norm(vec) + 1e-12)
		else:
			missing_texts.append(c_str)

	if missing_texts:
		encoded = _encode_(model, missing_texts, batch_size, encode_prompt)
		for c_str, vec in zip(missing_texts, encoded):
			v = np.asarray(vec, dtype=np.float32)
			canonical_emb_map[c_str] = v / (np.linalg.norm(v) + 1e-12)

	if verbose:
		n_in_x = len(unique_canonicals) - len(missing_texts)
		print(
			f"\n[CANONICAL EMBEDDING LOOKUP] {len(cluster_canonicals):,} clusters -> "
			f"{len(unique_canonicals):,} unique canonical strings "
			f"({n_in_x:,} indexed in X, {len(missing_texts):,} virtual/harmonized encoded on-the-fly)"
		)

	return canonical_emb_map

def _nearest_canonical_neighbors(
	canon_embs: np.ndarray,
	unit_centroids: np.ndarray,
	chunk: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""
	For every cluster row (0..n_clusters-1): find the index of the most similar OTHER
	cluster in canonical embedding space, breaking exact canonical ties (e.g. identical
	canonical strings with similarity=1.0) via member-centroid cosine similarity.

	Geometric Workflow:
	-------------------
	For any pair of clusters (Cluster A and Cluster B):

	1. Canonical Label Similarity (Primary Metric):
	   Canonical A: e(canonical_A) ───> Normalize ───> Ĉ_A
	                                                    │
	                                    cosine similarity = Ĉ_A • Ĉ_B
	                                                    │
	   Canonical B: e(canonical_B) ───> Normalize ───> Ĉ_B

	2. Member-Centroid Cosine Similarity (Semantic Guard & Tie-Breaker):
	   Cluster A: [a₁, a₂, ..., aₘ] ───> Average & Normalize ───> Unit Centroid Û_A
	                                                                  │
	                                                  cosine similarity = Û_A • Û_B
	                                                                  │
	   Cluster B: [b₁, b₂, ..., bₙ] ───> Average & Normalize ───> Unit Centroid Û_B

	Returns
	-------
	nearest_cluster_indices   : (n,) int64 index of nearest neighbor cluster
	nearest_canonical_sims    : (n,) float32 pure canonical-to-canonical cosine similarity
	nearest_centroid_sims     : (n,) float32 member-centroid cosine similarity for that pair
	"""
	canonical_embs_norm = np.asarray(canon_embs, dtype=np.float32)
	canonical_embs_norm = canonical_embs_norm / (np.linalg.norm(canonical_embs_norm, axis=1, keepdims=True) + 1e-12)

	unit_centroids_norm = np.asarray(unit_centroids, dtype=np.float32)
	unit_centroids_norm = unit_centroids_norm / (np.linalg.norm(unit_centroids_norm, axis=1, keepdims=True) + 1e-12)

	n_clusters = canonical_embs_norm.shape[0]
	nearest_cluster_indices = np.zeros(n_clusters, dtype=np.int64)
	nearest_canonical_sims = np.full(n_clusters, -1.0, dtype=np.float32)
	nearest_centroid_sims = np.full(n_clusters, -1.0, dtype=np.float32)

	if n_clusters < 2:
		return nearest_cluster_indices, nearest_canonical_sims, nearest_centroid_sims

	for chunk_start in range(0, n_clusters, chunk):
		chunk_end = min(chunk_start + chunk, n_clusters)
		canonical_chunk = canonical_embs_norm[chunk_start:chunk_end]
		centroid_chunk = unit_centroids_norm[chunk_start:chunk_end]

		# 1. Pairwise canonical-to-canonical cosine similarity:
		#    sim_canonical_matrix[i, j] = Ĉ_i • Ĉ_j
		sim_canonical_matrix = canonical_chunk @ canonical_embs_norm.T

		# 2. Pairwise member-centroid cosine similarity:
		#    sim_centroid_matrix[i, j] = Û_i • Û_j  (average of all member embeddings)
		sim_centroid_matrix = centroid_chunk @ unit_centroids_norm.T

		# 3. Combined ranking score: canonical similarity dominates,
		#    with a 1e-6 centroid tie-breaker to resolve identical canonical strings (sim=1.0)
		ranking_scores = sim_canonical_matrix + 1e-6 * sim_centroid_matrix

		chunk_rows = np.arange(chunk_end - chunk_start)
		global_diagonal_cols = chunk_rows + chunk_start
		ranking_scores[chunk_rows, global_diagonal_cols] = -np.inf  # exclude self-comparison

		best_neighbor_indices = ranking_scores.argmax(axis=1)

		nearest_cluster_indices[chunk_start:chunk_end] = best_neighbor_indices
		nearest_canonical_sims[chunk_start:chunk_end] = np.clip(
			sim_canonical_matrix[chunk_rows, best_neighbor_indices], -1.0, 1.0
		)
		nearest_centroid_sims[chunk_start:chunk_end] = np.clip(
			sim_centroid_matrix[chunk_rows, best_neighbor_indices], -1.0, 1.0
		)

	return nearest_cluster_indices, nearest_canonical_sims, nearest_centroid_sims

def dry_run_cluster_canonical_nearest_neighbor(
	embedding_model_id: str,
	X: np.ndarray,
	labels: np.ndarray,
	label_texts: List[str],
	cluster_canonicals: Dict[int, Dict],
	canonical_emb_map: Dict[str, np.ndarray],
	min_centroid_similarity: float,
	max_merged_size: Optional[int] = None,
	threshold: Optional[float] = None,
	review_path: Optional[str] = None,
	verbose: bool = False,
) -> Dict[str, Any]:
	"""
	Post-canonical cluster proximity diagnostics computed directly on per-cluster
	canonical label embeddings (after `assign_canonical_labels()` and before
	`merge_cluster_canonical_nearest_neighbor()`).

	If `threshold` is None (default), it is derived dynamically from the
	non-identical canonical 1-NN similarity distribution via three intrinsic
	signals (MAD fence, Kneedle elbow, and Mutual 1-NN p75).
	"""

	if verbose:
		print("\n" + "=" * 120)
		print("[DRY-RUN DIAGNOSTIC] cluster canonicals NNs\nPre-Merge 1-Nearest-Neighbor Canonical Label Cosine Similarity Diagnostics")

	ids = [int(c) for c in np.unique(labels)]
	n_clusters = len(ids)

	cluster_members: Dict[int, List[str]] = {}
	cluster_medoids: Dict[int, str] = {}
	cluster_medoid_sims: Dict[int, float] = {}
	cluster_canon_strs: Dict[int, str] = {}
	cluster_is_virtual: Dict[int, bool] = {}
	cluster_canon_cent_sims: Dict[int, float] = {}
	cluster_canon_mem_sims: Dict[int, float] = {}

	sizes = np.zeros(n_clusters, dtype=np.int64)
	unit_centroid_list = []
	canon_emb_list = []

	for pos, c in enumerate(ids):
		m_idx = np.where(labels == c)[0]
		members_c = [label_texts[i] for i in m_idx]
		cluster_members[c] = members_c
		sizes[pos] = len(m_idx)

		emb_c = X[m_idx]

		# 1. Compute the synthetic centroid
		centroid = emb_c.mean(axis=0).astype(np.float32)
		unit_c = centroid / (np.linalg.norm(centroid) + 1e-12)
		unit_centroid_list.append(unit_c)

		# 2. Find the medoid: member with highest cosine similarity to the centroid
		sims_to_centroid = emb_c @ unit_c
		medoid_local = int(np.argmax(sims_to_centroid))
		cluster_medoids[c] = members_c[medoid_local]

		# 3. Compute its average similarity to all OTHER members (excluding self-similarity of 1.0)
		if len(m_idx) > 1:
			medoid_emb = emb_c[medoid_local]
			medoid_sims_to_others = emb_c @ medoid_emb
			avg_medoid_sim = float((medoid_sims_to_others.sum() - 1.0) / (len(m_idx) - 1))
		else:
			avg_medoid_sim = 1.0

		cluster_medoid_sims[c] = avg_medoid_sim

		meta = cluster_canonicals.get(c, {})
		canon_str = meta.get("canonical_harmonized") or meta.get("canonical") or cluster_medoids[c]
		is_virt = bool(meta.get("virtual", False))
		cluster_canon_strs[c] = canon_str
		cluster_is_virtual[c] = is_virt

		c_emb = canonical_emb_map[canon_str]
		canon_emb_list.append(c_emb)
		cluster_canon_cent_sims[c] = round(float(c_emb @ unit_c), 4)
		cluster_canon_mem_sims[c] = round(float((emb_c @ c_emb).mean()), 4)

	unit_centroids = np.vstack(unit_centroid_list) if n_clusters > 0 else np.empty((0, X.shape[1]), dtype=np.float32)
	canon_embs = np.vstack(canon_emb_list) if n_clusters > 0 else np.empty((0, X.shape[1]), dtype=np.float32)

	nn_idx, nn_canon_sim, nn_centroid_sim = _nearest_canonical_neighbors(
		canon_embs=canon_embs,
		unit_centroids=unit_centroids,
		chunk=4096,
	)

	if max_merged_size is not None:
		active_max_size = int(max_merged_size)
		max_size_mode = "manual"
	else:
		p90_sz = float(np.percentile(sizes, 90)) if len(sizes) > 0 else 20.0
		active_max_size = int(max(60, round(3.0 * p90_sz)))
		max_size_mode = "adaptive"

	info: Dict[int, Dict] = {}
	for pos, c in enumerate(ids):
		npos = int(nn_idx[pos])
		n = ids[npos]
		c_sim = float(nn_canon_sim[pos])
		cent_sim = float(nn_centroid_sim[pos])
		is_mutual = bool(int(nn_idx[npos]) == pos)
		comb_size = int(sizes[pos] + sizes[npos])
		size_ok = bool(comb_size <= active_max_size)
		centroid_ok = bool(cent_sim >= min_centroid_similarity)
		merge_ok = bool(is_mutual and size_ok and centroid_ok)
		info[c] = {
			'cluster_id': int(n),
			'canonical_similarity': c_sim,
			'centroid_similarity': cent_sim,
			'same_canonical_string': bool(cluster_canon_strs[c].lower() == cluster_canon_strs[n].lower()),
			'mutual': is_mutual,
			'combined_size': comb_size,
			'centroid_guard_passed': centroid_ok,
			'merge_eligible': merge_ok,
			'canonical': cluster_canon_strs[n],
			'is_virtual': cluster_is_virtual[n],
			'medoid': cluster_medoids[n],
			'medoid_similarity': cluster_medoid_sims[n],
			'members': cluster_members[n][:4],
		}

	sims = nn_canon_sim.astype(float)
	cent_sims = nn_centroid_sim.astype(float)
	mutual_mask = np.array([bool(info[c]['mutual']) for c in ids], dtype=bool)
	oneway_mask = ~mutual_mask
	eligible_mask = np.array([bool(info[c]['merge_eligible']) for c in ids], dtype=bool)

	dyn = _estimate_dynamic_neighbor_thresholds(sims, mutual_mask, verbose=verbose)

	is_dynamic_thresh = threshold is None
	active_threshold = float(dyn['threshold'] if is_dynamic_thresh else threshold)

	pairs: Dict[Tuple[int, int], Tuple[float, float]] = {}
	for pos, c in enumerate(ids):
		n = info[c]['cluster_id']
		c_sim = float(nn_canon_sim[pos])
		cent_sim = float(nn_centroid_sim[pos])
		if c_sim >= active_threshold:
			pairs[(min(c, n), max(c, n))] = (c_sim, cent_sim)

	levels = [0.98, 0.95, 0.92, 0.90, 0.88, 0.85, 0.80]
	n_unique_canon_before = len({s.lower() for s in cluster_canon_strs.values()})
	summary = {
		'n_clusters': n_clusters,
		'n_unique_canonicals': n_unique_canon_before,
		'threshold': round(active_threshold, 4),
		'threshold_mode': 'dynamic' if is_dynamic_thresh else 'manual',
		'min_centroid_similarity': round(float(min_centroid_similarity), 4),
		'max_merged_size': active_max_size,
		'max_merged_size_mode': max_size_mode,
		'dynamic_thresholds': dyn,
		'min_nearest_similarity': round(float(np.min(sims)), 4) if n_clusters else 0.0,
		'p25_nearest_similarity': round(float(np.percentile(sims, 25)), 4) if n_clusters else 0.0,
		'median_nearest_similarity': round(float(np.median(sims)), 4) if n_clusters else 0.0,
		'p75_nearest_similarity': round(float(np.percentile(sims, 75)), 4) if n_clusters else 0.0,
		'p90_nearest_similarity': round(float(np.percentile(sims, 90)), 4) if n_clusters else 0.0,
		'p95_nearest_similarity': round(float(np.percentile(sims, 95)), 4) if n_clusters else 0.0,
		'max_nearest_similarity': round(float(np.max(sims)), 4) if n_clusters else 0.0,
		'nearest_at_or_above': {f'{t:.2f}': int((sims >= t).sum()) for t in levels},
		'nearest_at_or_above_mutual': {f'{t:.2f}': int(((sims >= t) & mutual_mask).sum()) for t in levels},
		'nearest_at_or_above_oneway': {f'{t:.2f}': int(((sims >= t) & oneway_mask).sum()) for t in levels},
		'mergeable_pairs_at_or_above': {f'{t:.2f}': int(((sims >= t) & eligible_mask).sum()) // 2 for t in levels},
	}

	if review_path:
		def _side(c: int):
			return {
				'cluster_id': int(c),
				'size': len(cluster_members[c]),
				'canonical': cluster_canon_strs[c],
				'is_virtual': cluster_is_virtual[c],
				'canonical_to_centroid_similarity': cluster_canon_cent_sims[c],
				'canonical_to_members_similarity': cluster_canon_mem_sims[c],
				'medoid': cluster_medoids[c],
				'medoid_similarity': cluster_medoid_sims[c],
				'members': cluster_members[c],
			}

		review = []
		for (a, b), (c_sim, cent_sim) in sorted(pairs.items(), key=lambda kv: (-kv[1][0], -kv[1][1])):
			a_to_b = bool(info[a]['cluster_id'] == b)
			b_to_a = bool(info[b]['cluster_id'] == a)
			is_mutual = bool(a_to_b and b_to_a)
			comb_sz = int(len(cluster_members[a]) + len(cluster_members[b]))
			size_ok = bool(comb_sz <= active_max_size)
			centroid_ok = bool(cent_sim >= min_centroid_similarity)
			merge_ok = bool(is_mutual and size_ok and centroid_ok)
			same_canon = bool(cluster_canon_strs[a].lower() == cluster_canon_strs[b].lower())

			pref_id_a = int(info[a]['cluster_id'])
			pref_sim_a = float(info[a]['canonical_similarity'])
			pref_id_b = int(info[b]['cluster_id'])
			pref_sim_b = float(info[b]['canonical_similarity'])

			record = {
				'canonical_similarity': round(float(c_sim), 6),
				'centroid_similarity': round(float(cent_sim), 6),
				'same_canonical_string': same_canon,
				'mutual': is_mutual,
				'a_to_b': a_to_b,
				'b_to_a': b_to_a,
				'a_to_b_sim': round(float(c_sim), 6),
				'b_to_a_sim': round(float(c_sim), 6),
				'a_1nn_target': pref_id_a,
				'a_1nn_sim': round(pref_sim_a, 6),
				'b_1nn_target': pref_id_b,
				'b_1nn_sim': round(pref_sim_b, 6),
			}

			if not a_to_b:
				record['a_prefers'] = {
					'cluster_id': pref_id_a,
					'canonical': cluster_canon_strs[pref_id_a],
					'is_virtual': cluster_is_virtual[pref_id_a],
					'medoid': cluster_medoids[pref_id_a],
					'canonical_similarity': round(pref_sim_a, 6),
					'centroid_similarity': round(float(info[a]['centroid_similarity']), 6),
					'pair_canonical_similarity': round(float(c_sim), 6),
					'margin_over_b': float(round(pref_sim_a - float(c_sim), 6)),
				}

			if not b_to_a:
				record['b_prefers'] = {
					'cluster_id': pref_id_b,
					'canonical': cluster_canon_strs[pref_id_b],
					'is_virtual': cluster_is_virtual[pref_id_b],
					'medoid': cluster_medoids[pref_id_b],
					'canonical_similarity': round(pref_sim_b, 6),
					'centroid_similarity': round(float(info[b]['centroid_similarity']), 6),
					'pair_canonical_similarity': round(float(c_sim), 6),
					'margin_over_a': float(round(pref_sim_b - float(c_sim), 6)),
				}

			record.update({
				'merge_eligible': merge_ok,
				'centroid_guard_passed': centroid_ok,
				'size_guard_passed': size_ok,
				'combined_size': comb_sz,
				'a': _side(a),
				'b': _side(b),
			})
			review.append(record)

		with open(review_path, 'w', encoding='utf-8') as f:
			pairs_results = {
				'embedding': embedding_model_id,
				'threshold': float(active_threshold),
				'threshold_mode': summary['threshold_mode'],
				'min_centroid_similarity': float(min_centroid_similarity),
				'max_merged_size': summary['max_merged_size'],
				'max_merged_size_mode': summary['max_merged_size_mode'],
				'dynamic_thresholds': dyn,
				'n_clusters': n_clusters,
				'n_unique_canonicals': n_unique_canon_before,
				'n_pairs': len(review),
				'n_merge_eligible_pairs': sum(1 for r in review if r['merge_eligible']),
				'n_centroid_blocked_pairs': sum(1 for r in review if r['mutual'] and not r['centroid_guard_passed']),
				'pairs': review,
			}
			json.dump(pairs_results, f, indent=2, ensure_ascii=False, default=_json_default)

	if verbose:
		n_mutual_total = int(mutual_mask.sum())
		n_eligible_total = int(eligible_mask.sum()) // 2
		size_limit_str = f"<= max_merged_size={active_max_size} ({max_size_mode})"
		size_header_str = f"Mergeable Pairs (<={active_max_size})"
		print(
			f"Total Clusters: {n_clusters:,} (Unique Canonicals: {n_unique_canon_before:,}) | "
			f"Mutual 1-NN: {n_mutual_total:,}/{n_clusters:,} ({100.0 * n_mutual_total / max(n_clusters, 1):.1f}%) "
			f"[{n_mutual_total // 2:,} mutual pairs, {n_eligible_total:,} eligible pairs ({size_limit_str}, centroid_sim>={min_centroid_similarity:.2f})]"
		)
		if n_clusters > 1:
			print(
				f"Distribution: min={summary['min_nearest_similarity']:.3f} | "
				f"p25={summary['p25_nearest_similarity']:.3f} | "
				f"median={summary['median_nearest_similarity']:.3f} | "
				f"p75={summary['p75_nearest_similarity']:.3f} | "
				f"p90={summary['p90_nearest_similarity']:.3f} | "
				f"p95={summary['p95_nearest_similarity']:.3f} | "
				f"max={summary['max_nearest_similarity']:.3f}"
			)
			t_mut_str = f"{dyn['t_mutual_p75']:.4f}" if dyn['t_mutual_p75'] is not None else "N/A (<5 mutual)"
			print(
				f"Intrinsic Estimators: "
				f"MAD fence={dyn['t_mad']:.4f} (med+1.0*MAD, σ={dyn['sigma_mad']:.4f}) | "
				f"Kneedle elbow={dyn['t_elbow']:.4f} | "
				f"Mutual 1-NN p75={t_mut_str}"
			)
			print(
				f"Active Threshold "
				f"canonical_threshold={active_threshold:.4f} ({summary['threshold_mode']}) "
				f"min_centroid_similarity={min_centroid_similarity}"
			)
		print("-" * 120)
		print(
			f"  {'>= Sim':<8} {'All Clusters':>16} {'Mutual 1-NN':>18} {'One-Way 1-NN':>18} "
			f"{size_header_str:>28}  {'Intrinsic Landmark / Role'}"
		)
		print(f"  {'-'*8:<8} {'-'*16:>16} {'-'*18:>18} {'-'*18:>18} {'-'*28:>28}  {'-'*32}")

		raw_rows = [(t, None) for t in levels]
		if n_clusters > 1:
			raw_rows.extend([
				(summary['p95_nearest_similarity'], 'p95 (top 5% tail)'),
				(dyn['t_elbow'], 'kneedle elbow'),
				(summary['p90_nearest_similarity'], 'p90 (top 10% tail)'),
				(active_threshold, f"ACTIVE threshold ({summary['threshold_mode']})"),
				(dyn['t_mad'], 'median + 1.0*MAD'),
				(summary['p75_nearest_similarity'], 'p75 (upper quartile)'),
				(summary['median_nearest_similarity'], 'p50 (median)'),
			])
			if dyn['t_mutual_p75'] is not None:
				raw_rows.append((dyn['t_mutual_p75'], 'mutual 1-NN p75'))

		merged_rows = []
		for val, tag in sorted(raw_rows, key=lambda r: -r[0]):
			if val is None:
				continue
			val_r = round(float(val), 4)
			if merged_rows and abs(merged_rows[-1][0] - val_r) < 1e-6:
				if tag and tag not in merged_rows[-1][1]:
					merged_rows[-1][1].append(tag)
			else:
				merged_rows.append((val_r, [tag] if tag else []))

		for val_r, tags in merged_rows:
			n_all = int((sims >= val_r).sum())
			n_mut = int(((sims >= val_r) & mutual_mask).sum())
			n_one = int(((sims >= val_r) & oneway_mask).sum())
			n_mrg_pairs = int(((sims >= val_r) & eligible_mask).sum()) // 2
			pct_all = 100.0 * n_all / max(n_clusters, 1)
			pct_mut = 100.0 * n_mut / max(n_clusters, 1)
			pct_one = 100.0 * n_one / max(n_clusters, 1)
			tag_str = f"<- {', '.join(tags)}" if tags else ""
			print(
				f"  {val_r:<8.4f} {f'{n_all:,} ({pct_all:5.1f}%)':>16} "
				f"{f'{n_mut:,} ({pct_mut:5.1f}%)':>18} {f'{n_one:,} ({pct_one:5.1f}%)':>18} "
				f"{f'{n_mrg_pairs:,} pairs':>28}  {tag_str}"
			)

		print("-" * 120)

		if pairs:
			n_cand_clusters = int((sims >= active_threshold).sum())
			n_mut_pairs = sum(1 for (a, b) in pairs if info[a]['cluster_id'] == b and info[b]['cluster_id'] == a)
			n_cent_blocked = sum(
				1 for (a, b), (_, cent_s) in pairs.items()
				if info[a]['cluster_id'] == b and info[b]['cluster_id'] == a and cent_s < min_centroid_similarity
			)
			n_mrg_pairs = sum(
				1 for (a, b), (_, cent_s) in pairs.items()
				if info[a]['cluster_id'] == b
				and info[b]['cluster_id'] == a
				and cent_s >= min_centroid_similarity
				and len(cluster_members[a]) + len(cluster_members[b]) <= active_max_size
			)
			n_size_blocked = (n_mut_pairs - n_cent_blocked) - n_mrg_pairs
			n_asym_pairs = len(pairs) - n_mut_pairs
			n_same_canon = sum(1 for (a, b) in pairs if cluster_canon_strs[a].lower() == cluster_canon_strs[b].lower())
			n_synonym_pairs = len(pairs) - n_same_canon

			print(f"Candidate Canonical Pairs at Active Threshold (canonical_similarity >= {active_threshold:.4f} [{summary['threshold_mode']}]):")
			print(f"  ├─ Unique pairs extracted {len(pairs):,} ({n_mut_pairs:,} mutual 1-NN, {n_asym_pairs:,} one-way 1-NN)")
			print(f"  ├─ Lexical breakdown      {n_synonym_pairs:,} distinct synonym pairs, {n_same_canon:,} identical-canonical pairs")
			print(
				f"  ├─ Step 6b merge-eligible {n_mrg_pairs:,} mutual pairs "
				f"({n_cent_blocked:,} blocked by centroid_sim < {min_centroid_similarity:.2f}, "
				f"{n_size_blocked:,} blocked by size > {active_max_size} [{max_size_mode}])"
			)
			print(f"  └─ Individual clusters    {n_cand_clusters:,} ({100.0 * n_cand_clusters / max(n_clusters, 1):.1f}% of total clusters)")

			# Show top synonym pairs (distinct canonical strings)
			synonym_pairs = [
				((a, b), (c_sim, cent_sim))
				for (a, b), (c_sim, cent_sim) in pairs.items()
				if cluster_canon_strs[a].lower() != cluster_canon_strs[b].lower()
			]

			top_k = min(5, len(synonym_pairs))

			if top_k > 0:
				sorted_syn = sorted(synonym_pairs, key=lambda kv: (-kv[1][0], -kv[1][1]))[:top_k]
				print(f"\nTop-{top_k} Closest Synonym Canonical Neighbor Pairs (Distinct Canonicals):")

				for rank, ((a, b), (c_sim, cent_sim)) in enumerate(sorted_syn, start=1):
					is_mut = info[a]['cluster_id'] == b and info[b]['cluster_id'] == a
					comb_sz = len(cluster_members[a]) + len(cluster_members[b])
					cent_ok = cent_sim >= min_centroid_similarity
					size_ok = comb_sz <= active_max_size
					
					if is_mut and cent_ok and size_ok:
						status_tag = f"mutual (A<->B, a_to_b_sim={c_sim:.4f}, b_to_a_sim={c_sim:.4f}), merge-eligible (combined={comb_sz})"
					elif is_mut and not cent_ok:
						status_tag = f"mutual (A<->B, a_to_b_sim={c_sim:.4f}, b_to_a_sim={c_sim:.4f}), CENTROID-BLOCKED (centroid_sim={cent_sim:.4f} < {min_centroid_similarity:.2f})"
					elif is_mut:
						status_tag = f"mutual (A<->B, a_to_b_sim={c_sim:.4f}, b_to_a_sim={c_sim:.4f}), size-blocked (combined={comb_sz}>{active_max_size})"
					elif info[a]['cluster_id'] == b:
						pref_b = int(info[b]['cluster_id'])
						pref_sim_b = float(info[b]['canonical_similarity'])
						margin_b = pref_sim_b - c_sim
						status_tag = (
							f"one-way (A->B: a_to_b_sim={c_sim:.4f}; "
							f"B prefers C{pref_b} {cluster_canon_strs[pref_b]!r}: "
							f"b_1nn_sim={pref_sim_b:.4f} vs b_to_a_sim={c_sim:.4f}, "
							f"margin=+{margin_b:.4f})"
						)
					elif info[b]['cluster_id'] == a:
						pref_a = int(info[a]['cluster_id'])
						pref_sim_a = float(info[a]['canonical_similarity'])
						margin_a = pref_sim_a - c_sim
						status_tag = (
							f"one-way (B->A: b_to_a_sim={c_sim:.4f}; "
							f"A prefers C{pref_a} {cluster_canon_strs[pref_a]!r}: "
							f"a_1nn_sim={pref_sim_a:.4f} vs a_to_b_sim={c_sim:.4f}, "
							f"margin=+{margin_a:.4f})"
						)
					else:
						pref_a = int(info[a]['cluster_id'])
						pref_b = int(info[b]['cluster_id'])
						status_tag = f"neither (a_to_b_sim={c_sim:.4f}, A prefers C{pref_a}, B prefers C{pref_b})"

					v_tag_a = " [VIRTUAL]" if cluster_is_virtual[a] else ""
					v_tag_b = " [VIRTUAL]" if cluster_is_virtual[b] else ""
					
					print(f" {rank:2d}. canonical_to_canonical_sim={c_sim:.4f} centroid_sim={cent_sim:.4f}")
					print(f"  {status_tag}")
					print(f"  Cluster {a:5d} ({len(cluster_members[a]):3d} labels) canonical: {cluster_canon_strs[a] + v_tag_a!r:<35}medoid: {cluster_medoids[a]!r:<40}{cluster_members[a][:9]}")
					print(f"  Cluster {b:5d} ({len(cluster_members[b]):3d} labels) canonical: {cluster_canon_strs[b] + v_tag_b!r:<35}medoid: {cluster_medoids[b]!r:<40}{cluster_members[b][:9]}")
					print()

		if review_path:
			print(f"\n[SAVED] {review_path}")

	return summary

def merge_cluster_canonical_nearest_neighbor(
	X: np.ndarray,
	labels: np.ndarray,
	label_texts: List[str],
	cluster_canonicals: Dict[int, Dict],
	canonical_emb_map: Dict[str, np.ndarray],
	threshold: Optional[float] = None,
	min_centroid_similarity: float = 0.70,
	max_merged_size: Optional[int] = None,
	max_rounds: int = 25,
	report_path: Optional[str] = None,
	verbose: bool = False,
) -> Tuple[np.ndarray, Dict[int, Dict]]:
	"""
	Conservative two-phase natural convergence pass over clusters using assigned canonical labels:

	Two-Phase Architecture:
	-----------------------
	Phase 1: Identical-Canonical Consolidation (sim == 1.0, exact text string match)
	         Merges concept fragments created by the tree cut that share the identical canonical
	         label. Runs to natural convergence (until 0 identical pairs remain) before synonym search.
	Phase 2: Distinct Synonym Canonical Consolidation (threshold <= sim < 1.0)
	         Merges near-synonym clusters guarded by the Adaptive Size Guard and Centroid Coherence.
	         Runs to natural convergence (until 0 synonym pairs remain).

	Guards:
	-------
	1. Strict Mutual 1-Nearest Neighbor (both clusters select each other).
	2. Centroid Coherence Guard: real-member centroid cosine similarity >= min_centroid_similarity.
	3. Adaptive Size Guard: prevents runaway super-clusters (snowballing).

	Returns
	-------
	new_labels             : contiguous re-indexed cluster array (same length as `labels`)
	new_cluster_canonicals : updated {new_cid: meta_dict} aligned with `new_labels`
	"""

	if verbose:
		print("\n" + "=" * 120)
		print("[MERGE CLUSTERS (canonical nearest neighbors)]\nTwo-Phase Natural Convergence 1-NN Canonical Label Merging Diagnostics")

	ids = [int(c) for c in np.unique(labels)]
	cluster_ids = list(ids)
	members = [np.where(labels == c)[0] for c in ids]
	initial_sizes = np.array([len(m) for m in members])
	sums = np.vstack([X[m].sum(axis=0) for m in members]).astype(np.float32)
	unit_centroids = sums / (np.linalg.norm(sums, axis=1, keepdims=True) + 1e-12)
	sizes = np.array([len(m) for m in members])
	n_before = len(members)

	# Adaptive Size Guard: prevent runaway super-clusters while allowing normal consolidation
	if max_merged_size is not None:
		active_max_size = int(max_merged_size)
		max_size_mode = "manual"
	else:
		p90_sz = float(np.percentile(initial_sizes, 90)) if len(initial_sizes) > 0 else 20.0
		active_max_size = int(max(60, round(3.0 * p90_sz)))
		max_size_mode = "adaptive"

	def _get_medoid_info(m_indices: np.ndarray, sum_vec: np.ndarray) -> Tuple[str, float]:
		if len(m_indices) == 0:
			return "", 0.0
		emb = X[m_indices]
		norm = np.linalg.norm(sum_vec)
		unit = sum_vec / (norm + 1e-12)
		sims = emb @ unit
		local_idx = int(np.argmax(sims))
		medoid_text = label_texts[m_indices[local_idx]]
		if len(m_indices) > 1:
			med_emb = emb[local_idx]
			med_sims = emb @ med_emb
			avg_sim = float((med_sims.sum() - 1.0) / (len(m_indices) - 1))
		else:
			avg_sim = 1.0
		return medoid_text, round(avg_sim, 4)

	# Initialize canonical state per cluster
	canon_strs: List[str] = []
	canon_embs_list: List[np.ndarray] = []
	canon_metas: List[Dict] = []
	candidate_canonicals: List[List[str]] = []

	for pos, c in enumerate(ids):
		meta = dict(cluster_canonicals.get(c, {}))
		c_str = meta.get("canonical_harmonized") or meta.get("canonical")
		if not c_str:
			c_str, _ = _get_medoid_info(members[pos], sums[pos])
		canon_strs.append(c_str)
		canon_embs_list.append(canonical_emb_map[c_str])
		canon_metas.append(meta)
		candidate_canonicals.append([c_str])

	canon_embs = np.vstack(canon_embs_list) if n_before > 0 else np.empty((0, X.shape[1]), dtype=np.float32)
	n_unique_canon_before = len({s.lower() for s in canon_strs})

	if threshold is None:
		nn_idx_init, nn_canon_sim_init, _ = _nearest_canonical_neighbors(
			canon_embs=canon_embs,
			unit_centroids=unit_centroids,
			chunk=4096,
		)

		mutual_mask_init = np.array(
			[
				bool(int(nn_idx_init[int(nn_idx_init[pos])]) == pos)
				for pos in range(n_before)
			], 
			dtype=bool
		)

		dyn_init = _estimate_dynamic_neighbor_thresholds(
			sims=nn_canon_sim_init.astype(float),
			mutual_mask=mutual_mask_init,
			verbose=verbose,
		)
		threshold = float(dyn_init['threshold'])
		threshold_mode = "dynamic"
	else:
		threshold_mode = "manual"

	merges = []
	centroid_blocked_pairs = []
	seen_blocked_keys = set()
	round_progression = []
	drop = set()

	def _apply_merge(i_idx: int, j_idx: int, c_sim_val: float, cent_sim_val: float, rnd_num: int, phase_num: int):
		nonlocal merges, drop, members, sums, unit_centroids, sizes, canon_strs, canon_embs, candidate_canonicals
		merged_indices = np.concatenate([members[i_idx], members[j_idx]])
		merged_sum = sums[i_idx] + sums[j_idx]
		unit_merged = merged_sum / (np.linalg.norm(merged_sum) + 1e-12)

		med_a, med_a_sim = _get_medoid_info(members[i_idx], sums[i_idx])
		med_b, med_b_sim = _get_medoid_info(members[j_idx], sums[j_idx])
		med_merged, med_merged_sim = _get_medoid_info(merged_indices, merged_sum)

		members_a_texts = [label_texts[k] for k in members[i_idx]]
		members_b_texts = [label_texts[k] for k in members[j_idx]]
		merged_members_texts = members_a_texts + members_b_texts
		merged_members_set = set(merged_members_texts)

		canon_a = canon_strs[i_idx]
		canon_b = canon_strs[j_idx]
		emb_a = canon_embs[i_idx]
		emb_b = canon_embs[j_idx]
		sim_a_to_merged = float(emb_a @ unit_merged)
		sim_b_to_merged = float(emb_b @ unit_merged)

		cand_pool = list(dict.fromkeys(candidate_canonicals[i_idx] + candidate_canonicals[j_idx]))
		cand_scores = {}
		for cand in cand_pool:
			cand_scores[cand] = float(canonical_emb_map[cand] @ unit_merged)

		# Tie-break identical similarity by larger cluster size
		if abs(sim_a_to_merged - sim_b_to_merged) < 1e-6:
			if sizes[i_idx] >= sizes[j_idx]:
				winning_canon = canon_a
				winner_from = "cluster_a_tiebreak_size" if canon_a != canon_b else "identical_canonical"
			else:
				winning_canon = canon_b
				winner_from = "cluster_b_tiebreak_size"
		elif sim_a_to_merged > sim_b_to_merged:
			winning_canon = canon_a
			winner_from = "cluster_a"
		else:
			winning_canon = canon_b
			winner_from = "cluster_b"

		# Check if an earlier constituent canonical strictly beats both
		best_pool_cand = max(cand_pool, key=lambda c: cand_scores[c])
		if cand_scores[best_pool_cand] > max(sim_a_to_merged, sim_b_to_merged) + 1e-6:
			winning_canon = best_pool_cand
			winner_from = "constituent_pool"

		winning_sim_to_merged = cand_scores[winning_canon]
		winner_margin = round(float(abs(sim_a_to_merged - sim_b_to_merged)), 6)

		is_virt_a = canon_a not in set(members_a_texts)
		is_virt_b = canon_b not in set(members_b_texts)
		is_virt_merged = winning_canon not in merged_members_set

		merge = {
			'merge_id': len(merges) + 1,
			'phase': phase_num,
			'phase_name': 'identical_canonical' if phase_num == 1 else 'synonym',
			'round': rnd_num,
			'canonical_similarity': round(c_sim_val, 6),
			'centroid_similarity': round(cent_sim_val, 6),
			'same_canonical_string': bool(canon_a.lower() == canon_b.lower()),
			'cluster_a': {
				'id': cluster_ids[i_idx],
				'size': int(sizes[i_idx]),
				'canonical': canon_a,
				'is_virtual': is_virt_a,
				'canonical_to_merged_centroid_sim': round(sim_a_to_merged, 4),
				'medoid': med_a,
				'medoid_similarity': med_a_sim,
				'members': members_a_texts,
			},
			'cluster_b': {
				'id': cluster_ids[j_idx],
				'size': int(sizes[j_idx]),
				'canonical': canon_b,
				'is_virtual': is_virt_b,
				'canonical_to_merged_centroid_sim': round(sim_b_to_merged, 4),
				'medoid': med_b,
				'medoid_similarity': med_b_sim,
				'members': members_b_texts,
			},
			'merged': {
				'size': int(sizes[i_idx] + sizes[j_idx]),
				'canonical': winning_canon,
				'is_virtual': is_virt_merged,
				'winner_from': winner_from,
				'winner_margin': winner_margin,
				'canonical_to_merged_centroid_sim': winning_sim_to_merged,
				'medoid': med_merged,
				'medoid_similarity': med_merged_sim,
				'medoid_agrees_with_canonical': bool(med_merged.lower() == winning_canon.lower()),
				'candidate_pool_scores': {k: round(v, 4) for k, v in cand_scores.items()},
				'members': merged_members_texts,
			},
		}

		merges.append(merge)

		members[i_idx] = merged_indices
		sums[i_idx] = merged_sum
		unit_centroids[i_idx] = unit_merged
		sizes[i_idx] += sizes[j_idx]
		canon_strs[i_idx] = winning_canon
		canon_embs[i_idx] = canonical_emb_map[winning_canon]
		candidate_canonicals[i_idx] = cand_pool
		drop.add(j_idx)

	def _reindex_arrays():
		nonlocal members, cluster_ids, sums, unit_centroids, sizes, canon_strs, canon_embs, canon_metas, candidate_canonicals, drop
		keep = [k for k in range(len(members)) if k not in drop]
		members = [members[k] for k in keep]
		cluster_ids = [cluster_ids[k] for k in keep]
		sums = sums[keep]
		unit_centroids = unit_centroids[keep]
		sizes = sizes[keep]
		canon_strs = [canon_strs[k] for k in keep]
		canon_embs = canon_embs[keep]
		canon_metas = [canon_metas[k] for k in keep]
		candidate_canonicals = [candidate_canonicals[k] for k in keep]

	# =========================================================================
	# PHASE 1: IDENTICAL-CANONICAL CONSOLIDATION (sim == 1.0, same text string)
	# =========================================================================
	phase1_rounds = 0
	phase1_merges_total = 0
	p1_size_limit = max(active_max_size, 100) if max_size_mode == "adaptive" else active_max_size

	for p1_rnd in range(1, max_rounds + 1):
		if len(members) < 2:
			break

		nn_idx, nn_canon_sim, nn_centroid_sim = _nearest_canonical_neighbors(
			canon_embs=canon_embs,
			unit_centroids=unit_centroids,
			chunk=4096,
		)
		drop = set()
		round_merges = 0
		round_centroid_blocked = 0
		round_size_blocked = 0
		round_canon_sims = []
		round_cent_sims = []
		clusters_in_round = len(members)

		for i in range(len(members)):
			j = int(nn_idx[i])
			if not (i < j and int(nn_idx[j]) == i):
				continue

			same_canon = bool(canon_strs[i].lower() == canon_strs[j].lower())
			if not same_canon:
				continue  # Phase 1 only merges identical canonical strings

			c_sim_val = float(nn_canon_sim[i])
			cent_sim_val = float(nn_centroid_sim[i])

			if sizes[i] + sizes[j] > p1_size_limit:
				round_size_blocked += 1
				continue

			if cent_sim_val < min_centroid_similarity:
				round_centroid_blocked += 1
				bkey = (min(cluster_ids[i], cluster_ids[j]), max(cluster_ids[i], cluster_ids[j]))
				if bkey not in seen_blocked_keys:
					seen_blocked_keys.add(bkey)
					med_a, med_a_sim = _get_medoid_info(members[i], sums[i])
					med_b, med_b_sim = _get_medoid_info(members[j], sums[j])
					members_a = [label_texts[k] for k in members[i]]
					members_b = [label_texts[k] for k in members[j]]
					centroid_blocked_pairs.append({
						'phase': 1,
						'round': len(round_progression) + 1,
						'canonical_similarity': c_sim_val,
						'centroid_similarity': cent_sim_val,
						'min_centroid_similarity': min_centroid_similarity,
						'cluster_a': {
							'id': cluster_ids[i],
							'size': int(sizes[i]),
							'canonical': canon_strs[i],
							'is_virtual': canon_strs[i] not in set(members_a),
							'medoid': med_a,
							'medoid_similarity': med_a_sim,
							'members': members_a,
						},
						'cluster_b': {
							'id': cluster_ids[j],
							'size': int(sizes[j]),
							'canonical': canon_strs[j],
							'is_virtual': canon_strs[j] not in set(members_b),
							'medoid': med_b,
							'medoid_similarity': med_b_sim,
							'members': members_b,
						},
					})
				continue

			_apply_merge(i, j, c_sim_val, cent_sim_val, rnd_num=len(round_progression) + 1, phase_num=1)
			round_merges += 1
			round_canon_sims.append(c_sim_val)
			round_cent_sims.append(cent_sim_val)

		if not drop:
			# Phase 1 naturally converged!
			break

		phase1_rounds += 1
		phase1_merges_total += round_merges
		round_progression.append({
			'phase': 1,
			'phase_name': 'Identical',
			'round': len(round_progression) + 1,
			'phase_round': p1_rnd,
			'clusters_in': clusters_in_round,
			'merges': round_merges,
			'centroid_blocked': round_centroid_blocked,
			'size_blocked': round_size_blocked,
			'clusters_out': clusters_in_round - round_merges,
			'min_canonical_similarity': round(float(min(round_canon_sims)), 6) if round_canon_sims else None,
			'median_canonical_similarity': round(float(np.median(round_canon_sims)), 6) if round_canon_sims else None,
			'max_canonical_similarity': round(float(max(round_canon_sims)), 6) if round_canon_sims else None,
			'min_centroid_similarity': round(float(min(round_cent_sims)), 6) if round_cent_sims else None,
			'median_centroid_similarity': round(float(np.median(round_cent_sims)), 6) if round_cent_sims else None,
		})

		_reindex_arrays()

	# =========================================================================
	# PHASE 2: DISTINCT SYNONYM CONSOLIDATION (threshold <= sim < 1.0)
	# =========================================================================
	phase2_rounds = 0
	phase2_merges_total = 0
	termination_reason = "converged_natural"

	for p2_rnd in range(1, max_rounds + 1):
		if len(members) < 2:
			termination_reason = "insufficient_clusters"
			break

		nn_idx, nn_canon_sim, nn_centroid_sim = _nearest_canonical_neighbors(
			canon_embs=canon_embs,
			unit_centroids=unit_centroids,
			chunk=4096,
		)

		drop = set()
		round_merges = 0
		round_centroid_blocked = 0
		round_size_blocked = 0
		round_canon_sims = []
		round_cent_sims = []
		clusters_in_round = len(members)

		for i in range(len(members)):
			j = int(nn_idx[i])
			if not (i < j and int(nn_idx[j]) == i):
				continue

			c_sim_val = float(nn_canon_sim[i])
			cent_sim_val = float(nn_centroid_sim[i])

			if c_sim_val < threshold:
				continue

			# Adaptive Size Guard strictly enforced on synonyms
			if sizes[i] + sizes[j] > active_max_size:
				round_size_blocked += 1
				continue

			if cent_sim_val < min_centroid_similarity:
				round_centroid_blocked += 1
				bkey = (
					min(cluster_ids[i], cluster_ids[j]), 
					max(cluster_ids[i], cluster_ids[j])
				)
				
				if bkey not in seen_blocked_keys:
					seen_blocked_keys.add(bkey)

					med_a, med_a_sim = _get_medoid_info(members[i], sums[i])
					med_b, med_b_sim = _get_medoid_info(members[j], sums[j])

					members_a = [label_texts[k] for k in members[i]]
					members_b = [label_texts[k] for k in members[j]]

					centroid_blocked_pair = {
						'phase': 2,
						'round': len(round_progression) + 1,
						'canonical_similarity': c_sim_val,
						'centroid_similarity': cent_sim_val,
						'min_centroid_similarity': min_centroid_similarity,
						'cluster_a': {
							'id': cluster_ids[i],
							'size': int(sizes[i]),
							'canonical': canon_strs[i],
							'is_virtual': canon_strs[i] not in set(members_a),
							'medoid': med_a,
							'medoid_similarity': med_a_sim,
							'members': members_a,
						},
						'cluster_b': {
							'id': cluster_ids[j],
							'size': int(sizes[j]),
							'canonical': canon_strs[j],
							'is_virtual': canon_strs[j] not in set(members_b),
							'medoid': med_b,
							'medoid_similarity': med_b_sim,
							'members': members_b,
						},
					}
					centroid_blocked_pairs.append(centroid_blocked_pair)
				
				continue

			_apply_merge(i, j, c_sim_val, cent_sim_val, rnd_num=len(round_progression) + 1, phase_num=2)
			round_merges += 1
			round_canon_sims.append(c_sim_val)
			round_cent_sims.append(cent_sim_val)

		if not drop:
			# Phase 2 naturally converged!
			termination_reason = "converged_natural"
			break

		phase2_rounds += 1
		phase2_merges_total += round_merges
		round_progression.append({
			'phase': 2,
			'phase_name': 'Synonym',
			'round': len(round_progression) + 1,
			'phase_round': p2_rnd,
			'clusters_in': clusters_in_round,
			'merges': round_merges,
			'centroid_blocked': round_centroid_blocked,
			'size_blocked': round_size_blocked,
			'clusters_out': clusters_in_round - round_merges,
			'min_canonical_similarity': round(float(min(round_canon_sims)), 6) if round_canon_sims else None,
			'median_canonical_similarity': round(float(np.median(round_canon_sims)), 6) if round_canon_sims else None,
			'max_canonical_similarity': round(float(max(round_canon_sims)), 6) if round_canon_sims else None,
			'min_centroid_similarity': round(float(min(round_cent_sims)), 6) if round_cent_sims else None,
			'median_centroid_similarity': round(float(np.median(round_cent_sims)), 6) if round_cent_sims else None,
		})

		_reindex_arrays()
	else:
		if round_merges > 0:
			termination_reason = "max_rounds_reached"

	new_labels = np.empty_like(labels)
	new_cluster_canonicals: Dict[int, Dict] = {}

	for new_id, m in enumerate(members):
		new_labels[m] = new_id
		merged_member_set = {label_texts[k] for k in m}
		w_canon = canon_strs[new_id]
		is_virt_now = w_canon not in merged_member_set
		meta = dict(canon_metas[new_id])
		meta.update({
			'canonical': w_canon,
			'canonical_harmonized': w_canon,
			'changed_by_harmonize': False,
			'virtual': is_virt_now,
			'size': int(len(m)),
			'score': round(float(canon_embs[new_id] @ unit_centroids[new_id]), 4),
		})
		new_cluster_canonicals[new_id] = meta

	rounds_completed = len(round_progression)
	final_sizes = np.array([len(m) for m in members])
	n_unique_canon_after = len({s.lower() for s in canon_strs})
	all_canon_sims = [m['canonical_similarity'] for m in merges]
	all_cent_sims = [m['centroid_similarity'] for m in merges]

	if all_canon_sims:
		merge_sim_stats = {
			'count': len(all_canon_sims),
			'synonym_merges': sum(1 for m in merges if not m['same_canonical_string']),
			'identical_canonical_merges': sum(1 for m in merges if m['same_canonical_string']),
			'canonical_similarity': {
				'min': round(float(np.min(all_canon_sims)), 4),
				'p25': round(float(np.percentile(all_canon_sims, 25)), 4),
				'median': round(float(np.median(all_canon_sims)), 4),
				'mean': round(float(np.mean(all_canon_sims)), 4),
				'p75': round(float(np.percentile(all_canon_sims, 75)), 4),
				'p90': round(float(np.percentile(all_canon_sims, 90)), 4),
				'max': round(float(np.max(all_canon_sims)), 4),
			},
			'centroid_similarity': {
				'min': round(float(np.min(all_cent_sims)), 4),
				'p25': round(float(np.percentile(all_cent_sims, 25)), 4),
				'median': round(float(np.median(all_cent_sims)), 4),
				'mean': round(float(np.mean(all_cent_sims)), 4),
				'p75': round(float(np.percentile(all_cent_sims, 75)), 4),
				'p90': round(float(np.percentile(all_cent_sims, 90)), 4),
				'max': round(float(np.max(all_cent_sims)), 4),
			},
		}
	else:
		merge_sim_stats = {}

	size_stats = {
		'before': {
			'min': int(np.min(initial_sizes)) if len(initial_sizes) > 0 else 0,
			'median': float(np.median(initial_sizes)) if len(initial_sizes) > 0 else 0.0,
			'mean': round(float(np.mean(initial_sizes)), 2) if len(initial_sizes) > 0 else 0.0,
			'p75': float(np.percentile(initial_sizes, 75)) if len(initial_sizes) > 0 else 0.0,
			'p90': float(np.percentile(initial_sizes, 90)) if len(initial_sizes) > 0 else 0.0,
			'max': int(np.max(initial_sizes)) if len(initial_sizes) > 0 else 0,
		},
		'after': {
			'min': int(np.min(final_sizes)) if len(final_sizes) > 0 else 0,
			'median': float(np.median(final_sizes)) if len(final_sizes) > 0 else 0.0,
			'mean': round(float(np.mean(final_sizes)), 2) if len(final_sizes) > 0 else 0.0,
			'p75': float(np.percentile(final_sizes, 75)) if len(final_sizes) > 0 else 0.0,
			'p90': float(np.percentile(final_sizes, 90)) if len(final_sizes) > 0 else 0.0,
			'max': int(np.max(final_sizes)) if len(final_sizes) > 0 else 0,
		},
	}

	if verbose:
		size_limit_str = f"max_size={active_max_size} ({max_size_mode})"
		reduction_count = n_before - len(members)
		reduction_pct = (1.0 - len(members) / max(1, n_before)) * 100.0
		canon_red = n_unique_canon_before - n_unique_canon_after

		print(
			f"Policy: Two-Phase Natural Convergence | canonical_threshold >= {threshold:.5f} ({threshold_mode}) | "
			f"min_centroid_similarity >= {min_centroid_similarity} | "
			f"Size Guard: {size_limit_str}"
		)
		print(
			f"Cluster Reduction  : {n_before:,} -> {len(members):,} clusters "
			f"(-{reduction_count:,} clusters, -{reduction_pct:.2f}%) "
			f"across {rounds_completed} round(s) (status: {termination_reason})"
		)
		print(
			f"Canonical Reduction: {n_unique_canon_before:,} -> {n_unique_canon_after:,} unique canonical labels "
			f"(-{canon_red:,} near-duplicate canonicals consolidated)"
		)
		print(
			f"Phase Breakdown    : {phase1_merges_total:,} identical-canonical merges ({phase1_rounds} rounds) + "
			f"{phase2_merges_total:,} synonym merges ({phase2_rounds} rounds)"
		)
		print("-" * 125)

		if round_progression:
			print("Round-by-Round Progression:")
			print(
				f"  {'Round':<10} {'Phase':<11} {'Clusters In':>12} {'Merges Done':>12} {'Cent Blocked':>13} {'Size Blocked':>13} {'Clusters Out':>13} "
				f"{'Canon Min':>10} {'Canon Med':>10} {'Canon Max':>10} {'Cent Med':>10}"
			)
			print(
				f"  {'-'*10} {'-'*11} {'-'*12} {'-'*12} {'-'*13} {'-'*13} {'-'*13} {'-'*10} {'-'*10} {'-'*10} {'-'*10}"
			)
			for rp in round_progression:
				c_min_s = f"{rp['min_canonical_similarity']:.4f}" if rp['min_canonical_similarity'] is not None else "-"
				c_med_s = f"{rp['median_canonical_similarity']:.4f}" if rp['median_canonical_similarity'] is not None else "-"
				c_max_s = f"{rp['max_canonical_similarity']:.4f}" if rp['max_canonical_similarity'] is not None else "-"
				ct_med_s = f"{rp['median_centroid_similarity']:.4f}" if rp['median_centroid_similarity'] is not None else "-"
				p_str = f"R{rp['phase_round']} (P{rp['phase']})"
				print(
					f"  {p_str:<10} {rp['phase_name']:<11} {rp['clusters_in']:>12,} {rp['merges']:>12,} {rp['centroid_blocked']:>13,} {rp['size_blocked']:>13,} "
					f"{rp['clusters_out']:>13,} {c_min_s:>10} {c_med_s:>10} {c_max_s:>10} {ct_med_s:>10}"
				)
			print("-" * 125)

		print("Cluster Size Distributions:")
		print(
			f"  Before Merge: min={size_stats['before']['min']} | median={size_stats['before']['median']:.1f} | "
			f"mean={size_stats['before']['mean']:.2f} | p75={size_stats['before']['p75']:.1f} | "
			f"p90={size_stats['before']['p90']:.1f} | max={size_stats['before']['max']}"
		)
		print(
			f"  After Merge : min={size_stats['after']['min']} | median={size_stats['after']['median']:.1f} | "
			f"mean={size_stats['after']['mean']:.2f} | p75={size_stats['after']['p75']:.1f} | "
			f"p90={size_stats['after']['p90']:.1f} | max={size_stats['after']['max']}"
		)

		if merge_sim_stats:
			cs = merge_sim_stats['canonical_similarity']
			cts = merge_sim_stats['centroid_similarity']
			n_virt_winners = sum(1 for m in merges if m['merged']['is_virtual'])
			n_med_agree = sum(1 for m in merges if m['merged']['medoid_agrees_with_canonical'])
			print(
				f"\nMerge Similarity Percentiles (N={merge_sim_stats['count']:,}: "
				f"{merge_sim_stats['synonym_merges']:,} synonym merges, "
				f"{merge_sim_stats['identical_canonical_merges']:,} identical-canonical merges):\n"
				f"  Canonical Sim: min={cs['min']:.4f} | p25={cs['p25']:.4f} | median={cs['median']:.4f} | "
				f"mean={cs['mean']:.4f} | p75={cs['p75']:.4f} | p90={cs['p90']:.4f} | max={cs['max']:.4f}\n"
				f"  Centroid Sim : min={cts['min']:.4f} | p25={cts['p25']:.4f} | median={cts['median']:.4f} | "
				f"mean={cts['mean']:.4f} | p75={cts['p75']:.4f} | p90={cts['p90']:.4f} | max={cts['max']:.4f}\n"
				f"  Winner Stats : {n_virt_winners:,}/{len(merges):,} virtual canonical winners | "
				f"{n_med_agree:,}/{len(merges):,} ({100.0 * n_med_agree / max(1, len(merges)):.1f}%) agree with raw member medoid"
			)

		if merges:
			topk = min(5, len(merges))
			synonym_merges = [m for m in merges if not m['same_canonical_string']]
			display_pool = synonym_merges if synonym_merges else merges
			topk_confident_merges = sorted(display_pool, key=lambda m: (m['canonical_similarity'], m['centroid_similarity']), reverse=True)[:topk]
			topk_borderline_merges = sorted(display_pool, key=lambda m: (m['canonical_similarity'], m['centroid_similarity']), reverse=False)[:topk]

			print("-" * 120)
			print(f"Top-{topk} Closest Canonical Synonym Merges (Highest Confidence / Similarity)")
			for rank, m in enumerate(topk_confident_merges, 1):
				comb_sz = m['merged']['size']
				ca, cb, cm = m['cluster_a'], m['cluster_b'], m['merged']
				va = " [VIRTUAL]" if ca.get('is_virtual', False) else ""
				vb = " [VIRTUAL]" if cb.get('is_virtual', False) else ""
				vm = " [VIRTUAL]" if cm.get('is_virtual', False) else ""
				phase_lbl = f"(P{m.get('phase', 2)} Rnd {m['round']})"
				print(
					f" {rank}. "
					f"canonical_to_canonical_sim={m['canonical_similarity']:.4f} >= {threshold:.5f} "
					f"centroid_sim={m['centroid_similarity']:.4f} "
					f"{phase_lbl} | Combined size: {comb_sz} ({ca['size']} + {cb['size']})\n"
					f"  Cluster {ca['id']:5d} canonical: {ca['canonical'] + va!r:<25}sim_to_merged={ca['canonical_to_merged_centroid_sim']:.4f} medoid: {repr(ca['medoid']):<40} {ca['members'][:5]}\n"
					f"  Cluster {cb['id']:5d} canonical: {cb['canonical'] + vb!r:<25}sim_to_merged={cb['canonical_to_merged_centroid_sim']:.4f} medoid: {repr(cb['medoid']):<40} {cb['members'][:5]}\n"
					f"  -> Winning canonical: {cm['canonical'] + vm} "
					f"(from {cm['winner_from']}, margin=+{cm['winner_margin']:.4f}, merged_medoid={repr(cm['medoid'])})\n"
				)

			print(f"\nTop-{topk} Borderline Canonical Merges (Near Cutoff Threshold)")
			for rank, m in enumerate(topk_borderline_merges, 1):
				comb_sz = m['merged']['size']
				ca, cb, cm = m['cluster_a'], m['cluster_b'], m['merged']
				va = " [VIRTUAL]" if ca.get('is_virtual', False) else ""
				vb = " [VIRTUAL]" if cb.get('is_virtual', False) else ""
				vm = " [VIRTUAL]" if cm.get('is_virtual', False) else ""
				phase_lbl = f"(P{m.get('phase', 2)} Rnd {m['round']})"
				print(
					f" {rank}. "
					f"canonical_to_canonical_sim={m['canonical_similarity']:.5f} >= {threshold:.5f} "
					f"AND centroid_sim={m['centroid_similarity']:.4f} > {min_centroid_similarity} "
					f"{phase_lbl} Combined size: {comb_sz} ({ca['size']} + {cb['size']})\n"
					f"  Cluster {ca['id']:5d} canonical: {ca['canonical'] + va!r:<25}sim_to_merged={ca['canonical_to_merged_centroid_sim']:.4f} medoid: {ca['medoid']!r:<35}{ca['members'][:5]}\n"
					f"  Cluster {cb['id']:5d} canonical: {cb['canonical'] + vb!r:<25}sim_to_merged={cb['canonical_to_merged_centroid_sim']:.4f} medoid: {cb['medoid']!r:<35}{cb['members'][:5]}\n"
					f"  -> Winning canonical: {cm['canonical'] + vm} "
					f"(from {cm['winner_from']}, margin=+{cm['winner_margin']:.4f}, merged_medoid={repr(cm['medoid'])})\n"
				)
			print(f"  (lowest-similarity canonical merges; borderline to review) threshold: {threshold:.5f}")

		if centroid_blocked_pairs:
			print("-" * 120)
			print(f"[BLOCKED] Centroid Coherence Guard Blocked {len(centroid_blocked_pairs)} Mutual Canonical Pair(s)")

			for rank, bp in enumerate(sorted(centroid_blocked_pairs, key=lambda x: -x['canonical_similarity']), 1):
				ca, cb = bp['cluster_a'], bp['cluster_b']
				va = " [VIRTUAL]" if ca.get('is_virtual', False) else ""
				vb = " [VIRTUAL]" if cb.get('is_virtual', False) else ""
				phase_tag = f"(Phase {bp['phase']})" if 'phase' in bp else ""

				print(
					f" {rank}. canonical_to_canonical_sim={bp['canonical_similarity']:.4f} >= {threshold:.4f} BUT centroid_similarity={bp['centroid_similarity']:.4f} < {min_centroid_similarity} {phase_tag}\n"
					f"   Cluster {ca['id']:5d} ({len(ca['members']):4d} labels) canonical: {ca['canonical'] + va:<25}medoid: {ca['medoid']!r:<35}{ca['members'][:9]}\n"
					f"   Cluster {cb['id']:5d} ({len(cb['members']):4d} labels) canonical: {cb['canonical'] + vb:<25}medoid: {cb['medoid']!r:<35}{cb['members'][:9]}\n"
				)

		if report_path:
			print(f"\n[SAVED] {report_path}")
			print("-" * 120)

	if report_path:
		with open(report_path, 'w', encoding='utf-8') as f:
			new_result = {
				'meta': {
					'threshold': threshold,
					'threshold_mode': threshold_mode,
					'min_centroid_similarity': min_centroid_similarity,
					'max_merged_size': active_max_size,
					'max_merged_size_mode': max_size_mode,
					'phases': {
						'phase1_identical_merges': phase1_merges_total,
						'phase1_rounds': phase1_rounds,
						'phase2_synonym_merges': phase2_merges_total,
						'phase2_rounds': phase2_rounds,
					},
					'max_rounds': max_rounds,
					'rounds_completed': rounds_completed,
					'termination_reason': termination_reason,
					'clusters_before': n_before,
					'clusters_after': len(members),
					'unique_canonicals_before': n_unique_canon_before,
					'unique_canonicals_after': n_unique_canon_after,
					'total_merges': len(merges),
					'total_centroid_blocked_pairs': len(centroid_blocked_pairs),
					'reduction_pct': round((1.0 - len(members) / max(1, n_before)) * 100, 2),
					'round_progression': round_progression,
					'cluster_size_stats': size_stats,
					'merge_similarity_stats': merge_sim_stats,
				},
				'threshold': threshold,
				'min_centroid_similarity': min_centroid_similarity,
				'max_merged_size': active_max_size,
				'clusters_before': n_before,
				'clusters_after': len(members),
				'rounds': rounds_completed,
				'merges': merges,
				'centroid_blocked_pairs': centroid_blocked_pairs,
			}
			json.dump(new_result, f, indent=2, ensure_ascii=False, default=_json_default)

	return new_labels, new_cluster_canonicals

def _validate_embeddings(X: np.ndarray, unique_labels: List[str]) -> None:
	if np.isnan(X).any():
		nan_rows = np.where(np.isnan(X).any(axis=1))[0]
		print(f"\n❌ ERROR: {np.isnan(X).sum()} NaN values in embeddings!")
		for idx in nan_rows[:10]:
			print(f"  - {unique_labels[idx]}")
		raise ValueError("Cannot proceed with NaN embeddings")
	if np.isinf(X).any():
		raise ValueError(f"Infinite values detected ({np.isinf(X).sum()}) - numerical overflow!")
	if X.shape[0] == 0:
		raise ValueError("No embeddings generated")
	if np.allclose(X, 0):
		raise ValueError("All embeddings are zero vectors")

_AUG_TRAILING_PUNCT = re.compile(r'[^\w]+$')
_AUG_DOTTED_ACRONYM = re.compile(r'^(?:[a-z]\.)+[a-z]?$')
_AUG_LETTER_DOT_DIGIT = re.compile(r'(?<=[A-Za-z])\.(?=\d)')
_AUG_MARKER_DOT_SUFFIX = re.compile(r'(?i)\b(mk|ausf|mod|typ|no)\.(?=[A-Za-z0-9])')
_AUG_ROLE_DOT_MARK = re.compile(
	r'(?<!\.)\b(B|F|FB|PR|NF|GR|LF|HF|FR|TF|TR|T|C|D)\.(?=(?:Mk|Mark|(?:[IVX]{1,4}[a-h]?|lV|Vl)(?!\.))\b)'
)
_AUG_SPACE_DOT_ROMAN = re.compile(r'(?<=\s)\.(?=[IVX]{1,4}[A-Ha-h]?\b)')
_AUG_VERSION_RE = re.compile(r'^(?:(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})|#?\d+(?:/\d+)?[a-z]{0,2}|[a-z])$')
_AUG_ROMAN_VARIANT_RE = re.compile(r'^(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})[a-z]{1,2}$')
_AUG_BARE_ROMAN_VARIANT_RE = re.compile(
	r'^(?:[LF]?(?:X{1,3}(?:IX|IV|V?I{0,3})|IX|IV|VI{1,3}|I{2,3})[A-Ha-h]|V[a-h]|I[a-ce]|I[ABCF]|FXII)$'
)
_AUG_SUBVARIANT_RE = re.compile(r'^[a-z]-\d+(?:/[a-z0-9-]+)?$')
_AUG_ORDINAL_OR_YEAR_RE = re.compile(r'^(?:\d+(?:st|nd|rd|th)|1[89]\d\d)$')
_AUG_VERSION_MARKERS = frozenset({'mk', 'mark', 'mod', 'type', 'typ', 'model', 'no', 'number', 'ausf', 'series'})
_AUG_VERSION_WORDS = frozenset({
	'zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
	'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty',
})
_AUG_ROLE_CODES_AFTER_VERSION = frozenset({'pr', 'gr', 'nf', 'lf', 'hf', 'fb', 'tf', 'tr', 'fr', 'b', 'c', 'd', 'f'})
_AUG_LEGAL_OR_GEN_SUFFIXES = frozenset({
	'co', 'corp', 'inc', 'ltd', 'limited', 'plc', 'gmbh', 'ag', 'llc', 'bros', 'sons', 'jr', 'sr',
})
_AUG_COMPOUND_MODEL_EXCLUDE = frozenset({
	'the', 'and', 'for', 'nor', 'but', 'yet', 'per', 'via',
	'war', 'ww', 'no', 'nr', 'mk', 'typ', 'mod', 'day', 'age', 'era',
})
_AUG_VESSEL_DESIGNATORS = frozenset({
	'uss', 'usat', 'hms', 'hmcs', 'hmas', 'hmnzs', 'usns', 'uscgc', 'rms', 'mv',
})
_AUG_SHIP_CLASS_HEADS = frozenset({
	'battleship', 'cruiser', 'destroyer', 'submarine', 'gunboat', 'frigate',
	'corvette', 'minesweeper', 'steamer', 'steamship', 'ferryboat', 'schooner',
	'cutter', 'tugboat',
})
_AUG_SHIP_PREFIXES = _AUG_VESSEL_DESIGNATORS | _AUG_SHIP_CLASS_HEADS | frozenset({'ss'})
_AUG_SHIP_COMMON_TAIL_EXCLUDE = frozenset({
	'helicopter', 'plane', 'aircraft', 'airplane', 'fighter', 'bomber', 'escort',
	'deck', 'bridge', 'hull', 'bow', 'stern', 'turret', 'gun', 'guns', 'mast',
	'anchor', 'propeller', 'rudder', 'funnel', 'stack', 'cabin', 'hangar',
	'engine', 'boiler', 'compartment', 'interior', 'exterior', 'model', 'badge',
	'flag', 'bell', 'memorial', 'monument', 'wreck', 'sinking', 'fire', 'launch',
	'launching', 'commissioning', 'crew', 'sailor', 'sailors', 'officer', 'officers',
	'captain', 'commander', 'admiral', 'man', 'men', 'soldier', 'soldiers', 'squad',
	'troops', 'relatives', 'guard', 'uniform', 'division', 'fleet', 'forces', 'force',
	'squadron', 'base', 'pen', 'yard', 'dock', 'tender', 'school', 'warfare',
	'patrol', 'attack', 'torpedo', 'mine', 'mines', 'photo', 'photograph',
	'building', 'station', 'office', 'room', 'tent', 'pavilion', 'pilot', 'pilots',
	'airfield', 'personnel', 'staff', 'courtyard', 'entrance', 'ward', 'bed', 'ship',
	'train', 'unit', 'hospital',
})
_AUG_SS_NAZI_FOLLOWERS = frozenset({
	'man', 'men', 'officer', 'officers', 'soldier', 'soldiers', 'squad',
	'relatives', 'troops', 'guard', 'guards', 'division', 'uniform', 'general',
	'commander', 'captain', 'colonel', 'major', 'lieutenant', 'sergeant',
	'trooper', 'troopers', 'member', 'members', 'leader', 'leaders', 'lssah',
})
_AUG_GEO_FACILITY_PREFIXES = frozenset({'cape', 'fort', 'ft', 'port', 'mount', 'mt', 'lake', 'river'})
_AUG_FACILITY_ABBREV_MAP = {'ft': 'fort', 'mt': 'mount'}
_AUG_TERMINAL_FACILITY_NOUNS = frozenset({
	'station', 'lighthouse', 'bridge', 'airport', 'airfield', 'hospital',
	'dam', 'reservoir', 'harbor', 'harbour', 'tower', 'building', 'church', 'base', 'plant',
	'camp', 'arsenal', 'headquarters', 'unit', 'club', 'stadium', 'chapel',
	'guard', 'reception', 'tournament', 'eruption', 'boat',
})
# Pure spatial / viewpoint / facet and temporal / placeholder light nouns whose standalone head
# embedding pulls unrelated domains together in Step 3 ('Mosquito front' + 'Rheims Front',
# 'Valentine's Day' + 'National Day of Catalonia', 'barnacle interior' + 'engine interior').
# Kept as 2-token compound heads in Step 3 and blocked as bare 1-word virtual hypernyms in Step 6.
_AUG_FACET_HEADS = frozenset({
	'front', 'back', 'rear', 'side', 'top', 'bottom', 'end', 'edge', 'corner',
	'view', 'scene', 'angle', 'interior', 'exterior', 'surface', 'foreground',
	'background', 'detail', 'left', 'spot', 'level',
	'day', 'week', 'time', 'period', 'type', 'object', 'item', 'activity',
	'action', 'style', 'standing',
})
# Homonymous / cross-domain heads kept as 2-token compound heads in Step 3 ONLY
# ('system of education' vs 'Southern Railway System', 'power drill' vs 'Company Drill'),
# without blocking 'system'/'drill' as Step-6 virtual canonicals when genuinely needed.
_AUG_STEP3_ONLY_COMPOUND_HEADS = frozenset({'system', 'drill', 'line'})
_AUG_COMPOUND_HEADS = _AUG_FACET_HEADS | _AUG_STEP3_ONLY_COMPOUND_HEADS
_AUG_FACET_MODIFIER_SKIP = frozenset({'the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'and', 'or'})
_VIRTUAL_FACET_BLOCKLIST = _AUG_FACET_HEADS | frozenset({'right', 'line', 'part', 'piece'})

_AUG_TITLE_ABBREV_MAP = {
	'lt': 'lieutenant', 'lieut': 'lieutenant', 'sgt': 'sergeant', 'capt': 'captain',
	'maj': 'major', 'col': 'colonel', 'brig': 'brigadier', 'gen': 'general',
	'pfc': 'private', 'pvt': 'private', 'adm': 'admiral', 'cpl': 'corporal',
	'pres': 'president', 'gov': 'governor',
}
_AUG_SURNAME_PARTICLES = frozenset({
	'de', 'del', 'della', 'van', 'von', 'la', 'le', 'da', 'di', 'du', 'al', 'el',
})
_AUG_COMPOUND_TITLE_MODIFIERS = frozenset({
	'major', 'maj', 'brigadier', 'brig', 'lieutenant', 'lt', 'lieut',
	'vice', 'rear', 'fleet', 'field', 'chief', 'prime', 'deputy',
	'assistant', 'acting', 'former', 'sergeant', 'sgt', 'master', 'staff',
	'chaplain',
})
_AUG_APPOSITIVE_TITLES = frozenset({
	'ambassador', 'ambassadors', 'consul', 'diplomat', 'president', 'general',
	'admiral', 'minister', 'senator', 'governor', 'mayor', 'colonel', 'captain',
	'lieutenant', 'commander', 'sergeant', 'corporal', 'private', 'major',
	'brigadier', 'marshal', 'commodore', 'ensign', 'cadet', 'chaplain',
	'seaman', 'airman', 'midshipman', 'yeoman',
	'king', 'queen', 'prince', 'princess', 'emperor', 'empress', 'pope',
	'bishop', 'archbishop', 'cardinal', 'father', 'reverend', 'rabbi',
	'baron', 'count', 'lady',
	'chancellor', 'premier', 'secretary', 'commissioner', 'judge', 'justice',
	'doctor', 'professor',
	'actress', 'actor', 'sculptor', 'artist', 'photographer', 'pianist',
	'composer', 'singer', 'musician',
}) | frozenset(_AUG_TITLE_ABBREV_MAP.keys())

_AUG_POSTPOSITIVE_GENERAL_TITLES = frozenset({
	'consul', 'secretary', 'attorney', 'solicitor', 'advocate', 'inspector',
	'postmaster', 'governor', 'surgeon', 'director', 'comptroller', 'vicar',
})

_AUG_FACILITY_EVENT_FOLLOWERS = frozenset({
	'hotel', 'bridge', 'building', 'palace', 'residence', 'house', 'office',
	'embassy', 'consulate', 'legation', 'mission', 'delegation', 'commission',
	'committee', 'conference', 'meeting', 'summit', 'reception', 'banquet',
	'luncheon', 'dinner', 'party', 'ball', 'visit', 'tour', 'arrival', 'departure',
	'car', 'plane', 'aircraft', 'ship', 'yacht', 'train', 'truck', 'motor', 'motors',
	'electric', 'dynamics', 'aviation', 'aerospace', 'industries', 'supply',
	'company', 'corporation', 'store', 'warehouse', 'depot', 'factory', 'plant', 'shop', 'works',
	'hospital', 'school',
	'university', 'college', 'library', 'museum', 'park', 'square', 'street',
	'avenue', 'boulevard', 'memorial', 'monument', 'statue', 'portrait', 'bust',
	'tomb', 'grave', 'funeral', 'wedding', 'wife', 'family', 'staff', 'guard',
	'escort', 'trophy', 'cup', 'medal', 'award', 'prize', 'flag', 'seal', 'coat',
	'uniform', 'hat', 'cap', 'helmet', 'sword', 'rifle', 'tank', 'division',
	'regiment', 'battalion', 'brigade', 'corps', 'army', 'fleet', 'squadron',
	'league', 'property', 'sector', 'enterprise', 'collection', 'home', 'road', 'way',
	'barracks', 'infantry', 'officer', 'class', 'ranch',
})

_AUG_HEAD_INITIAL_FACILITIES = frozenset({
	'hotel', 'interhotel', 'motel', 'hostel', 'hostal', 'pension', 'pensionat',
	'villa', 'chateau', 'schloss', 'palazzo', 'albergo', 'resort', 'camp',
	'fort', 'ft', 'mount', 'mt', 'lake', 'port', 'cape', 'river', 'rue', 'via', 'bahnhof', 'gare',
	'pier', 'dock', 'runway', 'berth', 'wharf', 'quay', 'hangar',
})

_FACILITY_OCCUPATION_OR_PART_FOLLOWERS = frozenset({
	'manager', 'staff', 'clerk', 'porter', 'waiter', 'waitress', 'maid', 'cook',
	'chef', 'director', 'owner', 'guest', 'employee', 'worker', 'boy', 'room',
	'lobby', 'suite', 'reservation', 'building', 'car', 'bus', 'service', 'services',
	'department', 'office', 'branch',
})

def _aug_norm_token(tok: str) -> str:
	t = _AUG_TRAILING_PUNCT.sub('', tok.lower())
	return t.replace('.', '') if _AUG_DOTTED_ACRONYM.match(t) else t

def _aug_pre_tokenize_clean(label: str) -> str:
	"""Split letter.digit ('S.10' -> 'S 10'), dotted British role.mark ('B.IV' -> 'B IV', 'FB.Mk.Vl' -> 'FB Mk Vl'),
	marker.suffix ('Mk.III' -> 'Mk III', 'Ausf.K' -> 'Ausf K'), and stray space-dot Romans ('B.Mk .XVI' -> 'B Mk XVI')."""
	s = _AUG_LETTER_DOT_DIGIT.sub(' ', label)
	s = _AUG_ROLE_DOT_MARK.sub(r'\1 ', s)
	s = _AUG_MARKER_DOT_SUFFIX.sub(r'\1 ', s)
	s = _AUG_SPACE_DOT_ROMAN.sub('', s)
	return s

def _aug_tokenize_pairs(label: str) -> List[Tuple[str, str]]:
	norm_lbl = _aug_pre_tokenize_clean(label)
	return [(t, _aug_norm_token(t)) for t in norm_lbl.split() if _aug_norm_token(t)]

def _aug_fac_head_idx(hp_pairs: List[Tuple[str, str]]) -> Optional[int]:
	if len(hp_pairs) < 2:
		return None
	# 0. 'Class T 14', 'Class G 4/5', 'Class S 10' -> 'class' when followed by a designation code
	if (
		hp_pairs[0][1] == 'class'
		and (
			bool(_AUG_VERSION_RE.match(hp_pairs[1][1]))
			or hp_pairs[1][1] in _AUG_VERSION_WORDS
			or any(ch.isdigit() for ch in hp_pairs[1][1])
		)
	):
		return 0

	last_rt, last_nt = hp_pairs[-1]
	tail_is_common = (
		last_nt in _AUG_SHIP_COMMON_TAIL_EXCLUDE
		or _stem_token(last_nt) in _AUG_SHIP_COMMON_TAIL_EXCLUDE
	)

	# 1. Ship class before a vessel designator or Title-Case ship name
	#    ('Battleship USS Massachusetts' -> 'battleship', 'Italian Submarine Bronzo' -> 'submarine',
	#     while 'Submarine Division' / 'Submarine Patrol' keep 'division' / 'patrol')
	if not tail_is_common:
		for i, (_, nt) in enumerate(hp_pairs[:-1]):
			if nt not in _AUG_SHIP_CLASS_HEADS:
				continue
			next_rt, next_nt = hp_pairs[i + 1]
			if next_nt in _AUG_VESSEL_DESIGNATORS or (next_nt == 'ss' and '.' in next_rt):
				return i
			if (
				next_rt[:1].isupper()
				and last_rt[:1].isupper()
				and next_nt not in _AUG_SHIP_COMMON_TAIL_EXCLUDE
				and _stem_token(next_nt) not in _AUG_SHIP_COMMON_TAIL_EXCLUDE
			):
				return i

	# 2. Vessel designator prefixes (before _AUG_HEAD_INITIAL_FACILITIES so 'USS Mount Vernon' -> 'uss',
	#    not 'mount'; skips common part/vehicle tails like 'USS Manchester helicopter' and Nazi 'SS men')
	if not tail_is_common:
		for i, (rt, nt) in enumerate(hp_pairs[:-1]):
			is_vessel = nt in _AUG_VESSEL_DESIGNATORS
			is_dotted_ss = (nt == 'ss' and '.' in rt)
			is_ship_ss = (
				nt == 'ss'
				and '.' not in rt
				and hp_pairs[i + 1][0][:1].isupper()
				and hp_pairs[i + 1][1] not in _AUG_SS_NAZI_FOLLOWERS
				and last_nt not in _AUG_SS_NAZI_FOLLOWERS
			)
			if is_vessel or is_dotted_ss or is_ship_ss:
				return i

	# 3. Head-initial military/facility proper-name prefixes:
	#    'Operation Cobra' -> 'operation', 'RAF Malta' / 'Squadron RAF France' -> 'raf',
	#    'Hospital Boucicaut' -> 'hospital' (preserving 'operation tent', 'RAF pilot', 'hospital entrance')
	if not tail_is_common:
		if hp_pairs[0][1] == 'operation' and all(tp[0][:1].isupper() for tp in hp_pairs[1:]):
			return 0
		if (
			hp_pairs[0][1] == 'hospital'
			and all(tp[0][:1].isupper() for tp in hp_pairs[1:])
			and last_nt not in _FACILITY_OCCUPATION_OR_PART_FOLLOWERS
		):
			return 0
		for i, (_, nt) in enumerate(hp_pairs[:-1]):
			if (
				nt == 'raf'
				and (i == 0 or hp_pairs[i - 1][1] in {'squadron', 'sqn', 'no'})
				and all(tp[0][:1].isupper() for tp in hp_pairs[i + 1:])
			):
				return i

	# 4. Head-initial facilities ('Hotel Crillon', 'Camp Pontanezan', 'Fort Carroll', 'Mount Vernon')
	for i, (_, nt) in enumerate(hp_pairs):
		if nt in _AUG_HEAD_INITIAL_FACILITIES:
			if i == len(hp_pairs) - 1:
				return i
			if nt in _AUG_GEO_FACILITY_PREFIXES and last_nt in _AUG_TERMINAL_FACILITY_NOUNS:
				continue
			if hp_pairs[i + 1][1] not in _FACILITY_OCCUPATION_OR_PART_FOLLOWERS:
				return i
	return None

def _aug_strip_version_tail(toks: List[str], raw_toks: Optional[List[str]] = None) -> List[str]:
	toks = list(toks)
	raws = list(raw_toks) if raw_toks is not None else None
	stripped_version = False
	while len(toks) > 1:
		raw_last = (_AUG_TRAILING_PUNCT.sub('', raws[-1]) or raws[-1]) if raws is not None else ''
		if bool(_AUG_VERSION_RE.match(toks[-1])) or toks[-1] in _AUG_VERSION_WORDS:
			if toks[-1][0].isdigit() and (
				'/' in toks[-2]
				or (
					re.fullmatch(r'[a-z]{1,3}', toks[-2])
					and toks[-2] not in _AUG_VERSION_MARKERS
					and toks[-2] not in _AUG_COMPOUND_MODEL_EXCLUDE
				)
			):
				break
			toks.pop()
			if raws is not None:
				raws.pop()
			stripped_version = True
			while len(toks) > 1 and toks[-1] in _AUG_VERSION_MARKERS:
				toks.pop()
				if raws is not None:
					raws.pop()
		elif raws is not None and bool(_AUG_BARE_ROMAN_VARIANT_RE.match(raw_last)):
			toks.pop()
			raws.pop()
			stripped_version = True
			while len(toks) > 1 and toks[-1] in _AUG_VERSION_MARKERS:
				toks.pop()
				raws.pop()
		elif len(toks) > 2 and toks[-2] in _AUG_VERSION_MARKERS and (
			any(ch.isdigit() for ch in toks[-1])
			or bool(_AUG_ROMAN_VARIANT_RE.match(toks[-1]))
			or toks[-1] in {'lv', 'vl'}
		):
			toks.pop()
			if raws is not None:
				raws.pop()
			stripped_version = True
			while len(toks) > 1 and toks[-1] in _AUG_VERSION_MARKERS:
				toks.pop()
				if raws is not None:
					raws.pop()
		elif _AUG_SUBVARIANT_RE.match(toks[-1]) and any(ch.isdigit() for ch in toks[-2]) and not _AUG_ORDINAL_OR_YEAR_RE.match(toks[-2]):
			toks.pop()
			if raws is not None:
				raws.pop()
			stripped_version = True
		elif toks[-1] in {'mk', 'ausf'}:
			toks.pop()
			if raws is not None:
				raws.pop()
			stripped_version = True
		else:
			break
	while stripped_version and len(toks) > 1 and toks[-1] in _AUG_ROLE_CODES_AFTER_VERSION:
		toks.pop()
	return toks

def _aug_extract_base_pairs(raw_pairs: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], bool]:
	"""Apply steps 1-4 (preposition cut, spaced-acronym join, version/legal suffix strip, post-positive general, facility head)."""
	cut = len(raw_pairs)
	for i, (_, nt) in enumerate(raw_pairs):
		if i > 0 and nt in _CORE_PREPOSITIONS:
			# Keep single-letter 'X of Y <Noun+>' acronyms intact ('K of C Float', 'K. OF C. AUDITORIUM COLLAPSE')
			if (
				i == 1
				and nt == 'of'
				and len(raw_pairs[0][1]) == 1
				and len(raw_pairs) >= 4
				and len(raw_pairs[2][1]) == 1
			):
				continue
			cut = i
			break
	hp_pairs = raw_pairs[:cut]

	# Collapse spaced single-letter acronyms ('Y M C A', 'A. R. C.', 'R. O. T. C.') before version stripping
	if len(hp_pairs) >= 3 and all(len(nt) == 1 and nt.isalpha() for _, nt in hp_pairs):
		joined_raw = ''.join(rt for rt, _ in hp_pairs)
		joined_norm = ''.join(nt for _, nt in hp_pairs)
		return [(joined_raw, joined_norm)], False

	norm_seq = _aug_strip_version_tail(
		[nt for _, nt in hp_pairs],
		raw_toks=[rt for rt, _ in hp_pairs],
	)
	hp_pairs = hp_pairs[:len(norm_seq)]

	if len(hp_pairs) >= 2 and hp_pairs[-1][1] == 'general' and hp_pairs[-2][1] in _AUG_POSTPOSITIVE_GENERAL_TITLES:
		hp_pairs = hp_pairs[:-1]

	while len(hp_pairs) > 1 and hp_pairs[-1][1] in _AUG_LEGAL_OR_GEN_SUFFIXES:
		hp_pairs = hp_pairs[:-1]

	fac_head_idx = _aug_fac_head_idx(hp_pairs)
	is_fac_initial = False
	if fac_head_idx is not None and fac_head_idx < len(hp_pairs) - 1:
		hp_pairs = hp_pairs[:fac_head_idx + 1]
		is_fac_initial = True

	return hp_pairs, is_fac_initial

def _aug_head_from_pairs(
	hp_pairs: List[Tuple[str, str]],
	raw_fallback: str,
	raw_pairs: Optional[List[Tuple[str, str]]] = None,
) -> Tuple[str, Optional[str]]:
	"""Resolve head token (keeping 1-3 letter + number, slash-unit, or 2-token facet compounds) and optional compound surface."""
	if not hp_pairs:
		return raw_fallback, None
	last_rt, last_nt = hp_pairs[-1]
	if len(hp_pairs) >= 2 and last_nt and last_nt[0].isdigit():
		prev_rt, prev_nt = hp_pairs[-2]
		if '/' in prev_nt:
			clean_prev = _AUG_TRAILING_PUNCT.sub('', prev_rt) or prev_rt
			clean_last = _AUG_TRAILING_PUNCT.sub('', last_rt) or last_rt
			return f"{prev_nt} {last_nt}", f"{clean_prev} {clean_last}"
		if (
			re.fullmatch(r'[a-z]{1,3}', prev_nt)
			and prev_nt not in _CORE_PREPOSITIONS
			and prev_nt not in _AUG_COMPOUND_MODEL_EXCLUDE
			and prev_nt not in _AUG_VERSION_MARKERS
		):
			clean_prev = _AUG_TRAILING_PUNCT.sub('', prev_rt) or prev_rt
			clean_last = _AUG_TRAILING_PUNCT.sub('', last_rt) or last_rt
			return f"{prev_nt}{last_nt}", f"{clean_prev} {clean_last}"
	facet_stem = last_nt if last_nt in _AUG_COMPOUND_HEADS else _stem_token(last_nt)
	if facet_stem in _AUG_COMPOUND_HEADS:
		if len(hp_pairs) >= 2:
			prev_rt, prev_nt = hp_pairs[-2]
			if prev_nt and prev_nt not in _CORE_PREPOSITIONS and prev_nt not in _AUG_FACET_MODIFIER_SKIP:
				clean_prev = _AUG_TRAILING_PUNCT.sub('', prev_rt) or prev_rt
				clean_last = _AUG_TRAILING_PUNCT.sub('', last_rt) or last_rt
				return f"{prev_nt} {facet_stem}", f"{clean_prev} {clean_last}"
		if len(hp_pairs) == 1 and raw_pairs and len(raw_pairs) >= 3 and raw_pairs[1][1] == 'of':
			obj_idx = 2
			while obj_idx < len(raw_pairs) and raw_pairs[obj_idx][1] in _AUG_FACET_MODIFIER_SKIP:
				obj_idx += 1
			if obj_idx < len(raw_pairs) and raw_pairs[obj_idx][1] not in _CORE_PREPOSITIONS:
				end_idx = obj_idx
				while end_idx + 1 < len(raw_pairs) and raw_pairs[end_idx + 1][1] not in _CORE_PREPOSITIONS:
					end_idx += 1
				obj_rt, obj_nt = raw_pairs[end_idx]
				if obj_nt and obj_nt not in _CORE_PREPOSITIONS and obj_nt not in _AUG_FACET_MODIFIER_SKIP:
					clean_obj = _AUG_TRAILING_PUNCT.sub('', obj_rt) or obj_rt
					clean_last = _AUG_TRAILING_PUNCT.sub('', last_rt) or last_rt
					return f"{obj_nt} {facet_stem}", f"{clean_obj} {clean_last}"
	return _AUG_FACILITY_ABBREV_MAP.get(last_nt, last_nt), None

def _aug_appositive_fallback(
	hp_pairs: List[Tuple[str, str]],
	h: str,
	is_fac: bool,
	known_vocab: Optional[set] = None,
	raw_head_counts: Optional[Counter] = None,
	untitled_head_counts: Optional[Counter] = None,
) -> Optional[Tuple[str, List[Tuple[str, str]]]]:
	"""Return (title_head, truncated_pairs) when a personal title precedes a surname, skipping ship prefixes."""
	if is_fac or len(hp_pairs) < 2:
		return None
	if raw_head_counts is not None and untitled_head_counts is not None:
		if not (raw_head_counts[h] == 1 or (raw_head_counts[h] <= 2 and untitled_head_counts[h] == 0)):
			return None
	for i, (_, nt) in enumerate(hp_pairs[:-1]):
		canon_nt = _AUG_TITLE_ABBREV_MAP.get(nt, nt)
		stem_nt = _stem_token(canon_nt)
		if nt not in _AUG_APPOSITIVE_TITLES and stem_nt not in _AUG_APPOSITIVE_TITLES:
			continue
		next_nt = hp_pairs[i + 1][1]
		if (
			(nt in _AUG_COMPOUND_TITLE_MODIFIERS or canon_nt in _AUG_COMPOUND_TITLE_MODIFIERS)
			and (next_nt in _AUG_APPOSITIVE_TITLES or _stem_token(_AUG_TITLE_ABBREV_MAP.get(next_nt, next_nt)) in _AUG_APPOSITIVE_TITLES)
		):
			continue
		if any(pt in _AUG_SHIP_PREFIXES for _, pt in hp_pairs[:i]):
			continue
		tail = hp_pairs[i + 1:]
		if tail and tail[-1][0][:1].isupper() and all(
			(tp[0][:1].isupper() or tp[1] in _AUG_SURNAME_PARTICLES)
			and tp[1] not in _AUG_FACILITY_EVENT_FOLLOWERS
			and not any(ch.isdigit() for ch in tp[1])
			for tp in tail
		):
			target_title = stem_nt if (known_vocab and stem_nt in known_vocab) else canon_nt
			if raw_head_counts is None or raw_head_counts.get(target_title, 0) >= 2 or target_title in _AUG_APPOSITIVE_TITLES:
				return target_title, hp_pairs[:i + 1]
	return None

def _extract_single_syntactic_head(
	label: str,
	known_vocab: Optional[set] = None,
	raw_head_counts: Optional[Counter] = None,
	untitled_head_counts: Optional[Counter] = None,
) -> Tuple[List[str], str]:
	"""
	Extract the syntactic head phrase and normalized head token for a single label.
	Shares normalization rules with _extract_syntactic_head_tokens.
	"""
	raw_pairs = _aug_tokenize_pairs(label)
	if not raw_pairs:
		clean = label.lower().strip() or "unknown"
		return [clean], clean

	hp_pairs, is_fac = _aug_extract_base_pairs(raw_pairs)
	h, _ = _aug_head_from_pairs(hp_pairs, raw_pairs[-1][1], raw_pairs=raw_pairs)

	app = _aug_appositive_fallback(hp_pairs, h, is_fac, known_vocab, raw_head_counts, untitled_head_counts)
	if app is not None:
		h, hp_pairs = app

	stem_h = _stem_token(h)
	if stem_h != h and len(stem_h) >= 3:
		if known_vocab is None or stem_h in known_vocab:
			h = stem_h
			if hp_pairs:
				hp_pairs[-1] = (hp_pairs[-1][0], stem_h)

	return [nt for _, nt in hp_pairs], h

def _extract_syntactic_head_tokens(
	unique_labels: List[str]
) -> Tuple[List[str], Dict[str, str], Dict[str, Any]]:
	"""
	Extract corpus-normalized syntactic head tokens (Embedding Feature Space Augmentation)
	and Step 6 (Canonical Selection).
	"""
	parsed_phrases: List[List[Tuple[str, str]]] = []
	raw_heads: List[str] = []
	fac_initial_flags: List[bool] = []
	surface_counts: Dict[str, Counter] = defaultdict(Counter)
	single_word_vocab: set = set()

	for lbl in unique_labels:
		raw_pairs = _aug_tokenize_pairs(lbl)
		if not raw_pairs:
			parsed_phrases.append([])
			raw_heads.append(lbl.lower().strip() or "unknown")
			fac_initial_flags.append(False)
			continue

		if len(raw_pairs) == 1:
			single_word_vocab.add(raw_pairs[0][1])

		for rt, nt in raw_pairs:
			clean_rt = _AUG_TRAILING_PUNCT.sub('', rt) or rt
			surface_counts[nt][clean_rt] += 1

		hp_pairs, is_fac_initial = _aug_extract_base_pairs(raw_pairs)
		h_raw, comp_surface = _aug_head_from_pairs(hp_pairs, raw_pairs[-1][1], raw_pairs=raw_pairs)
		if comp_surface is not None:
			surface_counts[h_raw][comp_surface] += 1

		fac_initial_flags.append(is_fac_initial)
		parsed_phrases.append(hp_pairs)
		raw_heads.append(h_raw)

	raw_head_counts = Counter(raw_heads)
	known_vocab = set(raw_head_counts.keys()) | single_word_vocab
	untitled_head_counts: Counter = Counter()
	for hp_pairs, h_raw in zip(parsed_phrases, raw_heads):
		has_title = any(
			nt in _AUG_APPOSITIVE_TITLES or _stem_token(nt) in _AUG_APPOSITIVE_TITLES
			for _, nt in hp_pairs[:-1]
		)
		if not has_title:
			untitled_head_counts[h_raw] += 1

	final_heads: List[str] = []
	final_parsed_phrases: List[List[Tuple[str, str]]] = []
	n_appositive_normalized = 0
	n_plural_normalized = 0
	appositive_examples: List[Dict[str, str]] = []
	plural_examples: List[Dict[str, str]] = []

	for idx, (lbl, hp_pairs, h_raw, is_fac) in enumerate(zip(unique_labels, parsed_phrases, raw_heads, fac_initial_flags)):
		h = h_raw
		res_pairs = list(hp_pairs)

		app = _aug_appositive_fallback(hp_pairs, h_raw, is_fac, known_vocab, raw_head_counts, untitled_head_counts)
		if app is not None:
			h, res_pairs = app
			n_appositive_normalized += 1
			if len(appositive_examples) < 10:
				appositive_examples.append({"label": lbl, "from_head": h_raw, "to_head": h})

		# 6. Corpus-aware plural-to-singular normalization ('ambassadors' -> 'ambassador', 'embassies' -> 'embassy')
		stem_h = _stem_token(h)
		if stem_h != h and len(stem_h) >= 3 and stem_h in known_vocab:
			if len(plural_examples) < 10 and h != stem_h:
				plural_examples.append({"label": lbl, "from_head": h, "to_head": stem_h})
			h = stem_h
			if res_pairs:
				res_pairs[-1] = (res_pairs[-1][0], stem_h)
			n_plural_normalized += 1

		final_heads.append(h)
		final_parsed_phrases.append(res_pairs)

	# Preferred surface form for each normalized head token
	head_surface_map: Dict[str, str] = {}
	for h in set(final_heads):
		if h in surface_counts and surface_counts[h]:
			head_surface_map[h] = max(surface_counts[h].items(), key=lambda kv: (kv[1], kv[0]))[0]
		else:
			head_surface_map[h] = h

	head_counts = Counter(final_heads)
	stats = {
		"n_labels": len(unique_labels),
		"n_unique_raw_heads": len(raw_head_counts),
		"n_unique_normalized_heads": len(head_counts),
		"consolidation_factor": round(len(unique_labels) / max(len(head_counts), 1), 2),
		"n_appositive_title_normalized": n_appositive_normalized,
		"n_plural_singular_normalized": n_plural_normalized,
		"top_syntactic_heads": [
			{"head_token": k, "surface": head_surface_map.get(k, k), "count": int(v), "pct": round(v / max(len(unique_labels), 1) * 100, 2)}
			for k, v in head_counts.most_common(15)
		],
		"appositive_examples": appositive_examples[:6],
		"plural_examples": plural_examples[:6],
		"label_to_head": dict(zip(unique_labels, final_heads)),
		"label_to_head_phrase": {lbl: [nt for _, nt in p] for lbl, p in zip(unique_labels, final_parsed_phrases)},
		"raw_head_counts": raw_head_counts,
		"untitled_head_counts": untitled_head_counts,
	}
	return final_heads, head_surface_map, stats

def _print_augmentation_diagnostics(aug_info: Dict[str, Any], cached: bool = False) -> None:
	if not aug_info or not aug_info.get("enabled", False):
		return
	tag = " --(CACHED)--" if cached else ""
	print("\n" + "=" * 110)
	print(f"[HYBRID FEATURE SPACE AUGMENTATION{tag}]")
	print(f"  ├─ Mathematical Model       X_tilde = [ sqrt(1 - β²) · X_full  ||  β · H_head_proj ]  (Direct-Sum Hilbert Space)")
	print(f"  ├─ Subspace Dimensions      Full: {aug_info['base_dim']}D  ⊕  Head: {aug_info['head_subspace_dim']}D  =>  Augmented: {aug_info['augmented_dim']}D")
	print(f"  ├─ Weighting Parameters     β (head_weight) = {aug_info['head_weight']}  |  α = sqrt(1 - β²) = {aug_info['full_weight']}")
	print(f"  ├─ Variance Allocation      Full-Phrase Semantics: {aug_info['full_variance_pct']:.2f}%  |  Syntactic-Head Semantics: {aug_info['head_variance_pct']:.2f}%")
	if "head_anisotropy_before" in aug_info:
		print(
			f"  ├─ Head Space Centering     Anisotropy (mean off-diag head cos): "
			f"{aug_info['head_anisotropy_before']:.4f} -> {aug_info['head_anisotropy_after']:.4f} "
			f"(mean norm={aug_info.get('head_mean_vec_norm', 0.0):.4f})"
		)
	print(f"  ├─ SVD Head Subspace        Retained {aug_info['svd_explained_energy_pct']:.2f}% centered Gram energy in {aug_info['head_subspace_dim']}D (elapsed: {aug_info.get('elapsed_sec', 0.0):.2f}s)")

	h_stats = aug_info.get("head_extraction", {})
	if h_stats:
		print(f"  ├─ Syntactic Head Vocab     {h_stats['n_unique_normalized_heads']:,} unique heads from {h_stats['n_labels']:,} labels ({h_stats['consolidation_factor']}x label-to-head ratio)")
		print(f"  ├─ Linguistic Norm          Plural->Singular: {h_stats['n_plural_singular_normalized']:,}  |  Appositive Title Fallback: {h_stats['n_appositive_title_normalized']:,}")
		print(f"  ├─ Head Embedding Lookup    Indexed in X: {aug_info.get('n_heads_indexed_in_X', 0):,}  |  Encoded on-the-fly: {aug_info.get('n_heads_encoded_on_fly', 0):,}")
		top_heads = h_stats.get("top_syntactic_heads", [])[:10]
		if top_heads:
			top_str = ", ".join(f"{h['head_token']!r}:{h['count']}" for h in top_heads)
			print(f"  ├─ Top Syntactic Heads      {top_str}")

	bench = aug_info.get("disentanglement_benchmark", {})
	if bench and bench.get("n_same_head_pairs", 0) > 0:
		print(f"  └─ Semantic Disentanglement Verification (Same-Head/Diff-Modifier vs. Same-Modifier/Diff-Head):")
		print(f"     ├─ Same-Head / Diff-Modifier ({bench['n_same_head_pairs']:,} pairs)     : Pre-Aug Cosine = {bench['same_head_cos_before']:.4f}  ->  Post-Aug Cosine = {bench['same_head_cos_after']:.4f} ({bench['same_head_delta']:+.4f})")
		print(f"     ├─ Same-Modifier / Diff-Head ({bench['n_same_modifier_pairs']:,} pairs) : Pre-Aug Cosine = {bench['same_modifier_cos_before']:.4f}  ->  Post-Aug Cosine = {bench['same_modifier_cos_after']:.4f} ({bench['same_modifier_delta']:+.4f})")
		print(f"     └─ Entity Separation Margin (SameHead - SameMod) : Pre-Aug = {bench['margin_before']:+.4f}  ->  Post-Aug = {bench['margin_after']:+.4f} (Gain = {bench['margin_gain']:+.4f})")

		examples = bench.get("example_pairs", [])
		if examples:
			print("-" * 115)
			print(f"{'Pairs':<26} {'Label A':<30} {'Label B':<30} {'PreCos':<8} {'PostCos':<8} {'ΔCos'}")
			print("-" * 115)
			for ex in examples:
				print(
					f"{ex['pair_type']:<26} {ex['label_a'][:29]:<30} {ex['label_b'][:29]:<30} "
					f"{ex['cos_before']:<8.4f} {ex['cos_after']:<8.4f} {ex['delta']:+.4f}"
				)
	print("=" * 115)

def _build_augmented_feature_space(
	X: np.ndarray,
	unique_labels: List[str],
	model: SentenceTransformer,
	batch_size: int,
	encode_prompt: Optional[str] = None,
	head_weight: float = 0.45,
	head_subspace_dim: int = 256,
	verbose: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
	"""
	Option B: Embedding Feature Space Augmentation.
	Constructs the orthogonal direct-sum representation:
		X_tilde_i = [ sqrt(1 - β²) * X_i  ||  β * H_head(i) ]
	where X_i is the unit-normalized full-label embedding in R^D and H_head(i)
	is the unit-normalized SVD-compressed syntactic head embedding in R^{d_head}.
	"""
	t0 = time.time()
	n_labels, base_dim = X.shape
	if head_weight <= 0.0 or head_weight >= 1.0:
		info = {
			"enabled": False,
			"head_weight": 0.0,
			"full_weight": 1.0,
			"base_dim": int(base_dim),
			"head_subspace_dim": 0,
			"augmented_dim": int(base_dim),
		}
		return X, info

	# Ensure base X rows are unit L2-normalized
	x_norms = np.linalg.norm(X, axis=1, keepdims=True)
	x_norms = np.where(x_norms == 0, 1.0, x_norms)
	X_unit = (X / x_norms).astype(np.float32, copy=False)

	# 1. Extract corpus-normalized syntactic head tokens
	head_tokens, head_surface_map, head_stats = _extract_syntactic_head_tokens(unique_labels)
	unique_heads = sorted(set(head_tokens))
	head_to_uidx = {h: i for i, h in enumerate(unique_heads)}
	n_unique_heads = len(unique_heads)

	# 2. Resolve head embeddings: 
	# reuse rows from X_unit when head exists as a standalone label, encode missing
	label_lower_to_idx = {lbl.lower(): idx for idx, lbl in enumerate(unique_labels)}
	U_head = np.zeros((n_unique_heads, base_dim), dtype=np.float32)
	missing_uidx: List[int] = []
	missing_surfaces: List[str] = []

	for uidx, h in enumerate(unique_heads):
		surf = head_surface_map.get(h, h)
		if surf.lower() in label_lower_to_idx:
			U_head[uidx] = X_unit[label_lower_to_idx[surf.lower()]]
		elif h in label_lower_to_idx:
			U_head[uidx] = X_unit[label_lower_to_idx[h]]
		else:
			missing_uidx.append(uidx)
			missing_surfaces.append(surf)

	n_indexed_in_X = n_unique_heads - len(missing_uidx)
	n_encoded_on_fly = len(missing_uidx)

	if missing_surfaces:
		encoded_missing = _encode_(model, missing_surfaces, batch_size, encode_prompt)
		m_norms = np.linalg.norm(encoded_missing, axis=1, keepdims=True)
		m_norms = np.where(m_norms == 0, 1.0, m_norms)
		U_head[missing_uidx] = (encoded_missing / m_norms).astype(np.float32)

	# 3. Mean-center U_head to remove the shared LLM/prompt anisotropy cone before SVD compression.
	# Without centering, single-word heads encoded with an instruction prompt share a large mean vector
	# (off-diagonal cosine ~0.85-0.91), preventing distinct heads ('ambassador' vs 'embassy') from separating.
	rng_aniso = np.random.default_rng(42)
	sample_k = min(512, n_unique_heads)
	sample_idx = rng_aniso.choice(n_unique_heads, size=sample_k, replace=False) if n_unique_heads > sample_k else np.arange(n_unique_heads)
	if sample_k > 1:
		G_raw = U_head[sample_idx] @ U_head[sample_idx].T
		head_aniso_before = float((np.sum(G_raw) - sample_k) / (sample_k * (sample_k - 1)))
	else:
		head_aniso_before = 0.0

	if n_unique_heads > 1:
		head_mean_vec = np.mean(U_head, axis=0, keepdims=True)
		head_mean_norm = float(np.linalg.norm(head_mean_vec))
		U_head_centered = U_head - head_mean_vec
		c_norms = np.linalg.norm(U_head_centered, axis=1, keepdims=True)
		c_norms = np.where(c_norms == 0, 1.0, c_norms)
		U_head_centered = (U_head_centered / c_norms).astype(np.float32)
	else:
		head_mean_norm = 0.0
		U_head_centered = U_head.copy()

	# Compress centered head embedding matrix U_head_centered (K, D) -> U_proj (K, d_head) via 2-pass randomized SVD
	d_head = min(int(head_subspace_dim), n_unique_heads, base_dim)
	if d_head < base_dim:
		if n_unique_heads > d_head:
			rng = np.random.default_rng(42)
			oversample = min(16, max(1, n_unique_heads - d_head))
			q_dim = d_head + oversample
			omega = rng.standard_normal((base_dim, q_dim)).astype(np.float32)
			Y = U_head_centered @ omega
			for _ in range(2):
				Q, _ = np.linalg.qr(Y, mode='reduced')
				Z_sub = U_head_centered.T @ Q
				Q_z, _ = np.linalg.qr(Z_sub, mode='reduced')
				Y = U_head_centered @ Q_z
			Q, _ = np.linalg.qr(Y, mode='reduced')
			B = Q.T @ U_head_centered
			_, S_sub, Vt_sub = np.linalg.svd(B, full_matrices=False)
		else:
			# Exact thin SVD when K <= d_head: zero information loss in K dimensions
			_, S_sub, Vt_sub = np.linalg.svd(U_head_centered, full_matrices=False)
		total_energy = float(np.sum(U_head_centered ** 2))
		retained_energy = float(np.sum(S_sub[:d_head] ** 2))
		explained_energy_pct = round(min(100.0, retained_energy / max(total_energy, 1e-12) * 100.0), 2)
		U_proj = (U_head_centered @ Vt_sub[:d_head].T).astype(np.float32)
	else:
		U_proj = U_head_centered.copy()
		d_head = U_proj.shape[1]
		explained_energy_pct = 100.0

	# Unit-normalize projected head vectors so ||H_head(i)||_2 = 1.0
	p_norms = np.linalg.norm(U_proj, axis=1, keepdims=True)
	p_norms = np.where(p_norms == 0, 1.0, p_norms)
	U_proj = (U_proj / p_norms).astype(np.float32)

	if sample_k > 1:
		G_proj = U_proj[sample_idx] @ U_proj[sample_idx].T
		head_aniso_after = float((np.sum(G_proj) - sample_k) / (sample_k * (sample_k - 1)))
	else:
		head_aniso_after = 0.0

	# 4. Assemble X_aug = [ sqrt(1 - β²) * X_unit  ||  β * H_proj ] in R^{D + d_head}
	beta = float(head_weight)
	alpha = float(np.sqrt(max(0.0, 1.0 - beta * beta)))
	head_row_indices = np.array([head_to_uidx[h] for h in head_tokens], dtype=np.int32)

	X_aug = np.empty((n_labels, base_dim + d_head), dtype=np.float32)
	X_aug[:, :base_dim] = alpha * X_unit
	X_aug[:, base_dim:] = beta * U_proj[head_row_indices]

	# 5. Compute Semantic Disentanglement Benchmark (Same-Head/Diff-Mod vs Same-Mod/Diff-Head)
	by_head: Dict[str, List[int]] = defaultdict(list)
	by_modifier: Dict[str, List[int]] = defaultdict(list)
	for idx, (lbl, h) in enumerate(zip(unique_labels, head_tokens)):
		toks = [_aug_norm_token(t) for t in lbl.split() if _aug_norm_token(t)]
		if len(toks) == 2 and toks[1] != toks[0]:
			by_head[h].append(idx)
			by_modifier[toks[0]].append(idx)

	rng_bench = np.random.default_rng(42)
	same_head_pairs: List[Tuple[int, int]] = []
	for h, idxs in by_head.items():
		if len(idxs) >= 2:
			for _ in range(min(6, len(idxs))):
				i1, i2 = rng_bench.choice(idxs, size=2, replace=False)
				if unique_labels[i1].split()[0].lower() != unique_labels[i2].split()[0].lower():
					same_head_pairs.append((int(i1), int(i2)))
					if len(same_head_pairs) >= 1500:
						break
		if len(same_head_pairs) >= 1500:
			break

	same_mod_pairs: List[Tuple[int, int]] = []
	for mod, idxs in by_modifier.items():
		if len(idxs) >= 2:
			for a_i in range(len(idxs)):
				for b_i in range(a_i + 1, min(len(idxs), a_i + 4)):
					i1, i2 = idxs[a_i], idxs[b_i]
					if head_tokens[i1] != head_tokens[i2]:
						same_mod_pairs.append((int(i1), int(i2)))
						if len(same_mod_pairs) >= 1500:
							break
				if len(same_mod_pairs) >= 1500:
					break
		if len(same_mod_pairs) >= 1500:
			break

	def _eval_pairs(pairs: List[Tuple[int, int]]) -> Tuple[float, float]:
		if not pairs:
			return 0.0, 0.0
		p_arr = np.array(pairs, dtype=np.int32)
		idx_a, idx_b = p_arr[:, 0], p_arr[:, 1]
		cos_before = np.sum(X_unit[idx_a] * X_unit[idx_b], axis=1)
		cos_after = np.sum(X_aug[idx_a] * X_aug[idx_b], axis=1)
		return float(np.mean(cos_before)), float(np.mean(cos_after))

	sh_before, sh_after = _eval_pairs(same_head_pairs)
	sm_before, sm_after = _eval_pairs(same_mod_pairs)

	# Collect illustrative example pairs (prioritizing diplomatic/institutional pairs if present)
	example_pairs: List[Dict[str, Any]] = []
	target_Anchors = [
		("Same-Modifier / Diff-Head", "Cuban Ambassador", "Cuban Embassy"),
		("Same-Modifier / Diff-Head", "German Ambassador", "German Embassy"),
		("Same-Modifier / Diff-Head", "Turkish Ambassador", "Turkish Embassy"),
		("Same-Head / Diff-Modifier", "Cuban Ambassador", "Brazilian Ambassador"),
		("Same-Head / Diff-Modifier", "Cuban Embassy", "Peruvian Embassy"),
		("Same-Head / Diff-Modifier", "German Ambassador", "French Ambassador"),
	]
	for ptype, la, lb in target_Anchors:
		ia = label_lower_to_idx.get(la.lower())
		ib = label_lower_to_idx.get(lb.lower())
		if ia is not None and ib is not None:
			cb = float(np.dot(X_unit[ia], X_unit[ib]))
			ca = float(np.dot(X_aug[ia], X_aug[ib]))
			ex_pair = {
				"pair_type": ptype,
				"label_a": unique_labels[ia],
				"label_b": unique_labels[ib],
				"head_a": head_tokens[ia],
				"head_b": head_tokens[ib],
				"cos_before": round(cb, 4),
				"cos_after": round(ca, 4),
				"delta": round(ca - cb, 4),
			}
			example_pairs.append(ex_pair)

	if len(example_pairs) < 4:
		for ptype, plist in [("Same-Modifier / Diff-Head", same_mod_pairs[:3]), ("Same-Head / Diff-Modifier", same_head_pairs[:3])]:
			for ia, ib in plist:
				cb = float(np.dot(X_unit[ia], X_unit[ib]))
				ca = float(np.dot(X_aug[ia], X_aug[ib]))
				ex_pair = {
					"pair_type": ptype,
					"label_a": unique_labels[ia],
					"label_b": unique_labels[ib],
					"head_a": head_tokens[ia],
					"head_b": head_tokens[ib],
					"cos_before": round(cb, 4),
					"cos_after": round(ca, 4),
					"delta": round(ca - cb, 4),
				}
				example_pairs.append(ex_pair)

	elapsed = round(time.time() - t0, 2)
	aug_info = {
		"enabled": True,
		"method": "direct_sum_syntactic_head_augmentation",
		"head_weight": beta,
		"full_weight": alpha,
		"full_variance_pct": alpha * alpha * 100.0,
		"head_variance_pct": beta * beta * 100.0,
		"base_dim": int(base_dim),
		"head_subspace_dim": int(d_head),
		"augmented_dim": int(base_dim + d_head),
		"head_mean_centered": True,
		"head_mean_vec_norm": head_mean_norm,
		"head_anisotropy_before": head_aniso_before,
		"head_anisotropy_after": head_aniso_after,
		"svd_explained_energy_pct": explained_energy_pct,
		"n_heads_indexed_in_X": int(n_indexed_in_X),
		"n_heads_encoded_on_fly": int(n_encoded_on_fly),
		"elapsed_sec": elapsed,
		"head_extraction": head_stats,
		"disentanglement_benchmark": {
			"n_same_head_pairs": len(same_head_pairs),
			"n_same_modifier_pairs": len(same_mod_pairs),
			"same_head_cos_before": sh_before,
			"same_head_cos_after": sh_after,
			"same_head_delta": sh_after - sh_before,
			"same_modifier_cos_before": sm_before,
			"same_modifier_cos_after": sm_after,
			"same_modifier_delta": sm_after - sm_before,
			"margin_before": sh_before - sm_before,
			"margin_after": sh_after - sm_after,
			"margin_gain": (sh_after - sm_after) - (sh_before - sm_before),
			"example_pairs": example_pairs,
		},
	}

	if verbose:
		_print_augmentation_diagnostics(aug_info, cached=False)

	return X_aug, aug_info

def _compute_linkage(
	X: np.ndarray, 
	linkage_method: str, 
	distance_metric: str, 
	verbose: bool = False
) -> np.ndarray:

	if linkage_method == "ward":
		if use_fastcluster:
			if verbose:
				print(f"[COMPUTE LINKAGE] {linkage_method} distance_metric: euclidean (fastcluster) {X.shape} (takes a while...)")
			return fastcluster.linkage(X, method=linkage_method, metric='euclidean')
		else:
			return linkage(X, method='ward', metric='euclidean')

	if distance_metric == "cosine":
		distance_matrix = np.clip(1 - (X @ X.T), 0, 2)
		np.fill_diagonal(distance_matrix, 0)
		condensed_dist = squareform(distance_matrix, checks=False)
		
		if verbose:
			print(f"[LINKAGE] {linkage_method} linkage with {distance_metric} distance")
		
		return fastcluster.linkage(condensed_dist, method=linkage_method) if use_fastcluster \
			else scipy.cluster.hierarchy.linkage(condensed_dist, method=linkage_method)

	if distance_metric == "euclidean":
		if verbose:
			print(f"[LINKAGE] {linkage_method} linkage with {distance_metric} distance")
		return fastcluster.linkage(X, method=linkage_method, metric='euclidean') if use_fastcluster \
			else scipy.cluster.hierarchy.linkage(X, method=linkage_method, metric='euclidean')
	
	raise ValueError(f"Unsupported distance metric: {distance_metric}")

def _caching(
	clusters_fname: str,
	model: SentenceTransformer,
	linkage_method: str,
	distance_metric: str,
	unique_labels: List[str],
	encode_prompt: Optional[str] = None,
	head_augmentation_weight: float = 0.45,
	head_subspace_dim: int = 256,
	verbose: bool = False,
) -> Tuple[str, str]:

	model_id = model.model_card_data.base_model 
	dtype = next(model.parameters()).dtype

	# Canonical representation of the label set
	label_blob = "\x1f".join(unique_labels)
	label_hash = hashlib.sha1(
			label_blob.encode("utf-8")
	).hexdigest()[:16]
	
	# Full cache key for raw embeddings X
	# The prompt changes every embedding, so it is part of the key. It is added ONLY when set:
	# with encode_prompt=None the key is byte-for-byte what it was, so existing X caches stay valid.
	key_parts = [
		model_id, 
		str(dtype), 
		linkage_method, 
		distance_metric
	]

	if encode_prompt:
		key_parts.append("PROMPT:" + encode_prompt)

	key_parts.append(label_blob)
	cache_blob = "\x1f".join(key_parts)
	
	key = hashlib.sha1(
		cache_blob.encode("utf-8")
	).hexdigest()[:16]
	
	stem = os.path.join(
		os.path.dirname(clusters_fname) or ".",
		f"cache_{key}"
	)
	
	x_path = stem + "_embeddings_X.npy"
	if head_augmentation_weight and head_augmentation_weight > 0.0:
		z_path = f"{stem}_headaug_centered_w{head_augmentation_weight:.2f}_d{head_subspace_dim}_linkage_Z.npy"
	else:
		z_path = stem + "_linkage_Z.npy"
	
	if verbose:
		print(f"[CACHE]")
		print(f"  ├─ model          {model_id}")
		print(f"  ├─ dtype          {dtype}")
		print(f"  ├─ linkage        {linkage_method}")
		print(f"  ├─ distance       {distance_metric}")
		print(f"  ├─ encode prompt  {encode_prompt!r}")
		print(f"  ├─ head aug (β)   {head_augmentation_weight:.2f} (subspace_dim={head_subspace_dim})")
		print(f"  ├─ labels         {len(unique_labels)}")
		print(f"  ├─ label hash     {label_hash}")
		print(f"  ├─ cache key      {key}")
		print(f"  ├─ x_path exists  {os.path.exists(x_path)}")
		print(f"  ├─ z_path exists  {os.path.exists(z_path)}")
		print(f"  ├─ embeddings     {x_path}")
		print(f"  └─ linkage        {z_path}")
	
	return x_path, z_path

def _save_npy_atomic(path: str, arr: np.ndarray) -> None:
	os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
	tmp = path + ".tmp.npy"
	try:
		np.save(tmp, arr)
		os.replace(tmp, path)
	except Exception:
		if os.path.exists(tmp):
			try:
				os.remove(tmp)
			except OSError:
				pass
		raise

def _save_cache_manifest(
	x_path: str,
	model_id: str,
	dtype: Any,
	distance_metric: str,
	unique_labels: List[str],
	embedding_shape: tuple,
	embedding_dtype: Any,
	linkage_method: str,
	encode_prompt: Optional[str]=None,
	feature_space_augmentation: Optional[Dict[str, Any]]=None,
	verbose: bool=False,
) -> str:
	manifest_path = x_path.replace("_embeddings_X.npy", "_manifest.json")
	
	label_hash = hashlib.sha1(
		"\x1f".join(unique_labels).encode("utf-8")
	).hexdigest()
	
	manifest = {
		"model_id": model_id,
		"dtype": str(dtype),
		"linkage_method": linkage_method,
		"distance_metric": distance_metric,
		"n_labels": len(unique_labels),
		"label_hash": label_hash,
		"embedding_shape": list(embedding_shape),
		"embedding_dtype": str(embedding_dtype),
		"encode_prompt": encode_prompt,
		"feature_space_augmentation": feature_space_augmentation,
		"created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
	}
	
	if verbose:
		print(json.dumps(manifest, indent=2))

	tmp_path = manifest_path + ".tmp"
	
	try:
		with open(tmp_path, "w", encoding="utf-8") as f:
			json.dump(manifest, f, indent=2)
		os.replace(tmp_path, manifest_path)
	except Exception:
		if os.path.exists(tmp_path):
			try:
				os.remove(tmp_path)
			except OSError:
				pass
		raise
	
	return manifest_path

def get_clustering_artifacts(
	clusters_fname: str,
	unique_labels: List[str],
	model: SentenceTransformer,
	batch_size: int,
	linkage_method: str,
	distance_metric: str,
	use_cache: bool = True,
	encode_prompt: Optional[str] = None,
	head_augmentation_weight: float = 0.45,
	head_subspace_dim: int = 256,
	return_augmentation_info: bool = False,
	verbose: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
	"""
	Load cached embeddings/linkage when valid; otherwise compute and
	independently cache each artifact.

	When head_augmentation_weight > 0, constructs the Option B Hybrid Feature Space
	Augmentation X_tilde = [sqrt(1 - β²) X || β H_head] prior to computing the
	hierarchical linkage Z, while returning the un-distorted base embeddings X
	for downstream similarity evaluation and canonical selection.
	"""
	model_id = model.model_card_data.base_model 
	dtype = next(model.parameters()).dtype

	x_path, z_path = _caching(
		clusters_fname=clusters_fname,
		model=model,
		linkage_method=linkage_method,
		distance_metric=distance_metric,
		unique_labels=unique_labels,
		encode_prompt=encode_prompt,
		head_augmentation_weight=head_augmentation_weight,
		head_subspace_dim=head_subspace_dim,
		verbose=verbose,
	)
	z_aug_meta_path = z_path.replace("_linkage_Z.npy", "_augmentation_meta.json")

	X = None
	Z = None
	augmentation_info: Dict[str, Any] = {
		"enabled": bool(head_augmentation_weight and head_augmentation_weight > 0.0),
		"head_weight": float(head_augmentation_weight or 0.0),
		"head_subspace_dim": int(head_subspace_dim),
	}

	n_labels = len(unique_labels)

	# STEP 1: LOAD / COMPUTE EMBEDDINGS
	if use_cache and os.path.exists(x_path):

		if verbose:
			print(f"\n[CACHE HIT] Embeddings {x_path}")

		try:
			X = np.load(x_path, mmap_mode=None)

			expected_rows = n_labels

			if X.ndim != 2 or X.shape[0] != expected_rows:
				if verbose:
					print(
						f"[CACHE MISS] embedding shape mismatch: "
						f"{X.shape} vs expected "
						f"({expected_rows}, embedding_dim)"
					)
				X = None

			else:
				_validate_embeddings(X, unique_labels)

				if verbose:
					print(
						f"[CACHE HIT] embeddings: "
						f"{X.shape} {X.dtype} "
						f"({X.nbytes / 1e6:.2f} MB)"
					)

		except Exception as e:
			print(
				f"[CACHE] Failed to load embeddings "
				f"({type(e).__name__}: {e})"
			)
			X = None

	if X is None:

		if verbose:
			print(f"\n[EMBEDDING] {n_labels} unique labels...")

		t0 = time.time()

		X = _encode_(model, unique_labels, batch_size, encode_prompt)

		_validate_embeddings(X, unique_labels)

		if verbose:
			print(f"[EMBEDDING] {type(X)} {X.shape} {X.dtype} ({X.nbytes / 1e6:.2f} MB)")
			print(f"[EMBEDDING] Encoding time: {time.time() - t0:.1f} sec")

		if use_cache:
			_save_npy_atomic(x_path, X)
			manifest_path = _save_cache_manifest(
				x_path=x_path,
				model_id=model_id,
				dtype=dtype,
				linkage_method=linkage_method,
				distance_metric=distance_metric,
				unique_labels=unique_labels,
				embedding_shape=X.shape,
				embedding_dtype=X.dtype,
				encode_prompt=encode_prompt,
				verbose=verbose,
			)

			if verbose:
				print(f"[CACHE SAVE] embeddings: {x_path}  ({X.nbytes / 1e6:.2f} MB)")
				print(f"[CACHE SAVE] manifest  : {manifest_path}")

	# STEP 2: LOAD / COMPUTE LINKAGE
	if use_cache and os.path.exists(z_path):

		if verbose:
			print(f"\n[CACHE HIT] Linkage {z_path}")

		try:
			Z = np.load(z_path)

			expected_shape = (n_labels - 1, 4)

			if Z.shape != expected_shape:

				if verbose:
					print(
						f"[CACHE MISS] linkage shape mismatch: "
						f"{Z.shape} vs expected {expected_shape}"
					)

				Z = None

			else:
				if verbose:
					print(f"[CACHE HIT] linkage: {Z.shape} {Z.dtype} ({Z.nbytes / 1e6:.2f} MB)")
				if os.path.exists(z_aug_meta_path):
					try:
						with open(z_aug_meta_path, "r", encoding="utf-8") as f:
							augmentation_info = json.load(f)
						if verbose:
							_print_augmentation_diagnostics(augmentation_info, cached=True)
					except Exception as e:
						if verbose:
							print(f"[CACHE] Warning: could not read {z_aug_meta_path}: {e}")

		except Exception as e:
			print(f"[CACHE] Failed to load linkage ({type(e).__name__}: {e})")
			Z = None

	if Z is None:
		if head_augmentation_weight and head_augmentation_weight > 0.0:
			X_for_linkage, augmentation_info = _build_augmented_feature_space(
				X=X,
				unique_labels=unique_labels,
				model=model,
				batch_size=batch_size,
				encode_prompt=encode_prompt,
				head_weight=head_augmentation_weight,
				head_subspace_dim=head_subspace_dim,
				verbose=verbose,
			)
		else:
			X_for_linkage = X
			augmentation_info = {
				"enabled": False,
				"head_weight": 0.0,
				"full_weight": 1.0,
				"base_dim": int(X.shape[1]),
				"head_subspace_dim": 0,
				"augmented_dim": int(X.shape[1]),
			}

		t0 = time.time()

		Z = _compute_linkage(X_for_linkage, linkage_method, distance_metric, verbose=verbose)

		if X_for_linkage is not X:
			del X_for_linkage

		if verbose:
			print(
				f"[LINKAGE] Z[{linkage_method}] "
				f"{type(Z)} {Z.shape} {Z.dtype} "
				f"{Z.strides} {Z.itemsize} {Z.nbytes} "
				f"| {time.time() - t0:.1f} sec"
			)

		if use_cache:
			_save_npy_atomic(z_path, Z)
			try:
				with open(z_aug_meta_path, "w", encoding="utf-8") as f:
					json.dump(augmentation_info, f, indent=2, ensure_ascii=False, default=_json_default)
			except Exception as e:
				if verbose:
					print(f"[CACHE] Warning: failed to save augmentation metadata {z_aug_meta_path}: {e}")

			if verbose:
				print(f"[CACHE SAVE] linkage {z_path} ({Z.nbytes / 1e6:.2f} MB)")
				print(f"[CACHE SAVE] aug meta {z_aug_meta_path}")

	if return_augmentation_info:
		return X, Z, augmentation_info

	return X, Z

def _build_case_registry(original_label_counts: Dict[str, int]) -> Dict[str, str]:
	"""
	Build a lowercase -> preferred-surface-form registry from the corpus-wide
	label frequency dict.

	Since original_label_counts is built from documents that already passed
	through _normalize_label_case() upstream (in cluster() Step 1), there
	should be at most one real surface form per lowercase key already. This
	function guards against the rare case where two forms slip through
	(e.g. if this function is called with pre-fold data) by keeping the
	higher-frequency form.

	Parameters
	----------
	original_label_counts : Dict[str, int]
		Corpus-wide frequency of every real (case-folded) label.

	Returns
	-------
	Dict[str, str]
		{lowercase_key: preferred_surface_form}
	"""
	registry: Dict[str, str] = {}
	for label, freq in original_label_counts.items():
		key = label.lower()
		if key not in registry:
			registry[key] = label
		else:
			# Guard: keep whichever surface form has higher corpus frequency
			existing_freq = original_label_counts.get(registry[key], 0)
			if freq > existing_freq:
				registry[key] = label
	return registry

def _normalize_label_case(
	documents: List[List[str]],
	verbose: bool = False,
) -> List[List[str]]:
	"""
	Collapse case-only duplicate labels ('trench' / 'Trench' / 'TRENCH')
	into a single winning surface form, BEFORE `unique_labels` is computed
	in cluster().
	Why this is needed
	------------------
	cluster() Step 1 deduplicates case-SENSITIVELY:
			documents.append(list(set(lbl for lbl in doc if lbl is not None)))
			unique_labels = sorted(set(label for doc in documents for label in doc))
	Neither `set()` nor `sorted(set(...))` folds case, so 'trench' and
	'Trench' survive as two distinct unique labels.  Each then gets its own
	row in the embedding matrix X, its own leaf in the linkage matrix, and —
	worse — each contributes a separate (smaller) entry to label_freq_dict
	(STEP 5 of cluster()), weakening the frequency signal that
	assign_canonical_labels() relies on to pick cluster representatives.
	Why not blanket .lower()
	-----------------------
	Lowercasing everything would destroy meaningful capitalisation that
	canonical selection depends on ('Ausf', 'GR Mk', 'Constitution', proper
	nouns like 'Pepperell').  Instead, surface forms are grouped by their
	lowercase key and the most frequent REAL surface form in each group
	becomes the representative; every occurrence is rewritten to it.
	Determinism guarantees (reproducibility)
	-----------------------------------------
	1. Pass 1 counts frequencies — an order-free sum over documents.
	2. Pass 2 iterates surfaces in SORTED order, so group construction,
		 dict insertion order, and the verbose printout are functions of
		 input CONTENT only — immune to the hash-randomised per-document
		 label order produced by `list(set(...))` upstream (PYTHONHASHSEED).
	3. Pass 3 picks winners with a TOTAL-order key (frequency, surface).
		 Within a group all surfaces are distinct strings, so no two keys
		 can tie: the argmax is unique and cannot depend on iteration order.
		 Frequency ties are broken by the LEXICOGRAPHICALLY GREATEST surface
		 (under ASCII, lowercase > uppercase, so 'trench' beats 'Trench').
	4. Pass 4 output is a pure function of the input's content and
		 per-document order (first-occurrence order is preserved).
	What this function canNOT do
	-----------------------------
	It cannot create or destroy surface forms: the distinct raw string
	count (printed as "raw surface forms") is fixed by the caller's input.
	A run-to-run difference in that number therefore PROVES the input
	changed upstream — use the verbose block as a cheap drift detector.
	Parameters
	----------
	documents : List[List[str]]
			Per-sample label lists, expected to be None-filtered and per-doc
			deduplicated (case-sensitively) by cluster() Step 1.  A defensive
			Pass 0 additionally drops non-string / empty / whitespace-only
			labels in case that contract is violated (e.g. by a CSV round-trip).
	verbose : bool
			Print a reproducible summary of the fold (sorted examples, capped).
	Returns
	-------
	List[List[str]]
			Same number of documents; every label replaced by its group's
			winning surface form; each document re-deduplicated, ordered by
			first occurrence of each winner (documents may shrink: invalid
			labels dropped, case-variants collapsed onto one entry).
	"""

	# ── Pass 0 (defensive): enforce the input contract ───────────────────
	# cluster() Step 1 filters None, but a CSV round-trip can smuggle in
	# NaN floats or whitespace-only strings.  Dropping them here — with a
	# count, so nothing disappears silently — keeps the frequency counts
	# and the embeddings honest.  Note: surfaces are NOT stripped;
	# ' trench' stays ' trench' — only unusable labels are removed.
	if verbose:
		print(f"\n[CASE NORMALISATION]")
		print(f"  ├─ documents: {type(documents)} {len(documents)} {type(documents[0])} {len(documents[0])} {documents[0]}")
	clean_documents: List[List[str]] = []
	n_invalid = 0
	for doc in documents:
		kept = [lbl for lbl in doc if isinstance(lbl, str) and lbl.strip()]
		n_invalid += len(doc) - len(kept)
		clean_documents.append(kept)
	if n_invalid and verbose:
		print(f"[CASE NORMALISATION] dropped {n_invalid} non-string/empty label(s)")
	documents = clean_documents

	# ── Pass 1: corpus-wide surface-form frequency (order-free) ──────────
	# Counted once per document occurrence, matching label_freq_dict in
	# cluster() STEP 5 (input is per-doc deduped, so this equals "number of
	# documents containing the surface").  Counted BEFORE folding:
	# 'trench' and 'Trench' accrue separate frequencies, which Pass 3
	# then compares to elect the winner.
	surface_freq: Dict[str, int] = {}
	for doc in documents:
			for lbl in doc:
					surface_freq[lbl] = surface_freq.get(lbl, 0) + 1

	# ── Pass 2: group surface forms by lowercase key (SORTED iteration) ──
	# Iterating sorted(surface_freq) instead of the dict's insertion order
	# makes group construction AND the verbose example printout fully
	# deterministic.  This matters: the per-document label order upstream
	# comes from `list(set(...))`, which is hash-randomised per process —
	# without this sort, the log churns between runs (example lines swap
	# places) and log diffs become useless for spotting real input drift.
	#
	# str.lower() (not casefold()): sufficient for the ASCII English labels
	# in this corpus; casefold's extra aggressiveness ('ß'->'ss') is not
	# needed and would alter grouping for non-ASCII text.
	case_groups: Dict[str, List[str]] = {}
	for surface in sorted(surface_freq):
			case_groups.setdefault(surface.lower(), []).append(surface)

	# ── Pass 3: elect one winning surface form per group ─────────────────
	# Highest raw frequency wins; ties broken by the lexicographically
	# GREATEST surface (max() over the tuple (frequency, surface); ASCII
	# lowercase code points > uppercase, so 'trench' beats 'Trench').
	# Surfaces within a group are unique strings => the key is a total
	# order => the argmax is unique => the winner is iteration-order-
	# independent.  This is the core reproducibility property of the fold.
	#
	# sorted(case_groups) is redundant determinism-wise (insertion order is
	# already fixed by Pass 2) but keeps this pass self-evidently
	# order-independent even if Pass 2 is edited later.
	winner_map: Dict[str, str] = {}
	collapsed_groups = 0
	for key in sorted(case_groups):
		surfaces = case_groups[key]
		if len(surfaces) == 1:
			# No case variants: identity mapping, so Pass 4 can look up
			# every label unconditionally.
			winner_map[surfaces[0]] = surfaces[0]
			continue
		collapsed_groups += 1
		winner = max(surfaces, key=lambda s: (surface_freq[s], s))
		for s in surfaces:
			winner_map[s] = winner

	# ── Pass 4: rewrite every document, RE-DEDUPLICATING on the way ──────
	# Two jobs, one comprehension:
	#
	#  (a) REPLACE each label with its group winner.
	#  (b) RE-DEDUP each document.  The upstream per-doc dedup in
	#      cluster() was case-SENSITIVE, so a document holding both
	#      'Trench' and 'trench' (e.g. human annotation + LLM keywords
	#      disagreeing on casing) would collapse to
	#      ['trench', 'trench'] after mapping.  Left in, that double-counts
	#      in label_freq_dict (STEP 5) and skews the frequency signal used
	#      by assign_canonical_labels().
	#
	# dict.fromkeys() removes duplicates while preserving FIRST-OCCURRENCE
	# order — deterministic given the input document's order, and O(n).
	normalized_documents: List[List[str]] = [
		list(dict.fromkeys(winner_map[lbl] for lbl in doc))
		for doc in documents
	]
	if verbose:
		n_before = len(surface_freq)             # distinct RAW surface forms
		n_after = len(set(winner_map.values()))  # distinct post-fold labels
		print(f"  ├─ {n_before:,} raw surface forms")
		print(f"  └─ Case-duplicate groups collapsed: {collapsed_groups:,}")

		if n_after < n_before:
			print(f"  Unique labels after fold: {n_after:,} (was {n_before:,})")
		if collapsed_groups > 0:
			examples = sorted(
				(surfaces, winner_map[surfaces[0]])
				for surfaces in case_groups.values()
				if len(surfaces) > 1
			)
			for surfaces, winner in examples:
				print(f"\t{surfaces} -> {repr(winner)}")

	return normalized_documents

def _check_json_csv_consistency(df: pd.DataFrame, json_path: str, verbose: bool = False) -> list:
	with open(json_path, encoding="utf-8") as f:
		js_canon = {c["cluster_id"]: c["canonical"] for c in json.load(f)["clusters"]}
	csv_canon = df[~df["is_injected"]].groupby("cluster")["canonical"].first().to_dict()
	mismatch = [(cid, js_canon[cid], csv_canon.get(cid)) for cid in js_canon if csv_canon.get(cid) != js_canon[cid]]

	if verbose:
		print(
			f"[CONSISTENCY] JSON vs CSV mismatches: {len(mismatch)} | distinct canonicals "
			f"JSON {len(set(js_canon.values()))}, CSV {len(set(csv_canon.values()))}"
		)
	
	return mismatch

def dissolve_low_cohesion_clusters(
	df,
	embeddings,
	threshold=0.5,
	verbose=True
):
		"""
		Dissolve clusters with intra-similarity < threshold.
		Ensures cluster IDs remain contiguous (0, 1, 2, ..., n-1).
		"""
		
		if verbose:
				print(f"\n[DISSOLUTION] Analyzing clusters...")
				print(f"  Threshold: {threshold}")
		
		clusters_to_dissolve = list()
		
		# Find low cohesion clusters
		for cluster_id in df['cluster'].unique():
				cluster_mask = df['cluster'] == cluster_id
				cluster_size = cluster_mask.sum()
				
				if cluster_size < 2:
						continue
				
				clustered_labels = df[cluster_mask]['label'].tolist()
				cluster_indices = df[cluster_mask].index.tolist()
				cluster_embeddings = embeddings[cluster_indices]
				
				sim_matrix = sklearn.metrics.pairwise.cosine_similarity(cluster_embeddings)
				n = len(cluster_embeddings)
				intra_sim = (sim_matrix.sum() - n) / (n * (n - 1))
				
				if intra_sim < threshold:
						clusters_to_dissolve.append({
								'cluster_id': cluster_id,
								'size': cluster_size,
								'intra_sim': intra_sim,
								'labels': clustered_labels
						})
		
		if verbose:
				print(f"\n[DISSOLUTION] Found {len(clusters_to_dissolve)} low cohesion clusters")
				print(f"  Total labels affected: {sum(c['size'] for c in clusters_to_dissolve)}")
		
		if len(clusters_to_dissolve) == 0:
				print("\n✅ No low cohesion clusters found. Nothing to dissolve.")
				return df
		
		# Get next available cluster ID
		max_cluster_id = df['cluster'].max()
		next_cluster_id = max_cluster_id + 1
		
		if verbose:
				print(f"\n[DISSOLVING] Reassigning labels to new clusters...")
		
		# Dissolve each low cohesion cluster
		for cluster_info in clusters_to_dissolve:
				cluster_id = cluster_info['cluster_id']
				cluster_mask = df['cluster'] == cluster_id
				
				for idx in df[cluster_mask].index:
						label_name = df.loc[idx, 'label']
						df.loc[idx, 'cluster'] = next_cluster_id
						df.loc[idx, 'canonical'] = label_name
						next_cluster_id += 1
		
		if verbose:
				print(f"\n[RE-INDEXING] Making cluster IDs contiguous...")
		
		unique_clusters = sorted(df['cluster'].unique())
		cluster_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_clusters)}
		
		df['cluster'] = df['cluster'].map(cluster_mapping)
		
		# statistics
		old_n_clusters = max_cluster_id + 1
		new_n_clusters = df['cluster'].nunique()
		old_consolidation = len(df) / old_n_clusters
		new_consolidation = len(df) / new_n_clusters
		
		if verbose:
				print(f"\n[RESULTS]")
				print(f"  Old clusters: {old_n_clusters:,}")
				print(f"  New clusters: {new_n_clusters:,}")
				print(f"  Change: +{new_n_clusters - old_n_clusters:,}")
				print(f"  Old consolidation: {old_consolidation:.2f}x")
				print(f"  New consolidation: {new_consolidation:.2f}x")
				print(f"  Cluster ID range: 0 to {df['cluster'].max()} (contiguous: {df['cluster'].max() == new_n_clusters - 1})")
				print(f"\n✅ Dissolution complete!")
		
		return df

def fix_poor_canonical_clusters(
	df,
	embeddings,
	threshold=0.60,
	verbose=True
):
	print(f"\n[FIX POOR CANONICAL] Threshold: {threshold}")
	
	# Identify poor canonical clusters
	poor_canonical_clusters = list()
	
	for cluster_id in df['cluster'].unique():
		cluster_mask = df['cluster'] == cluster_id
		clustered_labels = df[cluster_mask]['label'].tolist()
		cluster_size = len(clustered_labels)
		
		if cluster_size < 2:
			continue
		
		cluster_indices = df[cluster_mask].index.tolist()
		cluster_embeddings = embeddings[cluster_indices]
		
		# Get current canonical
		current_canonical = df[cluster_mask]['canonical'].iloc[0]
		canonical_idx = clustered_labels.index(current_canonical)
		canonical_emb = cluster_embeddings[canonical_idx].reshape(1, -1)
		
		# Compute representativeness (avg similarity to all members)
		canonical_rep = sklearn.metrics.pairwise.cosine_similarity(canonical_emb, cluster_embeddings).mean()
		
		if canonical_rep < threshold:
			poor_canonical_clusters.append(
				{
					'cluster_id': cluster_id,
					'current_canonical': current_canonical,
					'representativeness': canonical_rep,
					'size': cluster_size,
					'labels': clustered_labels
				}
			)
	
	if verbose:
		print(f"  Found {len(poor_canonical_clusters)} clusters with poor canonical")
	
	if len(poor_canonical_clusters) == 0:
		print("  ✓ All canonical labels are representative!")
		return df
	
	# Re-select canonical for each poor cluster
	fixed_count = 0
	
	for cluster_info in poor_canonical_clusters:
		cluster_id = cluster_info['cluster_id']
		clustered_labels = cluster_info['labels']
		old_canonical = cluster_info['current_canonical']
		
		cluster_mask = df['cluster'] == cluster_id
		cluster_indices = df[cluster_mask].index.tolist()
		cluster_embeddings = embeddings[cluster_indices]
		
		# Method 1: Centroid-nearest (most representative)
		centroid = cluster_embeddings.mean(axis=0, keepdims=True)
		similarities = sklearn.metrics.pairwise.cosine_similarity(centroid, cluster_embeddings)[0]
		best_idx = similarities.argmax()
		new_canonical = clustered_labels[best_idx]
		new_rep = similarities[best_idx]
		
		# Update canonical in dataframe
		df.loc[cluster_mask, 'canonical'] = new_canonical
		
		fixed_count += 1
		
		if verbose:
			print(f"\nCluster {cluster_id} ({len(clustered_labels)} labels):")
			print(f"\tOld: '{old_canonical}' (rep={cluster_info['representativeness']:.4f})")
			print(f"\tNew: '{new_canonical}' (rep={new_rep:.4f})")
			print(f"\tImprovement: {(new_rep - cluster_info['representativeness']):.4f}")
			print(f"\tLabels: {clustered_labels}")
	
	if verbose:
		print(f"\n✓ Fixed {fixed_count} clusters")
	
	return df

def get_optimal_super_clusters(
	linkage_matrix,
	embeddings,
	clustered_labels,
	unique_labels,
	linkage_method,
	clusters_fname,
	n_thresholds=50,
	min_clusters=3,
	max_clusters=10,
	verbose=False,
):
	print(f"\n[SUPER-CLUSTERS] Analyzing hierarchy...")

	distances = linkage_matrix[:, 2]
	candidate_distances = np.linspace(distances.min(), distances.max(), n_thresholds)
	best_score = -np.inf
	best_distance = None
	best_n_clusters = None
	print(f"[SUPER-CLUSTERS] Testing {len(candidate_distances)} distance thresholds...")
	for dist in candidate_distances:
			labels = scipy.cluster.hierarchy.fcluster(linkage_matrix, t=dist, criterion='distance')
			n_clusters = len(np.unique(labels))
			if n_clusters < min_clusters or n_clusters > max_clusters:
					continue
			score = silhouette_score(embeddings, labels, metric='cosine')
			if score > best_score:
					best_score = score
					best_distance = dist
					best_n_clusters = n_clusters
	if best_distance is None:
			# Fallback: choose dist whose n_clusters is closest to min_clusters
			print(f"[SUPER-CLUSTERS] No distance produced n_clusters in [{min_clusters}, {max_clusters}]. Falling back...")
			best_gap = np.inf
			for dist in candidate_distances:
					labels = fcluster(linkage_matrix, t=dist, criterion='distance')
					n_clusters = len(np.unique(labels))
					gap = abs(n_clusters - min_clusters)
					if gap < best_gap:
							best_gap = gap
							best_distance = dist
							best_n_clusters = n_clusters
			print(f"[SUPER-CLUSTERS] Fallback: distance={best_distance:.4f}, n_clusters={best_n_clusters}")
	else:
			print(f"[SUPER-CLUSTERS] Best silhouette: {best_score:.4f} at {best_n_clusters} clusters")

	super_cluster_distance, n_super_clusters = best_distance, best_n_clusters

	print(f"[SUPER-CLUSTERS] Optimal distance: {super_cluster_distance:.4f} ({n_super_clusters} super-clusters)")

	super_clustered_labels = scipy.cluster.hierarchy.fcluster(linkage_matrix, t=super_cluster_distance, criterion='distance') - 1

	print(f"\n[VERIFICATION] super-cluster alignment...")
	print(f"  ├─ Distance threshold: {super_cluster_distance:.4f}")
	print(f"  ├─ Expected clusters: {n_super_clusters}")

	# Recompute to verify
	labels_check = scipy.cluster.hierarchy.fcluster(linkage_matrix, t=super_cluster_distance, criterion='distance')
	n_clusters_check = len(np.unique(labels_check))
	print(f"  ├─ Actual clusters from fcluster: {n_clusters_check}")

	if n_clusters_check == n_super_clusters:
		print(f"  └─ Confirmed Alignment: {n_super_clusters} clusters at t={super_cluster_distance:.4f}")
	else:
		print(f"  └─ MISMATCH ALERT: Expected {n_super_clusters}, got {n_clusters_check}")

	# Map fine-grained clusters to super-clusters
	# Get the number of fine-grained clusters dynamically
	n_fine_clusters = len(np.unique(clustered_labels))
	
	# Create mapping: fine_cluster_id -> super_cluster_id
	cluster_to_supercluster = {}
	supercluster_stats = {}
	
	for fine_cluster_id in range(n_fine_clusters):
			# Get all label indices in this fine cluster
			fine_cluster_mask = clustered_labels == fine_cluster_id
			fine_cluster_indices = np.where(fine_cluster_mask)[0]
			
			# Find which super-cluster these labels belong to (majority vote)
			super_ids = super_clustered_labels[fine_cluster_indices]
			super_cluster_id = int(np.bincount(super_ids).argmax())
			
			cluster_to_supercluster[fine_cluster_id] = super_cluster_id
			
			# Track super-cluster stats
			if super_cluster_id not in supercluster_stats:
					supercluster_stats[super_cluster_id] = {
							'fine_clusters': [],
							'total_labels': 0
					}
			supercluster_stats[super_cluster_id]['fine_clusters'].append(fine_cluster_id)
			supercluster_stats[super_cluster_id]['total_labels'] += fine_cluster_mask.sum()
	
	print(f"\n[SUPER-CLUSTER] HIERARCHY")
	print(f"Total fine-grained clusters: {n_fine_clusters}")
	print(f"Total super-clusters: {n_super_clusters}")
	
	for super_id in sorted(supercluster_stats.keys()):
		stats = supercluster_stats[super_id]
		print(f"\n[Super-Cluster {super_id}]")
		print(f"  ├─ Fine clusters: {len(stats['fine_clusters'])} clusters")
		print(f"  ├─ Total labels: {stats['total_labels']} ({stats['total_labels']/len(unique_labels)*100:.1f}%)")
		print(f"  └─ Cluster IDs: {stats['fine_clusters'][:25]}{'...' if len(stats['fine_clusters']) > 25 else ''}")
	
	# 2D cluster visualizations
	plt.figure(figsize=(10, 7))
	scipy.cluster.hierarchy.dendrogram(
		linkage_matrix, 
		truncate_mode='lastp', 
		p=40, 
		show_leaf_counts=True, 
		color_threshold=super_cluster_distance
	)
	# plt.axhline(
	# 	y=super_cluster_distance, 
	# 	color='#000000', 
	# 	linestyle='--', 
	# 	label=f'Cut at {super_cluster_distance:.4f} ({n_super_clusters} super-clusters)',
	# 	linewidth=2.5,
	# 	zorder=10,
	# )

	plt.title(f'Hierarchical Clustering Dendrogram ({linkage_method} Linkage)\n{n_super_clusters} Super-Clusters at distance={super_cluster_distance:.4f}')
	plt.xlabel('Cluster')
	plt.ylabel('Distance')
	plt.legend(loc='upper right', fontsize=12)
	plt.grid(False)
	out_dendogram = clusters_fname.replace(".csv", "_dendrogram.png")
	plt.savefig(out_dendogram, dpi=200, bbox_inches='tight')
	plt.close()

	plt.figure(figsize=(24, 15))
	scipy.cluster.hierarchy.dendrogram(
		linkage_matrix,
		color_threshold=super_cluster_distance,
		leaf_font_size=8
	)
	plt.axhline(
		y=super_cluster_distance, 
		color='#000000', 
		linestyle='--', 
		linewidth=2.5,
		label=f'Cut at {super_cluster_distance:.4f}',
		zorder=10
	)
	plt.title(f'Full Dendrogram (All {n_fine_clusters} Fine Clusters)')
	plt.xlabel('Fine Cluster ID')
	plt.ylabel('Distance')
	plt.legend()
	
	out_full_dendogram = clusters_fname.replace(".csv", "_dendrogram_full.png")
	plt.savefig(out_full_dendogram, dpi=200, bbox_inches='tight')
	plt.close()

	# PCA
	pca_projection = PCA(n_components=2, random_state=0).fit_transform(embeddings)
	
	# t-SNE (subsample if too large)
	if len(unique_labels) > 10000:
		tsne_indices = np.random.choice(len(unique_labels), 10000, replace=False)
		tsne_projection = TSNE(n_components=2, random_state=0, perplexity=30).fit_transform(embeddings[tsne_indices])
		tsne_labels = clustered_labels[tsne_indices]
	else:
		tsne_projection = TSNE(n_components=2, random_state=0, perplexity=30).fit_transform(embeddings)
		tsne_labels = clustered_labels
	
	# Color palette
	n_colors = min(len(clustered_labels), 256)
	palette = sns.color_palette('tab20', n_colors) if n_colors <= 20 else sns.color_palette('husl', n_colors)
	colors = [palette[i % len(palette)] for i in clustered_labels]
	# PCA plot
	plt.figure(figsize=(27, 17))
	plt.scatter(*pca_projection.T, s=40, c=colors, alpha=0.6, marker='o')
	plt.title(f"PCA - Agglomerative Clustering ({len(clustered_labels)} clusters, {len(unique_labels)} labels)")
	plt.xlabel("PC1")
	plt.ylabel("PC2")
	out_pca = clusters_fname.replace(".csv", "_pca_agglomerative.png")
	plt.savefig(out_pca, dpi=150, bbox_inches='tight')
	plt.close()
	
	# t-SNE plot
	tsne_colors = [palette[i % len(palette)] for i in tsne_labels]
	plt.figure(figsize=(27, 17))
	plt.scatter(*tsne_projection.T, s=40, c=tsne_colors, alpha=0.6, marker='o')
	plt.title(f"t-SNE - Agglomerative Clustering ({len(clustered_labels)} clusters)")
	plt.xlabel("t-SNE 1")
	plt.ylabel("t-SNE 2")
	out_tsne = clusters_fname.replace(".csv", "_tsne_agglomerative.png")
	plt.savefig(out_tsne, dpi=150, bbox_inches='tight')
	plt.close()

def get_clustered_labels(
	X: np.ndarray,
	linkage_matrix: np.ndarray,
	label_texts: List[str],
	min_cluster_size: int,
	merge_singletons: bool,
	cluster_intra_similarity_threshold: float,
	min_consolidation: float,
	max_consolidation: float,
	min_singleton_ratio: float,
	max_singleton_ratio: float,
	target_singleton_ratio: float,
	quality_vs_consolidation_weight: float,
	min_singleton_merge_sim: Optional[float],
	nc: Optional[int]=None,
	verbose: bool=False,
):
	if nc:
		clustered_labels = scipy.cluster.hierarchy.fcluster(
			Z=linkage_matrix,
			t=nc,
			criterion='maxclust'
		) - 1 # make it 0‑based # <class 'numpy.ndarray'> (num_samples,)
		unique_labels = np.unique(clustered_labels)
		if verbose:
			num_clusters = len(unique_labels)
			print(f"\nManually defined number of clusters (nc) k={nc}")
			print(f"  ├─ clustered_labels: {type(clustered_labels)} {clustered_labels.shape} {clustered_labels}")
			print(f"  └─ {len(unique_labels)} labels mapped to {num_clusters} clusters")
		
		return clustered_labels

	num_samples = X.shape[0]
	valid_k_min = int(num_samples // max_consolidation)
	valid_k_max = int(num_samples // min_consolidation)
	if verbose:
		print("\n[ADAPTIVE OPTIMAL CLUSTER SELECTION]")
		print(f"  ├─ num_samples            {num_samples}")
		print(f"  ├─ Embeddings (X)         {type(X)} {X.shape} {X.dtype}")
		print(f"  ├─ Linkage    (Z)         {type(linkage_matrix)} {linkage_matrix.shape} [Cluster_A, Cluster_B, Merge_Distance, New_Cluster_Size]")
		print(f"  ├─ Min cluster size       {min_cluster_size}")
		print(f"  ├─ Merge singletons       {merge_singletons}")
		print(f"  ├─ Consolidation          {min_consolidation}x - {max_consolidation}x")
		print(f"  ├─ Required clusters      {valid_k_min} ≤ k ≤ {valid_k_max}")
		print(f"  ├─ Target singleton ratio {target_singleton_ratio}")
		print(f"  ├─ Quality weight         {quality_vs_consolidation_weight*100}%")
		print(f"  └─ Cluster intra-sim th   {cluster_intra_similarity_threshold}")
	
	# Adaptive coarse range based on dataset size
	if num_samples > int(3e4):
		coarse_step = 800
	elif num_samples > int(1e4):
		coarse_step = 500
	elif num_samples > int(5e3):
		coarse_step = 100
	else:
		coarse_step = max(1, (valid_k_max - valid_k_min) // 5)  # ~5 steps in valid zone
	
	# Extend range to cover from 10% of valid_k_min up to valid_k_max
	coarse_start = max(10, valid_k_min // 2)
	coarse_end = valid_k_max + coarse_step # Use overshoot to ensure valid_k_max is covered and peeked
	coarse_range = range(coarse_start, coarse_end, coarse_step)  # explicit +1, drop overshoot

	if verbose:
		print(f"\n[STAGE 1] COARSE SEARCH - Finding quality plateau: {valid_k_min} ≤ k ≤ {valid_k_max}")
		print(f"\t{len(coarse_range)} Testing Config {list(coarse_range)} (step={coarse_step})")
		print(f"\n{'k':<7} {'IntraSim (±Std)':<17} {'MinSim':<8} {'ΔThresh':<9} {'Consol':<8} {'Med/MaxSz':<11} {'SingleR':<9} {'Status':<36} {'Reason'}")
		print("-" * 190)
	
	coarse_results = list()
	best_intra_sim = 0
	plateau_k = None
	
	for n_clusters in coarse_range:
		labels = scipy.cluster.hierarchy.fcluster(linkage_matrix, n_clusters, criterion='maxclust') - 1
		
		if len(np.unique(labels)) < 2:
			continue
		
		# Mean intra-cluster Cosine similarity
		unique_labels = np.unique(labels)
		intra_sims = list()
		
		for cid in unique_labels:
			cluster_mask = labels == cid
			cluster_X = X[cluster_mask]
			
			if len(cluster_X) > 1:
				sim_matrix = sklearn.metrics.pairwise.cosine_similarity(cluster_X)
				n = len(cluster_X)
				intra_sim = (sim_matrix.sum() - n) / (n * (n - 1))
				intra_sims.append(intra_sim)
		
		mean_intra_sim = np.mean(intra_sims) if intra_sims else 0
		std_intra_sim = np.std(intra_sims) if intra_sims else 0.0
		min_intra_sim = np.min(intra_sims) if intra_sims else 0.0
		
		# Cluster statistics
		cluster_sizes = np.bincount(labels)
		n_singletons = np.sum(cluster_sizes == 1)

		singleton_ratio = n_singletons / n_clusters
		consolidation = num_samples / n_clusters
		max_sz = int(np.max(cluster_sizes)) if len(cluster_sizes) > 0 else 0
		med_sz = int(np.median(cluster_sizes)) if len(cluster_sizes) > 0 else 0
		delta_thresh = mean_intra_sim - cluster_intra_similarity_threshold
		
		coarse_results.append(
			{
				'k': n_clusters,
				'intra_sim': mean_intra_sim,
				'std_intra_sim': std_intra_sim,
				'min_intra_sim': min_intra_sim,
				'consolidation': consolidation,
				'singleton_ratio': singleton_ratio,
				'n_singletons': n_singletons,
				'med_size': med_sz,
				'max_size': max_sz,
				'delta_thresh': delta_thresh,
			}
		)
		
		# Check if in target range
		in_consol_range = min_consolidation <= consolidation <= max_consolidation
		in_singleton_range = min_singleton_ratio <= singleton_ratio <= max_singleton_ratio

		status = ""
		reason = ""
		if mean_intra_sim >= cluster_intra_similarity_threshold and in_consol_range:
			status = "✓ TARGET REACHED"
			reason = (
				f"IntraSim {mean_intra_sim:.4f} ≥ {cluster_intra_similarity_threshold} (Δ={delta_thresh:+.5f}) "
				f"AND consol {consolidation:.2f}x in [{min_consolidation}, {max_consolidation}]"
			)
			if plateau_k is None:
				plateau_k = n_clusters
		elif in_consol_range and in_singleton_range:
			status = "✓ OPTIMAL RANGE"
			reason = (
				f"Consol {consolidation:.2f}x in [{min_consolidation}, {max_consolidation}] "
				f"AND singleton: {n_singletons} ({singleton_ratio*100:.2f}%)"
			)
			if plateau_k is None:
				plateau_k = n_clusters
		elif mean_intra_sim > best_intra_sim:
			best_intra_sim = mean_intra_sim
			status = "↑ Staying on track"
			reason = (
				f"IntraSim {mean_intra_sim:.4f} > prev best {best_intra_sim:.4f} (gap={-delta_thresh:+.4f})"
				+ (f" | consol {consolidation:5.2f}x outside [{min_consolidation},{max_consolidation}]" if not in_consol_range else "")
				+ (f" | singleton {singleton_ratio:.4f} outside [{min_singleton_ratio:.3f},{max_singleton_ratio:.3f}]" if not in_singleton_range else "")
			)
		else:
			status = "→ Plateau region"
			reason = (
				f"IntraSim {mean_intra_sim:.4f} ≤ prev best {best_intra_sim:.4f} (no improvement)"
			)
		
		if verbose:
			intra_fmt = f"{mean_intra_sim:.4f} (±{std_intra_sim:.3f})"
			min_fmt = f"{min_intra_sim:.4f}"
			delta_fmt = f"{delta_thresh:+.4f}"
			consol_fmt = f"{consolidation:5.2f}x"
			sz_fmt = f"{med_sz:3d} / {max_sz:<4d}"
			sing_fmt = f"{singleton_ratio:.4f}"
			print(f"{n_clusters:<7} {intra_fmt:<17} {min_fmt:<8} {delta_fmt:<9} {consol_fmt:<8} {sz_fmt:<11} {sing_fmt:<9} {status:<36} {reason}")

		# Early stopping: If in optimal range for 2 consecutive steps
		if len(coarse_results) >= 2:
			recent = coarse_results[-2:] # # Looks at the last TWO evaluations
			both_optimal = all(
				r['intra_sim'] >= cluster_intra_similarity_threshold * 0.95 and
				min_consolidation <= r['consolidation'] <= max_consolidation
				for r in recent
			)
			if both_optimal and plateau_k is not None:
				break

	if not coarse_results:
		raise ValueError("No valid cluster configurations found in coarse search")
	
	max_observed_intra = max(r['intra_sim'] for r in coarse_results)
	gap = (cluster_intra_similarity_threshold - max_observed_intra) / cluster_intra_similarity_threshold
	if gap > 0.10:  # Target is >10% above what's achievable
		adjusted_target = max_observed_intra * 1.02  # 2% headroom above observed max
		if verbose:
			print(f"\n[STAGE 1] ⚠ Target intra-sim {cluster_intra_similarity_threshold} unreachable.")
			print(f"           Max observed: {max_observed_intra:.4f} (gap={gap*100:.1f}%)")
			print(f"           Auto-adjusting target → {adjusted_target:.4f}")
		cluster_intra_similarity_threshold = adjusted_target

	# Determine search region for Stage 2
	if plateau_k is None:
		# Use k that best balances quality and consolidation
		def score_coarse(r):
			# Penalize if outside consolidation range
			consol_penalty = 1.0
			
			if r['consolidation'] < min_consolidation:
				consol_penalty = 0.5
			elif r['consolidation'] > max_consolidation:
				consol_penalty = 0.7
			
			# Reward if near target singleton ratio
			singleton_penalty = 1.0 - abs(r['singleton_ratio'] - target_singleton_ratio)
			singleton_penalty = max(0.5, singleton_penalty)
			
			return r['intra_sim'] * consol_penalty * singleton_penalty
		
		best_coarse = max(coarse_results, key=score_coarse)
		plateau_k = best_coarse['k']
		
	if verbose:
		print(f"\n[STAGE 2] FINE SEARCH - Optimizing around plateau: k={plateau_k}")
	
	# Fine search range: ±20% around plateau with smaller steps
	fine_min = max(int(plateau_k * 0.8), valid_k_min)  # Never go below valid zone
	_step_proxy = max(1, (valid_k_max - valid_k_min) // 20)  # temporary, only for fine_max
	# Allow exactly 2 fine steps beyond the strict boundary
	fine_max = min(
		int(plateau_k * 1.2), # Strict 20% above plateau
		int(num_samples // min_consolidation) + 2 * _step_proxy  # +2 steps of headroom
	)
	
	if verbose:
		print(f"Pareto Principle [80:20]: {fine_min} ≤ k ≤ {fine_max}")

	# Guard: if plateau_k was outside valid range, just search the valid range
	if fine_min >= fine_max:
		if verbose:
			print(f"[WARNING] Plateau k={plateau_k} outside valid range: {valid_k_min} ≤ k ≤ {valid_k_max}. Searching valid range only.")
		fine_min = valid_k_min
		fine_max = valid_k_max

	fine_step = max(1, (fine_max - fine_min) // 20)  # ← always ~20 evaluations
	fine_range = range(fine_min, fine_max + 1, fine_step)
	
	if verbose:
		print(f"\t{len(fine_range)} Testing Config {list(fine_range)} (step={fine_step})")
		print(f"\n{'k':<7} {'IntraSim (±Std)':<17} {'MinSim':<8} {'ΔThresh':<9} {'Consol':<8} {'Med/MaxSz':<11} {'QualScr':<8} {'ConsScr':<8} {'SingScr':<8} {'Score':<8} {'Status':<14} {'Reason'}")
		print("-" * 185)
	
	fine_results = list()
	for n_clusters in fine_range:
		labels = scipy.cluster.hierarchy.fcluster(
			Z=linkage_matrix, 
			t=n_clusters, 
			criterion='maxclust'
		) - 1
		
		unique_labels = np.unique(labels)

		if len(unique_labels) < 2:
			continue
		
		# Compute intra-cluster similarity
		intra_sims = list()
		for cid in unique_labels:
			cluster_mask = labels == cid
			cluster_X = X[cluster_mask]
			
			if len(cluster_X) > 1:
				sim_matrix = sklearn.metrics.pairwise.cosine_similarity(cluster_X)
				n = len(cluster_X)
				intra_sim = (sim_matrix.sum() - n) / (n * (n - 1))
				intra_sims.append(intra_sim)
		
		mean_intra_sim = np.mean(intra_sims) if intra_sims else 0
		std_intra_sim = np.std(intra_sims) if intra_sims else 0.0
		min_intra_sim = np.min(intra_sims) if intra_sims else 0.0
		
		# Compute statistics
		cluster_sizes = np.bincount(labels)
		n_singletons = np.sum(cluster_sizes == 1)
		singleton_ratio = n_singletons / n_clusters
		consolidation = num_samples / n_clusters
		max_sz = int(np.max(cluster_sizes)) if len(cluster_sizes) > 0 else 0
		med_sz = int(np.median(cluster_sizes)) if len(cluster_sizes) > 0 else 0
		delta_thresh = mean_intra_sim - cluster_intra_similarity_threshold
		
		# COMPOSITE SCORING FUNCTION (Key Innovation!)
		# Quality component (normalized to 0-1)
		quality_score = mean_intra_sim / cluster_intra_similarity_threshold
		quality_score = min(1.0, quality_score)  # Cap at 1.0
		
		# Consolidation component (penalize if outside range)
		if consolidation < min_consolidation:
			consol_score = consolidation / min_consolidation  # Penalize low consolidation
		elif consolidation > max_consolidation:
			consol_score = max_consolidation / consolidation  # Penalize high consolidation
		else:
			consol_score = 1.0  # Perfect
		
		# Singleton component (penalize if far from target)
		singleton_error = abs(singleton_ratio - target_singleton_ratio)
		singleton_score = 1.0 - min(1.0, singleton_error / target_singleton_ratio)
		
		# Final composite score
		score = (
			quality_vs_consolidation_weight * quality_score +
			(1 - quality_vs_consolidation_weight) * 0.7 * consol_score +
			(1 - quality_vs_consolidation_weight) * 0.3 * singleton_score
		)
		
		fine_results.append(
			{
				'k': n_clusters,
				'intra_sim': mean_intra_sim,
				'std_intra_sim': std_intra_sim,
				'min_intra_sim': min_intra_sim,
				'consolidation': consolidation,
				'singleton_ratio': singleton_ratio,
				'n_singletons': n_singletons,
				'med_size': med_sz,
				'max_size': max_sz,
				'delta_thresh': delta_thresh,
				'quality_score': quality_score,
				'consol_score': consol_score,
				'singleton_score': singleton_score,
				'composite_score': score
			}
		)
		
		# Status + Reason
		status = ""
		reason = ""
		if quality_score >= 0.95 and consol_score >= 0.9:
			status = "EXCELLENT"
			reason = (
				f"QualityScore {quality_score:.3f} ≥ 0.95 "
				f"AND ConsolScore {consol_score:.3f} ≥ 0.90 "
				f"| SingletonScore {singleton_score:.3f}"
			)
		elif quality_score >= 0.90 and consol_score >= 0.8:
			status = "✓ GOOD"
			reason = (
				f"QualityScore {quality_score:.3f} ≥ 0.90 "
				f"AND ConsolScore {consol_score:.3f} ≥ 0.80 "
				f"| SingletonScore {singleton_score:.3f}"
			)
		elif score >= 0.70:
			status = "→ Acceptable"
			reason = (
				f"CompositeScore {score:.3f} ≥ 0.70 "
				f"| QualityScore {quality_score:.3f} ConsolScore {consol_score:.3f} SingletonScore {singleton_score:.3f}"
			)
		else:
			status = "✗ Below target"
			reason = (
				f"CompositeScore {score:.3f} < 0.70 "
				f"| QualScore {quality_score:.3f} ConsolScore {consol_score:.3f} SingletonScore {singleton_score:.3f}"
			)

		if verbose:
			intra_fmt = f"{mean_intra_sim:.4f} (±{std_intra_sim:.3f})"
			min_fmt = f"{min_intra_sim:.4f}"
			delta_fmt = f"{delta_thresh:+.4f}"
			consol_fmt = f"{consolidation:5.2f}x"
			sz_fmt = f"{med_sz:3d} / {max_sz:<4d}"
			qual_fmt = f"{quality_score:.4f}"
			cons_fmt = f"{consol_score:.4f}"
			sing_fmt = f"{singleton_score:.4f}"
			comp_fmt = f"{score:.4f}"
			print(f"{n_clusters:<7} {intra_fmt:<17} {min_fmt:<8} {delta_fmt:<9} {consol_fmt:<8} {sz_fmt:<11} {qual_fmt:<8} {cons_fmt:<8} {sing_fmt:<8} {comp_fmt:<8} {status:<14} {reason}")
	
	if not fine_results:
		raise ValueError("No valid cluster configurations found in fine search")
	
	# SELECT BEST CONFIGURATION
	# Priority: Highest composite score
	# Tie-breaker: Highest consolidation (lowest k, most parsimonious taxonomy)
	best = max(fine_results, key=lambda x: (round(x['composite_score'], 5), x['consolidation']))
	
	# STAGE 3: Merge singletons (slice linkage tree at best k)
	labels = scipy.cluster.hierarchy.fcluster(
		linkage_matrix, 
		best['k'], 
		criterion='maxclust'
	) - 1 # <class 'numpy.ndarray'> (num_samples,)

	if verbose:
		unique_best_labels = np.unique(labels)
		best_intra_sims = {}
		for cid in unique_best_labels:
			cluster_mask = labels == cid
			cluster_X = X[cluster_mask]
			if len(cluster_X) > 1:
				sim_matrix = sklearn.metrics.pairwise.cosine_similarity(cluster_X)
				n = len(cluster_X)
				best_intra_sims[cid] = float((sim_matrix.sum() - n) / (n * (n - 1)))
			else:
				best_intra_sims[cid] = 1.0

		sim_vals = list(best_intra_sims.values())
		p10_sim = float(np.percentile(sim_vals, 10)) if sim_vals else 0.0
		med_sim = float(np.median(sim_vals)) if sim_vals else 0.0
		p90_sim = float(np.percentile(sim_vals, 90)) if sim_vals else 0.0

		cluster_sizes_best = np.bincount(labels)
		p10_sz = float(np.percentile(cluster_sizes_best, 10))
		med_sz_best = float(np.median(cluster_sizes_best))
		p90_sz_best = float(np.percentile(cluster_sizes_best, 90))

		sorted_by_sim = sorted(best_intra_sims.items(), key=lambda x: x[1])
		lowest_cid, lowest_sim = sorted_by_sim[0]
		highest_cid, highest_sim = sorted_by_sim[-1]
		med_cid, med_sim_val = sorted_by_sim[len(sorted_by_sim) // 2]

		def _sample_cluster_repr(cid, sim):
			m_idxs = np.where(labels == cid)[0]
			sz = len(m_idxs)
			members_preview = [label_texts[idx] for idx in m_idxs[:8]]
			return f"Cluster {cid:5d} (size={sz:2d} intra_sim={sim:.4f}) {members_preview}"

		print(f"\n[STAGE 2] WINNER SELECTION: k={best['k']}")
		print(f"  ├─ Selection Rationale    Highest composite score ({best['composite_score']:.4f}) with parsimony tie-breaker (lowest k in tie)")
		print(f"  ├─ Quality Score          {best['quality_score']:.4f} (mean intra-sim {best['intra_sim']:.4f} ≥ threshold {cluster_intra_similarity_threshold}, margin={best['delta_thresh']:+.4f})")
		print(f"  ├─ Consolidation Score    {best['consol_score']:.4f} ({best['consolidation']:.2f}x in [{min_consolidation:.1f}x, {max_consolidation:.1f}x] target range)")
		print(f"  ├─ Singleton Score        {best['singleton_score']:.4f} ({best['n_singletons']} singletons, ratio: {best['singleton_ratio']:.4f}, target: {target_singleton_ratio:.4f})")
		print(f"  ├─ Intra-Sim Distribution min={min(sim_vals):.4f} | p10={p10_sim:.4f} | median={med_sim:.4f} | mean={best['intra_sim']:.4f} | p90={p90_sim:.4f} | max={max(sim_vals):.4f} | std={best.get('std_intra_sim', 0):.4f}")
		print(f"  ├─ Cluster Size Dist      min={int(min(cluster_sizes_best))} | p10={int(p10_sz)} | median={int(med_sz_best)} | mean={best['consolidation']:.2f} | p90={int(p90_sz_best)} | max={int(max(cluster_sizes_best))}")
		print(f"  └─ Semantic Cohesion Samples (from chosen cut k={best['k']}):")
		print(f"     ├─ [HIGH COHESION]   {_sample_cluster_repr(highest_cid, highest_sim)}")
		print(f"     ├─ [MEDIAN COHESION] {_sample_cluster_repr(med_cid, med_sim_val)}")
		print(f"     └─ [LOWEST COHESION] {_sample_cluster_repr(lowest_cid, lowest_sim)}")
		print()

	# Count number of occurrences of each value in array of non-negative ints.
	cluster_sizes = np.bincount(labels)
	singleton_clusters_indices = np.where(cluster_sizes == 1)[0]
	if len(singleton_clusters_indices) > 0:
		if verbose:
			print(f"[WARNING] {len(singleton_clusters_indices)} singleton cluster(s), e.g., containing only one label")
			print("[SINGLETONS BEFORE MERGING]")
			for singleton_id in singleton_clusters_indices:
				singleton_idx = np.where(labels == singleton_id)[0][0]
				print(f"  ├─ {singleton_id:5d} {label_texts[singleton_idx]}")

	kept_singletons = [] # singletons left alone because their best cluster was too dissimilar
	if len(singleton_clusters_indices) > 0 and merge_singletons:
		if verbose:
			print(f"\n[STAGE 3] MERGING {len(singleton_clusters_indices)} SINGLETON CLUSTERS")

		unique_labels = np.unique(labels)
		centroids = np.array([X[labels == cid].mean(axis=0) for cid in unique_labels])
		new_labels = labels.copy()
		merged_count = 0

		for singleton_id in singleton_clusters_indices:
			singleton_idx = np.where(labels == singleton_id)[0][0]
			singleton_vec = X[singleton_idx].reshape(1, -1)
			sims = sklearn.metrics.pairwise.cosine_similarity(singleton_vec, centroids)[0]
			sorted_ids = np.argsort(sims)[::-1]
 
			# Find nearest non-singleton cluster
			for nearest_id in sorted_ids:
				if cluster_sizes[nearest_id] < min_cluster_size:
					continue

				# Similarity floor: if even the best cluster is a weak match, the label
				# stays alone (it then simply names itself) instead of being forced into
				# a cluster it does not belong to (forced merges at sim 0.60-0.65 were seen).
				if min_singleton_merge_sim is not None and sims[nearest_id] < min_singleton_merge_sim:
					kept_singletons.append((label_texts[singleton_idx], float(sims[nearest_id]), int(nearest_id)))
					status = "KEPT"
					if verbose:
						print(
							f"  ├─ [{status:7s}] singleton cluster {singleton_id:5d} {repr(label_texts[singleton_idx]):<65}"
							f"best sim={sims[nearest_id]:.4f} < {min_singleton_merge_sim}"
						)
					break

				new_labels[singleton_idx] = nearest_id
				merged_count += 1
				status = "MERGED"

				if verbose:
					print(
						f"  ├─ [{status:7s}] singleton cluster {singleton_id:5d} {repr(label_texts[singleton_idx]):<65} "
						f"=> cluster {nearest_id:5d} sim: {sims[nearest_id]:.4f}"
					)

				break

		unique_new = np.unique(new_labels)
		label_map = {
			old: new 
			for new, old in enumerate(unique_new)
		}
		labels = np.array([label_map[l] for l in new_labels])
		
		if verbose:
			print(f"  ├─ Total merged: {merged_count} singleton(s)")
			print(f"  └─ Final clusters: {len(unique_new)} (initial: {len(unique_labels)})")

	# FINAL STATISTICS
	final_cluster_sizes = np.bincount(labels)
	final_n_clusters = len(np.unique(labels))

	final_singletons = np.sum(final_cluster_sizes == 1)
	final_max_size = final_cluster_sizes.max()
	
	# Recompute final intra-similarity
	final_intra_sims = list()
	for cid in np.unique(labels):
		cluster_X = X[labels == cid]
		if len(cluster_X) > 1:
			sim_matrix = sklearn.metrics.pairwise.cosine_similarity(cluster_X)
			n = len(cluster_X)
			intra_sim = (sim_matrix.sum() - n) / (n * (n - 1))
			final_intra_sims.append(intra_sim)
	
	final_mean_intra_sim = np.mean(final_intra_sims) if final_intra_sims else 0
	final_std_intra_sim = np.std(final_intra_sims) if final_intra_sims else 0
	
	stats = {
		'n_clusters': final_n_clusters,
		'max_cluster_size': int(final_max_size),
		'n_singletons': int(final_singletons),
		'max_size_ratio': round(float(final_max_size / num_samples), 4),	
		'mean_cluster_size': round(float(num_samples / final_n_clusters), 4),
		'consolidation_ratio': round(float(num_samples / final_n_clusters), 4),
		'mean_intra_similarity': round(float(final_mean_intra_sim), 4),
		'std_intra_similarity': round(float(final_std_intra_sim), 4),
		'singleton_ratio': round(float(final_singletons / final_n_clusters), 4) if final_n_clusters > 0 else 0,
		'n_singletons_kept_by_floor': len(kept_singletons),
	}
	
	if verbose:
		print(f"\n[STATISTICS]\n{json.dumps(stats, indent=2, ensure_ascii=False)}\n")

	return labels

def remove_problematic_clustered_labels(
	df,
	embeddings,
	low_cohesion_threshold: Optional[float] = None,
	poor_canonical_threshold: Optional[float] = None,
	outlier_sigma_multiplier: float = 2.5,
	min_labels_per_cluster: int = 2,
	verbose=False
):
	"""
	Remove ALL labels from problematic clusters.

	Removes labels from:
		1. Low-cohesion clusters (intra_sim < threshold)
		2. Poor canonical clusters (canonical_rep < threshold)

	When thresholds are None, they are derived adaptively using the
	Statistical 2.5-Sigma Rule from the empirical cluster cohesion distribution:
	    active_threshold = max(0.55, min(0.65, μ - 2.5 * σ))
	This surgically filters true noise/outlier clusters while preserving
	valid domain concepts that have natural lexical diversity.

	Invariant (enforced by the caller — Step 8 of cluster())
	---------------------------------------------------------
	Every cluster's canonical is guaranteed to be a real row in df before
	this function is called. 
	Virtual hypernyms are injected as genuine rows into df+X in Step 8, 
	so the lookup `clustered_labels.index(canonical)` is
	always safe and the old "canonical not in clustered_labels" guard is gone.

	Parameters
	----------
	df : pd.DataFrame
		Clustering results with ['label', 'cluster', 'canonical'].
		df.index must be 0-based and contiguous (reset_index applied upstream).
	embeddings : np.ndarray
		Label embeddings in the same row-order as df.
	low_cohesion_threshold : Optional[float]
		Intra-similarity threshold for low-cohesion detection. If None, derived via 2.5-sigma rule.
	poor_canonical_threshold : Optional[float]
		Canonical representativeness threshold. If None, derived via 2.5-sigma rule.
	outlier_sigma_multiplier : float
		Sigma multiplier for adaptive threshold derivation (default: 2.5).
	min_labels_per_cluster : int
		Minimum labels per cluster to be evaluated (default: 2).
	verbose : bool
		Print detailed statistics.

	Returns
	-------
	df_clean : pd.DataFrame
		Cleaned clustering with problematic labels removed.
	embeddings_clean : np.ndarray
		Embeddings aligned with df_clean.
	removed_labels : list
		List of removed labels for reference.
	"""
	# Pre-compute cluster metrics in a single pass over clusters
	cluster_records = list()
	for cluster_id in df['cluster'].unique():
		cluster_mask = df['cluster'] == cluster_id
		clustered_labels = df[cluster_mask]['label'].tolist()
		cluster_size = len(clustered_labels)

		if cluster_size < min_labels_per_cluster:
			continue

		current_canonical = df[cluster_mask]['canonical'].iloc[0]
		canonical_idx = clustered_labels.index(current_canonical)
		cluster_indices = df[cluster_mask].index.tolist()
		cluster_embeddings = embeddings[cluster_indices]

		n = len(cluster_embeddings)
		sim_matrix = sklearn.metrics.pairwise.cosine_similarity(cluster_embeddings)
		intra_sim = float((sim_matrix.sum() - n) / (n * (n - 1)))

		canonical_emb = cluster_embeddings[canonical_idx].reshape(1, -1)
		canonical_rep = float(sklearn.metrics.pairwise.cosine_similarity(canonical_emb, cluster_embeddings).mean())

		cluster_records.append(
			{
				'cluster_id': cluster_id,
				'intra_sim': intra_sim,
				'canonical_rep': canonical_rep,
				'size': cluster_size,
				'labels': clustered_labels,
				'canonical': current_canonical,
			}
		)

	# Compute distribution statistics
	all_intra = [r['intra_sim'] for r in cluster_records]
	mu_intra = float(np.mean(all_intra)) if all_intra else 0.79
	sigma_intra = float(np.std(all_intra)) if all_intra else 0.06

	all_rep = [r['canonical_rep'] for r in cluster_records]
	mu_rep = float(np.mean(all_rep)) if all_rep else 0.80
	sigma_rep = float(np.std(all_rep)) if all_rep else 0.06

	if low_cohesion_threshold is not None:
		active_low_cohesion = float(low_cohesion_threshold)
		low_mode = "manual"
	else:
		# Statistical 2.5-Sigma floor: 
		# bounded between 0.55 (noise floor) and 0.65 (normal concept boundary)
		active_low_cohesion = max(0.55, mu_intra - outlier_sigma_multiplier * sigma_intra)
		active_low_cohesion = min(active_low_cohesion, 0.65)
		low_mode = f"dynamic: μ - {outlier_sigma_multiplier:.1f}σ"

	if poor_canonical_threshold is not None:
		active_poor_canonical = float(poor_canonical_threshold)
		poor_mode = "manual"
	else:
		active_poor_canonical = max(0.55, mu_rep - outlier_sigma_multiplier * sigma_rep)
		active_poor_canonical = min(active_poor_canonical, 0.65)
		poor_mode = f"dynamic: μ - {outlier_sigma_multiplier:.1f}σ"

	if verbose:
		print("=" * 100)
		print(f"[DETECTION] Problematic clusters and labels")
		print(f"  ├─ clusters                  {len(df['cluster'].unique())}")
		print(f"  ├─ X                         {type(embeddings)} {embeddings.shape}")
		if all_intra:
			print(f"  ├─ Cohesion Distribution    mean={mu_intra:.4f} (std={sigma_intra:.4f}) min={min(all_intra):.4f} median={float(np.median(all_intra)):.4f} max={max(all_intra):.4f}")
		if all_rep:
			print(f"  ├─ Representativeness Dist  mean={mu_rep:.4f} (std={sigma_rep:.4f}) min={min(all_rep):.4f} median={float(np.median(all_rep)):.4f} max={max(all_rep):.4f}")
		print(f"  ├─ [threshold] Low cohesion: {active_low_cohesion:.5f} ({low_mode}) Poor canonical: {active_poor_canonical:.5f} ({poor_mode})")
		print(f"  └─ min_labels_per_cluster    {min_labels_per_cluster}")

	problematic_cluster_ids = set()
	removed_labels = list()

	# PART 1: Identify Low-Cohesion Clusters
	low_cohesion_clusters = list()
	for r in cluster_records:
		if r['intra_sim'] < active_low_cohesion:
			low_cohesion_clusters.append(
				{
					'cluster_id': r['cluster_id'],
					'intra_sim': r['intra_sim'],
					'size': r['size'],
					'labels': r['labels'],
					'canonical': r['canonical'],
				}
			)
			problematic_cluster_ids.add(r['cluster_id'])
			removed_labels.extend(r['labels'])

	if low_cohesion_clusters and verbose:
		print(f"\nLow Cohesion Clusters (th < {active_low_cohesion:.5f})")
		low_cohesion_clusters.sort(key=lambda c: (c['intra_sim'], c['size']), reverse=True)
		for i, cluster in enumerate(low_cohesion_clusters):
			print(
				f"[{i+1:4d}/{len(low_cohesion_clusters)}] "
				f"Cluster {cluster['cluster_id']:5d} "
				f"intra_sim: {cluster['intra_sim']:.4f} "
				f"canonical: {cluster['canonical']!r:<37}"
				f"{cluster['labels'][:7]}"
			)

	# PART 2: Identify Poor Canonical Clusters:
	poor_canonical_clusters = list()
	for r in cluster_records:
		if r['cluster_id'] in problematic_cluster_ids:
			continue # Already marked for removal

		if r['canonical_rep'] < active_poor_canonical:
			poor_canonical_clusters.append(
				{
					'cluster_id': r['cluster_id'],
					'canonical': r['canonical'],
					'canonical_representativeness': r['canonical_rep'],
					'size': r['size'],
					'labels': r['labels'],
				}
			)
			problematic_cluster_ids.add(r['cluster_id'])
			removed_labels.extend(r['labels'])

	if poor_canonical_clusters and verbose:
		print(f"\n[POOR CANONICAL] {len(poor_canonical_clusters)} clusters (th < {active_poor_canonical:.5f})")
		poor_canonical_clusters.sort(key=lambda c: (c['canonical_representativeness'], c['size']), reverse=True)
		for i, cluster in enumerate(poor_canonical_clusters):
			print(
				f"[{i+1:4d}/{len(poor_canonical_clusters)}] "
				f"Cluster {cluster['cluster_id']:5d} "
				f"rep: {cluster['canonical_representativeness']:.5f} "
				f"canonical: {cluster['canonical']!r:<27} "
				f"{cluster['labels'][:12]}"
			)
	
	if verbose:
		print(f"\n[REMOVAL SUMMARY]")
		print(f"  ├─ problematic clusters {len(problematic_cluster_ids):5d} = {len(poor_canonical_clusters):5d} (poor canonical) + {len(low_cohesion_clusters):5d} (low cohesion)")
		print(f"  ├─ problematic labels   {len(removed_labels):5d} = {sum(c['size'] for c in poor_canonical_clusters):5d} (poor canonical) + {sum(c['size'] for c in low_cohesion_clusters):5d} (low cohesion)")
		print(f"  ├─ labels to remove     {len(removed_labels):5d} / {len(df):<7}({len(removed_labels)/len(df)*100:.3f}%)")
		print(f"  └─ clusters to remove   {len(problematic_cluster_ids):5d} / {len(df['cluster'].unique()):<7}({len(problematic_cluster_ids)/len(df['cluster'].unique())*100:.3f}%)")

	# PART 3: Remove Problematic Labels
	df_clean = df[~df['cluster'].isin(problematic_cluster_ids)].copy()
	kept_indices = df_clean.index.tolist()
	embeddings_clean = embeddings[kept_indices]

	# Re-index cluster IDs to be contiguous
	unique_clusters  = sorted(df_clean['cluster'].unique())
	cluster_mapping  = {
		old_id: new_id 
		for new_id, old_id in enumerate(unique_clusters)
	}
	df_clean['cluster'] = df_clean['cluster'].map(cluster_mapping)
	df_clean = df_clean.reset_index(drop=True)

	if verbose:
		original_consolidation = len(df) / df['cluster'].nunique()
		new_consolidation      = len(df_clean) / df_clean['cluster'].nunique()

		print(f"\n[RESULTS]")
		print(f"df            {df.shape} -> {df_clean.shape} (Removed labels: {len(df) - len(df_clean):,})")
		print(f"embeddings    {embeddings.shape} -> {embeddings_clean.shape}")
		print(f"clusters      {df['cluster'].nunique():,} -> {df_clean['cluster'].nunique():,} (Removed: {df['cluster'].nunique() - df_clean['cluster'].nunique():,})")		
		print(f"consolidation {original_consolidation:.4f}x -> {new_consolidation:.4f}x (diff: {(new_consolidation - original_consolidation):.5f}x)")
		print("="*100)

	return df_clean, embeddings_clean, removed_labels

_HARMONIZE_PROTECTED_PLURALS = {
	# plurale tantum
	"pants", "shorts", "glasses", "scissors", "pliers", "tongs", "trousers",
	"binoculars", "goggles", "barracks", "headquarters", "clothes", "belongings",
	"remains", "surroundings", "outskirts", "archives", "overalls",
	# protected plurals / proper names
	"united nations", "united states", "howards", "reins", "airlines", "marines",
	"lines", "life savers", "pyrotechnics", "general motors",
	"marine corps", "corps",
	# plural is a different word from the singular
	"arms", "papers", "grounds", "works", "steelworks", "quarters", "customs",
	"goods", "colors", "colours", "forces", "spectacles", "manners", "means",
	"premises", "provisions", "letters", "minutes", "terms",

	"breeches", "pantaloons", "tights", "drawers", "leggings", "bloomers",
	"braces", "suspenders", "bifocals",
}

def _spacing_key(s: str) -> str:
	"""Lowercase, letters and digits only ('ice breaker' == 'icebreaker'; 'C-46' != 'C-47')."""
	return re.sub(r'[^a-z0-9]', '', s.lower())

def _load_english_words() -> set:
	words: set = set()

	# (a) System dict (present on Debian/Ubuntu, absent on Cray/RHEL)
	for path in ("/usr/share/dict/words", "/usr/dict/words"):
		if os.path.exists(path):
			try:
				with open(path, encoding="utf-8", errors="ignore") as f:
					words |= {w.strip().lower() for w in f if w.strip().isalpha()}
				if words:
					return words
			except OSError:
				pass

	# (b) wordfreq (if installed)
	try:
		from wordfreq import top_n_list
		words |= {w.lower() for w in top_n_list("en", 60_000) if w.isalpha()}
		if words:
			return words
	except ImportError:
		pass

	# (c) NLTK word corpus (verified available on LUMI and Roihu)
	try:
		from nltk.corpus import words as _nltk_words
		words |= {w.lower() for w in _nltk_words.words() if w.isalpha()}
		if words:
			return words
	except (ImportError, LookupError):
		pass

	# (d) WordNet lemmas
	try:
		from nltk.corpus import wordnet as _wn
		words |= {w.lower() for w in _wn.words() if w.isalpha()}
		if words:
			return words
	except (ImportError, LookupError):
		pass

	warnings.warn(
		"No English wordlist found. Acronym detection may produce false positives "
		"for shouting words ('MODEL', 'HELLO').",
		RuntimeWarning,
	)
	return words

_ENGLISH_WORDS: set = _load_english_words()

# Known acronyms that happen to spell ordinary English words
_PROTECTED_WORD_ACRONYMS = {
	"CARE", "SPAR", "SPARS", "WAVE", "WAVES", "SEAL", "SEALS",
	"AID", "AIDS", "NOW", "WHO", "CORE", "ACT", "RAM", "ROM",
}

# High-frequency acronyms that wordfreq/dictionaries often contain
_COMMON_ACRONYMS = {
	"FBI", "CIA", "NASA", "NATO", "RAF", "USAF", "DDT", "TNT",
	"UN", "US", "USA", "UK", "USSR", "LCVP", "HBIM", "AEF",
	"USN", "USS", "HMS", "RMS", "EU",
}

def _is_acronym(s: str) -> bool:
	"""
	Returns True for true acronyms ('NASA', 'FBI', 'A.E.F.', 'LCVP', 'SPAR'),
	and False for ordinary English words in uppercase ('MODEL', 'PLANE', 'HELLO')
	or alphanumeric designations ('A1B', 'F-16').
	"""
	# 1. Must be a single whitespace-separated token
	if len(s.split()) != 1:
		return False

	# 2. Reject alphanumeric designations with numbers (A1B, F-16, C-46)
	if any(c.isdigit() for c in s):
		return False

	# 3. Extract pure letters
	letters = re.sub(r'[^A-Za-z]', '', s)
	if len(letters) < 2 or not letters.isupper():
		return False

	# 4. Dotted abbreviations are always acronyms: 'A.E.F.', 'U.S.', 'L.C.V.P.'
	if '.' in s:
		return True

	# 5. Protected acronyms (bypass dictionary so 'CARE' stays an acronym)
	if letters in _PROTECTED_WORD_ACRONYMS or letters in _COMMON_ACRONYMS:
		return True

	# 6. Length ceiling: acronyms are rarely > 6 chars (avoids screaming words)
	if len(letters) > 6:
		return False

	# 7. Ordinary English dictionary word check ('MODEL', 'PLANE', 'HELLO' -> False)
	if _ENGLISH_WORDS and s.lower() in _ENGLISH_WORDS:
		return False

	return True

def _cap_score(s: str) -> int:
	return sum(1 for c in s if c.isupper())

# Non-plural English words ending in -men that should not be mapped to -man
_NON_PLURAL_MEN = frozenset({
	"abdomen", "acumen", "albumen", "amen", "bitumen", "bremen", "carmen",
	"cyclamen", "dolmen", "flamen", "foramen", "hymen", "lumen", "numen",
	"omen", "ramen", "regimen", "rumen", "semen", "specimen", "stamen",
	"yemen",
})

# Known irregular English noun plurals -> singular lemma
_IRREGULAR_NOUN_PLURALS = {
	"people": "person",
	"children": "child",
	"feet": "foot",
	"teeth": "tooth",
	"geese": "goose",
	"mice": "mouse",
	"oxen": "ox",
}

# Known -ves irregular plurals -> singular lemma
_IRREGULAR_VES_PLURALS = {
	"shelves": "shelf",
	"knives": "knife",
	"wolves": "wolf",
	"leaves": "leaf",
	"halves": "half",
	"calves": "calf",
	"scarves": "scarf",
	"lives": "life",
	"wives": "wife",
	"loaves": "loaf",
	"thieves": "thief",
	"sheaves": "sheaf",
}

def _singular_candidates(low: str) -> List[str]:
	"""
	Propose candidate singular roots for `low`, covering:
	  1. Regular suffix rules (-ies -> -y, -ches/-shes/-xes/-zes/-sses/-oes -> strip -es, -s -> strip -s)
	  2. Irregular ablaut plurals: -men -> -man & -women -> -woman (congressmen -> congressman, servicemen -> serviceman, women -> woman)
	  3. Irregular f/fe plurals: -ves -> -f / -fe (shelves -> shelf, knives -> knife)
	  4. Irregular root plurals: children -> child, people -> person, feet -> foot, etc.
	Multi-word compound phrases ('freshmen congressmen', 'school children') are supported via last-token inspection.
	"""
	out = []
	words = low.split()
	last = words[-1] if words else ""
	prefix = (" ".join(words[:-1]) + " ") if len(words) > 1 else ""

	# 1. Regular -ies -> -y (batteries -> battery, field batteries -> field battery)
	if low.endswith("ies") and len(last) > 4:
		out.append(low[:-3] + "y")

	# 2. Sibilant plurals -ches, -shes, -xes, -zes, -sses, -oes (trenches -> trench)
	elif low.endswith(("ches", "shes", "xes", "zes", "sses", "oes")) and len(last) > 4:
		out.append(low[:-2])

	# 3. Irregular f/fe plurals: -ves -> -f / -fe (shelves -> shelf, knives -> knife)
	elif last in _IRREGULAR_VES_PLURALS:
		out.append(prefix + _IRREGULAR_VES_PLURALS[last])

	# 4. Standard -s (cars -> car, freight cars -> freight car)
	elif low.endswith("s") and not low.endswith("ss") and len(last) > 3:
		out.append(low[:-1])

	# 5. Irregular -women -> -woman & -men -> -man
	# Supports compounds ('congressmen' -> 'congressman', 'spokesmen' -> 'spokesman', 'freshmen' -> 'freshman', 'women' -> 'woman', 'men' -> 'man')
	if last.endswith("women") and len(last) >= 5:
		out.append(low[:-2] + "an")
	elif last.endswith("men") and len(last) >= 3 and last not in _NON_PLURAL_MEN:
		out.append(low[:-2] + "an")

	# 6. Irregular root plurals (children -> child, people -> person)
	if last in _IRREGULAR_NOUN_PLURALS:
		out.append(prefix + _IRREGULAR_NOUN_PLURALS[last])

	return [c for c in dict.fromkeys(out) if c and c != low]

def _canonical_group_keys(
	cluster_canonicals: Dict[int, Dict],
	protected_plurals: Optional[set] = None,
	verbose: bool = False,
) -> Tuple[Dict[int, str], Dict[str, str]]:
	"""
	Single definition of "these canonicals are the same name", shared by
	_resolve_shared_canonicals and _harmonize_final_canonicals.

	Two canonicals have the same key when they differ only by case, spacing/punctuation,
	dotted-acronym form, or an attested singular/plural ('tank' / 'tanks' / 'Tank').
	A plural maps to its singular only if the singular is itself a canonical of some
	cluster and the plural is not protected ('arms', 'quarters', ...).

	Returns (keys, plural_of): keys[cid] -> group key; plural_of[surface] -> singular spacing key.
	"""
	protected = _HARMONIZE_PROTECTED_PLURALS if protected_plurals is None else protected_plurals

	surfaces = {cid: m['canonical'] for cid, m in cluster_canonicals.items() if m.get('canonical')}
	distinct = set(surfaces.values())
	attested_keys = {_spacing_key(s) for s in distinct if not _is_acronym(s)}

	plural_of: Dict[str, str] = {}
	plural_details: Dict[str, Dict[str, str]] = {}

	for s in distinct:
		low = s.lower()
		if _is_acronym(s) or low in protected or low.endswith("ss"):
			continue

		for cand in _singular_candidates(low):
			k = _spacing_key(cand)
			if k in attested_keys and k != _spacing_key(low):
				plural_of[s] = k
				last_cand = cand.split()[-1]
				if last_cand.endswith("man"):
					rule = "irregular_men"
				elif last_cand in _IRREGULAR_VES_PLURALS.values() or cand.endswith(("f", "fe")):
					rule = "irregular_ves"
				elif last_cand in _IRREGULAR_NOUN_PLURALS.values():
					rule = "irregular_root"
				else:
					rule = "regular_s"
				plural_details[s] = {'singular_candidate': cand, 'target_key': k, 'rule': rule}
				break

	keys = {
		cid: ("ACRONYM::" + _spacing_key(s)) if _is_acronym(s) else plural_of.get(s, _spacing_key(s))
		for cid, s in surfaces.items()
	}

	if verbose:
		print("[CANONICAL GROUP KEYS] Lexical Equivalence Indexing:")
		acronyms = sorted({s for s in distinct if _is_acronym(s)})
		print(f"  ├─ Acronyms {len(acronyms)}")
		for acr in acronyms:
			print(f"  │    {acr}")

		irreg_matches = {s: d for s, d in plural_details.items() if d['rule'] != 'regular_s'}
		print(f"  ├─ Plural -> Singular mappings : {len(plural_of):,} total ({len(plural_of) - len(irreg_matches):,} regular, {len(irreg_matches):,} irregular)")
		if irreg_matches:
			print(f"  ├─ Irregular plural matches (attested in cluster canonicals):")
			for surf, d in sorted(irreg_matches.items()):
				print(f"  │    {surf!r:<20} -> {d['singular_candidate']!r:<20} (group key: {d['target_key']!r}, rule: {d['rule']})")
		else:
			print(f"  ├─ Irregular plural matches : none attested in current canonicals")

		caps_words = sorted(
			{
				s for s in distinct
				if s.isupper() and len(re.sub(r'[^A-Za-z]', '', s)) >= 2 and not _is_acronym(s)
			}
		)
		if caps_words:
			print(f"  ├─ Uppercase Words (non-acronym) {len(caps_words)}")
			for w in caps_words:
				print(f"  │    {w}")

	return keys, plural_of

def _pick_group_surface(
	variants,
	size_by_surface: Dict[str, int],
	plural_of: Dict[str, str],
	original_label_counts: Dict[str, int],
) -> str:
	"""
	Winner among surface variants: 
	singular first, 
	real corpus label, 
	frequency, size, 
	capitalisation, 
	lexicographic.
	"""
	pool = [s for s in variants if s not in plural_of] or list(variants)
	return max(
		pool,
		key=lambda s: (
			s in original_label_counts,
			original_label_counts.get(s, 0),
			size_by_surface[s],
			_cap_score(s),
			s,
		),
	)

def _label_tokens(label: str) -> set:
	"""Lowercased tokens with trailing punctuation stripped (same as selection)."""
	return {t for t in (re.sub(r'[^\w]+$', '', w.lower()) for w in label.split()) if t}

def _tokens_match(a: str, b: str) -> bool:
	"""Equal, or regular plural of each other ('tank'/'tanks', 'battery'/'batteries', 'trench'/'trenches').
	Deliberately no fuzzy matching and no -ing stripping ('stand' != 'standing')."""
	if a == b:
		return True
	if len(a) < 3 or len(b) < 3:
		return False
	for x, y in ((a, b), (b, a)):
		if y == x + "s" or y == x + "es":
			return True
		if x.endswith("y") and y == x[:-1] + "ies":
			return True
	return False

def _name_matches_label(name_toks: set, label: str) -> bool:
	"""True if every token of the canonical name is matched (plural-aware) by some token of `label`."""
	if not name_toks:
		return False
	label_toks = _label_tokens(label)
	return all(any(_tokens_match(n, l) for l in label_toks) for n in name_toks)

_CORE_PREPOSITIONS = frozenset(
	"of in on at with over under near from by for during into onto across along above below "
	"behind beside between inside outside through toward towards upon within without after "
	"before around against to".split()
)

def _stem_token(t: str) -> str:
	"""
	Crude plural stemmer used only to compare phrases
	('tanks' -> 'tank', 'batteries' -> 'battery', 'workmen' -> 'workman').
	"""
	if t.endswith("ies") and len(t) > 4:
		return t[:-3] + "y"

	if t.endswith(("ches", "shes", "xes", "zes", "sses")) and len(t) > 4:
		return t[:-2]

	if t.endswith("men") and len(t) >= 3 and t not in _NON_PLURAL_MEN:
		return t[:-2] + "an"

	if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
		return t[:-1]

	return t

def _stem_seq(label: str) -> List[str]:
	return [_stem_token(t) for t in re.findall(r"[a-z0-9]+", label.lower())]

def _head_phrase_stems(label: str) -> List[str]:
	"""Stemmed tokens before the first preposition ('storage tank room' keeps all; 'tank of water' -> ['tank'])."""
	out = []
	for t in re.findall(r"[a-z0-9]+", label.lower()):
		if out and t in _CORE_PREPOSITIONS:
			break
		out.append(_stem_token(t))
	return out

def _build_label_index(original_label_counts: Dict[str, int]) -> Dict[str, str]:
	"""stem-key -> most frequent corpus surface ('storagetank' -> 'storage tank')."""
	best: Dict[str, Tuple[int, str]] = {}
	for label, cnt in original_label_counts.items():
		key = "".join(_stem_seq(label))
		if key and (key not in best or (cnt, label) > best[key]):
			best[key] = (cnt, label)
	return {k: v[1] for k, v in best.items()}

def _attested_core(
	members: List[str],
	surface: str,
	label_index: Dict[str, str],
	taken_keys: set,
	min_support_frac: float = 0.5,
) -> Optional[Tuple[str, bool]]:
	"""
	For a cluster demoted from the shared name `surface`, look for a QUALIFIED core:
	the name plus 1-2 qualifier words, taken from the END of the members' head phrases
	('storage tank', 'dressing station'), which is

	  * strictly longer than the shared name (a bare name is what we are leaving),
	  * supported by >= max(2, ceil(min_support_frac * n)) members (joint, contiguous),
	  * ATTESTED: it is itself a corpus label (plural-insensitive), and
	  * not already the canonical of another cluster (that would create a new shared name).

	Returns (surface_label, is_virtual) or None. is_virtual is True when the label is
	not one of this cluster's members, in which case it must be injected like a virtual.
	"""
	name = _stem_seq(surface)
	n = len(members)
	if not name or n < 2:
		return None
	need = max(2, -(-int(min_support_frac * 100) * n // 100))  # ceil without importing math
	heads = [_head_phrase_stems(m) for m in members]
	L = len(name)

	cands = set()
	for h in heads:
		if len(h) > L and h[-L:] == name:
			for q in (1, 2):
				if len(h) >= L + q:
					cands.add(tuple(h[-(L + q):]))
	scored = []
	for c in cands:
		support = sum(1 for h in heads if len(h) >= len(c) and tuple(h[-len(c):]) == c)
		if support >= need:
			scored.append((support, len(c), c))
	for support, _, c in sorted(scored, key=lambda t: (-t[0], -t[1], t[2])):
		key = "".join(c)
		if key in taken_keys:
			continue
		label = label_index.get(key)
		if label is None:
			continue
		member = next((m for m in members if "".join(_stem_seq(m)) == key), None)
		return (member, False) if member is not None else (label, True)
	return None

def _resolve_shared_canonicals(
	cluster_canonicals: Dict[int, Dict],
	cluster_centroids: Dict[int, np.ndarray],
	cluster_members: Dict[int, List[str]],
	original_label_counts: Dict[str, int],
	threshold: float,
	low_margin_ratio: float=1.5, # evidence decisions closer than this are flagged as coin flips
	verbose: bool = False,
) -> Dict[int, Dict]:
	"""
	Post-pass over clusters whose canonicals share a NAME.

	"Share a name" is decided by _canonical_group_keys (the same definition harmonize
	uses): case, spacing/punctuation, dotted acronyms and attested singular/plural all
	collapse, so 'tank' / 'tanks' / 'Tank' are ONE group. Previously the resolver grouped
	on the exact lowercase string and clusters later renamed by harmonize bypassed it.

	Steps per group
	---------------
	1. Group surface (name evidence only). Renaming is owned by _harmonize_final_canonicals.
	2. Primary neighbourhood by NAME EVIDENCE: evidence[c] = sum of corpus counts of the
	   members of c that contain the name (plural-aware token match).
	3. Anchored membership: keep clusters within `threshold` of the primary neighbourhood's
	   mean centroid. No chaining.
	4. Demoted clusters get, in order: an ATTESTED qualified core (see _attested_core: the name plus
	   1-2 qualifiers, a corpus label, majority support), else real_fallback, else real_runner_up.
	   A fallback in the same name group does not count. If none remains the cluster is
	   'kept_no_alternative'. shared_fallback_kind records which one was used.

	Fields written on every cluster in a multi-cluster group:
		shared_resolution, shared_group_size, shared_anchor_similarity,
		shared_name_evidence, shared_threshold, shared_key, shared_surface,
		shared_margin, shared_low_margin
		shared_demoted_from (demoted only)
	`shared_margin` is evidence(seed neighbourhood) / evidence(best other neighbourhood),
	None when the group is kept whole. `shared_low_margin` is True when it is < low_margin_ratio.
	"""
	if verbose:
		print("-"*130)
		print(f"[RESOLVE SHARED CANONICALS]")
		print(f"  ├─ unique labels {len(original_label_counts)}")
		print(f"  ├─ Clusters      {len(cluster_canonicals)} with {len(cluster_centroids)} centroids")
		print(f"  ├─ demotion th   {threshold}")

	# 0. Grouping on the harmonize key (before the loop)
	keys, plural_of = _canonical_group_keys(
		cluster_canonicals=cluster_canonicals, 
		protected_plurals=None, 
		verbose=verbose
	)

	label_index = _build_label_index(original_label_counts)  # stem-key -> corpus surface (for attested cores)
	canonical_keys = {_spacing_key(m["canonical"]) for m in cluster_canonicals.values() if m.get("canonical")}
	groups: Dict[str, List[int]] = defaultdict(list)
	for cid in cluster_canonicals:
		if cid in keys:
			groups[keys[cid]].append(int(cid))

	stats = Counter()
	for key in sorted(groups):
		cids = sorted(groups[key])
		if len(cids) == 1:
			continue

		# 1. Group surface and all its spelling variants
		variants = sorted({cluster_canonicals[c]["canonical"] for c in cids})
		size_by_surface = Counter()
		for c in cids:
			size_by_surface[cluster_canonicals[c]["canonical"]] += int(cluster_canonicals[c]["size"])
		
		surface = _pick_group_surface(variants, size_by_surface, plural_of, original_label_counts)
		if len(variants) > 1:
			stats["groups_with_variants"] += 1
		if len({v.lower() for v in variants}) > 1:
			stats["groups_beyond_exact_match"] += 1

		stats["shared_groups"] += 1

		# 2. Name evidence and primary neighbourhood
		name_tok_sets = [_label_tokens(v) for v in variants]
		evidence = {
			c: sum(
				original_label_counts.get(m, 1)
				for m in cluster_members[c]
				if any(_name_matches_label(nt, m) for nt in name_tok_sets)
			)
			for c in cids
		}
		volume = {
			c: sum(original_label_counts.get(m, 1) for m in cluster_members[c])
			for c in cids
		}

		V = np.vstack([cluster_centroids[c] for c in cids]).astype(float)
		V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
		S = V @ V.T

		scored = []
		for i, c in enumerate(cids):
			nb = [j for j in range(len(cids)) if S[i, j] >= threshold]
			score = (
				sum(evidence[cids[j]] for j in nb),
				sum(volume[cids[j]] for j in nb),
				len(nb),
				-c,
			)
			scored.append((score, i, nb))
		best = max(scored, key=lambda t: t[0])
		_, seed, nb = best

		# 3. Anchored membership threshold cut
		anchor = V[nb].mean(axis=0)
		anchor /= np.linalg.norm(anchor) + 1e-12
		anchor_sim = V @ anchor
		keep = {j for j in range(len(cids)) if anchor_sim[j] >= threshold} | {seed}
		stats["groups_kept_whole" if len(keep) == len(cids) else "groups_split"] += 1

		# How decisive was the evidence for the winning neighbourhood?
		margin = None
		if len(keep) < len(cids):
			nb_set = set(nb)
			others = [t[0][0] for t in scored if t[1] not in nb_set]
			margin = best[0][0] / max(max(others), 1) if others else None
		low_margin = margin is not None and margin < low_margin_ratio

		changes = []
		for j, c in enumerate(cids):
			meta = cluster_canonicals[c]
			meta.update(
				shared_group_size=len(cids),
				shared_anchor_similarity=float(anchor_sim[j]),
				shared_name_evidence=int(evidence[c]),
				shared_threshold=float(threshold),
				shared_key=key,
				shared_surface=surface,
				shared_margin=None if margin is None else float(margin),
				shared_low_margin=bool(low_margin),
			)
			if j in keep:
				meta["shared_resolution"] = "kept"
				continue

			same_name = {key} | {_spacing_key(v) for v in variants}
			fallback, kind, as_virtual = None, None, False

			# 4a. An ATTESTED qualified core with majority support beats a synthesized/bare name
			core = _attested_core(
				cluster_members[c], 
				surface, 
				label_index, 
				taken_keys=canonical_keys - {_spacing_key(meta["canonical"])},
			)
			if core is not None:
				fallback, as_virtual = core
				kind = "attested_core"
			else:
				# 4b. Otherwise the best real member, then the real runner-up
				for field in ("real_fallback", "real_runner_up"):
					f = meta.get(field)
					if f and _spacing_key(f) not in same_name and plural_of.get(f, _spacing_key(f)) != key:
						fallback, kind = f, field
						break

			if fallback is None:
				meta["shared_resolution"] = "kept_no_alternative"
				stats["kept_no_alternative"] += 1
				continue

			meta["shared_resolution"] = "demoted"
			meta["shared_demoted_from"] = meta["canonical"]
			meta["shared_fallback_kind"] = kind
			meta["canonical"] = fallback
			meta["virtual"] = as_virtual  # an attested core that is not a member is injected like a virtual
			meta["score"] = meta.get("real_fallback_score", meta["score"])
			stats["demoted_" + kind] += 1
			stats["demoted"] += 1
			
			if low_margin:
				stats["demoted_low_margin"] += 1

			changes.append((c, fallback, anchor_sim[j]))

		if verbose and changes:
			demoted = {c: fb for c, fb, _ in changes}
			flag = f"[LOW MARGIN {margin:.2f}x < {low_margin_ratio}x]" if low_margin else ""

			print(f"\n{len(cids)} clusters: {cids} SHARED CANONICAL LABEL: {repr(surface):<25}{flag}")

			for j, c in enumerate(cids):
				tag = "KEPT" if j in keep else f"DEMOTED (< {threshold}) {demoted[c]}" if c in demoted else "KEPT_NO_ALT"
				print(
					f"cluster {c:5d} "
					f"anchor_sim: {anchor_sim[j]:.4f} "
					f"evidence: {evidence[c]:<5}"
					f"{tag!r:<45}"
					f"{cluster_members[c][:13]}"
				)

	if verbose:
		print(f"\nRESOLVED SHARED CANONICALS")
		print(json.dumps(stats, indent=2, ensure_ascii=False))
		print("-"*70)

	return cluster_canonicals

def report_shared_group_similarities(
	cluster_canonicals: Dict[int, Dict],
	cluster_centroids: Dict[int, np.ndarray],
	cluster_members: Dict[int, List[str]],
	names: List[str],
	n_members: int = 3,
) -> Dict[str, Dict]:
	print("-"*120)
	out = {}
	for name in names:
		cids = sorted(
			c for c, m in cluster_canonicals.items()
			if m['canonical'].lower() == name.lower()
		)

		if len(cids) < 2:
			print(f"SKIPPED {repr(name):<15} < {len(cids)} clusters!")
			continue
		
		V = np.vstack([cluster_centroids[c] for c in cids]).astype(float)
		V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
		S = V @ V.T
		off = S[~np.eye(len(cids), dtype=bool)]
		mean_to_others = (S.sum(axis=1) - 1.0) / (len(cids) - 1)

		print(
			f"\n[{name!r}] {len(cids)} clusters | pairwise sim min {off.min():.3f} "
			f"median {np.median(off):.3f} max {off.max():.3f}"
		)

		for i, c in sorted(enumerate(cids), key=lambda x: -mean_to_others[x[0]]):
			print(
				f"    cluster {c:6d} mean sim to others {mean_to_others[i]:.3f} "
				f"{cluster_members[c][:n_members]}"
			)
		
		out[name] = {'cluster_ids': cids, 'pairwise': S.tolist()}

	print("-"*120)

	return out

def _harmonize_final_canonicals(
	cluster_canonicals: Dict[int, Dict],
	original_label_counts: Dict[str, int],
	protected_plurals: Optional[set] = None,
	verbose: bool = False,
) -> Dict[int, Dict]:
	"""
	Global post-pass that unifies surface variants of the chosen canonicals:
	1) case ('Nurse' / 'nurse'), 
	2) spacing and punctuation ('ice breaker' / 'icebreaker', 'dug-out' / 'dugout'),
	3) attested singular/plural ('car' / 'cars').

	It does NOT overwrite meta['canonical']. 
	Internal steps (virtual-row injection, remove_problematic_clustered_labels) 
	require the canonical to be a member of its cluster, 
	and a harmonized name often is not ('wing tip' -> 'wingtip').

	Instead each cluster gets a display name:

		meta['canonical_harmonized']   final name (equals 'canonical' if unchanged)
		meta['changed_by_harmonize']   bool
		meta['canonical_pre_harmonize']  old name, only when changed

	cluster() applies the display names as a string rename after
	remove_problematic_clustered_labels(). 
	All clusters sharing a surface are in
	the same group and get the same winner, so the rename is well defined.

	Rules
	-----
	* Names are compared on a normalised key: lowercase, with every character that is
		not a letter or digit removed. Digits are kept, so different designations never
		merge ('C-46' vs 'C-47'), while formatting variants do ('B-17G' / 'B17G').
	* Plural -> singular only when the singular is itself an attested canonical
		(compared on the same key, so 'icebreakers' finds 'ice breaker' and
		'gun-mounts' finds 'gun mount').
	* Protected plurals (different words: arms, papers, grounds, ...) never map.
	* All-caps acronyms never merge with ordinary words 
		('SPAR' vs 'spars', 'CARE' vs 'care'). 
		They are compared on their letters, so a dotted acronym and its plain form do merge 
		('A.E.F.' / 'AEF', 'L.C.V.P.' / 'LCVP').
	* Winner: singular form first, then a real corpus label, then corpus
		frequency, then total cluster size, then capitalisation, then lexicographic.
	"""
	if verbose:
		print("[CANONICAL LABEL HARMONIZATION]")
		print(f"  ├─ Vocabs (Dict) {len(_ENGLISH_WORDS)}")
		print(f"  ├─ unique labels {len(original_label_counts)}")
		print(f"  ├─ Clusters      {len(cluster_canonicals)}")

	keys, plural_of = _canonical_group_keys(
		cluster_canonicals=cluster_canonicals,
		protected_plurals=protected_plurals,
		verbose=False, # intentional
	)
	
	surfaces = {
		cid: m['canonical'] 
		for cid, m in cluster_canonicals.items() 
		if m.get('canonical')
	}

	groups: Dict[str, list] = defaultdict(list)
	for cid in surfaces:
		groups[keys[cid]].append(cid)

	stats, examples = Counter(), []
	for cids in groups.values():
		variants = {
			cluster_canonicals[c]['canonical'] 
			for c in cids
		}
		if len(variants) == 1:
			for c in cids:
				m = cluster_canonicals[c]
				m['canonical_harmonized'] = m['canonical']
				m['changed_by_harmonize'] = False
			continue

		size = Counter()
		for c in cids:
			size[cluster_canonicals[c]['canonical']] += int(cluster_canonicals[c].get('size', 1))
		
		winner = _pick_group_surface(variants, size, plural_of, original_label_counts)

		stats['groups_changed'] += 1

		for c in cids:
			m = cluster_canonicals[c]
			m['canonical_harmonized'] = winner
			m['changed_by_harmonize'] = m['canonical'] != winner
			if m['changed_by_harmonize']:
				m['canonical_pre_harmonize'] = m['canonical']
				stats['clusters_renamed'] += 1

		examples.append((sorted(variants), winner))

	if verbose:
		print(f"  ├─ changed group(s)   {stats['groups_changed']}")
		print(f"  └─ renamed cluster(s) {stats['clusters_renamed']}\n")
		for variants, winner in examples:
			print(f"{repr(winner):<27}{variants}")
		print("-"*70)

	return cluster_canonicals

def _finalize_selection_records(
	selection_records: List[Dict],
	cluster_canonicals: Dict[int, Dict],
	pre_postpass: Dict[int, str],
) -> None:
	for rec in selection_records:
		cid = rec['cluster_id']
		meta = cluster_canonicals[cid]
		final = meta.get('canonical_harmonized', meta['canonical'])
		rec['canonical_selected'] = final
		rec['changed_by_postpass'] = final != pre_postpass[cid]
		rec['is_virtual'] = meta['virtual']  # final state, not pre-post-pass
		rec['harmonize'] = {
			'changed': bool(meta.get('changed_by_harmonize', False)),
			'from':    meta.get('canonical_pre_harmonize'),
		}
		rec['shared'] = {
			'resolution':            meta.get('shared_resolution'),
			'group_size':            meta.get('shared_group_size'),
			'anchor_similarity':     meta.get('shared_anchor_similarity'),
			'name_evidence':         meta.get('shared_name_evidence'),
			'threshold':             meta.get('shared_threshold'),
			'demoted_from':          meta.get('shared_demoted_from'),
			'group_key':             meta.get('shared_key'),
			'fallback_kind':         meta.get('shared_fallback_kind'),
			'margin':                meta.get('shared_margin'),
			'low_margin':            meta.get('shared_low_margin'),
			'spelling_unified_from': meta.get('spelling_unified_from'),
		}

def _clean(v, ndigits: int = 4):
	"""numpy -> python; NaN -> None; floats rounded for readability."""
	if isinstance(v, (np.bool_, bool)):
		return bool(v)
	if isinstance(v, (np.integer, int)):
		return int(v)
	if isinstance(v, (np.floating, float)):
		return None if np.isnan(v) else round(float(v), ndigits)
	return v

def _candidate_json(r: Dict) -> Dict:
	return {
		'rank': _clean(r['rank']),
		'label': r['candidate'],
		'is_virtual': _clean(r['is_virtual']),
		'roles': [
			role for role, flag in (
				('selected', r['is_selected']),
				('pure_similarity_winner', r['is_pure_sim_winner']),
				('no_frequency_winner', r['is_no_freq_winner']),
			) if flag
		],
		'head_token': r['head_token'],
		'corpus_freq': _clean(r['raw_freq']),
		'scores': {
			'similarity':  _clean(r['sim']),
			'frequency':   _clean(r['freq_score']),
			'head':        _clean(r['head_score']),
			'containment': _clean(r['cont_score']),
			'brevity':     _clean(r['brevity_score']),
		},
		'composite_without_frequency': _clean(r['composite_no_freq']),
		'composite': _clean(r['composite']),
		'eligible': _clean(r.get('eligible', True)),
	}

def _cluster_json(rec: Dict, cands: List[Dict]) -> Dict:
	return {
		'cluster_id': _clean(rec['cluster_id']),
		'size': _clean(rec['cluster_size']),
		'members': rec['members'].split(" | "),
		'canonical': rec['canonical_selected'],
		'harmonize': rec['harmonize'],
		'canonical_pre_postpass': rec['canonical_pre_postpass'],
		'changed_by_postpass': _clean(rec['changed_by_postpass']),
		'is_virtual': _clean(rec['is_virtual']),
		'selection_method': rec['selection_method'],
		'freq_guard': rec['freq_guard'],
		'shared_canonical': {
			k: (v if isinstance(v, str) else _clean(v))
			for k, v in rec['shared'].items()
		},
		'margin_to_runner_up': _clean(rec['margin_to_runner_up']),
		'numeric': {
			'ineligible': _clean(rec.get('numeric_ineligible', 0)),
			'unresolved': _clean(rec.get('numeric_unresolved', False)),
		},
		'winners': {
			'selected': rec['canonical_pre_postpass'],
			'composite_before_guard': rec['composite_winner_pre_guard'] or None,
			'without_frequency': rec['no_freq_winner'] or None,
			'pure_similarity': rec['pure_sim_label'],
			'runner_up': rec['runner_up'] or None,
		},
		'virtual_hypernym': {
			'candidate': rec['virtual_candidate'] or None,
			'entered_pool': _clean(rec['virtual_entered_pool']),
			'route': rec['virtual_route'] or None,
			'support': _clean(rec['virtual_support']),
			'threshold': _clean(rec['virtual_threshold']),
			'note': rec['virtual_note'],
		},
		'candidates': [_candidate_json(r) for r in cands],
	}

def _build_clusters_json(
	selection_records: List[Dict],
	candidate_records: List[Dict],
) -> List[Dict]:
	by_cluster: Dict[int, List[Dict]] = defaultdict(list)
	for r in candidate_records:
		by_cluster[r['cluster_id']].append(r)
	return [
		_cluster_json(rec, sorted(by_cluster[rec['cluster_id']], key=lambda r: r['rank']))
		for rec in selection_records
	]

def _build_debug_payload(
	clusters_json: List[Dict],
	selection_records: List[Dict],
	n_candidates: int,
	weights: Dict[str, float],
	min_support: float,
	virtual_gates: Dict[str, Any],
	freq_gain_guard: float,
	feature_space_augmentation: Optional[Dict[str, Any]] = None,
) -> Dict:
	method_counts = Counter(rec['selection_method'] for rec in selection_records)
	resolution_counts = Counter(
		rec['shared']['resolution']
		for rec in selection_records
		if rec['shared'].get('resolution')
	)
	virtual_route_counts = Counter(
		rec['virtual_route'] for rec in selection_records
		if rec.get('virtual_entered_pool') and rec.get('virtual_route')
	)
	virtual_winner_route_counts = Counter(
		rec['virtual_route'] for rec in selection_records
		if rec.get('is_virtual') and rec.get('virtual_route')
	)
	return {
		'meta': {
			'n_clusters': len(clusters_json),
			'n_candidates': n_candidates,
			'weights': weights,
			'min_support': min_support,
			'virtual_gates': virtual_gates,
			'freq_gain_guard': freq_gain_guard,
			'feature_space_augmentation': feature_space_augmentation,
			'selection_method_counts': dict(method_counts.most_common()),
			'virtual_winners': sum(1 for c in clusters_json if c['is_virtual']),
			'virtual_route_counts': dict(virtual_route_counts.most_common()),
			'virtual_winner_route_counts': dict(virtual_winner_route_counts.most_common()),
			'changed_by_postpass': sum(1 for c in clusters_json if c['changed_by_postpass']),
			'shared_resolution_counts': dict(resolution_counts.most_common()),
		},
		'clusters': clusters_json,
	}

def _write_debug_json(
	path: str,
	payload: Dict,
	verbose: bool = False,
) -> None:
	with open(path, 'w', encoding='utf-8') as f:
		json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
	
	if verbose:
		print(f"[CLUSTERS WITH CANONICALS]")
		print(f"  ├─ {len(payload['clusters'])} clusters")
		print(f"  ├─ {payload['meta']['n_candidates']} candidates")
		print(f"  ├─ {path}")

def _print_selection_overview(
	selection_records: List[Dict],
	virtual_rejections: Counter,
) -> None:
	sel = pd.DataFrame(selection_records)
	print("\nHow canonicals were chosen:")
	for m, cnt in sel['selection_method'].value_counts().items():
		print(f"  {m:<34} {cnt:6d} ({cnt / len(sel) * 100:5.1f}%)")

	routes = sel.loc[sel['virtual_entered_pool'], 'virtual_route'].value_counts()
	if len(routes):
		print("  Virtual candidates entering the pool, by route:")
		for r, cnt in routes.items():
			won = int(((sel['virtual_route'] == r) & sel['is_virtual']).sum())
			print(f"    {r:<14} {cnt:6d} entered, {won:6d} won")

	dup = sel['canonical_selected'].value_counts()
	dup = dup[dup > 1]
	if len(dup):
		print(
			f"  Canonicals shared by >1 cluster: {len(dup)} "
			f"(top: {', '.join(f'{k!r}x{v}' for k, v in dup.head(8).items())})"
		)

	print(f"  Postpass (case-collision) changed: {int(sel['changed_by_postpass'].sum())} cluster(s)")
	if virtual_rejections:
		print(f"  Virtual candidates rejected by the quality gates: {dict(virtual_rejections)}")

def _categorize_trades(
	total_sim_loss: List[float],
	total_freq_gain: List[float],
	questionable_examples: List[Dict],
) -> Dict[str, List[Dict]]:
	"""Mutually exclusive partition of every (sim_loss, freq_gain) trade."""
	buckets: Dict[str, List[Dict]] = {
		'free_upgrades': [],       # s <= 2%, f >= 1.0
		'high_yield': [],          # s <= 5%, f >= 5.0
		'structural': [],          # f < 1.0, s <= 5%
		'fair': [],                # s <= 8%, f >= 2.0
		'high_loss_good_gain': [], # s > 8%, f >= 5.0
		'questionable': [],        # (s > 8% and f < 2.0) or s > 12%
		'other_mild': [],
	}
	for idx, (s, f) in enumerate(zip(total_sim_loss, total_freq_gain)):
		ex = questionable_examples[idx] if idx < len(questionable_examples) else None
		item = {'sim_loss': s, 'freq_gain': f, 'example': ex}
		if s <= 0.02 and f >= 1.0:
			buckets['free_upgrades'].append(item)
		elif s <= 0.05 and f >= 5.0:
			buckets['high_yield'].append(item)
		elif f < 1.0 and s <= 0.05:
			buckets['structural'].append(item)
		elif s <= 0.08 and f >= 2.0:
			buckets['fair'].append(item)
		elif s > 0.08 and f >= 5.0:
			buckets['high_loss_good_gain'].append(item)
		elif (s > 0.08 and f < 2.0) or s > 0.12:
			buckets['questionable'].append(item)
		else:
			buckets['other_mild'].append(item)
	return buckets

def _print_tradeoff_analysis(
	total_sim_loss: List[float],
	total_freq_gain: List[float],
	questionable_examples: List[Dict],
) -> None:
	print(
		f"\nSIMILARITY LOSS "
		f"(min, max): ({np.min(total_sim_loss)}, {np.max(total_sim_loss)}) "
		f"μ±σ: {np.mean(total_sim_loss)} ± {np.std(total_sim_loss)} (Median: {np.median(total_sim_loss)})"
	)
	print(
		f"FREQUENCY GAIN  "
		f"(min, max): ({np.min(total_freq_gain)}, {np.max(total_freq_gain)}) "
		f"μ±σ: {np.mean(total_freq_gain)} ± {np.std(total_freq_gain)} (Median: {np.median(total_freq_gain)}x)"
	)

	b = _categorize_trades(total_sim_loss, total_freq_gain, questionable_examples)
	n_trades = len(total_sim_loss)

	log2_gains = np.log2(np.maximum(total_freq_gain, 0.01))
	sim_losses = np.maximum(total_sim_loss, 0.005)
	trade_roi = log2_gains / (sim_losses * 100)  # doublings per 1% sim loss

	rows = [
		("Free Upgrades      (s <= 2%,  f >= 1x)      ", 'free_upgrades',       "[Semantic drift < noise floor]"),
		("High-Yield Trades  (s <= 5%,  f >= 5x)      ", 'high_yield',          "[High frequency consolidation]"),
		("Fair / Modest      (s <= 8%,  f >= 2x)      ", 'fair',                "[Balanced compromise]"),
		("Structural/Brevity (f <  1x,  s <= 5%)      ", 'structural',          "[Driven by head-token / brevity]"),
		("Mild Adjustments   (s <= 8%,  f in 1-2x)    ", 'other_mild',          "[Benign low-loss variations]"),
		("High Loss & Gain   (s >  8%,  f >= 5x)      ", 'high_loss_good_gain', "[Aggressive trade, inspectable]"),
		("Truly Questionable (s >  8% & f < 2x / >12%)", 'questionable',        "[Poor ROI or high semantic loss]"),
	]
	print("\nCANONICAL SELECTION TRADEOFF ANALYSIS (100% Partitioned):")
	for i, (title, key, note) in enumerate(rows):
		branch = "└─" if i == len(rows) - 1 else "├─"
		cnt = len(b[key])
		print(f"  {branch} {title} {cnt:<5d} ({cnt / n_trades * 100:5.1f}%) {note}")
	print(f"\n  Average Trade ROI: {np.median(trade_roi):.2f} frequency doublings per 1% similarity loss (Median)")

	questionable = b['questionable']
	if questionable:
		print(f"\n[WARNING] {len(questionable)} genuinely questionable trades detected:")
		print(f"{'Sim Loss(%)':<15} {'Freq Gain':<15} {'ROI (doublings/1% loss)'}")
		print("-" * 60)
		for t in sorted(questionable, key=lambda x: x['sim_loss'], reverse=True)[:15]:
			roi = np.log2(max(t['freq_gain'], 0.01)) / (max(t['sim_loss'], 0.005) * 100)
			print(f"{t['sim_loss']*100:<15.2f} {t['freq_gain']:<15.2f}x {roi:<10.2f}")
	else:
		print("\n  ✅ Zero destructive trades detected. All canonical selections maintain strong semantic integrity.")

	_print_overall_verdict(
		avg_sim_loss_pct=np.mean(total_sim_loss) * 100,
		avg_freq_gain=np.mean(total_freq_gain),
	)

def _print_overall_verdict(avg_sim_loss_pct: float, avg_freq_gain: float) -> None:
	print(f"\nOVERALL VERDICT:")
	if avg_sim_loss_pct < 3 and avg_freq_gain > 50:
		print(f"[EXCELLENT] Small quality cost ({avg_sim_loss_pct:.1f}%) for huge frequency benefit ({avg_freq_gain:.0f}x)")
	elif avg_sim_loss_pct < 5 and avg_freq_gain > 10:
		print(f"[GOOD] Acceptable quality cost ({avg_sim_loss_pct:.1f}%) for strong frequency benefit ({avg_freq_gain:.0f}x)")
	elif avg_sim_loss_pct < 8 and avg_freq_gain > 5:
		print(f"[ACCEPTABLE] Moderate quality cost ({avg_sim_loss_pct:.1f}%) for moderate frequency benefit ({avg_freq_gain:.0f}x)")
	else:
		print(
			f"[POOR] High quality cost ({avg_sim_loss_pct:.1f}%) for limited frequency benefit ({avg_freq_gain:.0f}x) "
			f"Consider reducing frequency weight"
		)

def _print_frequency_impact(
	n_clusters: int,
	virtual_used_count: int,
	freq_changed_count: int,
	debug_json_path: Optional[str],
) -> None:
	print("-" * 100)
	print("[CLUSTERING] FREQUENCY WEIGHTING IMPACT")
	print(f"  Total clusters analyzed: {n_clusters}")
	print(f"  Virtual hypernym used as canonical: {virtual_used_count} ({virtual_used_count / n_clusters * 100:.1f}%)")
	print(f"  Clusters where score changed the canonical: {freq_changed_count} ({freq_changed_count / n_clusters * 100:.1f}%)")
	if debug_json_path:  # summarize_canonical_selection reads the JSON
		summarize_canonical_selection(path=debug_json_path)
	print("-" * 100)

def _synthesize_virtual(
	cluster_texts: List[str],
	synth_fn: Callable,
	restore_fn: Callable,
	norm_token_set_fn: Callable,
	norm_tokens_fn: Callable,
	case_registry: Dict[str, str],
) -> Tuple[Optional[str], Optional[str], Dict]:
	"""Returns (virtual_hypernym, vh_raw, vh_info). virtual_hypernym is None if absent or suppressed."""
	vh_info = {'route': '', 'support': 0, 'threshold': 0, 'note': 'cluster too small'}
	if len(cluster_texts) < 2:
		return None, None, vh_info

	vh_raw, vh_info = synth_fn(cluster_texts)
	if vh_raw is None:
		return None, None, vh_info

	norm_vh = set(norm_tokens_fn(vh_raw))
	twin = next((l for l in cluster_texts if norm_token_set_fn(l) == norm_vh), None)
	if twin is not None:
		vh_info['note'] += f" | suppressed: identical to real member {twin!r}"
		return None, vh_raw, vh_info

	virtual_hypernym = restore_fn(vh_raw, cluster_texts)
	# Align with an existing corpus spelling ('industrial' -> 'Industrial')
	registry_hit = case_registry.get(virtual_hypernym.lower())
	if registry_hit is not None and registry_hit != virtual_hypernym:
		vh_info['note'] += f" | respelled via corpus as {registry_hit!r}"
		virtual_hypernym = registry_hit
	return virtual_hypernym, vh_raw, vh_info

def _print_virtual_trace(
	vh_raw: Optional[str],
	virtual_hypernym: Optional[str],
	vh_info: Dict,
	cluster_size: int,
) -> None:
	if vh_raw is None:
		print(f"Virtual: none -- {vh_info['note']}")
	elif virtual_hypernym is None:
		print(f"Virtual: {vh_raw!r} [{vh_info['route']}] {vh_info['note']}")
	else:
		print(
			f"Virtual: {virtual_hypernym!r} [{vh_info['route']}, "
			f"support {vh_info['support']}/{cluster_size}, "
			f"need {vh_info['threshold']}] {vh_info['note']}"
		)

def _centroid_similarities(
	centroid: np.ndarray,
	cluster_embeddings: np.ndarray,
	virtual_hypernym: Optional[str],
	model,
	encode_prompt: Optional[str],
) -> np.ndarray:
	"""Cosine of centroid to every real member (+ the virtual, last, if present)."""
	if virtual_hypernym is not None:
		vh_emb = _encode_(model, [virtual_hypernym], 1, encode_prompt)[0]
		all_embeddings = np.vstack([cluster_embeddings, vh_emb[np.newaxis, :]])
	else:
		all_embeddings = cluster_embeddings
	
	centroid_sim = sklearn.metrics.pairwise.cosine_similarity(centroid.reshape(1, -1), all_embeddings)[0]

	return centroid_sim

def _gate_virtual_by_similarity(
	virtual_hypernym: Optional[str],
	similarities: np.ndarray,
	cluster_size: int,
	min_sim_ratio: Optional[float],
	abs_floor: float, # min acceptable virtual-label similarity
	vh_info: Dict,
	virtual_rejections: Counter,
	max_dist_ratio: Optional[float] = 5.0, # max cosine-distance ratio (1 - v) / (1 - best_real)
	dist_ratio_min_gap: float = 0.08, # require meaningful absolute cosine drop before dist_ratio fires
) -> Tuple[Optional[str], np.ndarray, str]:
	"""
	A virtual is a SUMMARY of the cluster.
	If its embedding is far from the centroid compared with the best real member
	(either by relative similarity ratio, absolute floor, or cosine-distance ratio
	when a real member sits tightly on the centroid), drop it and let a real member win.
	Returns (virtual_hypernym or None, similarities, rejection_tag).
	The tag is '' if nothing was rejected.
	"""
	if virtual_hypernym is None or (min_sim_ratio is None and max_dist_ratio is None):
		return virtual_hypernym, similarities, ""

	# highest centroid similarity among the original labels
	best_real = float(similarities[:cluster_size].max())

	# similarity between the virtual label and the cluster centroid
	sim = float(similarities[cluster_size])

	ratio = sim / max(best_real, 1e-12)
	gap = best_real - sim
	dist_ratio = (1.0 - sim) / max(1.0 - best_real, 1e-4)

	ratio_fail = (min_sim_ratio is not None) and (ratio < min_sim_ratio)
	abs_fail = sim < abs_floor
	dist_fail = (
		(max_dist_ratio is not None)
		and (gap > dist_ratio_min_gap)
		and (dist_ratio >= max_dist_ratio)
	)

	if not (ratio_fail or abs_fail or dist_fail):
		return virtual_hypernym, similarities, ""

	if ratio_fail:
		reason = f"sim ratio {ratio:.2f} < {min_sim_ratio}"
		virtual_rejections['similarity_ratio'] += 1
	elif abs_fail:
		reason = f"abs sim {sim:.3f} < {abs_floor}"
		virtual_rejections['similarity_ratio'] += 1
	else:
		reason = f"dist ratio {dist_ratio:.1f}x >= {max_dist_ratio}x (gap {gap:.3f} > {dist_ratio_min_gap})"
		virtual_rejections['distance_ratio'] += 1

	vh_info['note'] += (
		f" | rejected: {reason} "
		f"(virtual {sim:.3f} vs best member {best_real:.3f})"
	)

	tag = (
		f"[REJECTED VIRTUAL] "
		f"{repr(virtual_hypernym):<25}"
		f"{reason} "
		f"(virtual={sim:.5f}, best_real={best_real:.5f})"
	)

	return None, similarities[:cluster_size], tag

def _build_candidate_pool(
	cluster_texts: List[str],
	virtual_hypernym: Optional[str],
) -> Tuple[List[str], List[bool]]:
	n = len(cluster_texts)
	if virtual_hypernym:
		return cluster_texts + [virtual_hypernym], [False] * n + [True]
	return list(cluster_texts), [False] * n

# Unit aliases -> canonical unit. Only numbers followed by one of these (or an ordinal) take part
# in the signature, so designations ('Ki-46', 'Bf 109', 'Hill 272') are never touched.
_NUM_UNITS = {
	"mm": "mm", "cm": "cm", "km": "km", "inch": "inch", "inches": "inch",
	"ft": "ft", "foot": "ft", "feet": "ft", "yd": "yd", "yard": "yd", "yards": "yd", "mile": "mile", "miles": "mile",
	"lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb", "pdr": "pdr", "pounder": "pdr", "kg": "kg",
	"ton": "ton", "tons": "ton", "tonne": "ton", "tonnes": "ton", "gallon": "gallon", "gallons": "gallon",
	"barrel": "barrel", "barrels": "barrel", "hp": "hp", "kw": "kw", "mw": "mw", "kv": "kv", "volt": "volt", "volts": "volt",
	"mph": "mph", "knot": "knot", "knots": "knot", "kt": "knot", "cc": "cc",
	"gun": "gun", "guns": "gun", "cal": "cal", "caliber": "cal", "calibre": "cal",
	"day": "day", "days": "day", "hour": "hour", "hours": "hour", "minute": "minute", "minutes": "minute",
	"year": "year", "years": "year", "man": "man", "men": "man", "car": "car", "cars": "car",
	"story": "story", "storey": "story", "floor": "floor", "seat": "seat", "seater": "seat", "wheel": "wheel", "wheeler": "wheel",
}
_DANGLING_MEASUREMENT_UNITS = frozenset({
	"mm", "cm", "km", "inch", "inches", "ft", "yd",
	"lb", "lbs", "pdr", "kg", "ton", "tons", "tonne", "tonnes",
	"hp", "kw", "mw", "kv", "mph", "cc", "kt",
})
_NUM_WORDS = {
	"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
	"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
	"eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
	"seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUM_WORD_RE = re.compile(
	r'(?<![A-Za-z])(?:(' + "|".join(_TENS) + r')[\s-]+(one|two|three|four|five|six|seven|eight|nine)|(' + "|".join(_NUM_WORDS) + r'))(?=[\s-]*[A-Za-z])',
	re.I,
)

def _words_to_digits(label: str) -> str:
	"""'six inch gun' -> '6 inch gun', 'twenty-one gun salute' -> '21 gun salute' (only the number words;
	whether a unit follows is decided later), so spelled-out numbers cannot slip past the signature."""
	def sub(m):
		if m.group(1):
			return str(_TENS[m.group(1).lower()] + _NUM_WORDS[m.group(2).lower()])
		return str(_NUM_WORDS[m.group(3).lower()])
	return _NUM_WORD_RE.sub(sub, label)

_ORDINAL_RE = re.compile(r'(?<![A-Za-z0-9])(\d+)(?:st|nd|rd|th)(?![A-Za-z0-9])', re.I)
_NUM_UNIT_RE = re.compile(r'(?<![A-Za-z0-9])(\d{1,3}(?:,\d{3})+|\d*\.?\d+)\s*-?\s*([A-Za-z]+)')

def _numeric_signature(label: str) -> Dict[str, frozenset]:
	"""unit -> set of values, for number+unit pairs and ordinals: '10-ton trailers' -> {'ton': {10.0}};
	'18th century dress' -> {'ord': {18.0}}; 'French 75' / 'Ki-46' / 'Hill 272' -> {} (no unit)."""
	sig: Dict[str, set] = defaultdict(set)
	label = _words_to_digits(label)
	for m in _ORDINAL_RE.finditer(label):
		sig["ord"].add(float(m.group(1)))
	rest = _ORDINAL_RE.sub(" ", label)
	for m in _NUM_UNIT_RE.finditer(rest):
		unit = _NUM_UNITS.get(m.group(2).lower())
		if unit:
			sig[unit].add(float(m.group(1).replace(",", "")))
	return {u: frozenset(v) for u, v in sig.items()}

def _numeric_conflict(cand: Dict[str, frozenset], member: Dict[str, frozenset]) -> bool:
	"""True when a candidate's numeric claim is not backed by a member that states numbers.

	* cardinal units (ton, mm, gun, ...): every (unit, values) the candidate states must be stated
	  identically by the member, so '17 Pounder Guns' cannot name a cluster that holds '170mm gun'
	  and '10-ton trailers' cannot name one that holds '1-tons aanhangwagen'.
	* ordinals ('18th'): they conflict only when both labels state a different one.
	A label that is silent ('French 75', 'gun salute') never conflicts.
	"""
	for u, vals in cand.items():
		if u == "ord":
			if "ord" in member and member["ord"] != vals:
				return True
		elif member.get(u) != vals:
			return True
	return False

def _numeric_eligibility(candidates: List[str], cluster_texts: List[str]) -> np.ndarray:
	"""eligible[i] is False when candidate i makes a numeric claim that a number-bearing member does not back."""
	member_sigs = [s for s in (_numeric_signature(m) for m in cluster_texts) if s]
	if not member_sigs:
		return np.ones(len(candidates), dtype=bool)
	out = np.ones(len(candidates), dtype=bool)
	for i, c in enumerate(candidates):
		sc = _numeric_signature(c)
		if sc and any(_numeric_conflict(sc, s) for s in member_sigs):
			out[i] = False
	return out

INELIGIBLE_SCORE = -1.0  # below any real composite (weights sum to 1, sim >= -1)

def _score_candidates(
	candidates: List[str],
	cluster_texts: List[str],
	similarities: np.ndarray,
	raw_freqs: np.ndarray,
	head_token_fn: Callable,
	containment_fn: Callable,
	weights: Dict[str, float],
) -> Dict[str, np.ndarray]:
	"""Signals 2-5 and both composites (with / without the frequency term)."""
	cluster_size = len(cluster_texts)

	freq_scores = np.log1p(raw_freqs) / np.log1p(raw_freqs.max() + 1e-12)

	head_counts = Counter(head_token_fn(l) for l in cluster_texts)
	head_scores = np.array(
		[head_counts.get(head_token_fn(c), 0) / cluster_size for c in candidates]
	)

	cont_scores = containment_fn(candidates, cluster_texts)

	token_lengths = np.array([len(c.split()) for c in candidates], dtype=float)
	brevity_scores = 1.0 - (token_lengths - 1.0) / max(token_lengths.max(), 1)

	composite_no_freq = (
		weights['sim'] * similarities
		+ weights['head'] * head_scores
		+ weights['cont'] * cont_scores
		+ weights['brev'] * brevity_scores
	)
	combined_scores = composite_no_freq + weights['freq'] * freq_scores

	# Numeric-signature eligibility: a candidate that states a number contradicting a member
	# ('10-ton trailers' vs '1-tons aanhangwagen') cannot name the cluster. If EVERY candidate
	# conflicts the mask is skipped and the cluster is flagged instead of left without a name.
	eligible = _numeric_eligibility(candidates, cluster_texts)
	unresolved = not eligible.any()
	if unresolved:
		eligible = np.ones(len(candidates), dtype=bool)
	elif not eligible.all():
		composite_no_freq = np.where(eligible, composite_no_freq, INELIGIBLE_SCORE)
		combined_scores = np.where(eligible, combined_scores, INELIGIBLE_SCORE)

	return {
		'freq_scores': freq_scores,
		'head_scores': head_scores,
		'cont_scores': cont_scores,
		'brevity_scores': brevity_scores,
		'composite_no_freq': composite_no_freq,
		'combined_scores': combined_scores,
		'eligible': eligible,
		'numeric_unresolved': unresolved,
	}

def _unscored(n: int) -> Dict[str, np.ndarray]:
	"""All-NaN scores for singletons / no frequency data."""
	nan_vec = np.full(n, np.nan)
	out = {
		k: nan_vec for k in (
			'freq_scores', 'head_scores', 'cont_scores', 'brevity_scores',
			'composite_no_freq', 'combined_scores',
		)
	}
	out['eligible'] = np.ones(n, dtype=bool)
	out['numeric_unresolved'] = False
	return out

def _pick_best_candidate(
	scored: bool,
	scores: Dict[str, np.ndarray],
	similarities: np.ndarray,
	raw_freqs: np.ndarray,
	virtual_flags: List[bool],
	cluster_size: int,
	pure_sim_idx: int,
	freq_gain_guard: float,
	sim_gap_guard: float,
	min_virtual_flip_containment: float = 0.10,
	max_freq_sim_loss: float = 0.06,
) -> Dict[str, Any]:
	"""
	Composite argmax + frequency guard (only when frequency flipped the decision).
	Returns best_idx, best_real_idx, composite_idx, nofreq_idx, freq_guard.
	"""
	if not scored:
		# Singleton or no frequency data: pure centroid similarity
		return {
			'best_idx': pure_sim_idx,
			'best_real_idx': pure_sim_idx,
			'composite_idx': None,
			'nofreq_idx': None,
			'freq_guard': 'not_applicable',
		}

	combined = scores['combined_scores']
	composite_idx = int(combined.argmax())
	nofreq_idx = int(scores['composite_no_freq'].argmax())
	best_idx = composite_idx

	if composite_idx == nofreq_idx:
		freq_guard = 'not_triggered'
	elif (
		virtual_flags[nofreq_idx]
		and not virtual_flags[composite_idx]
		and (similarities[composite_idx] - similarities[nofreq_idx]) > sim_gap_guard
	):
		sim_gap = similarities[composite_idx] - similarities[nofreq_idx]
		freq_guard = f'passed (real-vs-virtual sim gap {sim_gap:.3f} > {sim_gap_guard:.2f})'
		best_idx = composite_idx
	else:
		gain = raw_freqs[composite_idx] / max(raw_freqs[nofreq_idx], 1)
		cont_scores = scores.get('cont_scores')
		comp_cont = float(cont_scores[composite_idx]) if cont_scores is not None else 1.0
		best_real_sim = float(similarities[:cluster_size].max())
		sim_loss = best_real_sim - float(similarities[composite_idx])
		if gain < freq_gain_guard:
			freq_guard = f'reverted ({gain:.1f}x < {freq_gain_guard:.0f}x)'
			best_idx = nofreq_idx
		elif not virtual_flags[composite_idx] and sim_loss >= max_freq_sim_loss:
			freq_guard = f'reverted (sim loss {sim_loss:.3f} >= {max_freq_sim_loss:.2f})'
			best_idx = nofreq_idx
		elif (
			virtual_flags[nofreq_idx]
			and not virtual_flags[composite_idx]
			and cluster_size >= 6
			and comp_cont < min_virtual_flip_containment
		):
			freq_guard = (
				f'reverted (containment {comp_cont:.2f} < {min_virtual_flip_containment:.2f} vs virtual)'
			)
			best_idx = nofreq_idx
		else:
			freq_guard = f'passed ({gain:.1f}x)'

	return {
		'best_idx': best_idx,
		'best_real_idx': int(combined[:cluster_size].argmax()),
		'composite_idx': composite_idx,
		'nofreq_idx': nofreq_idx,
		'freq_guard': freq_guard,
	}

def _prefer_attested_singular_idx(
	best_idx: int,
	candidates: List[str],
	virtual_flags: List[bool],
	similarities: np.ndarray,
	combined_scores: np.ndarray,
	eligible: np.ndarray,
	scored: bool,
	min_sim_ratio: float = 0.85,
) -> int:
	"""
	Prefer an attested eligible singular candidate in the same cluster over a
	winning plural candidate (e.g. 'workmen' -> 'Workman'), skipping protected
	plurals, acronyms, -ss words, and low-similarity outliers.
	"""
	chosen = candidates[best_idx]
	low = chosen.lower()
	if _is_acronym(chosen) or low in _HARMONIZE_PROTECTED_PLURALS or low.endswith("ss"):
		return best_idx

	chosen_key = _spacing_key(low)
	chosen_sim = float(similarities[best_idx])

	for sing in _singular_candidates(low):
		target_key = _spacing_key(sing)
		if not target_key or target_key == chosen_key:
			continue
		matches = [
			i for i, cand in enumerate(candidates)
			if i != best_idx
			and eligible[i]
			and not _is_acronym(cand)
			and _spacing_key(cand) == target_key
			and float(similarities[i]) >= min_sim_ratio * chosen_sim
		]
		if matches:
			return max(
				matches,
				key=lambda i: (
					not virtual_flags[i],
					float(combined_scores[i]) if scored else 0.0,
					float(similarities[i]),
				),
			)

	return best_idx

def _label_selection_method(
	composite_idx: Optional[int],
	is_virtual_pick: bool,
	freq_guard: str,
	best_idx: int,
	pure_sim_idx: int,
	singular_promoted: bool = False,
) -> str:
	"""Why this label won."""
	if composite_idx is None:
		return 'singular_preferred' if singular_promoted else 'pure_similarity_fallback'
	if is_virtual_pick:
		return 'virtual_hypernym'
	if singular_promoted:
		return 'singular_preferred'
	if freq_guard.startswith('reverted'):
		return 'freq_guard_revert'
	if freq_guard.startswith('passed'):
		return 'composite_frequency'
	if best_idx == pure_sim_idx:
		return 'composite_agrees_with_similarity'
	return 'composite_structural'

def _tradeoff_for_pick(
	cid: int,
	cluster_texts: List[str],
	candidates: List[str],
	similarities: np.ndarray,
	original_label_counts: Dict[str, int],
	best_idx: int,
	pure_sim_idx: int,
) -> Dict:
	real_freqs = np.array([original_label_counts.get(t, 1) for t in cluster_texts])
	sim_loss = float((similarities[pure_sim_idx] - similarities[best_idx]) / (similarities[pure_sim_idx] + 1e-12))
	freq_gain = float(real_freqs[best_idx] / max(real_freqs[pure_sim_idx], 1))
	return {
		'cluster_id':     cid,
		'pure_choice':    cluster_texts[pure_sim_idx],
		'freq_choice':    candidates[best_idx],
		'pure_freq':      real_freqs[pure_sim_idx],
		'freq_freq':      real_freqs[best_idx],
		'pure_sim':       similarities[pure_sim_idx],
		'freq_sim':       similarities[best_idx],
		'sim_loss':       sim_loss,
		'freq_gain':      freq_gain,
		'cluster_size':   len(cluster_texts),
		'clustered_labels': cluster_texts,
		'questionable':   sim_loss > 0.10 or freq_gain < 3.0,
	}

def _build_candidate_rows(
	cid: int,
	candidates: List[str],
	virtual_flags: List[bool],
	raw_freqs: np.ndarray,
	similarities: np.ndarray,
	scores: Dict[str, np.ndarray],
	best_idx: int,
	pure_sim_idx: int,
	nofreq_idx: Optional[int],
	head_token_fn: Callable,
) -> Tuple[List[Dict], List[int]]:
	"""One row per candidate (verbose table + JSON), with 'rank' filled in. Also returns the ranking."""
	rows = [
		{
			'cluster_id':         cid,
			'candidate':          c,
			'is_virtual':         virtual_flags[i],
			'head_token':         head_token_fn(c),
			'raw_freq':           int(raw_freqs[i]),
			'sim':                float(similarities[i]),
			'freq_score':         float(scores['freq_scores'][i]),
			'head_score':         float(scores['head_scores'][i]),
			'cont_score':         float(scores['cont_scores'][i]),
			'brevity_score':      float(scores['brevity_scores'][i]),
			'composite_no_freq':  float(scores['composite_no_freq'][i]),
			'composite':          float(scores['combined_scores'][i]),
			'eligible':           bool(scores['eligible'][i]),
			'is_selected':        i == best_idx,
			'is_pure_sim_winner': i == pure_sim_idx,
			'is_no_freq_winner':  nofreq_idx is not None and i == nofreq_idx,
		}
		for i, c in enumerate(candidates)
	]
	ranking = sorted(range(len(rows)), key=lambda i: -np.nan_to_num(rows[i]['composite'], nan=-1))
	for rank, i in enumerate(ranking, 1):
		rows[i]['rank'] = rank
	return rows, ranking

def _build_canonical_entry(
	candidates: List[str],
	cluster_texts: List[str],
	virtual_flags: List[bool],
	similarities: np.ndarray,
	combined_scores: np.ndarray,
	best_idx: int,
	best_real_idx: int,
	composite_idx: Optional[int],
	method: str,
	eligible: Optional[np.ndarray] = None,
) -> Dict:
	cluster_size = len(cluster_texts)
	order = [int(i) for i in np.argsort(-combined_scores[:cluster_size])]
	if eligible is not None:
		order = [i for i in order if eligible[i]]
	return {
		'canonical': candidates[best_idx],
		'score': float(similarities[best_idx]),
		'size': cluster_size,
		'virtual': virtual_flags[best_idx],
		'real_fallback': cluster_texts[best_real_idx],
		'real_fallback_score': float(similarities[best_real_idx]),
		'real_runner_up': (
			cluster_texts[order[1]]
			if composite_idx is not None and len(order) > 1
			else None
		),
		'method': method,
	}

def _build_selection_record(
	cid: int,
	cluster_texts: List[str],
	original_label_counts: Dict[str, int],
	candidates: List[str],
	virtual_flags: List[bool],
	virtual_hypernym: Optional[str],
	vh_raw: Optional[str],
	vh_info: Dict,
	similarities: np.ndarray,
	combined_scores: np.ndarray,
	raw_freqs: np.ndarray,
	best_idx: int,
	pure_sim_idx: int,
	composite_idx: Optional[int],
	nofreq_idx: Optional[int],
	runner_up: Optional[int],
	method: str,
	freq_guard: str,
) -> Dict:
	canonical = candidates[best_idx]
	margin = (
		combined_scores[best_idx] - combined_scores[runner_up]
		if runner_up is not None and composite_idx is not None
		else np.nan
	)
	return {
		'cluster_id':                 cid,
		'cluster_size':               len(cluster_texts),
		'members':                    " | ".join(cluster_texts),
		'member_freqs':               " | ".join(str(original_label_counts.get(t, 0)) for t in cluster_texts),
		'canonical_selected':         canonical,  # overwritten after post-passes
		'canonical_pre_postpass':     canonical,
		'changed_by_postpass':        False,
		'selection_method':           method,
		'is_virtual':                 virtual_flags[best_idx],
		'freq_guard':                 freq_guard,
		'virtual_candidate':          virtual_hypernym if virtual_hypernym else (vh_raw or ''),
		'virtual_entered_pool':       virtual_hypernym is not None,
		'virtual_route':              vh_info['route'],
		'virtual_support':            vh_info['support'],
		'virtual_threshold':          vh_info['threshold'],
		'virtual_note':               vh_info['note'],
		'pure_sim_label':             cluster_texts[pure_sim_idx],
		'pure_sim_score':             float(similarities[pure_sim_idx]),
		'no_freq_winner':             candidates[nofreq_idx] if nofreq_idx is not None else '',
		'composite_winner_pre_guard': candidates[composite_idx] if composite_idx is not None else '',
		'canonical_sim':              float(similarities[best_idx]),
		'canonical_composite':        float(combined_scores[best_idx]),
		'canonical_freq':             int(raw_freqs[best_idx]),
		'runner_up':                  candidates[runner_up] if runner_up is not None else '',
		'margin_to_runner_up':        float(margin),
	}

def assign_canonical_labels(
	df: pd.DataFrame,
	X: np.ndarray,
	model,
	original_label_counts: Dict[str, int],
	debug_json_path: Optional[str] = None,
	shared_calibration_names: Optional[List[str]] = None,
	encode_prompt: Optional[str] = None,
	shared_threshold: float = 0.82,
	virtual_min_sim_ratio: Optional[float] = 0.80, # relative drop threshold
	virtual_abs_sim: float = 0.72, # absolute floor aligned with shared_threshold buffer
	virtual_max_dist_ratio: Optional[float] = 5.0, # max cosine-distance ratio (1 - v) / (1 - best_real)
	virtual_dist_ratio_min_gap: float = 0.08, # min absolute cosine gap for distance-ratio gate
	min_distinct_concepts: int = 2,
	feature_space_augmentation: Optional[Dict[str, Any]] = None,
	verbose: bool = False,
) -> Dict[int, Dict]:
	"""
	The most intricate block which has:
	1) per-cluster loop 
	2) global post-passes.

	Assign a canonical label to every cluster using a five-signal composite
	score, with optional virtual hypernym synthesis.

	Composite score (per candidate)
	-------------------------------
		0.30 * cosine similarity to the cluster centroid
		+ 0.15 * corpus frequency (log-normalised; virtual candidates get 0)
		+ 0.20 * head-noun dominance across the cluster
		+ 0.25 * lexical containment (fraction of members containing ALL of
				 the candidate's tokens)
		+ 0.10 * brevity (shorter -> more general)

	Virtual hypernym synthesis (three routes, tried in order)
	--------------------------------------------------------
	1. head_suffix : the members share a head noun phrase at the END of
		 their head phrase, e.g.
			 ['black aircraft', 'white aircraft']           -> 'aircraft'
			 ['aerial view of harbor', 'aerial view of lake'] -> 'aerial view'
		 A label's head phrase is everything before its first preposition,
		 after dropping a trailing version marker, so 'aerial view of harbor'
		 has head phrase 'aerial view' and 'Ventura Mk II' has head 'ventura'.
	2. title_prefix : the members share a leading designator, e.g.
			 ['USS Arizona', 'USS Iowa']       -> 'USS'
			 ['Cruiser Mk I', 'Cruiser Mk II'] -> 'Cruiser'  (a dangling Mk / Ausf is dropped)
		 Only vessel designators, 'Operation' and 'X Mk' / 'X Ausf' families
		 are allowed: a shared lowercase prefix is a MODIFIER, not a category.
	3. dominant_token : when member labels share a dominant content token across a
		 supermajority (>= 60% and >= threshold) of the cluster, even if it appears
		 as an adjunct or modifier rather than as a strict trailing head suffix across
		 all members (e.g. ['70th Birthday', '76th Birthday Banquet', '80th Birthday Party',
		 '80th birthday cake'] -> 'Birthday'). Numerals, ordinals, version markers, corporate
		 suffixes, designator prefixes, and function words are excluded.

	All routes require support (in at least max(2, ceil(0.5 * n)) members, or >= 60% for
	dominant_token), prefer the core covering the most members (ties -> longer core / head token),
	and never end in a function word.

	Virtual hypernym quality gates
	------------------------------
	A synthesised head is only a good canonical if it still describes the images, so a candidate is
	dropped (a real member then names the cluster) when:
		1. the members are only spelling / typo / hyphen variants of ONE concept
		 ('torsion test machine' x3 -> not 'machine'); designation variants stay distinct
		 (min_distinct_concepts);
		2. the core is a bare numeral, Roman numeral or single letter ('18', 'II', 'E'), a two-letter
		 fragment ('Co', 'FA') or a corporate suffix ('company', 'Limited'); the next valid suffix is
		 then considered ('Rubber Company');
		3. its cosine to the cluster centroid is below virtual_min_sim_ratio of the best real member's
		 ('Act' for named laws, 'class' for mechanic classes). A ratio, not an absolute cosine, so
		 the gate holds when the embedding space changes (prompted vs un-prompted).
	Every rejection is counted in meta.virtual_gates.rejections of the JSON and keeps a note on the
	cluster's virtual_hypernym.

	Acronym spelling
	----------------
	Dotted acronyms compare equal to their plain form ('Y.M.C.A.' == 'YMCA'). A virtual restored from
	dotted members keeps the final period ('Y.M.C.A.', 'S.S.') and is aligned with the corpus spelling.

	Frequency guard
	---------------
	Applied only when frequency actually flipped the decision, i.e. the
	composite winner differs from the winner of the same score WITHOUT the
	frequency term. The flip stands only if the frequency gain is >= 3x;
	otherwise the no-frequency winner is kept. Structural wins (e.g.
	'Lighthouse' beating 'coastal lighthouse' on containment/brevity) are
	no longer vetoed.

	Debug output (when debug_json_path is given)
	--------------------------------------------
	One JSON file: a 'meta' block (weights, thresholds, method counts, virtual gates) and a
	'clusters' list. Each cluster holds its members, the final canonical, how
	it was chosen (method, frequency-guard outcome, margin to the runner-up),
	the virtual-hypernym trace (route, support, note), its nearest other cluster, and every
	candidate sorted by rank with all five score components.

	Parameters
	----------
	df : pd.DataFrame
		Columns ['label', 'cluster'] with contiguous cluster IDs.
	X : np.ndarray, shape (n_unique_labels, d)
		L2-normalised embeddings; row order matches df['label'].
	model : SentenceTransformer
		Used to encode virtual hypernym candidates (and for its model id in the neighbour report).
	original_label_counts : Dict[str, int]
		Corpus frequency of every label.
	debug_json_path : str, optional
		Where to write the per-cluster selection JSON (see above).
	shared_threshold : float
		Centroid-similarity threshold of the shared-name resolver.
	shared_calibration_names : list of str, optional
		Names whose shared-canonical groups are printed (verbose only) to calibrate shared_threshold.
	neighbor_review_min_sim : float
		Minimum similarity for the nearest-cluster review file.
	encode_prompt : str, optional
		Prompt used when encoding virtual hypernyms. Must equal the prompt used for X.
	virtual_min_sim_ratio : float or None
		Minimum (virtual cosine / best real member cosine) for a virtual to stay in the pool.
		None disables the similarity gate.
	min_distinct_concepts : int
		Minimum number of distinct concepts (after collapsing spelling variants) a cluster needs
		before a virtual may be synthesised.
	verbose : bool
		Print per-cluster decisions.

	Returns
	-------
	cluster_canonicals : Dict[int, Dict]
		{
			cid: {
				'canonical',
				'score',
				'size',
				'virtual',
				'real_fallback',
				'real_fallback_score',
				'real_runner_up',
				'method'
			}
		}
	"""
	if verbose:
		print("-"*80)
		print(f"[CANONICAL SELECTION]")
		print(f"  ├─ df: {df.shape} {list(df.columns)}")
		print(f"  ├─ X:  {X.shape}")
		print(f"  ├─ shared_threshold      {shared_threshold}")
		print(f"  ├─ virtual_min_sim_ratio {virtual_min_sim_ratio}")
		print(f"  ├─ virtual_abs_sim       {virtual_abs_sim}")
		print(f"  ├─ virtual_max_dist_ratio {virtual_max_dist_ratio} (min_gap={virtual_dist_ratio_min_gap})")
		print(f"  ├─ min_distinct_concepts {min_distinct_concepts}")
		print(f"  ├─ Frequency dict has    {len(original_label_counts)} labels")
		print(f"  ├─ Total label instances {sum(original_label_counts.values())}")
		print(f"  └─ Most frequent         {max(original_label_counts.items(), key=lambda x: x[1])}")
		print(df.head(10))
		print()

	W_SIM, W_FREQ, W_HEAD, W_CONT, W_BREV = 0.30, 0.15, 0.20, 0.25, 0.10
	weights = {
		'sim': W_SIM, 
		'freq': W_FREQ, 
		'head': W_HEAD, 
		'cont': W_CONT, # containment
		'brev': W_BREV  # brevity
	}

	MIN_SUPPORT     = 0.5
	FREQ_GAIN_GUARD = 3.0

	# Virtual-hypernym quality gates (see the docstring). Each rejection is counted for the JSON.
	VIRTUAL_SIM_GAP_GUARD = 0.25                   # max allowable sim loss when virtual beats real on structure
	MIN_DISTINCT_CONCEPTS = min_distinct_concepts
	virtual_rejections    = Counter()

	# Build unified syntactic head mapping across all unique labels in df
	unique_corpus_labels = list(dict.fromkeys(df['label'].dropna().tolist()))
	corpus_heads, corpus_head_surfaces, corpus_head_stats = _extract_syntactic_head_tokens(unique_corpus_labels)
	label_head_map: Dict[str, str] = corpus_head_stats.get("label_to_head", dict(zip(unique_corpus_labels, corpus_heads)))
	label_head_phrase_map: Dict[str, List[str]] = corpus_head_stats.get("label_to_head_phrase", {})
	corpus_head_vocab: set = set(corpus_heads)
	corpus_raw_head_counts: Counter = corpus_head_stats.get("raw_head_counts", Counter())
	corpus_untitled_head_counts: Counter = corpus_head_stats.get("untitled_head_counts", Counter())

	# Prepositions introduce a post-modifier: in 'aerial view of harbor' the
	# head phrase is 'aerial view'. Function words can never start or end a
	# synthesised hypernym ('aerial view of' is rejected).
	PREPOSITIONS = {
		'of', 'in', 'on', 'at', 'with', 'over', 'under', 'near', 'from', 'by',
		'for', 'during', 'into', 'onto', 'across', 'along', 'above', 'below',
		'behind', 'beside', 'between', 'inside', 'outside', 'through',
		'toward', 'towards', 'upon', 'within', 'without', 'after', 'before',
		'around', 'to',
	}
	FUNCTION_WORDS = PREPOSITIONS | {'the', 'a', 'an', 'and', 'or', 'as'}

	# Token normalisation
	# Lowercase + strip trailing punctuation, so 'Ausf.' == 'Ausf' == 'ausf'.
	_TRAILING_PUNCT = re.compile(r'[^\w]+$')

	# 'Y.M.C.A.' and 'YMCA' (and 'S.S.' / 'SS', 'U.S.' / 'US') are ONE token in every comparison:
	# suffix support, containment, head scores and variant detection.
	_DOTTED_ACRONYM = re.compile(r'^(?:[a-z]\.)+[a-z]?$')

	def _norm_token(tok: str) -> str:
		t = _TRAILING_PUNCT.sub('', tok.lower())
		return t.replace('.', '') if _DOTTED_ACRONYM.match(t) else t

	def _norm_tokens(label: str) -> List[str]:
		norm_lbl = _aug_pre_tokenize_clean(label)
		return [_norm_token(t) for t in norm_lbl.split() if _norm_token(t)]

	def _norm_token_set(label: str) -> set:
		return set(_norm_tokens(label))

	def _token_pairs(label: str) -> List[Tuple[str, str]]:
		"""(raw_token, normalised_token) pairs, 
		aligned, empties dropped.
		"""
		norm_lbl = _aug_pre_tokenize_clean(label)
		return [(t, _norm_token(t)) for t in norm_lbl.split() if _norm_token(t)]

	# ── Version tails and hygiene ─────────────────────────────────────────────
	# 'Ventura II', 'Stalag 7A', 'Senate Resolution 77', 'Camp B': the trailing numeral / number /
	# letter is a version marker, not part of the category. Roman numerals are matched strictly
	# (I..XXXIX), so real words made of those letters ('mill', 'civil', 'mix') are never stripped.
	_VERSION_RE = _AUG_VERSION_RE
	_VERSION_MARKERS = set(_AUG_VERSION_MARKERS)
	_LEGAL_SUFFIXES = {
		'co', 
		'corp', 
		'corporation', 
		'company', 
		'inc', 
		'ltd', 
		'limited', 
		'plc', 
		'gmbh', 
		'ag', 
		'llc', 
		'bros', 
		'sons'
	}

	def _is_version_token(tok: str) -> bool:
		return bool(_VERSION_RE.match(tok)) or tok in _AUG_VERSION_WORDS

	def _core_rejection(core: List[str]) -> Optional[str]:
		"""Why a synthesised head can never be a canonical: bare numeral / Roman numeral / single letter,
		a version marker ('Mk', 'Ausf'), a 2-letter fragment, a corporate suffix, or a bare spatial/viewpoint
		facet word ('front', 'interior', 'view', 'scene', 'line', etc.; multi-word phrases like 'western front'
		or 'aerial view' stay valid). Alphanumeric designations ('He 111', 'C-82') stay valid."""
		if all(_is_version_token(t) or t in _VERSION_MARKERS for t in core):
			return 'numeral_or_letter'
		if all(t in _LEGAL_SUFFIXES for t in core):
			return 'corporate_suffix'
		if len(core) == 1 and (core[0] in _VIRTUAL_FACET_BLOCKLIST or _stem_token(core[0]) in _VIRTUAL_FACET_BLOCKLIST):
			return 'generic_facet_head'
		if len(re.sub(r'[^a-z]', '', ''.join(core))) < 3 and not any(ch.isdigit() for t in core for ch in t):
			return 'too_short'
		return None

	def _crude_stem(tok: str) -> str:
		for suf in ('ing', 'ed', 'es', 's'):
			if len(tok) > len(suf) + 2 and tok.endswith(suf):
				return tok[:-len(suf)]
		return tok

	def _distinct_concepts(lbls: List[str]) -> int:
		"""Number of distinct concepts once spelling variants are collapsed: hyphen / spacing / possessive /
		plural differences and typos ('Venezualan' / 'Venezuelan') merge. Numbers, Roman numerals and single
		letters must match exactly, so 'A-4 Skyhawk' / 'A-4B Skyhawk' and 'Mk I' / 'Mk II' stay distinct."""
		import difflib
		keys = []
		for l in lbls:
			lbl_lower = (l == l.lower())
			l = re.sub(r'(?:[A-Za-z]\.){2,}[A-Za-z]?', lambda mo: mo.group(0).replace('.', ''), l)   # 'U.S.S.' -> 'USS'
			# Normalize saint prefix variants ('S. Sebastian' / 'St. Sebastian' / 'Saint Sebastian')
			l = re.sub(r'\b(?:St\.?|Ste\.?|Sainte?)\s+(?=[A-Z])', 'saint ', l)
			l = re.sub(r'^S\.\s+(?=[A-Z][a-z]+$)', 'saint ', l)

			# Normalize number-unit spacing so '88mm', '88 mm', '105mm' parse consistent numbers
			l = re.sub(r'(\d+)\s*(mm|cm|in|inch|inches|hp|ton|tons|pdr|pounder)\b', r'\1 \2', l, flags=re.IGNORECASE)

			toks = re.findall(r"[a-z0-9]+", l.lower())

			num = tuple(
				t 
				for t in toks 
				if any(ch.isdigit() for ch in t) 
				or (len(t) > 1 and _is_version_token(t))
				or (len(t) == 1 and t != 's')
			)
			
			alpha = ''.join(_crude_stem(t) for t in toks if t not in num and len(t) > 1)
			keys.append((num, alpha, lbl_lower))
		parent = list(range(len(keys)))

		def find(i):
			while parent[i] != i:
				parent[i] = parent[parent[i]]
				i = parent[i]
			return i

		for i in range(len(keys)):
			for j in range(i + 1, len(keys)):
				# Fuzzy (typo / morphology) matching is for common nouns and long keys: 'knit socks' /
				# 'knitted socks' and 'Venezualan lancers' / 'Venezuelan Lancers' are one concept, but short
				# capitalised names such as 'USS Texan' / 'USS Texana' / 'USS Texas' are three different ships.
				fuzzy_ok = min(len(keys[i][1]), len(keys[j][1])) >= 12 or (keys[i][2] and keys[j][2])
				if keys[i][0] == keys[j][0] and (
					keys[i][1] == keys[j][1]
					or (fuzzy_ok and difflib.SequenceMatcher(None, keys[i][1], keys[j][1]).ratio() >= 0.90)
				):
					parent[find(j)] = find(i)
		
		return len({find(i) for i in range(len(keys))})

	def _head_phrase(norm_toks_or_label: Union[List[str], str]) -> List[str]:
		"""Tokens before the first preposition, stripped of version markers, postpositive titles,
		and head-initial modifiers. Unified with Step 3's syntactic head extraction."""
		if isinstance(norm_toks_or_label, str):
			lbl = norm_toks_or_label
		else:
			lbl = " ".join(norm_toks_or_label)

		if lbl in label_head_phrase_map:
			return label_head_phrase_map[lbl]

		hp, _ = _extract_single_syntactic_head(
			lbl,
			known_vocab=corpus_head_vocab,
			raw_head_counts=corpus_raw_head_counts,
			untitled_head_counts=corpus_untitled_head_counts,
		)

		return hp

	def _head_token(label: str) -> str:
		if label in label_head_map:
			return label_head_map[label]

		_, h = _extract_single_syntactic_head(
			label,
			known_vocab=corpus_head_vocab,
			raw_head_counts=corpus_raw_head_counts,
			untitled_head_counts=corpus_untitled_head_counts,
		)

		return h

	def _trim_function_words(toks) -> List[str]:
		toks = list(toks)
		while toks and toks[0] in FUNCTION_WORDS:
			toks.pop(0)
		while toks and toks[-1] in FUNCTION_WORDS:
			toks.pop()
		return toks

	_SAINT_PREFIXES = {'st', 'ste', 'saint', 'sainte', 's', 'san', 'santa', 'santo'}

	def _head_suffix_core(lbls: List[str], threshold: int):
		"""Route 1: shared contiguous suffix of the members' head phrases.

		The winner is the suffix with the highest support (ties -> the longer one). Cores that can never
		be a canonical (numerals, single letters, corporate suffixes) are skipped, so the next valid
		suffix is considered: 'rubber company' instead of a bare 'company'.
		"""
		n = len(lbls)
		hps = [_head_phrase(l) for l in lbls]
		max_len = max((len(h) for h in hps), default=0)
		best, best_below, blocked = None, None, []        # (support, length, core)
		for k in range(1, max_len + 1):
			counts = Counter(tuple(h[-k:]) for h in hps if len(h) >= k)
			for suffix, support in counts.items():
				core = _trim_function_words(suffix)
				while core and core[0] in _DANGLING_MEASUREMENT_UNITS:
					core.pop(0)
				core = _trim_function_words(core)
				if not core:
					continue
				why = _core_rejection(core)
				if why is None and len(core) == 1:
					tok = core[0]
					saint_hits = sum(1 for h in hps if len(h) >= 2 and h[-1] == tok and h[-2] in _SAINT_PREFIXES)
					if saint_hits >= threshold:
						why = 'saint_prefix_stripped'
					elif (
						tok not in _AUG_APPOSITIVE_TITLES
						and _stem_token(tok) not in _AUG_APPOSITIVE_TITLES
						and tok not in _AUG_FACILITY_EVENT_FOLLOWERS
						and _stem_token(tok) not in _AUG_FACILITY_EVENT_FOLLOWERS
					):
						# Avoid stripping a shared personal title down to a bare surname
						# ('Governor Earl Warren' / 'Gov. Fuller Warren' -> 'Warren',
						#  'Capt. Harry' / 'Captain Harry' -> 'Harry') when a single canonical
						# title precedes the capitalized surname in a strict majority (> 50%) of members.
						title_counts: Counter = Counter()
						for lbl, h in zip(lbls, hps):
							if len(h) < 2 or h[-1] != tok:
								continue
							raw_toks = lbl.split()
							if not raw_toks or not raw_toks[-1][:1].isupper():
								continue
							member_titles = set()
							for ti, pt in enumerate(h[:-1]):
								canon_pt = 'marshal' if pt == 'marshall' else _AUG_TITLE_ABBREV_MAP.get(pt, pt)
								stem_pt = _stem_token(canon_pt)
								if pt not in _AUG_APPOSITIVE_TITLES and canon_pt not in _AUG_APPOSITIVE_TITLES and stem_pt not in _AUG_APPOSITIVE_TITLES:
									continue
								if ti + 1 < len(h) - 1:
									nxt = h[ti + 1]
									if (
										(pt in _AUG_COMPOUND_TITLE_MODIFIERS or canon_pt in _AUG_COMPOUND_TITLE_MODIFIERS)
										and (nxt in _AUG_APPOSITIVE_TITLES or _stem_token(_AUG_TITLE_ABBREV_MAP.get(nxt, nxt)) in _AUG_APPOSITIVE_TITLES)
									):
										continue
								member_titles.add(canon_pt)
							for mt in member_titles:
								title_counts[mt] += 1
						strict_maj = max(2, (n // 2) + 1)
						if title_counts and title_counts.most_common(1)[0][1] >= strict_maj:
							why = 'title_prefix_stripped'
				if why:
					if support >= threshold:
						blocked.append((' '.join(core), why))
					continue
				cand = (support, len(core), tuple(core))
				if support >= threshold:
					if best is None or cand > best:
						best = cand
				elif best_below is None or cand > best_below:
					best_below = cand
		if best:
			return list(best[2]), best[0], ''
		if blocked:
			virtual_rejections['hygiene:' + blocked[0][1]] += 1
			return None, 0, f"head_suffix: rejected {blocked[0][0]!r} ({blocked[0][1]})"
		if best_below:
			note = (f"head_suffix: best '{' '.join(best_below[2])}' only "
					f"{best_below[0]}/{n} (need {threshold})")
		else:
			note = "head_suffix: no shared head"
		return None, 0, note

	def _title_prefix_core(lbls: List[str], threshold: int):
		"""
		Route 2: conservative title / designation prefix synthesis.

		Allowed prefixes (nothing else):
			1. Named-vessel / transport designators:
					USS, HMS, HMCS, HMAS, HMNZS, USAT, USNS, USCGC, RMS, MV, and dotted
					S.S. (undotted 'SS' is excluded: in this corpus it is mostly the
					Schutzstaffel, an organisation).
			2. 'Operation', as an explicit archival designation.
			3. A base name followed by Mk / Ausf: 'Sunderland Mk', 'Grille Ausf'.
				A bare 'Mk' or 'Ausf' is never allowed.

		Deliberately NOT allowed: organisations (RAF, NATO, NASA, AAF, USMC),
		countries (U.S., British, Italian), and generic acronyms (VIP, TWA, NBC).
		As a canonical, those name the owner or origin, not the thing pictured.

		Dotted and undotted spellings are grouped together ('U.S.S. Luzon' and
		'USS Leyte' support the same prefix). The prefix is maximal: on equal
		support, the longer prefix wins.
		"""
		n = len(lbls)
		pairs = [_token_pairs(l) for l in lbls]
		max_len = max((len(p) for p in pairs), default=0)

		DESIGNATOR_PREFIXES = {
			'uss', 
			'hms', 
			'hmcs', 
			'hmas', 
			'hmnzs', 
			'usat', 
			'usns', 
			'uscgc', 
			'rms', 
			'mv',
		}

		EXPLICIT_PREFIXES   = {'operation'}

		DESIGNATION_ENDINGS = {'mk', 'ausf'}
		
		def _key_token(raw: str, norm: str) -> str:
			"""Dot-insensitive key; undotted 'SS' gets a key that is never allowed."""
			k = norm.replace('.', '')
			if k == 'ss' and '.' not in raw:
				return 'ss#undotted'
			return k

		def _is_allowed(key: tuple) -> bool:
			if len(key) == 1:
				return key[0] in DESIGNATOR_PREFIXES or key[0] in EXPLICIT_PREFIXES or key[0] == 'ss'
			if key[-1] in DESIGNATION_ENDINGS:
				base = key[:-1]
				return (
					all(t not in FUNCTION_WORDS and t not in DESIGNATION_ENDINGS for t in base)
					and any(len(re.sub(r'[^a-z]', '', t)) >= 3 for t in base)
				)
			
			return False

		best, best_below = None, None            # (support, length, core_tuple)
		for k in range(1, max_len):
			groups: Dict[tuple, List[tuple]] = defaultdict(list)
			for p in pairs:
				if len(p) > k:
					key = tuple(_key_token(r, t) for r, t in p[:k])
					groups[key].append(tuple(t for _, t in p[:k]))
			for key, variants in groups.items():
				if not _is_allowed(key):
					continue
				support = len(variants)
				counts = Counter(variants)
				core = max(counts, key=lambda v: (counts[v], v))   # most common spelling
				cand = (support, k, core)
				if support >= threshold:
					if best is None or cand > best:
						best = cand
				elif best_below is None or cand > best_below:
					best_below = cand

		if best:
			return list(best[2]), best[0], ''
		if best_below:
			note = (f"title_prefix: best allowed prefix '{' '.join(best_below[2])}' "
							f"only {best_below[0]}/{n} (need {threshold})")
		else:
			note = "title_prefix: no allowed designator prefix"
		return None, 0, note

	def _dominant_token_core(lbls: List[str], threshold: int):
		"""Route 3: dominant content token shared across cluster members.

		When members combine a core semantic noun with varied modifiers, adjuncts, or
		different head nouns (e.g. '70th Birthday', '76th Birthday Banquet',
		'80th Birthday Party', '80th birthday cake'), Route 1 fails because the trailing
		syntactic head is not identical across members. Route 3 extracts a dominant content
		token that appears in a substantial supermajority (>= 60% and >= threshold) of members.
		Numerals, version markers, corporate suffixes, designator prefixes, and function words
		are excluded.
		"""
		n = len(lbls)
		dom_threshold = max(threshold, int(np.ceil(0.60 * n)))

		token_member_counts: Counter = Counter()
		token_head_counts: Counter = Counter()

		for l in lbls:
			toks = _norm_tokens(l)
			unique_toks = set(toks)
			hp_tok = _head_token(l)
			for t in unique_toks:
				# Skip function words (prepositions, articles, conjunctions)
				if t in FUNCTION_WORDS:
					continue
				# Skip numbers / ordinals (e.g. '70th', '76th', '1945')
				if any(ch.isdigit() for ch in t):
					continue
				# Skip version markers / tokens (e.g. 'mk', 'ausf', 'type', 'model')
				if _is_version_token(t) or t in _VERSION_MARKERS:
					continue
				# Skip corporate / legal suffixes
				if t in _LEGAL_SUFFIXES:
					continue
				# Skip vessel / designator prefixes (handled by Route 2)
				if t in {'uss', 'hms', 'hmcs', 'hmas', 'hmnzs', 'usat', 'usns', 'uscgc', 'rms', 'mv', 'operation'}:
					continue
				# Skip short fragments (< 3 alpha characters)
				if len(re.sub(r'[^a-z]', '', t)) < 3:
					continue

				token_member_counts[t] += 1
				if t == hp_tok or _stem_token(t) == hp_tok or _stem_token(hp_tok) == t:
					token_head_counts[t] += 1

		best, best_below, blocked = None, None, []
		for tok, support in token_member_counts.items():
			# A dominant hypernym must function as the syntactic head noun in at least
			# one member label, preventing bare adjectives/nationalities (e.g. 'German',
			# 'Latin') from being synthesized when they only ever appear as modifiers.
			head_cnt = token_head_counts.get(tok, 0)
			if head_cnt < 1:
				continue

			why = _core_rejection([tok])
			if why:
				if support >= dom_threshold:
					blocked.append((tok, why))
				continue
			# Candidate tuple: (support, head_count, length, token)
			cand = (support, head_cnt, len(tok), tok)
			if support >= dom_threshold:
				if best is None or cand > best:
					best = cand
			elif best_below is None or cand > best_below:
				best_below = cand

		if best:
			return [best[3]], best[0], ''
		if blocked:
			virtual_rejections['hygiene:' + blocked[0][1]] += 1
			return None, 0, f"dominant_token: rejected {blocked[0][0]!r} ({blocked[0][1]})"
		if best_below:
			note = (f"dominant_token: best '{best_below[3]}' only "
					f"{best_below[0]}/{n} (need {dom_threshold})")
		else:
			note = "dominant_token: no shared content token"
		return None, 0, note

	def _virtual_hypernym(lbls: List[str]):
		n = len(lbls)
		threshold = max(2, int(np.ceil(MIN_SUPPORT * n)))
		info = {'route': '', 'support': 0, 'threshold': threshold, 'note': ''}

		k = _distinct_concepts(lbls)

		if k < MIN_DISTINCT_CONCEPTS:
			virtual_rejections['one_concept'] += 1
			info['note'] = f"rejected: the {n} members are spelling variants of {k} concept (need >= {MIN_DISTINCT_CONCEPTS})"
			return None, info

		# Route 1 (head_suffix) 
		# Preserves shared multi-token trailing heads (['aerial view'], ['aircraft']).
		core, support, note_a = _head_suffix_core(lbls, threshold)
		if core:
			info.update(
				route='head_suffix', 
				support=support,
				note=f"shared head phrase in {support}/{n}"
			)
			return " ".join(core), info

		# Route 2 (title_prefix)
		# Preserves ship/operation prefixes (['USS'], ['Cruiser']).
		core, support, note_b = _title_prefix_core(lbls, threshold)
		if core:
			# while len(core) > 1 and core[-1] in ('mk', 'ausf'):      # 'Cruiser Mk' -> 'Cruiser'
			# 	core = core[:-1]
			info.update(
				route='title_prefix', 
				support=support,
				note=f"shared title in {support}/{n}; {note_a}"
			)
			return " ".join(core), info

		# Route 3 (dominant_token) 
		# Captures pervasive root concepts (['birthday'], ['wolf']).
		core, support, note_c = _dominant_token_core(lbls, threshold)
		if core:
			dom_threshold = max(threshold, int(np.ceil(0.60 * n)))
			info.update(
				route='dominant_token',
				support=support,
				threshold=dom_threshold,
				note=f"dominant root token in {support}/{n}; {note_a}; {note_b}"
			)
			return " ".join(core), info

		info['note'] = f"{note_a}; {note_b}; {note_c}"

		return None, info

	def _restore_surface(vh: str, cluster_texts: List[str]) -> str:
		"""Borrow each token's most frequent surface form from the members."""
		restored = []
		for ntok in _norm_tokens(vh):
			surface_forms: Dict[str, int] = {}
			for lbl in cluster_texts:
				for raw_tok in lbl.split():
					if _norm_token(raw_tok) == ntok:
						freq = original_label_counts.get(lbl, 1)
						surface_forms[raw_tok] = surface_forms.get(raw_tok, 0) + freq
			if surface_forms:
				# deterministic: highest weight, then lexicographic
				restored.append(max(surface_forms, key=lambda s: (surface_forms[s], s)))
			else:
				restored.append(ntok.title())
		out = " ".join(restored)
		# The final period belongs to a dotted abbreviation ('Y.M.C.A.', 'S.S.', 'U.S.'): stripping it would
		# create 'Y.M.C.A', a spelling that exists nowhere in the corpus and splits the class from 'Y.M.C.A.'.
		if re.search(r'(?:[A-Za-z]\.){2,}$', out):
			return out
		# strip trailing punctuation left over from a raw token like 'Ausf.'
		return _TRAILING_PUNCT.sub('', out) or out

	def _containment_scores(candidates: List[str], cluster_lbls: List[str]) -> np.ndarray:
		"""Fraction of members whose token set contains ALL candidate tokens."""
		cluster_norm_sets = [_norm_token_set(lbl) for lbl in cluster_lbls]
		return np.array([
			sum(1 for ns in cluster_norm_sets if _norm_token_set(c) <= ns)
			/ max(len(cluster_lbls), 1)
			for c in candidates
		])
	
	case_registry = _build_case_registry(original_label_counts)

	cluster_canonicals = {}
	virtual_used_count = 0
	freq_changed_count = 0
	selection_records  = [] # one per cluster -> debug CSV
	candidate_records  = [] # one per candidate -> nested into the JSON
	cluster_centroids: Dict[int, np.ndarray] = {}
	cluster_members:  Dict[int, List[str]]  = {}
	n_clusters_total: int = df.cluster.nunique()
	tradeoff_records: List[Dict] = [] # one per real pick (differs from pure similarity)

	for cid in sorted(df.cluster.unique()):
		cluster_mask       = df.cluster == cid
		cluster_texts      = df[cluster_mask]['label'].tolist()
		cluster_indices    = df[cluster_mask].index.tolist()
		cluster_embeddings = X[cluster_indices] # (n, d) L2-normalised
		cluster_size       = len(cluster_texts)

		if verbose:
			nl = '\n' if cluster_size > 10 else ' '
			print(f"\n[Cluster {cid:5d}/{n_clusters_total}] {cluster_size} labels{nl}{cluster_texts}")

		centroid = cluster_embeddings.mean(axis=0)  # real members only
		cluster_centroids[cid] = centroid
		cluster_members[cid]   = cluster_texts

		# ── Virtual hypernym: synthesise, then gate on similarity ────
		virtual_hypernym, vh_raw, vh_info = _synthesize_virtual(
			cluster_texts=cluster_texts,
			synth_fn=_virtual_hypernym,
			restore_fn=_restore_surface,
			norm_token_set_fn=_norm_token_set,
			norm_tokens_fn=_norm_tokens,
			case_registry=case_registry,
		)
		if verbose:
			_print_virtual_trace(vh_raw, virtual_hypernym, vh_info, cluster_size)

		similarities = _centroid_similarities(
			centroid, 
			cluster_embeddings, 
			virtual_hypernym, 
			model, 
			encode_prompt
		)
		pure_sim_idx = int(similarities[:cluster_size].argmax())  # real labels only

		virtual_hypernym, similarities, rejection_virtual_tag = _gate_virtual_by_similarity(
			virtual_hypernym,
			similarities,
			cluster_size,
			min_sim_ratio=virtual_min_sim_ratio,
			abs_floor=virtual_abs_sim,
			vh_info=vh_info,
			virtual_rejections=virtual_rejections,
			max_dist_ratio=virtual_max_dist_ratio,
			dist_ratio_min_gap=virtual_dist_ratio_min_gap,
		)
		candidates, virtual_flags = _build_candidate_pool(cluster_texts, virtual_hypernym)

		raw_freqs = np.array(
			[0 if virtual_flags[i] else original_label_counts.get(c, 0) for i, c in enumerate(candidates)],
			dtype=float,
		)

		# ── Scoring + frequency guard ────
		scored = bool(original_label_counts) and cluster_size > 1
		scores = (
			_score_candidates(
				candidates, cluster_texts, similarities, raw_freqs,
				head_token_fn=_head_token,
				containment_fn=_containment_scores,
				weights=weights,
			)
			if scored else _unscored(len(candidates))
		)

		pick = _pick_best_candidate(
			scored, scores, similarities, raw_freqs, virtual_flags,
			cluster_size, pure_sim_idx,
			freq_gain_guard=FREQ_GAIN_GUARD,
			sim_gap_guard=VIRTUAL_SIM_GAP_GUARD,
		)

		best_idx_raw  = pick['best_idx']
		best_idx      = _prefer_attested_singular_idx(
			best_idx=best_idx_raw,
			candidates=candidates,
			virtual_flags=virtual_flags,
			similarities=similarities,
			combined_scores=scores['combined_scores'],
			eligible=scores['eligible'],
			scored=scored,
		)
		singular_promoted = best_idx != best_idx_raw
		composite_idx = pick['composite_idx']
		nofreq_idx    = pick['nofreq_idx']
		freq_guard    = pick['freq_guard']
		is_virtual_pick = virtual_flags[best_idx]

		method = _label_selection_method(
			composite_idx,
			is_virtual_pick,
			freq_guard,
			best_idx,
			pure_sim_idx,
			singular_promoted=singular_promoted,
		)

		# statistics block
		if is_virtual_pick:
			virtual_used_count += 1
		elif best_idx != pure_sim_idx and composite_idx is not None and not singular_promoted:
			freq_changed_count += 1
			tradeoff_record = _tradeoff_for_pick(
				cid, 
				cluster_texts, 
				candidates, 
				similarities,
				original_label_counts, 
				best_idx, 
				pure_sim_idx,
			)
			tradeoff_records.append(tradeoff_record)

		# ── Records ────
		rows, ranking = _build_candidate_rows(
			cid, candidates, virtual_flags, raw_freqs, similarities, scores,
			best_idx, pure_sim_idx, nofreq_idx, head_token_fn=_head_token,
		)
		candidate_records.extend(rows)
		runner_up = next((i for i in ranking if i != best_idx and scores['eligible'][i]), None)

		cluster_canonicals[cid] = _build_canonical_entry(
			candidates, cluster_texts, virtual_flags, similarities,
			scores['combined_scores'], best_idx, pick['best_real_idx'],
			composite_idx, method,
			eligible=scores['eligible'],
		)

		selected_rec = _build_selection_record(
			cid,
			cluster_texts,
			original_label_counts,
			candidates,
			virtual_flags,
			virtual_hypernym,
			vh_raw,
			vh_info,
			similarities,
			scores['combined_scores'],
			raw_freqs,
			best_idx,
			pure_sim_idx,
			composite_idx,
			nofreq_idx,
			runner_up,
			method,
			freq_guard,
		)

		selection_records.append(selected_rec)

		selection_records[-1]['numeric_ineligible'] = int((~scores['eligible']).sum() + (len(candidates) if scores['numeric_unresolved'] else 0))
		selection_records[-1]['numeric_unresolved'] = bool(scores['numeric_unresolved'])

		if verbose:
			if is_virtual_pick:
				best_real_sim = float(similarities[pure_sim_idx])
				ratio = float(similarities[best_idx]) / max(best_real_sim, 1e-12)
				route_tag = f" [{vh_info['route']}]" if vh_info.get('route') else ""
				tag = (
					f" [VIRTUAL{route_tag}] (virtual={similarities[best_idx]:.5f}, "
					f"best_real={best_real_sim:.5f}, ratio={ratio:.3f}, "
					f"best_real={repr(cluster_texts[pure_sim_idx])})"
				)
			else:
				tag = ""
			if scores['numeric_unresolved']:
				tag += " [NUMERIC CONFLICT: no eligible candidate, mask skipped]"
			elif not scores['eligible'].all():
				dropped = [c for c, ok in zip(candidates, scores['eligible']) if not ok]
				tag += f" [NUMERIC: excluded {dropped}]"
			print(
				f"  => Selected Canonical {candidates[best_idx]!r:<45}"
				f"(sim={similarities[best_idx]:.4f}){tag} {rejection_virtual_tag}"
			)

	pre_postpass = {
		cid: meta['canonical']
		for cid, meta in cluster_canonicals.items()
	}

	if shared_calibration_names and verbose:
		report_shared_group_similarities(
			cluster_canonicals,
			cluster_centroids,
			cluster_members,
			names=shared_calibration_names,
		)

	cluster_canonicals = _resolve_shared_canonicals(
		cluster_canonicals=cluster_canonicals,
		cluster_centroids=cluster_centroids,
		cluster_members=cluster_members,
		original_label_counts=original_label_counts,
		threshold=shared_threshold,
		verbose=verbose,
	)

	cluster_canonicals = _harmonize_final_canonicals(
		cluster_canonicals=cluster_canonicals,
		original_label_counts=original_label_counts,
		verbose=verbose,
	)

	# stamp final state onto the per-cluster records
	_finalize_selection_records(
		selection_records=selection_records,
		cluster_canonicals=cluster_canonicals,
		pre_postpass=pre_postpass,
	)

	if debug_json_path:
		clusters_json = _build_clusters_json(selection_records, candidate_records)

		payload = _build_debug_payload(
			clusters_json=clusters_json,
			selection_records=selection_records,
			n_candidates=len(candidate_records),
			weights=weights,
			min_support=MIN_SUPPORT,
			virtual_gates={
				'min_sim_ratio': virtual_min_sim_ratio,
				'abs_sim_floor': virtual_abs_sim,
				'max_dist_ratio': virtual_max_dist_ratio,
				'dist_ratio_min_gap': virtual_dist_ratio_min_gap,
				'min_distinct_concepts': MIN_DISTINCT_CONCEPTS,
				'rejections': dict(virtual_rejections),
			},
			freq_gain_guard=FREQ_GAIN_GUARD,
			feature_space_augmentation=feature_space_augmentation,
		)
		_write_debug_json(debug_json_path, payload, verbose=verbose)

	if verbose:
		if selection_records:
			_print_selection_overview(selection_records, virtual_rejections)
		if tradeoff_records:
			_print_tradeoff_analysis(
				total_sim_loss=[r['sim_loss'] for r in tradeoff_records],
				total_freq_gain=[r['freq_gain'] for r in tradeoff_records],
				questionable_examples=[r for r in tradeoff_records if r['questionable']],
			)
		else:
			print("\nScore-based selection made no changes (all clusters picked highest similarity)")
			print("=" * 100)

		_print_frequency_impact(
			n_clusters=df.cluster.nunique(),
			virtual_used_count=virtual_used_count,
			freq_changed_count=freq_changed_count,
			debug_json_path=debug_json_path,
		)

	return cluster_canonicals

def map_inject_and_clean_clusters(
	df: pd.DataFrame,
	X: np.ndarray,
	cluster_canonicals: Dict[int, Dict],
	canonical_emb_map: Dict[str, np.ndarray],
	model: Any,
	batch_size: int,
	low_cohesion_threshold: Optional[float] = None,
	poor_canonical_threshold: Optional[float] = None,
	outlier_sigma_multiplier: float = 2.5,
	encode_prompt: Optional[str] = None,
	clusters_fname: Optional[str] = None,
	verbose: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
	"""
	STEP 7: Map canonical labels, inject virtual canonical rows for validation,
	filter problematic clusters, harmonize display surfaces, and export CSV.

	Parameters
	----------
	df : pd.DataFrame
		DataFrame containing 'label' and 'cluster' assignments.
	X : np.ndarray
		Embedding matrix aligned with rows of df.
	cluster_canonicals : Dict[int, Dict]
		Mapping of cluster IDs to canonical metadata.
	canonical_emb_map : Dict[str, np.ndarray]
		Lookup dictionary for precomputed canonical embeddings.
	model : Any
		SentenceTransformer model for encoding virtual canonicals if not in canonical_emb_map.
	batch_size : int
		Batch size for fallback encoding.
	low_cohesion_threshold : Optional[float]
		Cosine intra-similarity threshold to drop low-cohesion clusters (None for dynamic 2.5-sigma rule).
	poor_canonical_threshold : Optional[float]
		Representativeness threshold to drop poorly represented canonical clusters (None for dynamic 2.5-sigma rule).
	outlier_sigma_multiplier : float
		Sigma multiplier for adaptive threshold derivation (default: 2.5).
	encode_prompt : Optional[str]
		Prompt for fallback encoding.
	clusters_fname : Optional[str]
		Base CSV path used to export the final consolidated DataFrame.
	verbose : bool
		Whether to print injection, cleaning, and harmonization summaries.

	Returns
	-------
	df : pd.DataFrame
		Final cleaned and harmonized DataFrame.
	X_clean : np.ndarray
		Embedding matrix aligned with cleaned df.
	removed_labels : List[str]
		List of labels removed by low-cohesion / poor-canonical filters.
	"""
	df["canonical"] = df["cluster"].map(lambda c: cluster_canonicals[c]["canonical"])
	df["is_injected"] = False

	# Every virtual canonical is injected as a row of its OWN cluster, even when
	# the same string is a real label in another cluster. Injected rows exist only
	# so internal checks (remove_problematic_clustered_labels, the quality report)
	# find the canonical among the cluster's rows. They are excluded from the
	# label -> canonical mapping in get_canonical_labels (is_injected == False),
	# so a duplicate string can never overwrite a real label's mapping.
	real_labels = set(df["label"])
	virtual_rows, virtual_texts = [], []
	for cid, meta in cluster_canonicals.items():
		if not meta.get("virtual"):
			continue
		vh = meta["canonical"]
		virtual_rows.append({"label": vh, "cluster": cid, "canonical": vh, "is_injected": True})
		virtual_texts.append(vh)

	if virtual_rows:
		if all(vh in canonical_emb_map for vh in virtual_texts):
			virtual_embs = np.vstack([canonical_emb_map[vh] for vh in virtual_texts]).astype(np.float32)
		else:
			virtual_embs = _encode_(model, virtual_texts, batch_size, encode_prompt)
		df = pd.concat([df, pd.DataFrame(virtual_rows)], ignore_index=True)
		X = np.vstack([X, virtual_embs])

	if verbose:
		shared = sum(1 for t in virtual_texts if t in real_labels)
		print(
			f"\n[INJECT] {len(virtual_rows)} virtual canonical row(s) injected "
			f"({shared} share a string with a real label in another cluster; "
			f"excluded from the label mapping via is_injected)"
		)
		print(df.info(verbose=verbose, memory_usage=True))

	df, X_clean, removed_labels = remove_problematic_clustered_labels(
		df=df,
		embeddings=X,
		low_cohesion_threshold=low_cohesion_threshold,
		poor_canonical_threshold=poor_canonical_threshold,
		outlier_sigma_multiplier=outlier_sigma_multiplier,
		verbose=verbose,
	)

	df["canonical_internal"] = df["canonical"]
	rename = {
		m["canonical"]: m["canonical_harmonized"]
		for m in cluster_canonicals.values()
		if m.get("changed_by_harmonize") and m.get("canonical_harmonized")
	}
	if rename:
		df["canonical"] = df["canonical"].replace(rename)
		if verbose:
			print(f"\n[HARMONIZE DISPLAY] {len(rename)} canonical surface rename(s)")
			for old, new in list(rename.items()):
				print(f"  {repr(old):<30} -> {new!r}")

	if clusters_fname is not None:
		out_csv = clusters_fname.replace(".csv", "_semantic_consolidation_agglomerative.csv")
		df.to_csv(out_csv, index=False)

	return df, X_clean, removed_labels

def export_consolidated_clusters_json(
	df: pd.DataFrame,
	X: np.ndarray,
	clusters_fname: str,
	canonical_selection_json_path: Optional[str] = None,
	canonical_merges_json_path: Optional[str] = None,
	removed_labels: Optional[List[str]] = None,
	canonical_merges_done: int = 0,
	feature_space_augmentation: Optional[Dict[str, Any]] = None,
	verbose: bool = False,
) -> str:
	"""
	Export a comprehensive, post-merge, post-filtering consolidated JSON file
	aligned 1-to-1 with the final clustered DataFrame and output CSV.

	Parameters
	----------
	df : pd.DataFrame
		Final cleaned and harmonized DataFrame.
	X : np.ndarray
		Embedding matrix aligned with rows of df.
	clusters_fname : str
		Base CSV path used to derive the final JSON filename.
	canonical_selection_json_path : Optional[str]
		Path to initial Step 6 canonical selection JSON (pre-merge).
	canonical_merges_json_path : Optional[str]
		Path to Step 6b canonical merges JSON.
	removed_labels : Optional[List[str]]
		Labels removed during Step 7 cleaning.
	canonical_merges_done : int
		Number of cluster merges performed in Step 6b.
	verbose : bool
		Whether to print console diagnostics.

	Returns
	-------
	output_json_path : str
		Path to the written consolidated JSON file.
	"""
	if clusters_fname.endswith(".csv"):
		output_json_path = clusters_fname.replace(".csv", "_semantic_consolidation_clusters.json")
	else:
		output_json_path = os.path.splitext(clusters_fname)[0] + "_semantic_consolidation_clusters.json"

	step6_clusters_by_id: Dict[int, Dict] = {}
	step6_aug_info: Optional[Dict[str, Any]] = None
	if canonical_selection_json_path and os.path.exists(canonical_selection_json_path):
		try:
			with open(canonical_selection_json_path, "r", encoding="utf-8") as f:
				step6_data = json.load(f)
			step6_aug_info = step6_data.get("meta", {}).get("feature_space_augmentation")
			for c in step6_data.get("clusters", []):
				step6_clusters_by_id[int(c["cluster_id"])] = c
		except Exception as e:
			if verbose:
				print(f"[CONSOLIDATED JSON] Warning: Failed to read {canonical_selection_json_path}: {e}")

	merges_list: List[Dict] = []
	if canonical_merges_json_path and os.path.exists(canonical_merges_json_path):
		try:
			with open(canonical_merges_json_path, "r", encoding="utf-8") as f:
				merges_data = json.load(f)
			merges_list = merges_data.get("merges", [])
		except Exception as e:
			if verbose:
				print(f"[CONSOLIDATED JSON] Warning: Failed to read {canonical_merges_json_path}: {e}")

	norms = np.linalg.norm(X, axis=1, keepdims=True)
	norms = np.where(norms == 0, 1.0, norms)
	X_norm = (X / norms).astype(np.float32)

	final_clusters: List[Dict] = []
	unique_cids = sorted(int(c) for c in df["cluster"].unique())
	n_merged_clusters = 0

	for cid in unique_cids:
		c_mask = df["cluster"] == cid
		real_mask = c_mask & (~df["is_injected"])
		real_indices = np.where(real_mask)[0]
		real_members = df.loc[real_mask, "label"].tolist()

		canonical = df.loc[c_mask, "canonical"].iloc[0]
		canonical_internal = (
			df.loc[c_mask, "canonical_internal"].iloc[0]
			if "canonical_internal" in df.columns
			else canonical
		)
		has_injected = bool(df.loc[c_mask, "is_injected"].any())
		is_virtual = bool(has_injected or canonical not in set(real_members))
		cluster_size = len(real_members)

		# Cohesion and medoid
		if len(real_indices) > 0:
			cluster_embs = X_norm[real_indices]
			cent_vec = cluster_embs.sum(axis=0)
			cent_norm = np.linalg.norm(cent_vec)
			if cent_norm > 0:
				cent_vec = cent_vec / cent_norm
			sims_to_cent = cluster_embs @ cent_vec
			best_local_idx = int(np.argmax(sims_to_cent))
			medoid = real_members[best_local_idx]
			medoid_sim = round(float(sims_to_cent[best_local_idx]), 4)

			if len(real_indices) > 1:
				sim_matrix = cluster_embs @ cluster_embs.T
				n_pts = len(real_indices)
				intra_cohesion = round(
					float(np.clip((sim_matrix.sum() - n_pts) / (n_pts * (n_pts - 1)), -1.0, 1.0)), 
					4
				)
			else:
				intra_cohesion = 1.0

			# Canonical representativeness (similarity to real members)
			c_row_mask = c_mask & (df["label"] == canonical)
			if c_row_mask.any():
				c_idx = np.where(c_row_mask)[0][0]
				c_emb = X_norm[c_idx]
				sims_to_canon = cluster_embs @ c_emb
				canon_rep = round(float(np.mean(sims_to_canon)), 4)
			else:
				canon_rep = None
		else:
			medoid = canonical
			medoid_sim = 1.0
			intra_cohesion = 1.0
			canon_rep = 1.0

		# Trace provenance from Step 6 & Step 6b
		real_set = set(real_members)
		contributing_step6 = [
			c for c in step6_clusters_by_id.values()
			if set(c.get("members", [])) & real_set
		]

		if len(contributing_step6) > 1:
			n_merged_clusters += 1
			cids = [c["cluster_id"] for c in contributing_step6]
			const_canonicals = [c["canonical"] for c in contributing_step6]
			cids_set = set(cids)

			relevant_merges = []
			for m in merges_list:
				m_a_id = m.get("cluster_a", {}).get("id")
				m_b_id = m.get("cluster_b", {}).get("id")
				if m_a_id in cids_set or m_b_id in cids_set:
					relevant_merges.append({
						"round": m.get("round"),
						"canonical_similarity": m.get("canonical_similarity"),
						"centroid_similarity": m.get("centroid_similarity"),
						"cluster_a": {"id": m_a_id, "canonical": m.get("cluster_a", {}).get("canonical")},
						"cluster_b": {"id": m_b_id, "canonical": m.get("cluster_b", {}).get("canonical")},
						"winning_canonical": m.get("merged", {}).get("canonical"),
						"winner_from": m.get("merged", {}).get("winner_from"),
						"winner_margin": m.get("merged", {}).get("winner_margin"),
					})

			construction = {
				"was_merged": True,
				"constituent_step6_cids": cids,
				"constituent_initial_canonicals": const_canonicals,
				"winning_canonical": canonical,
				"merge_events": relevant_merges,
			}
		elif len(contributing_step6) == 1:
			c = contributing_step6[0]
			construction = {
				"was_merged": False,
				"step6_cluster_id": c["cluster_id"],
				"initial_canonical": c["canonical"],
				"selection_method": c.get("selection_method"),
			}
		else:
			construction = {
				"was_merged": False,
				"note": "untracked (Step 6 reference absent)",
			}

		cluster_record = {
			"cluster_id": cid,
			"size": cluster_size,
			"canonical": canonical,
			"canonical_internal": canonical_internal,
			"is_virtual": is_virtual,
			"intra_cohesion": intra_cohesion,
			"canonical_representativeness": canon_rep,
			"medoid": medoid,
			"medoid_similarity": medoid_sim,
			"members": real_members,
			"construction": construction,
		}
		final_clusters.append(cluster_record)

	removed_clusters_list: List[Dict] = []
	if removed_labels and step6_clusters_by_id:
		removed_set = set(removed_labels)
		for s6_id, s6_c in step6_clusters_by_id.items():
			s6_members = s6_c.get("members", [])
			overlap = [lbl for lbl in s6_members if lbl in removed_set]
			if overlap:
				removed_clusters_list.append({
					"original_step6_cluster_id": int(s6_id),
					"canonical": s6_c.get("canonical"),
					"size": len(s6_members),
					"removed_labels_count": len(overlap),
					"removed_labels": overlap,
					"reason": "low_cohesion_or_poor_canonical_guard",
				})

	meta = {
		"source_csv": os.path.basename(clusters_fname) if clusters_fname else None,
		"final_csv": os.path.basename(clusters_fname.replace(".csv", "_semantic_consolidation_agglomerative.csv")) if clusters_fname else None,
		"output_json": os.path.basename(output_json_path),
		"total_final_clusters": len(final_clusters),
		"total_labels": int((~df["is_injected"]).sum()),
		"total_injected_virtual_rows": int(df["is_injected"].sum()),
		"unique_canonicals": int(len({c["canonical"].lower() for c in final_clusters})),
		"clusters_from_merges": n_merged_clusters,
		"canonical_merges_done": int(canonical_merges_done),
		"problematic_labels_removed": len(removed_labels) if removed_labels else 0,
		"problematic_clusters_removed": len(removed_clusters_list),
		"feature_space_augmentation": feature_space_augmentation if feature_space_augmentation is not None else step6_aug_info,
	}

	payload = {
		"meta": meta,
		"clusters": final_clusters,
		"removed_clusters": removed_clusters_list,
	}

	with open(output_json_path, "w", encoding="utf-8") as f:
		json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)

	if verbose:
		print("[CONSOLIDATED CLUSTERS JSON]")
		print(f"  ├─ Final clusters saved     {len(final_clusters):,}")
		print(f"  ├─ Unique canonical labels  {meta['unique_canonicals']:,}")
		print(f"  ├─ Clusters from merges     {n_merged_clusters:,}")
		print(f"  ├─ Problematic clusters rm  {len(removed_clusters_list):,} ({meta['problematic_labels_removed']:,} labels)")
		print(f"  └─ {output_json_path}")

	return output_json_path

def cluster(
	labels: List[List[str]],
	model_id: str,
	clusters_fname: str,
	batch_size: int,
	device: Union[torch.device, str],
	nc: int,
	cluster_intra_similarity_threshold: float,
	min_consolidation: float,# = 7.0, #3.5, #4.0, # 3.8, #5.0, 
	max_consolidation: float,# = 12.5, #6.0, #6.5, # 5.0, #7.5, 
	linkage_method: str="ward",
	distance_metric: str="euclidean",
	min_singleton_ratio: float = 1.5e-2, # 1.5%
	max_singleton_ratio: float = 3.0e-2, # 3.0%
	min_singleton_merge_sim: Optional[float] = 0.60,
	merge_near_duplicate_clusters_medoid: bool = False,
	merge_near_duplicate_clusters_canonical: bool = False,
	merge_close_clusters_threshold: Optional[float] = None,
	merge_canonical_clusters_threshold: Optional[float] = None,
	merge_canonical_min_centroid_sim: float = 0.65,
	merge_max_size: Optional[int] = None,
	min_cluster_size: int = 2,
	merge_singletons: bool = True,
	low_cohesion_threshold: Optional[float] = None,
	poor_canonical_threshold: Optional[float] = None,
	outlier_sigma_multiplier: float = 2.5,
	head_augmentation_weight: float = 0.45,
	head_subspace_dim: int = 256,
	use_cache: bool = True,
	encode_prompt: Optional[str] = None,
	verbose: bool = False,
) -> pd.DataFrame:
	
	st_t = time.time()
	if encode_prompt is not None:
		# A prompted encoding is a different experiment: never overwrite the un-prompted outputs
		# (CSV, canonical-selection JSON, neighbour files). Delete these 3 lines when you adopt it for good.
		_stem, _ext = os.path.splitext(clusters_fname)
		clusters_fname = f"{_stem}_instruction_based_prompt{_ext}"
		if verbose:
			print(f"[ENCODE PROMPT] {encode_prompt!r}\n[ENCODE PROMPT] outputs are written with the suffix _instr -> {clusters_fname}")

	if verbose:
		print(f"\n[AGGLOMERATIVE CLUSTERING] {len(labels)} samples")
		print(f"  ├─ {model_id} | {device} | batch_size: {batch_size}")
		print(f"  ├─ linkage: {linkage_method} (head_augmentation_weight={head_augmentation_weight}, head_subspace_dim={head_subspace_dim})")
		print(f"  ├─ samples: {labels[:3]}")
		requires_type_exchange = isinstance(labels[0], str)
		print(f"  ├───> {type(labels[0])} requires_type_exchange? {requires_type_exchange}")
		print(f"  ├─ merge_near_duplicate_clusters_medoid: {merge_near_duplicate_clusters_medoid} (threshold: {merge_close_clusters_threshold if merge_close_clusters_threshold is not None else 'dynamic'})")
		print(f"  ├─ merge_near_duplicate_clusters_canonical: {merge_near_duplicate_clusters_canonical} (threshold: {merge_canonical_clusters_threshold if merge_canonical_clusters_threshold is not None else 'dynamic'}, min_centroid_sim: {merge_canonical_min_centroid_sim})")
		print(f"  ├─ encode_prompt: {encode_prompt!r}")
		print(f"  └─ nc: {nc} {f'Manually defined' if nc else '=> Adaptive Search'}")

	# STEP 1: DEDUP + FLATTEN
	documents = list()
	for i, doc in enumerate(labels):
		if doc is None:
			continue
		if isinstance(doc, str):
			try:
				doc = ast.literal_eval(doc)
			except (ValueError, SyntaxError):
				print(f"doc[{i}]: Failed to parse '{doc}' (skipping)")
				continue
		if not isinstance(doc, list):
			print(f"doc[{i}]: Invalid type {type(doc)} (skipping)")
			continue
		documents.append(list(set(lbl for lbl in doc if lbl is not None)))

	# Collapse case-only duplicates ('trench'/'Trench') 
	# before computing unique_labels,
	# so they are not embedded and clustered as if distinct.
	documents = _normalize_label_case(documents, verbose=verbose)
	unique_labels = sorted(
		set(
			label 
			for doc in documents 
			for label in doc
		)
	)

	if verbose:
		print("\n[DATASET SUMMARY]")
		print(f"  ├─ Total documents: {len(documents)} {documents[:3]}")
		print(f"  └─ Unique labels: {len(unique_labels)} {unique_labels[:15]}")

	attention, dtype = get_model_kwargs(verbose=verbose)
	model = SentenceTransformer(
		model_name_or_path=model_id,
		model_kwargs={"attn_implementation": attention, "dtype": dtype}, # no device_map
		trust_remote_code=True,
		device=device, # single device
		cache_folder=cache_directory,
		token=os.getenv("HUGGINGFACE_TOKEN"),
		processor_kwargs={"padding_side": "left"},
	)

	if verbose:
		print(
			f"[ENCODING] {len(unique_labels)} unique labels | {model.model_card_data.base_model} | "
			f"dtype: {next(model.parameters()).dtype} "
			f"({sum(p.numel() for p in model.parameters()):,} parameters)"
		)

	# STEP 3: LOAD / COMPUTE EMBEDDINGS + LINKAGE
	X, Z, augmentation_info = get_clustering_artifacts(
		clusters_fname=clusters_fname,
		unique_labels=unique_labels,
		model=model,
		batch_size=batch_size,
		linkage_method=linkage_method,
		distance_metric=distance_metric,
		use_cache=use_cache,
		encode_prompt=encode_prompt,
		head_augmentation_weight=head_augmentation_weight,
		head_subspace_dim=head_subspace_dim,
		return_augmentation_info=True,
		verbose=verbose,
	)

	# STEP 4: clustering the labels (manual or automatic)
	clustered_labels = get_clustered_labels(
		X=X,
		linkage_matrix=Z,
		label_texts=unique_labels,
		cluster_intra_similarity_threshold=cluster_intra_similarity_threshold,
		min_consolidation=min_consolidation,
		max_consolidation=max_consolidation,
		min_singleton_ratio=min_singleton_ratio,
		max_singleton_ratio=max_singleton_ratio,
		target_singleton_ratio=0.015,
		quality_vs_consolidation_weight=0.5,
		merge_singletons=merge_singletons,
		min_cluster_size=min_cluster_size,
		min_singleton_merge_sim=min_singleton_merge_sim,
		nc=nc,
		verbose=verbose,
	)

	# # STEP 4a: PRE-MERGE CLUSTER NEIGHBOUR DIAGNOSTICS & DYNAMIC THRESHOLDING
	# get_cluster_medoid_nearest_neighbor(
	# 	embedding_model_id=model.model_card_data.base_model,
	# 	X=X,
	# 	labels=clustered_labels,
	# 	label_texts=unique_labels,
	# 	max_merged_size=merge_max_size,
	# 	threshold=merge_close_clusters_threshold,
	# 	review_path=os.path.splitext(clusters_fname)[0] + "_medoid_nearest_neighbor_pairs.json",
	# 	verbose=verbose,
	# )

	# # STEP 4b: OPTIONAL MERGE OF NEAR-DUPLICATE CLUSTERS (before canonical selection)
	# if merge_near_duplicate_clusters_medoid:
	# 	clustered_labels = merge_cluster_medoid_nearest_neighbor(
	# 		X=X,
	# 		labels=clustered_labels,
	# 		label_texts=unique_labels,
	# 		threshold=merge_close_clusters_threshold,
	# 		max_merged_size=merge_max_size,
	# 		report_path=os.path.splitext(clusters_fname)[0] + "_medoid_nearest_neighbor_merges.json",
	# 		verbose=verbose,
	# 	)

	# # STEP 4c: CREATE A DATAFRAME
	df = pd.DataFrame({'label': unique_labels, 'cluster': clustered_labels})

	# STEP 5: LABEL FREQUENCY DICT
	label_freq_dict: dict = {}
	for doc in documents:
		for label in doc:
			label_freq_dict[label] = label_freq_dict.get(label, 0) + 1

	# STEP 6: CANONICAL SELECTION (with virtual hypernym synthesis)
	cluster_canonicals = assign_canonical_labels(
		df=df,
		X=X,
		model=model,
		original_label_counts=label_freq_dict,
		debug_json_path=os.path.splitext(clusters_fname)[0] + "_canonical_selection.json",
		encode_prompt=encode_prompt,
		feature_space_augmentation=augmentation_info,
		# # detailed report:
		# shared_calibration_names=[
		# 	'camera', 'cap', 'camp', 'debris', 'building', 'hospital', # should stay together
		# 	'press', 'ward', 'tank', 'float', 'race', 'gear', 'party', # should split
		# 	'hangar', 'bridge', 'sign', 'station',
		# ],
		verbose=verbose,
	)

	# STEP 6a: POST-CANONICAL NEIGHBOUR DIAGNOSTICS & DYNAMIC THRESHOLDING
	canonical_emb_map = _build_canonical_embedding_lookup(
		cluster_canonicals=cluster_canonicals,
		label_texts=unique_labels,
		X=X,
		model=model,
		batch_size=batch_size,
		encode_prompt=encode_prompt,
		verbose=verbose,
	)

	dry_run_cluster_canonical_nearest_neighbor(
		embedding_model_id=model.model_card_data.base_model,
		X=X,
		labels=clustered_labels,
		label_texts=unique_labels,
		cluster_canonicals=cluster_canonicals,
		canonical_emb_map=canonical_emb_map,
		max_merged_size=merge_max_size,
		threshold=merge_canonical_clusters_threshold,
		min_centroid_similarity=merge_canonical_min_centroid_sim,
		review_path=os.path.splitext(clusters_fname)[0] + "_canonical_nearest_neighbor_pairs.json",
		verbose=verbose,
	)

	# STEP 6b: OPTIONAL MERGE OF NEAR-DUPLICATE CANONICAL CLUSTERS (before virtual row injection)
	canonical_merges_done = 0
	if merge_near_duplicate_clusters_canonical:
		n_clusters_pre_canon_merge = len(np.unique(clustered_labels))

		clustered_labels, cluster_canonicals = merge_cluster_canonical_nearest_neighbor(
			X=X,
			labels=clustered_labels,
			label_texts=unique_labels,
			cluster_canonicals=cluster_canonicals,
			canonical_emb_map=canonical_emb_map,
			threshold=merge_canonical_clusters_threshold,
			min_centroid_similarity=merge_canonical_min_centroid_sim,
			max_merged_size=merge_max_size,
			report_path=os.path.splitext(clusters_fname)[0] + "_canonical_nearest_neighbor_merges.json",
			verbose=verbose,
		)

		df["cluster"] = clustered_labels

		canonical_merges_done = n_clusters_pre_canon_merge - len(np.unique(clustered_labels))

	# STEP 7: MAP CANONICALS + INJECT VIRTUAL ROWS + CLEAN
	# Statistical 2.5-Sigma Rule: adaptively removes true outlier clusters while preserving
	# legitimate domain concepts with natural lexical diversity.
	df, X_clean, removed_labels = map_inject_and_clean_clusters(
		df=df,
		X=X,
		cluster_canonicals=cluster_canonicals,
		canonical_emb_map=canonical_emb_map,
		model=model,
		batch_size=batch_size,
		encode_prompt=encode_prompt,
		low_cohesion_threshold=low_cohesion_threshold,
		poor_canonical_threshold=poor_canonical_threshold,
		outlier_sigma_multiplier=outlier_sigma_multiplier,
		clusters_fname=clusters_fname,
		verbose=verbose,
	)

	# STEP 8: EXPORT FINAL CONSOLIDATED CLUSTERS JSON (Debugging & Diagnosis)
	canonical_selection_json = os.path.splitext(clusters_fname)[0] + "_canonical_selection.json"
	canonical_merges_json = os.path.splitext(clusters_fname)[0] + "_canonical_nearest_neighbor_merges.json"

	final_clusters_json_path = export_consolidated_clusters_json(
		df=df,
		X=X_clean,
		clusters_fname=clusters_fname,
		canonical_selection_json_path=canonical_selection_json,
		canonical_merges_json_path=canonical_merges_json,
		removed_labels=removed_labels,
		canonical_merges_done=canonical_merges_done,
		feature_space_augmentation=augmentation_info,
		verbose=verbose,
	)

	_check_json_csv_consistency(
		df, 
		final_clusters_json_path,
		verbose=verbose,
	)

	if verbose:
		unique_labels_array = df["label"].values
		clustered_labels = df["cluster"].values
		
		# Quality metrics must use member-safe names, not display renames.
		canonical_map = df.groupby("cluster")["canonical_internal"].first().to_dict()

		print("-" * 100)
		print("[CLUSTER QUALITY]")
		print(f"  ├─ Updated clustered_labels {len(np.unique(clustered_labels))} unique clusters")
		print(f"  ├─ Updated canonical_map    {len(canonical_map)} mappings")
		print(f"  ├─ unique_labels_array      {type(unique_labels_array)} {unique_labels_array.shape}")
		print(f"  ├─ clustered_labels         {type(clustered_labels)} {clustered_labels.shape}")
		print(f"  ├─ label_freq_dict          {len(label_freq_dict)} labels with frequencies")
		print(f"  ├─ df reports               {df['cluster'].nunique()} clusters")
		print(f"  └─ {len(df)} labels -> {df['cluster'].nunique()} clusters")
	
		if df["cluster"].nunique() != len(np.unique(clustered_labels)):
			print("[WARNING] Mismatch detected! Analysis may be stale!")

		print(df.head(20))
		print(f"[TOTAL CLUSTERING ELAPSED TIME] {time.time()-st_t:.2f} sec")
		print("-" * 100)
	
	# sys.exit()

	return df

def get_canonical_labels(
	labels: List[List[str]],
	label_source: str,
	output_dir: str,
	model_id: str,
	batch_size: int,
	device: Union[str, torch.device],
	cluster_intra_similarity_threshold: float,
	min_consolidation: float,
	max_consolidation: float,
	nc: Optional[int]=None,
	merge_near_duplicate_clusters_medoid: bool = True,
	merge_near_duplicate_clusters_canonical: bool = True,
	merge_close_clusters_threshold: Optional[float] = None,
	merge_canonical_clusters_threshold: Optional[float] = None,
	merge_canonical_min_centroid_sim: float = 0.70,
	head_augmentation_weight: float = 0.45,
	head_subspace_dim: int = 256,
	encode_prompt: Optional[str] = None,
	verbose: bool = False,
) -> Tuple[List[List[str]], dict]:
	
	clusters_fname = os.path.join(output_dir, f"clustering_{label_source}.csv")
	
	if verbose:
		print("-" * 50)
		print("[CANONICALIZATION] Sequential Mapping")
		print(f"  ├─ {label_source}")
		print(f"  ├─ {model_id}")
		print(f"  ├─ Batch size  : {batch_size}")
		print(
			f"  ├─ labels      : {len(labels)} "
			f"{type(labels[0])} {len(labels[0])} {labels[0]}"
		)
		print(f"  ├─ Output dir  : {output_dir}")
		print(f"  ├─ Clusters file: {clusters_fname}")
		print(
			f"  └─ ||Clusters||: {nc} "
			f"{'Manually defined' if nc else '=> Adaptive Search'}"
		)

	clustered_df = cluster(
		labels=labels,
		model_id=model_id,
		batch_size=batch_size,
		device=device,
		nc=nc,
		cluster_intra_similarity_threshold=cluster_intra_similarity_threshold,
		min_consolidation=min_consolidation,
		max_consolidation=max_consolidation,
		merge_near_duplicate_clusters_medoid=merge_near_duplicate_clusters_medoid,
		merge_near_duplicate_clusters_canonical=merge_near_duplicate_clusters_canonical,
		merge_close_clusters_threshold=merge_close_clusters_threshold,
		merge_canonical_clusters_threshold=merge_canonical_clusters_threshold,
		merge_canonical_min_centroid_sim=merge_canonical_min_centroid_sim,
		head_augmentation_weight=head_augmentation_weight,
		head_subspace_dim=head_subspace_dim,
		clusters_fname=clusters_fname,
		encode_prompt=encode_prompt,
		verbose=verbose,
	)

	# map from real rows only (exclude injected virtual hypernyms)
	real_rows = (
		clustered_df[~clustered_df["is_injected"]]
		if "is_injected" in clustered_df.columns
		else clustered_df
	)
	dup = real_rows["label"].duplicated()
	assert not dup.any(), f"duplicate real label rows: {real_rows.loc[dup, 'label'].head().tolist()}"
	canonical_map = real_rows.set_index("label")["canonical"].to_dict()

	lower_to_canonical = {k.lower(): v for k, v in canonical_map.items()}

	canonical_labels = list()
	missing_labels = set()

	for sample_labels in labels:
		if sample_labels is None:
			canonical_labels.append(None)
			continue
		
		if not isinstance(sample_labels, list):
			if isinstance(sample_labels, str):
				try:
					sample_labels = ast.literal_eval(sample_labels)
				except (ValueError, SyntaxError):
					canonical_labels.append(None)
					continue
			else:
				canonical_labels.append(None)
				continue
		
		mapped = list()
		for label in sample_labels:
			if label in canonical_map:
				mapped.append(canonical_map[label])
			elif label.lower() in lower_to_canonical:
				mapped.append(lower_to_canonical[label.lower()])
			else:
				missing_labels.add(label)
		
		canonical_labels.append(list(dict.fromkeys(mapped)))

	if verbose and missing_labels:
		print(f"[{label_source.upper()}]")
		print(f"  ├─ {len(missing_labels)} labels removed (not in canonical map)")
		print(f"  └─ {list(missing_labels)[:10]}")
		print("-"*100)

	# sys.exit()

	return canonical_labels, canonical_map