from utils import *
from data_prep import diagnose_tier_masks
import clip
from early_stopper import EarlyStopping

def check_lora_weight_health(model, optimizer=None, verbose=True):
	issues = []
	stats = {"A": {}, "B": {}}
	
	for name, param in model.named_parameters():
		if not param.requires_grad:
			continue

		group = "A" if "lora_A" in name else "B" if "lora_B" in name else None

		if group is None:
			continue

		has_nan = torch.isnan(param.data).any().item()
		has_inf = torch.isinf(param.data).any().item()
		norm = param.data.norm().item()

		if has_nan or has_inf:
			issues.append(f"  ✗ [weight] {name}: nan={has_nan} inf={has_inf} norm={norm:.4e}")

		stats[group][name] = norm

		# Check optimizer state for this parameter
		if optimizer is not None and param in optimizer.state:
			state = optimizer.state[param]
			for state_key in ("exp_avg", "exp_avg_sq"):  # Adam m and v
				if state_key in state:
					s = state[state_key]
					if torch.isnan(s).any() or torch.isinf(s).any():
						issues.append(
							f"  ✗ [optim.{state_key}] {name}: "
							f"nan={torch.isnan(s).any().item()} "
							f"inf={torch.isinf(s).any().item()}"
						)

	A_norms = list(stats["A"].values())
	B_norms = list(stats["B"].values())
	
	if verbose:
		print("-"*60)
		print(f"[LoRA Family Weight Health]")

		if A_norms:
			print(f"lora_A (min, max): ({min(A_norms):.4f}, {max(A_norms):.4f}) μ±σ: {np.mean(A_norms):.2f} ± {np.std(A_norms):.2f}")

		if B_norms:
			print(f"lora_B (min, max): ({min(B_norms):.4f}, {max(B_norms):.4f}) μ±σ: {np.mean(B_norms):.2f} ± {np.std(B_norms):.2f}")

		if issues:
			print(f"  !! {len(issues)} corrupted tensors:")
			for issue in issues[:20]:  # cap output
				print(issue)
		else:
			print(f"[OK] All weights and optimizer states healthy")

		print("-"*60)
	
	return len(issues) == 0, A_norms, B_norms

def check_training_health(
	model,
	epoch,
	mode,
	training_losses,
	validation_losses,
	align_score,
	temperature,        # ← pass in so the abort message can report it
	learning_rate,      # ← pass in for diagnostic message
	verbose=True,
):
	issues = []

	# ── Signal 1: Loss flatline (universal) ──────────────────────────────
	if len(training_losses) >= 2:
		loss_delta = abs(training_losses[0] - training_losses[-1])
		relative_delta = loss_delta / (training_losses[0] + 1e-8)
		if relative_delta < 0.005:
			issues.append(
				f"Loss flatline: {training_losses[0]:.6f} → "
				f"{training_losses[-1]:.6f} "
				f"({relative_delta*100:.3f}% change)"
			)

	# ── Signal 2: AlignScore frozen / collapsed (universal) ──────────────
	if (
		align_score is not None
		and align_score == align_score  # not NaN
		and epoch >= 0
		and align_score < 0.02
	):
		issues.append(f"AlignScore@5 critically low: {align_score:.6f}")

	# ── Signal 3: Method-specific parameter movement ──────────────────────
	mode_lower = mode.lower()
	if "probe" in mode_lower:
		# Probe W should diverge from zero-shot initialisation
		w_norms = [
			p.data.norm().item()
			for n, p in model.named_parameters()
			if p.requires_grad and "weight" in n
		]
		if w_norms and max(w_norms) < 1e-03:
			issues.append(f"Linear probe W has not moved: max norm={max(w_norms):.2e}")
	elif "full" in mode_lower:
		# Full FT — check that at least some vision layers have nonzero gradients
		# Use weight norm change as proxy since gradients are only available
		# during backward — compare to pretrained norms which should be ~O(1)
		# This signal is weak for Full FT so we skip Signal 3 and rely on 1+2
		pass  # Signals 1 and 2 are sufficient for Full FT
	elif "lora" in mode_lower or "dora" in mode_lower:
			B_norms = [
					p.data.norm().item()
					for n, p in model.named_parameters()
					if p.requires_grad and "lora_B" in n
			]
			if B_norms:
					mean_B = sum(B_norms) / len(B_norms)
					if mean_B < 1e-03:
							issues.append(
									f"LoRA B matrices static: mean norm={mean_B:.2e} < 1e-03"
							)
	elif "vera" in mode_lower:
			lb_vals = [
					p.data.abs().mean().item()
					for n, p in model.named_parameters()
					if p.requires_grad and "lambda_b" in n
			]
			if lb_vals:
					lb_mean = sum(lb_vals) / len(lb_vals)
					if lb_mean < 5e-04:
							issues.append(
									f"VeRA λ_b static: mean|λ_b|={lb_mean:.2e} < 5e-04"
							)
	elif "ia3" in mode_lower:
			deltas = [
					(p.data - 1.0).abs().mean().item()
					for n, p in model.named_parameters()
					if p.requires_grad and "ia3_scale" in n
			]
			if deltas:
					delta_mean = sum(deltas) / len(deltas)
					if delta_mean < 5e-04:
							issues.append(
									f"IA³ scaling vectors static: "
									f"mean|s-1|={delta_mean:.2e} < 5e-04"
							)
	elif "clip_adapter" in mode_lower:
			# CLIP-Adapter zero-initializes up_proj (like LoRA-B); inspect up_proj specifically
			# so Kaiming-initialized down_proj does not mask a dead gradient signal.
			up_norms = [
					p.data.norm().item()
					for n, p in model.named_parameters()
					if p.requires_grad and "up_proj" in n
			]
			if up_norms:
					mean_up = sum(up_norms) / len(up_norms)
					if mean_up < 1e-04:
							issues.append(f"CLIP-Adapter up_proj static: mean norm={mean_up:.2e} < 1e-04")
	elif "tip_adapter" in mode_lower or "tip" in mode_lower:
			# Tip-Adapter-F initializes cache_keys to unit-norm support features;
			# measure norm drift | ||k_m||_2 - 1 | as a movement signal.
			key_params = [
					p for n, p in model.named_parameters()
					if p.requires_grad and "cache_keys" in n
			]
			if key_params:
					mean_drift = sum((p.detach().float().norm(dim=-1) - 1.0).abs().mean().item() for p in key_params) / len(key_params)
					if mean_drift < 1e-05:
							issues.append(f"Tip-Adapter-F cache_keys static: mean|‖k‖-1|={mean_drift:.2e} < 1e-05")
	elif "adapter" in mode_lower:
			adapter_norms = [
					p.data.norm().item()
					for n, p in model.named_parameters()
					if p.requires_grad
			]
			if adapter_norms:
				mean_norm = sum(adapter_norms) / len(adapter_norms)
				if mean_norm < 1e-03:
					issues.append(f"Adapter weights static: mean norm={mean_norm:.2e} < 1e-03")

	# Decision logic
	should_abort = len(issues) >= 2
	if verbose:
		print(f"{'─'*60}")
		print(f"[Training Health Check — Epoch {epoch+1} | {mode.upper()}]")
		print(f"  Config: temperature={temperature} lr={learning_rate:.1e}")
		if issues:
			for issue in issues:
				print(f"  ⚠  {issue}")
		else:
			print(f"  ✓  All signals healthy — training proceeding normally")

		if should_abort:
			print(f"\n  ❌ ABORT: {len(issues)}/3 signals indicate broken gradient.")
			print(f"  Most likely causes given your config:")
			if temperature >= 0.5:
					print(f"    → temperature={temperature} is too high for "
								f"4667-class L2-normalised BCE — use 0.07")
			if learning_rate < 1e-05:
					print(f"    → learning_rate={learning_rate:.1e} may be too low")
			print(f"  Aborting to save GPU time.")
		else:
				print(f"  ✓  Training healthy — continuing.")
		print(f"{'─'*60}")

	return should_abort

def compute_adaptive_min_val_support(
	query_labels: torch.Tensor,   # [N, C]
	active_mask: torch.Tensor,    # [C]
	percentile: float = 0.05,     # bottom 5% of active class frequencies
	absolute_min: int = 1,        # never go below 1
	absolute_max: int = 10,       # never go above 10
	verbose: bool = True,
) -> int:
	"""
	Compute min_val_support as the 5th percentile of active class
	validation frequencies, clamped to [absolute_min, absolute_max].
	
	This ensures the threshold scales with dataset size:
		- SMU  (301 val samples):   ~1-2
		- HISTORY-X4 (40958 val):   ~3-5
	"""
	
	val_support = query_labels.sum(dim=0)          # [C] per-class image count
	active_support = val_support[active_mask]      # only active classes
	if verbose:
		print(f"\nAdaptive min_val_support")
		print(f"val_support: {type(val_support)} {val_support.shape} {val_support.device} (min, max): ({val_support.min().item()}, {val_support.max().item()})")
		print(f"active_support: {type(active_support)} {active_support.shape} {active_support.device} (min, max): ({active_support.min().item()}, {active_support.max().item()})")

	if active_support.numel() == 0:
		return absolute_min
	
	threshold = int(
		torch.quantile(
			active_support.float(), 
			percentile
		).item()
	)

	threshold = max(absolute_min, min(absolute_max, threshold))

	if verbose:
		print(
			f"\n[ADAPTIVE] Active class val frequencies "
			f"(min, max): "
			f"({active_support.min().item()}, {active_support.max().item()}) "
			f"mean: {active_support.float().mean().item():.3f} "
			f"std: {active_support.float().std().item():.3f} "
			f"median={active_support.float().median().item()}"
		)
		print(f"{percentile*100:.0f}th percentile = {threshold} (clamped to [{absolute_min}, {absolute_max}])")
		print(f"(Overall/Head/Rare) min_val_support: {threshold}")

	return threshold

def compute_tiered_retrieval_metrics(
	similarity_matrix: torch.Tensor,
	query_labels: torch.Tensor,
	topK_values: List[int],
	head_mask: torch.Tensor,
	rare_mask: torch.Tensor,
	active_mask: torch.Tensor,
	use_fixed_masks: bool,
	mode: str = "Image-to-Text",
	class_names: Optional[List[str]] = None,
	protocol_label: Optional[str] = None,
	verbose: bool = False,
) -> Dict:

	if verbose:
		proto_tag = f" [{protocol_label}]" if protocol_label else ""
		print("-"*80)
		print(f"TIERD RETRIEVAL METRICS{proto_tag}")

	if use_fixed_masks:
		# Fixed support floor: every tier class with ≥1 positive validation instance counts.
		min_val_support = 1
	else:
		min_val_support = compute_adaptive_min_val_support(
			query_labels=query_labels,
			active_mask=active_mask,
			percentile=0.05,
			absolute_min=1,
			absolute_max=10,
			verbose=verbose,
		)

	# Per-class validation support
	# query_labels: [N_images, C] — col sum gives per-class image count in VAL
	val_support = query_labels.sum(dim=0)  # [C]

	# Supported mask — classes with sufficient validation coverage
	# Applied to ALL tiers for consistency, not just T2I rare
	supported_mask = val_support >= min_val_support  # [C]

	# Derived validation tier partitions (intersecting train/protocol masks with val support)
	body_mask_raw = active_mask & ~head_mask & ~rare_mask
	inactive_mask_raw = ~active_mask

	tiers = {
		"overall": active_mask & supported_mask,
		"head":    head_mask & active_mask & supported_mask,
		"rare":    rare_mask & active_mask & supported_mask,
	}
	body_supported = body_mask_raw & supported_mask
	inactive_supported = inactive_mask_raw & supported_mask

	if verbose:
		n_val_images, n_total_classes = query_labels.shape
		print(f"  ├─ {mode.upper()}")
		print(f"  ├─ Similarity      : {similarity_matrix.shape} {similarity_matrix.device}")
		print(f"  ├─ Query labels    : {query_labels.shape} {query_labels.device} (N_val_images={n_val_images:,}, C_vocab={n_total_classes:,})")
		print(f"  ├─ use_fixed_masks : {use_fixed_masks} => min_val_support: {min_val_support}")
		print(f"  ├─ Head mask       : {head_mask.shape} True={int(head_mask.sum().item()):,}")
		print(f"  ├─ Rare mask       : {rare_mask.shape} True={int(rare_mask.sum().item()):,}")
		print(f"  ├─ Active mask     : {active_mask.shape} True={int(active_mask.sum().item()):,} | Inactive={int(inactive_mask_raw.sum().item()):,}")
		print(f"  └─ Supported Mask  : {supported_mask.shape} True={int(supported_mask.sum().item()):,} (val_support >= {min_val_support})")

		# Detailed Validation Tier Derivation Table
		print(f"\n[VAL TIER DERIVATION{(' — ' + protocol_label) if protocol_label else ''}] (train/protocol mask ∩ val_support >= {min_val_support})")
		print(f"  {'Tier':10s} {'InputMask':>10s} {'ValSupp':>9s} {'Dropped':>8s} | {'ValSupport (min..max, mean±std, med)':>38s} | {'ValImgWith≥1':>13s}")
		summary_rows = [
			("OVERALL",  active_mask,       tiers["overall"]),
			("HEAD",     head_mask & active_mask, tiers["head"]),
			("BODY",     body_mask_raw,     body_supported),
			("RARE",     rare_mask & active_mask, tiers["rare"]),
			("INACTIVE", inactive_mask_raw, inactive_supported),
		]
		for rname, raw_m, supp_m in summary_rows:
			n_in = int(raw_m.sum().item())
			n_sp = int(supp_m.sum().item())
			n_dr = n_in - n_sp
			if n_sp > 0:
				vs = val_support[supp_m].float()
				vs_std = vs.std(unbiased=False).item() if vs.numel() > 1 else 0.0
				vs_str = f"{int(vs.min().item())}..{int(vs.max().item())}, {vs.mean().item():.1f}±{vs_std:.1f}, med={vs.median().item():.0f}"
				n_imgs = int((query_labels[:, supp_m].sum(dim=1) > 0).sum().item())
				img_str = f"{n_imgs:,}/{n_val_images:,}"
			else:
				vs_str = "0 (none pass filter)"
				img_str = f"0/{n_val_images:,}"
			print(f"  {rname:10s} {n_in:10,d} {n_sp:9,d} {n_dr:8,d} | {vs_str:>38s} | {img_str:>13s}")

		if class_names is not None and len(class_names) == n_total_classes:
			def _fmt_val_samples(mask_t: torch.Tensor, desc: bool = True, limit: int = 5) -> str:
				idxs = torch.where(mask_t)[0]
				if idxs.numel() == 0:
					return "(none)"
				order = torch.argsort(val_support[idxs], descending=desc)
				picked = idxs[order[:limit]].tolist()
				return ", ".join(f"'{class_names[i]}'(val={int(val_support[i].item())})" for i in picked)

			dropped_active = active_mask & ~supported_mask
			print(f"\nVal tier examples:")
			print(f"  ├─ HEAD top-5    {_fmt_val_samples(tiers['head'], desc=True)}")
			print(f"  ├─ RARE bottom-5 {_fmt_val_samples(tiers['rare'], desc=False)}")
			if dropped_active.any():
				print(f"  └─ DROPPED (v<{min_val_support}) {_fmt_val_samples(dropped_active, desc=True)}")
			else:
				print(f"  └─ DROPPED (v<{min_val_support}) (none)")
		print()

	results = {}
	for tier_name, tier_mask in tiers.items():
		tier_indices = torch.where(tier_mask)[0]
		if tier_indices.numel() == 0:
			if verbose:
				print(f"  [{tier_name.upper():8s}] SKIP — no classes pass min_val_support={min_val_support}")

			results[tier_name] = {
				"mAP": {str(k): 0.0 for k in topK_values},
				"Recall": {str(k): 0.0 for k in topK_values},
				"mP": {str(k): 0.0 for k in topK_values},
			}

			continue

		if mode == "Image-to-Text":
			pool_idx  = torch.where(tiers["overall"])[0]              # same candidate pool for every tier
			in_tier   = tier_mask[pool_idx]
			pool_sim  = similarity_matrix[:, pool_idx].clone()
			pool_lab  = query_labels[:, pool_idx]
			tier_lab  = pool_lab * in_tier.to(pool_lab.dtype)         # only this tier's positives are relevant
			has_tier_label = tier_lab.sum(dim=1) > 0

			if has_tier_label.sum() == 0:
				if verbose:
					print(f"  [{tier_name.upper():8s}] SKIP — no images have labels in this tier")
				results[tier_name] = {
					"mAP": {str(k): 0.0 for k in topK_values},
					"Recall": {str(k): 0.0 for k in topK_values},
					"mP": {str(k): 0.0 for k in topK_values},
				}
				continue

			other_tier_pos_mask = (pool_lab > 0) & ~in_tier
			n_other_tier_masked = int(other_tier_pos_mask[has_tier_label].sum().item())
			pool_sim[other_tier_pos_mask] = float("-inf")             # other-tier positives: ignored, not negatives
			tier_sim, tier_query_labels = pool_sim[has_tier_label], tier_lab[has_tier_label]
			tier_candidate_labels = torch.arange(len(pool_idx), device=similarity_matrix.device)

			if verbose:
				avg_pos_per_q = tier_query_labels.sum(dim=1).float().mean().item()
				print(
					f"[I2T {tier_name.upper():7s} SETUP] "
					f"candidate_pool={len(pool_idx):,} | relevant_tier_cls={int(in_tier.sum().item()):,} | "
					f"val_queries={tier_sim.shape[0]:,}/{query_labels.shape[0]:,} | "
					f"avg_tier_pos/img={avg_pos_per_q:.2f} | other_tier_pos_masked={n_other_tier_masked:,}"
				)

		else:  # Text-to-Image
			# Queries are classes (rows), candidates are images (cols)
			tier_sim = similarity_matrix[tier_indices, :] # [tier, N]

			tier_query_labels = torch.arange(
				len(tier_indices),
				device=similarity_matrix.device,
			)

			tier_candidate_labels = query_labels[:, tier_indices] # [N, tier]

			if verbose:
				pos_per_cls = tier_candidate_labels.sum(dim=0).float()
				print(
					f"[T2I {tier_name.upper():7s} SETUP] "
					f"query_classes={len(tier_indices):,} | candidate_val_images={tier_sim.shape[1]:,} | "
					f"val_pos/class: min={int(pos_per_cls.min().item())} max={int(pos_per_cls.max().item())} "
					f"med={pos_per_cls.median().item():.0f}"
				)

		tier_metrics = compute_retrieval_metrics_from_similarity(
			similarity_matrix=tier_sim,
			query_labels=tier_query_labels,
			candidate_labels=tier_candidate_labels,
			topK_values=topK_values,
			mode=mode,
			verbose=False, # debugging retrieval metrics
		)

		results[tier_name] = tier_metrics

		if verbose:
			n_queries = tier_sim.shape[0]
			k=10
			print(
				f"{tier_name.upper():10s}"
				f"mAP@{k}={tier_metrics['mAP'].get(str(k), 0):.4f} "
				f"Recall@{k}={tier_metrics['Recall'].get(str(k), 0):.4f} "
				f"{tier_indices.shape[0]:6d} classes {n_queries:6d} queries"
			)

	return results

def chunked_similarity_computation(
		query_embeddings: torch.Tensor,
		candidate_embeddings: torch.Tensor,
		temperature: float,
		chunk_size: int = 1000,
	) -> torch.Tensor:
	num_queries = query_embeddings.shape[0]
	num_candidates = candidate_embeddings.shape[0]
	device = query_embeddings.device
	
	# Pre-allocate result tensor
	similarity_matrix = torch.zeros(
		num_queries, 
		num_candidates, 
		device=device, 
		dtype=torch.float32
	)
	
	for i in range(0, num_queries, chunk_size):
		end_i = min(i + chunk_size, num_queries)
		query_chunk = query_embeddings[i:end_i]
		
		# Compute similarity for this chunk
		chunk_similarities = torch.mm(query_chunk, candidate_embeddings.T) / temperature
		similarity_matrix[i:end_i] = chunk_similarities
	
	return similarity_matrix

@torch.no_grad()
def chunked_probe_logit_computation(
	image_embeds: torch.Tensor,
	probe_head: torch.nn.Module,
	temperature: float,
	chunk_size: int = 1000,
) -> torch.Tensor:
	"""
	Compute exact trained probe logits (x @ W.T + b) / temperature in chunks.
	Preserves learned weight row-norms ||W_c|| and per-class biases b_c
	instead of discarding them via L2-normalized cosine similarity.
	"""
	num_queries = image_embeds.shape[0]
	device = image_embeds.device
	probe_head.eval()

	# Infer output dimension from a 1-sample forward pass (supports Linear & MLP)
	probe_dtype = next(probe_head.parameters()).dtype
	first_chunk = probe_head(image_embeds[:1].to(device=device, dtype=probe_dtype)).float()
	num_classes = first_chunk.shape[1]

	logits_matrix = torch.zeros(
		num_queries,
		num_classes,
		device=device,
		dtype=torch.float32,
	)

	for i in range(0, num_queries, chunk_size):
		end_i = min(i + chunk_size, num_queries)
		query_chunk = image_embeds[i:end_i].to(device=device, dtype=probe_dtype)
		logits_matrix[i:end_i] = probe_head(query_chunk).float() / temperature

	return logits_matrix

@torch.no_grad()
def chunked_tip_adapter_logit_computation(
	image_embeds: torch.Tensor,
	tip_adapter_head: torch.nn.Module,
	temperature: float,
	chunk_size: int = 1000,
) -> torch.Tensor:
	"""
	Compute exact Tip-Adapter / Tip-Adapter-F logits in chunks (Zhang et al., ECCV 2022 Eq. 4-5):
		tip_logits = (f_norm @ W_c.T) / temperature + alpha * exp(-beta * (1 - f_norm @ K_norm.T)) @ L_val
	"""
	num_queries = image_embeds.shape[0]
	device = image_embeds.device
	tip_adapter_head.eval()

	num_classes = tip_adapter_head.text_features.shape[0]
	logits_matrix = torch.zeros(
		num_queries,
		num_classes,
		device=device,
		dtype=torch.float32,
	)

	for i in range(0, num_queries, chunk_size):
		end_i = min(i + chunk_size, num_queries)
		query_chunk = image_embeds[i:end_i].to(device=device, dtype=torch.float32)
		logits_matrix[i:end_i] = tip_adapter_head(query_chunk, temperature=temperature).float()

	return logits_matrix

def compute_multilabel_mrr(
		similarity_matrix: torch.Tensor,
		query_labels: torch.Tensor,
		candidate_labels: torch.Tensor,
		mode: str = "Image-to-Text"
) -> float:
		"""
		Compute Mean Reciprocal Rank for multi-label scenarios correctly.
		
		Args:
				similarity_matrix: [num_queries, num_candidates]
				query_labels: [num_queries, num_classes] for multi-label
				candidate_labels: [num_candidates, num_classes] or [num_classes] for classes
				mode: "Image-to-Text" or "Text-to-Image"
				
		Returns:
				Mean Reciprocal Rank score
		"""
		num_queries = similarity_matrix.shape[0]
		device = similarity_matrix.device
		
		# Get sorted indices (highest similarity first)
		sorted_indices = torch.argsort(similarity_matrix, dim=1, descending=True, stable=True)
		
		reciprocal_ranks = list()
		
		if mode == "Image-to-Text":
				# For each image query, find ranks of relevant text classes
				for i in range(num_queries):
						true_class_indices = torch.where(query_labels[i] == 1)[0]
						if len(true_class_indices) == 0:
								continue
						
						# Find the rank of the highest-ranked relevant class
						ranks_of_relevant = list()
						for class_idx in true_class_indices:
								# Find where this class appears in the sorted results
								rank_positions = (sorted_indices[i] == class_idx).nonzero(as_tuple=True)[0]
								if len(rank_positions) > 0:
										ranks_of_relevant.append(rank_positions[0].item() + 1)  # 1-indexed
						
						if ranks_of_relevant:
								# Use the best (lowest) rank among all relevant classes
								best_rank = min(ranks_of_relevant)
								reciprocal_ranks.append(1.0 / best_rank)
		
		else:  # Text-to-Image
				# For each class query, find ranks of relevant images
				for i in range(num_queries):
						class_idx = i  # Assuming query i corresponds to class i
						
						# Find images that have this class
						if len(candidate_labels.shape) == 2:  # Multi-label candidates
								relevant_images = torch.where(candidate_labels[:, class_idx] == 1)[0]
						else:  # Single-label candidates  
								relevant_images = torch.where(candidate_labels == class_idx)[0]
						
						if len(relevant_images) == 0:
								continue
						
						# Find rank of highest-ranked relevant image
						ranks_of_relevant = list()
						for img_idx in relevant_images:
								rank_positions = (sorted_indices[i] == img_idx).nonzero(as_tuple=True)[0]
								if len(rank_positions) > 0:
										ranks_of_relevant.append(rank_positions[0].item() + 1)
						
						if ranks_of_relevant:
								best_rank = min(ranks_of_relevant)
								reciprocal_ranks.append(1.0 / best_rank)
		
		return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0

# Bump this whenever the metric DEFINITION changes (not the code style).
# Any cache file written under a different version is treated as invalid,
# so a stale AP@K computed with the old (incorrect) denominator can never
# be silently reused after this fix.

def compute_retrieval_metrics_from_similarity(
	similarity_matrix: torch.Tensor,
	query_labels: torch.Tensor,
	candidate_labels: torch.Tensor,
	topK_values: List[int],
	mode: str,
	class_counts: Optional[torch.Tensor] = None,
	cache_dir: str = None,
	cache_key: str = None,
	is_training: bool = False,
	chunk_size: int = 1000,
	debug_query_indices: Optional[List[int]] = None,
	strict: bool = True,
	verbose: bool = False,
) -> Dict:
	"""
	Compute retrieval metrics (mP, mAP, Recall, HitRate)
	with memory optimization and proper multi-label support.

	AP@K definition (standard, matches trec_eval / pytrec_eval):
		AP@K(q) = sum_{r=1}^{K} P(r) * rel(r) / min(R_q, K)
	where R_q is the TOTAL number of relevant items for query q (not just
	those retrieved within the top-K), and K is the REQUESTED K.

	This is NOT the same as normalizing by the number of hits actually
	found in the top-K (i.e. correct_mask.sum(dim=1)).
	That alternative — used in an earlier version of this function —
	is not a recognized IR metric:
	it cannot penalize a query for missing relevant items that
	were achievable within K, which defeats the purpose of measuring
	rare-tier retrieval quality.
	Example: R_q=5, K=10, hits at ranks 3 and 8 →
	numerator=0.583. Dividing by hits-found (2) gives 0.292;
	dividing by min(R_q,K)=5 gives 0.117. The latter is correct AP@K.

	Recall@K definition (BOTH directions, since the I2T fix):
		Recall@K(q) = |relevant items retrieved in top-K| / R_q
	Previously the Image-to-Text branch computed
		correct_mask.any(dim=1).float().mean()
	which is Hit-Rate@K (a.k.a. Success@K) — a BINARY "did at least one
	relevant item land in the top-K?" — NOT recall. For single-label I2T
	(R_q = 1) the two coincide, which is why the bug was invisible there;
	for multi-label I2T it inflates the reported number (an image with
	R_q=4 and 1 hit scored 1.0 instead of 0.25). Hit-Rate is still a
	legitimate quantity, so it is now reported separately under the
	"HitRate" key for BOTH modes, under its correct name.

	Queries with R_q=0 (no relevant items exist) are excluded from the
	mAP / Recall averages via `has_relevant`, since those metrics are
	undefined for them — scoring them as 0 would penalize the model for
	an impossible task and bias the mean downward.

	Critical fix vs. earlier versions (independent of the above): any
	requested K exceeding the number of available candidates in a tier
	(e.g. K=10 on a shared-rare tier with only 3 classes) is no longer
	silently dropped from the output dict. Every requested K always
	produces an entry, keyed by the REQUESTED K; ranking internally uses
	effective_K = min(requested_K, num_candidates), but the AP@K
	normalization still divides by min(R_q, requested_K).

	Args:
			similarity_matrix: [num_queries, num_candidates]
			query_labels: [num_queries] for single-label or [num_queries, num_classes] for multi-label
			candidate_labels: [num_candidates] for single-label or [num_candidates, num_classes] for multi-label
			topK_values: List of K values for evaluation
			mode: "Image-to-Text" or "Text-to-Image"
			class_counts: Number of samples per class (for single-label recall / T2I R_q)
			cache_dir: Cache directory
			cache_key: Cache identifier
			is_training: Skip caching if True
			verbose: Print progress + diagnostics
			chunk_size: Chunk size for memory optimization
			debug_query_indices: Query rows to fully decompose (numerator/denominator/
				per-rank precision). Requires verbose=True. If None and verbose=True,
				defaults to the highest-R_q query (the "Head" query) plus query 0.
			strict: Raise on alignment-invariant violations instead of warning.

	Returns:
			Dictionary with mP, mAP, Recall and HitRate, one entry per REQUESTED K.
	"""

	num_queries, num_candidates = similarity_matrix.shape
	device = similarity_matrix.device
	max_effective_K = min(max(topK_values), num_candidates)

	def _flag(msg: str):
		"""Alignment / sanity violation: raise under strict, else warn loudly."""
		if strict:
			raise ValueError(f"[{mode}] {msg}")
		print(f"  [!! ALIGNMENT WARNING !!] [{mode}] {msg}")

	if verbose:
		print("-" * 120)
		print(f"[{mode.upper()} RETRIEVAL METRICS]")
		print(f"  ├─ similarity_matrix: {tuple(similarity_matrix.shape)} [num_queries x num_candidates]")
		print(f"  ├─ dtype/device: {similarity_matrix.dtype} / {similarity_matrix.device}")
		print(f"  ├─ Top-K requested: {topK_values} | max_effective_K: {max_effective_K}")

		if any(K > num_candidates for K in topK_values):
			dropped_effective = [K for K in topK_values if K > num_candidates]
			print(f"  ├─ [K clamp] requested K={dropped_effective} > num_candidates={num_candidates}")
			print(f"  │   compute at effective_K = min(K, num_candidates) but still report under the REQUESTED K key.")
		
		print(f"  ├─ query_labels: {tuple(query_labels.shape)} ({query_labels.dtype})")
		print(f"  └─ candidate_labels: {tuple(candidate_labels.shape)} ({candidate_labels.dtype})")

	if query_labels.dim() not in [1, 2] or candidate_labels.dim() not in [1, 2]:
		raise ValueError("Labels must be 1D (single-label) or 2D (multi-label)")

	is_multi_label = (
		len(candidate_labels.shape) == 2 if mode == "Text-to-Image"
		else len(query_labels.shape) == 2
	)

	# Similarity-matrix health check
	# Catches NaN/Inf, degenerate (constant) rows, and collapsed embeddings
	# before they silently turn into "zero recall" downstream.
	if verbose:
		print(f"\n[SIMILARITY MATRIX HEALTH]")
		n_nan = torch.isnan(similarity_matrix).sum().item()
		n_inf = torch.isinf(similarity_matrix).sum().item()
		sm_min = similarity_matrix.min().item()
		sm_max = similarity_matrix.max().item()
		sm_mean = similarity_matrix.mean().item()
		sm_std = similarity_matrix.std().item()
		row_span = (similarity_matrix.max(dim=1).values - similarity_matrix.min(dim=1).values)
		n_flat_rows = (row_span < 1e-6).sum().item()
		print(f"  ├─ {similarity_matrix.shape}")
		print(f"  ├─ (min, max): ({sm_min:.4f}, {sm_max:.4f}) μ±σ: {sm_mean:.4f} ± {sm_std:.4f} NaN: {n_nan}  Inf: {n_inf}")
		print(f"  └─ degenerate rows (max-min < 1e-6): {n_flat_rows} / {num_queries}")
		if n_nan or n_inf:
			print("      ^ NaN/Inf present -> argsort order is undefined; metrics are meaningless.")
		if n_flat_rows:
			print("      ^ flat rows -> ranking is arbitrary for those queries (embedding collapse?).")

	# Axis-alignment invariants
	# The single most common source of "mysteriously low" retrieval numbers is
	# a query/candidate axis mismatch, NOT the metric formula. Assert loudly.
	if mode == "Image-to-Text":
		if query_labels.shape[0] != num_queries:
			_flag(
				f"query_labels has {query_labels.shape[0]} rows but similarity_matrix "
				f"has {num_queries} query rows."
			)
		if is_multi_label and query_labels.shape[1] != num_candidates:
			# Not necessarily fatal: candidate_labels may map candidate positions
			# -> global class IDs. But it MUST be handled inside
			# compute_multilabel_correctness, so surface it.
			print(
				f"  [AXIS NOTE] query_labels has {query_labels.shape[1]} class columns "
				f"but there are {num_candidates} text candidates. This is only valid if "
				f"compute_multilabel_correctness maps candidate positions -> global class "
				f"IDs via candidate_labels. Verify explicitly."
			)
	else:  # Text-to-Image
		if is_multi_label and candidate_labels.shape[0] != num_candidates:
			_flag(
				f"candidate_labels has {candidate_labels.shape[0]} rows but "
				f"similarity_matrix has {num_candidates} candidate columns."
			)
		if is_multi_label and candidate_labels.shape[1] != num_queries:
			# relevant_counts = candidate_labels.sum(dim=0) yields one entry per
			# CLASS COLUMN; that is only a valid per-query R_q if class column q
			# IS query row q. Under tier subsetting (Head/Medium/Tail/Shared-Rare)
			# this silently breaks.
			_flag(
				f"candidate_labels has {candidate_labels.shape[1]} class columns but "
				f"similarity_matrix has {num_queries} text queries. "
				f"relevant_counts = candidate_labels.sum(dim=0) would be misaligned "
				f"with the query axis. Slice candidate_labels to the evaluated class "
				f"subset (and in the SAME order as the queries) before calling this."
			)

	# Sanity check for multi-label case
	if verbose and is_multi_label:
		if mode == "Image-to-Text":
			relevant_per_query = (query_labels > 0).sum(dim=1).float()
			print(f"\n[SANITY CHECK] Relevant items per query (out of {similarity_matrix.shape[1]} labels):")
		else:
			relevant_per_query = candidate_labels.sum(dim=0).float()
			print(f"\n[SANITY CHECK] Relevant items per query (out of {similarity_matrix.shape[1]} images):")
		print(f"  ├─ (min, max): ({relevant_per_query.min()}, {relevant_per_query.max()}) μ±σ: {relevant_per_query.mean():.2f} ± {relevant_per_query.std():.2f}")
		print(f"  └─ zero-relevant queries: {(relevant_per_query == 0).sum().item()}")

	# ── Cache — versioned so old (incorrect-denominator) caches are never reused ──
	cache_file = None
	if cache_dir and cache_key and not is_training:
		cache_file = os.path.join(cache_dir, f"{cache_key}_retrieval_metrics.json")
		if os.path.exists(cache_file):
			try:
				if verbose:
					print(f"[CACHE HIT] Loading cached metrics from {cache_file}")
					print("            ^ Metrics below were NOT recomputed. Delete this file "
						  "(or pass is_training=True) to force recomputation while debugging.")
				with open(cache_file, 'r') as f:
					return json.load(f)
			except Exception as e:
				if verbose:
					print(f"Cache loading failed: {e}. Computing metrics.")
		elif verbose:
			print(f"[CACHE MISS] Will compute and write -> {cache_file}")
	elif verbose:
		reason = "is_training=True" if is_training else "no cache_dir/cache_key"
		print(f"[CACHE DISABLED] ({reason}) -> metrics computed fresh.")

	all_sorted_indices = torch.cat(
		[
			torch.argsort(similarity_matrix[i:i + chunk_size], dim=1, descending=True, stable=True)[:, :max_effective_K]
			for i in range(0, similarity_matrix.shape[0], chunk_size)
		],
		dim=0
	)

	# ── R_q: total relevant items per query — computed ONCE, independent of K ──
	if is_multi_label:
		if mode == "Image-to-Text":
			relevant_counts = query_labels.sum(dim=1).float()
			rq_source = "query_labels.sum(dim=1)  [# positive classes per image]"
		else:
			relevant_counts = candidate_labels.sum(dim=0).float()
			rq_source = "candidate_labels.sum(dim=0)  [# positive images per class]"
	else:
		if mode == "Image-to-Text":
			relevant_counts = torch.ones(num_queries, device=device, dtype=torch.float32)
			rq_source = "ones(num_queries)  [single-label: exactly 1 correct class]"
		else:
			if class_counts is None:
				raise ValueError("class_counts required for single-label text-to-image")
			relevant_counts = class_counts[query_labels].float()
			rq_source = "class_counts[query_labels]  [# images of that class]"

	# R_q MUST be one value per query row. If not, every AP/Recall below is
	# comparing query q against some other query's relevance count.
	if relevant_counts.numel() != num_queries:
		_flag(
			f"relevant_counts has {relevant_counts.numel()} entries but there are "
			f"{num_queries} queries (R_q source: {rq_source}). "
			f"AP/Recall would be normalized by the wrong query's R_q."
		)

	has_relevant = relevant_counts > 0

	if verbose:
		print(f"\n[R_q CONSTRUCTION]")
		print(f"  ├─ source: {rq_source}")
		print(
			f"  ├─ {relevant_counts.shape} (must equal num_queries={num_queries}) "
			f"-> {'OK' if relevant_counts.numel() == num_queries else 'MISMATCH'}"
		)
		print(f"  ├─ (min, max): ({relevant_counts.min().item():.1f}, {relevant_counts.max().item():.1f}) μ±σ: {relevant_counts.mean().item():.2f} ± {relevant_counts.std().item():.2f}")
		print(f"  ├─ queries with R_q=0 (excluded from mAP/Recall): {(~has_relevant).sum().item()} / {num_queries}")

	# Pick the queries to fully decompose
	if verbose:
		if debug_query_indices is None:
			# Head query = largest R_q (the case where a wrongly-uncapped
			# denominator would be most visible), plus query 0 as a control.
			head_idx = int(torch.argmax(relevant_counts).item())
			debug_query_indices = sorted({0, head_idx})
		debug_query_indices = [q for q in debug_query_indices if 0 <= q < num_queries]
		print(f"  └─ debug_query_indices: {debug_query_indices}")
	else:
		debug_query_indices = []
	
	metrics = {"mP": {}, "mAP": {}, "Recall": {}, "HitRate": {}}

	for requested_K in topK_values:
		effective_K = min(requested_K, num_candidates)
		top_k_indices = all_sorted_indices[:, :effective_K]

		if is_multi_label:
			correct_mask = compute_multilabel_correctness(
				top_k_indices,
				query_labels,
				candidate_labels,
				mode,
				effective_K,
				chunk_size,
			)
		else:
			correct_mask = compute_singlelabel_correctness(
				top_k_indices, query_labels, candidate_labels, effective_K,
			)

		# The correctness mask must be [num_queries, effective_K]; a wrong shape
		# here means the gather/index-mapping inside the helper is broken.
		if tuple(correct_mask.shape) != (num_queries, effective_K):
			_flag(
				f"correct_mask shape {tuple(correct_mask.shape)} != "
				f"(num_queries={num_queries}, effective_K={effective_K}) at K={requested_K}."
			)

		key = str(requested_K)

		metrics["mP"][key] = correct_mask.float().mean().item()

		# ── Hit-Rate@K: fraction of queries with >= 1 relevant item in top-K ──
		# This is exactly what the OLD Image-to-Text "Recall" branch computed:
		#
		#   if mode == "Image-to-Text":
		#       metrics["Recall"][key] = correct_mask.any(dim=1).float().mean().item()
		#
		# It is a legitimate metric, but it is NOT recall: `.any()` returns True
		# as soon as ONE relevant item lands, so an image with R_q=4 that found
		# only 1 relevant class scored 1.0 instead of 0.25. Kept here under its
		# correct name, and now reported for BOTH modes so the two directions
		# are directly comparable.
		metrics["HitRate"][key] = correct_mask.any(dim=1).float().mean().item()

		# ── Recall@K = |hits in top-K| / R_q — identical definition in BOTH modes ──
		if mode == "Image-to-Text":
			retrieved_counts = correct_mask.float().sum(dim=1)
			recall_per_query = torch.where(
				has_relevant,
				retrieved_counts / relevant_counts.clamp(min=1),
				torch.zeros_like(retrieved_counts),
			)
			metrics["Recall"][key] = (
				recall_per_query[has_relevant].mean().item()
				if has_relevant.any() 
				else 0.0
			)
		else:  # Text-to-Image
			if is_multi_label:
				retrieved_counts = correct_mask.float().sum(dim=1)
				recall_per_query = torch.where(
					has_relevant,
					retrieved_counts / relevant_counts.clamp(min=1),
					torch.zeros_like(retrieved_counts),
				)
				metrics["Recall"][key] = (
					recall_per_query[has_relevant].mean().item() 
					if has_relevant.any() 
					else 0.0
				)
			else:
				recalled = correct_mask.sum(dim=1).float()
				recall_per_query = recalled / relevant_counts.clamp(min=1)
				metrics["Recall"][key] = recall_per_query.mean().item()

		# AP@K: AP@K(q) = sum P(r)*rel(r) / min(R_q, requested_K)
		positions = torch.arange(1, effective_K + 1, device=device, dtype=torch.float32).unsqueeze(0)
		cumulative_correct = correct_mask.float().cumsum(dim=1)
		precisions = cumulative_correct / positions

		ap_denominator = relevant_counts.clamp(min=1).clamp(max=requested_K)  # min(R_q, requested_K)
		ap_numerator = (precisions * correct_mask.float()).sum(dim=1)
		# ap_scores = ap_numerator / ap_denominator
		ap_scores = torch.where(
			has_relevant,
			ap_numerator / ap_denominator,
			torch.zeros_like(ap_numerator),
		)

		metrics["mAP"][key] = (
			ap_scores[has_relevant].mean().item()
			if has_relevant.any()
			else 0.0
		)

		# Aggregate diagnostics for this K
		if verbose:
			hits_per_query = correct_mask.float().sum(dim=1)
			denom_max = ap_denominator.max().item()
			print(f"\nrequested_K={requested_K} effective_K={effective_K}")
			print(
				f"  ├─ hits/query: "
				f"(min, max): ({hits_per_query.min().item():.3f}, {hits_per_query.max().item():.3f}) "
				f"μ±σ: {hits_per_query.mean().item():.3f} ± {hits_per_query.std().item():.3f}"
			)
			
			print(f"  ├─ queries with 0 hits: {(hits_per_query == 0).sum().item()} / {num_queries}")
			print(
				f"  ├─ AP denominator = min(R_q, {requested_K}): "
				f"(min, max): ({ap_denominator.min().item():.1f}, {denom_max:.1f}) "
				f"μ±σ: {ap_denominator.mean().item():.3f} ± {ap_denominator.std().item():.3f}"
			)

			if denom_max > requested_K + 1e-6:
				print(
					f"  │   [!! BUG !!] denominator exceeds requested_K={requested_K} "
					f"-> the min(R_q, K) cap is NOT being applied."
				)
			else:
				print(f"  │   [OK] denominator never exceeds requested_K={requested_K} (cap is applied).")
			
			print(
				f"  ├─ AP numerator: "
				f"(min,max): ({ap_numerator.min().item():.4f}, {ap_numerator.max().item():.4f}) "
				f"μ±σ: {ap_numerator.mean().item():.4f} ± {ap_numerator.std().item():.4f}"
			)
			
			if (ap_scores > 1.0 + 1e-6).any():
				n_bad = (ap_scores > 1.0 + 1e-6).sum().item()
				print(f"  │   [!! BUG !!] {n_bad} queries have AP > 1.0 -> numerator/denominator inconsistency.")
			
			print(f"  ├─ mP@{requested_K}:       {metrics['mP'][key]:.6f}")
			print(f"  ├─ mAP@{requested_K}:      {metrics['mAP'][key]:.6f}")
			print(f"  ├─ Recall@{requested_K} :  {metrics['Recall'][key]:.6f}  (|hits| / R_q)")
			print(f"  └─ HitRate@{requested_K}:  {metrics['HitRate'][key]:.6f} (>=1 hit; == old I2T 'Recall')")

			if metrics["HitRate"][key] > metrics["Recall"][key] + 1e-9:
				delta = metrics["HitRate"][key] - metrics["Recall"][key]
				print(
					f"      ^ HitRate exceeds Recall by {delta:.6f} "
					f"this gap is exactly the inflation the old I2T branch reported as 'Recall'."
				)

		# Per-query decomposition
		for q in debug_query_indices:
			q_hits = correct_mask[q].float()
			q_prec = precisions[q]
			q_rank_hits = torch.nonzero(q_hits, as_tuple=False).flatten() + 1  # 1-indexed ranks

			print(f"\nQUERY: {q}")
			print(f"  ├─ R_q (total relevant)   : {relevant_counts[q].item():.1f}")
			print(f"  ├─ has_relevant (in mean?): {bool(has_relevant[q].item())}")
			print(f"  ├─ hits in top-K          : {q_hits.sum().item():.0f}")
			print(f"  ├─ hit ranks (1-indexed)  : {q_rank_hits[:effective_K].tolist()}")
			print(f"  ├─ P(r)[:{effective_K}] = {[round(v, 4) for v in q_prec[:effective_K].tolist()]} rel(r)[:{effective_K}] = {q_hits[:effective_K].int().tolist()}")
			print(f"  ├─ retrieved cand. idx    : {top_k_indices[q][:effective_K].tolist()}")
			print(f"  ├─ top-K sims             : {[round(v, 4) for v in similarity_matrix[q][top_k_indices[q][:effective_K]].tolist()]}")
			exp_denom = min(max(relevant_counts[q].item(), 1.0), float(requested_K))
			print(
				f"  ├─ AP@{requested_K} = Σ P(r)·rel(r) / min(R_q, K) = "
				f"{ap_numerator[q].item()} / ({ap_denominator[q].item()} [expected: {exp_denom}]) "
				f"= {ap_scores[q].item()}"
			)
			# when R_q == 0, flag it explicitly as excluded:
			if not bool(has_relevant[q].item()):
				print(f"  │   ^ R_q=0 (no relevant items exist) AP@{requested_K}: undefined; QUERY: {q} EXCLUDED from mAP mean.")

			print(f"  ├─ Recall@{requested_K}:  {(q_hits.sum() / max(relevant_counts[q].item(), 1.0)).item():.6f}")
			print(f"  └─ HitRate@{requested_K}: {float(bool(q_hits.any().item())):.1f}")

			# Hard invariants for this query.
			if abs(ap_denominator[q].item() - exp_denom) > 1e-5:
				print(
					f"       [!! BUG !!] denominator {ap_denominator[q].item():.6f} != "
					f"min(R_q, requested_K)={exp_denom:.6f}"
				)
			
			if ap_scores[q].item() > 1.0 + 1e-6:
				print(f"       [!! BUG !!] AP@{requested_K}={ap_scores[q].item():.6f} > 1.0")
			
			if q_hits.sum().item() > relevant_counts[q].item() + 1e-6:
				print(
					f"       [!! BUG !!] hits ({q_hits.sum().item():.0f}) > R_q "
					f"({relevant_counts[q].item():.1f}) -> correctness mask is counting "
					f"items that are not actually relevant (index-mapping error?)."
				)

	if cache_file:
		try:
			with open(cache_file, 'w') as f:
				json.dump(metrics, f)
			if verbose:
				print(f"[CACHE WRITE] {cache_file}")
		except Exception as e:
			if verbose:
				print(f"Cache write failed: {e}")

	# if verbose:
	# 	print(metrics)
	# 	print()
	return metrics

def compute_multilabel_correctness(
	top_k_indices: torch.Tensor,
	query_labels: torch.Tensor, 
	candidate_labels: torch.Tensor,
	mode: str,
	K: int,
	chunk_size: int = 1000
) -> torch.Tensor:
	"""
	Compute correctness mask for multi-label scenarios 
	in chunks to work with memory optimization.
	"""
	num_queries = top_k_indices.shape[0]
	device = top_k_indices.device
	
	correct_mask = torch.zeros(
		num_queries, 
		K, 
		device=device, 
		dtype=torch.bool
	)
	
	if mode == "Image-to-Text":
		# Process in chunks to save memory
		for i in range(0, num_queries, chunk_size):
			end_i = min(i + chunk_size, num_queries)
			chunk_indices = top_k_indices[i:end_i]  # [chunk_size, K]
			chunk_queries = query_labels[i:end_i]   # [chunk_size, num_classes]
			
			# For each query in chunk, check if retrieved classes are relevant
			for j, (retrieved_classes, true_classes) in enumerate(zip(chunk_indices, chunk_queries)):
				true_class_indices = torch.where(true_classes == 1)[0]

				# Check which retrieved classes are in true classes
				chunk_correct = torch.isin(retrieved_classes, true_class_indices)
				correct_mask[i + j] = chunk_correct
	else:  # Text-to-Image
		# For each class query, check if retrieved samples have the class
		for i in range(num_queries):
			class_idx = i  # Assuming query i corresponds to class i
			retrieved_samples = top_k_indices[i]  # [K]
			
			if class_idx < candidate_labels.shape[1]:
				# Check which retrieved samples have this class
				has_class = candidate_labels[retrieved_samples, class_idx]  # [K]
				correct_mask[i] = has_class
	
	return correct_mask

def compute_singlelabel_correctness(
		top_k_indices: torch.Tensor,
		query_labels: torch.Tensor,
		candidate_labels: torch.Tensor, 
		K: int
) -> torch.Tensor:
		"""
		Compute correctness mask for single-label scenarios.
		"""
		# Get retrieved labels
		retrieved_labels = candidate_labels[top_k_indices]  # [num_queries, K]
		
		# Expand query labels to match
		query_labels_expanded = query_labels.unsqueeze(1).expand(-1, K)  # [num_queries, K]
		
		# Check correctness
		correct_mask = (retrieved_labels == query_labels_expanded)
		
		return correct_mask

@torch.no_grad()
def diagnose_embedding_geometry(
	image_embeds: torch.Tensor,
	class_text_embeds: torch.Tensor,
	class_names: List[str],
	i2t_similarity: Optional[torch.Tensor] = None,
	t2i_similarity: Optional[torch.Tensor] = None,
	min_number_samples: int = int(2e4),
	top_k_pairs: int = 100,
	verbose: bool = True,
) -> Dict[str, Any]:
	"""
	Diagnose embedding geometry, norm distributions, and alignment between image
	and text label embeddings.
	"""
	if not verbose:
		return {}

	diagnostics: Dict[str, Any] = {}

	print(f"\n[Embedding Geometry Diagnostics]")
	if i2t_similarity is not None and t2i_similarity is not None:
		print(
			f"\n\tSimilarity matrices: "
			f"I2T {type(i2t_similarity)} {i2t_similarity.shape} T2I {type(t2i_similarity)} {t2i_similarity.shape}"
		)

	# ── 1. Norm distribution of image embeddings ──────────────────
	img_norms = image_embeds.norm(dim=1)
	img_is_norm = bool(torch.allclose(img_norms, torch.ones_like(img_norms), atol=1e-3))
	print(
		f"\n\tImage embedding norms: "
		f"(min, max): ({img_norms.min():.3f}, {img_norms.max():.3f}) "
		f"μ±σ: {img_norms.mean():.3f} ± {img_norms.std():.3f} "
		f"Normalized? {img_is_norm}"
	)
	diagnostics["image_norms"] = {
		"min": float(img_norms.min()),
		"max": float(img_norms.max()),
		"mean": float(img_norms.mean()),
		"std": float(img_norms.std()),
		"is_normalized": img_is_norm,
	}

	# ── 2. Norm distribution of class embeddings ──────────────────
	cls_norms = class_text_embeds.norm(dim=1)
	cls_is_norm = bool(torch.allclose(cls_norms, torch.ones_like(cls_norms), atol=1e-3))
	print(
		f"\n\tLabel embedding norms: "
		f"(min, max): ({cls_norms.min():.3f}, {cls_norms.max():.3f}) "
		f"μ±σ: {cls_norms.mean():.3f} ± {cls_norms.std():.3f} "
		f"Normalized? {cls_is_norm}"
	)
	diagnostics["class_norms"] = {
		"min": float(cls_norms.min()),
		"max": float(cls_norms.max()),
		"mean": float(cls_norms.mean()),
		"std": float(cls_norms.std()),
		"is_normalized": cls_is_norm,
	}

	# ── 3. Pairwise image-class similarity distribution ───────────
	# Sample N images for efficiency
	n_sample = min(min_number_samples, image_embeds.shape[0])
	sample_idx = torch.randperm(
		image_embeds.shape[0],
		device=image_embeds.device,
	)[:n_sample]

	sample_img = torch.nn.functional.normalize(image_embeds[sample_idx], dim=1)
	sample_cls = torch.nn.functional.normalize(class_text_embeds, dim=1)

	# Raw cosine similarity without temperature
	sample_sims = sample_img @ sample_cls.T   # [n_sample, C]
	print(
		f"\n\tRaw cosine similarity image@class "
		f"({n_sample} sampled images): "
		f"(min, max): ({sample_sims.min():.3f}, {sample_sims.max():.3f}) "
		f"μ±σ: {sample_sims.mean():.3f} ± {sample_sims.std():.3f}"
	)
	diagnostics["raw_image_class_sim"] = {
		"min": float(sample_sims.min()),
		"max": float(sample_sims.max()),
		"mean": float(sample_sims.mean()),
		"std": float(sample_sims.std()),
		"n_sampled_images": n_sample,
	}

	# ── 4. Inter-class similarity — are class embeddings separated? ─
	num_sampled_labels = min(min_number_samples, class_text_embeds.shape[0])
	cls_sample_idx = torch.randperm(
		class_text_embeds.shape[0],
		device=class_text_embeds.device,
	)[:num_sampled_labels]

	cls_sample = sample_cls[cls_sample_idx]
	inter_cls_sims = cls_sample @ cls_sample.T

	off_diag_mask = ~torch.eye(
		num_sampled_labels,
		dtype=torch.bool,
		device=inter_cls_sims.device,
	)
	off_diag = inter_cls_sims[off_diag_mask]

	frac_gt_05 = float((off_diag > 0.5).float().mean())
	frac_gt_09 = float((off_diag > 0.9).float().mean())

	print(
		f"\n\tInter-class cosine similarity "
		f"({num_sampled_labels} sampled / {class_text_embeds.shape[0]} labels) "
		f"(min, max): ({off_diag.min():.3f}, {off_diag.max():.3f}) "
		f"μ±σ: {off_diag.mean():.3f} ± {off_diag.std():.3f}"
	)
	print(f"\t\tFraction [sim > 0.5]: {frac_gt_05:.4f} (high → class embeddings cluster together)")
	print(f"\t\tFraction [sim > 0.9]: {frac_gt_09:.4f} (high → near-duplicate class embeddings)")

	diagnostics["inter_class_sim"] = {
		"min": float(off_diag.min()) if off_diag.numel() > 0 else 0.0,
		"max": float(off_diag.max()) if off_diag.numel() > 0 else 0.0,
		"mean": float(off_diag.mean()) if off_diag.numel() > 0 else 0.0,
		"std": float(off_diag.std()) if off_diag.numel() > 0 else 0.0,
		"frac_gt_05": frac_gt_05,
		"frac_gt_09": frac_gt_09,
		"n_sampled_labels": num_sampled_labels,
	}

	# Top near-duplicate class pairs
	flat_sims = inter_cls_sims.masked_fill(~off_diag_mask, -1.0)
	num_possible_pairs = (num_sampled_labels * (num_sampled_labels - 1)) // 2
	k_pairs = min(top_k_pairs, num_possible_pairs)

	near_duplicate_pairs = []
	if k_pairs > 0:
		top_pairs = torch.triu(flat_sims, diagonal=1).flatten().topk(k_pairs)
		row_idx = top_pairs.indices // num_sampled_labels
		col_idx = top_pairs.indices % num_sampled_labels

		print(f"\n\tTop-{k_pairs} near-duplicate class pairs (sampled {num_sampled_labels} labels):")
		for val, r, c in zip(top_pairs.values.tolist(), row_idx.tolist(), col_idx.tolist()):
			global_r = cls_sample_idx[r].item()
			global_c = cls_sample_idx[c].item()
			name_r = class_names[global_r] if global_r < len(class_names) else f"label_{global_r}"
			name_c = class_names[global_c] if global_c < len(class_names) else f"label_{global_c}"
			print(f"\t\tsim: {val:.6f} label[{global_r:6d}] <-> label[{global_c:6d}] {repr(name_r):45s} <-> {repr(name_c)}")
			near_duplicate_pairs.append({
				"similarity": val,
				"label1_idx": global_r,
				"label2_idx": global_c,
				"label1_name": name_r,
				"label2_name": name_c,
			})
	diagnostics["near_duplicate_pairs"] = near_duplicate_pairs

	# ── 5. Max similarity per image to any class ──────────────────
	max_sims_per_image = sample_sims.max(dim=1).values
	frac_low_sim = float((max_sims_per_image < 0.1).float().mean())
	print(
		f"\n\tSimilarity per image to any label ({n_sample} sampled images) "
		f"(min, max): ({max_sims_per_image.min():.3f}, {max_sims_per_image.max():.3f}) "
		f"μ±σ: {max_sims_per_image.mean():.3f} ± {max_sims_per_image.std():.3f}"
	)
	print(
		f"\t\tImages with max_sim < 0.1: "
		f"{frac_low_sim:.4f} "
		f"(if high: image embeddings far from all labels)"
	)
	diagnostics["max_sim_per_image"] = {
		"min": float(max_sims_per_image.min()),
		"max": float(max_sims_per_image.max()),
		"mean": float(max_sims_per_image.mean()),
		"std": float(max_sims_per_image.std()),
		"frac_low_sim": frac_low_sim,
	}

	# Clean up diagnostic tensors
	del sample_img, sample_cls, sample_sims, cls_sample
	del inter_cls_sims, off_diag, max_sims_per_image
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	gc.collect()

	return diagnostics

@torch.no_grad()
def get_validation_metrics(
	model: torch.nn.Module,
	validation_loader: torch.utils.data.DataLoader,
	device: str,
	topK_values: List[int],
	cache_dir: str,
	temperature: float,
	finetune_strategy: str = None,
	chunk_size: int = 1024,
	force_recompute: bool = False,
	embeddings_cache: tuple = None,
	lora_params: Optional[Dict] = None,
	is_training: bool = False,
	model_hash: Optional[str] = None,
	save_embedding_cache: bool = False,
	min_number_samples: int = int(2e4),
	class_embeds_override: Optional[torch.Tensor] = None,
	use_probe_logits: bool = False,
	use_tip_logits: bool = False,
	active_mask: Optional[torch.Tensor] = None,
	verbose: bool = True,
) -> Dict:

	if verbose:
		print(f"\n[VALIDATION METRICS] is_training: {is_training}")

	model.eval()
	torch.cuda.empty_cache()
	start_time = time.time()
	
	if finetune_strategy is None:
		finetune_strategy = "zero_shot"
	
	model_class_name = model.__class__.__name__
	model_arch_name = getattr(model, 'name', 'unknown_arch')
	dataset_name = getattr(validation_loader, 'name', 'unknown_dataset')
	num_workers = getattr(validation_loader, 'num_workers', 'unknown_num_workers')
	
	try:
		class_names = validation_loader.dataset.dataset.classes
	except AttributeError:
		class_names = validation_loader.dataset.unique_labels
	
	n_classes = len(class_names)
	num_samples = len(validation_loader.dataset)

	n_collide = len(class_names) - len({n.lower() for n in class_names})

	if verbose:
		print(f"  ├─ {dataset_name}")
		print(f"  ├─ {model_class_name} {model_arch_name}")
		print(f"  ├─ {finetune_strategy}")
		print(f"  ├─ {num_samples} samples x {n_classes} labels")
		print(f"  ├─ bs: {validation_loader.batch_size}")
		print(f"  ├─ chunk_size: {chunk_size}")
		print(f"  ├─ temperature: {temperature}")
		print(f"  └─ nw: {num_workers}")
		if n_collide:
			print(f"[WARNING] {n_collide} class names collide after lowercasing -> identical text embeddings / ranking ties")


	if not is_training and model_hash is None:
		model_hash = get_model_hash(model)

	cache_file = None
	if not is_training and save_embedding_cache:
		cache_file = os.path.join(
			cache_dir,
			f"{dataset_name}_"
			f"{finetune_strategy}_"
			f"{model_arch_name.replace('/', '_')}_"
			f"bs_{validation_loader.batch_size}_"
			f"nw_{num_workers}_"
			f"val_emb.pt"
		)
		if model_hash:
			cache_file = cache_file.replace(".pt", f"_{model_hash}.pt")
	
	# Step 2: Load or compute embeddings
	cache_loaded = False
	
	# Try to use provided cache first (callers only pass embeddings_cache when visual encoder is frozen)
	if embeddings_cache is not None:
		all_image_embeds, _ = embeddings_cache
		all_labels = _prepare_labels_tensor(validation_loader, num_samples, n_classes, device)
		cache_loaded = True
		if verbose:
			print(f"Embeddings cache loaded from provided embeddings_cache: {type(embeddings_cache)}")	
	elif cache_file and os.path.exists(cache_file) and not force_recompute:
		if verbose:
			print(f"Loading cached embeddings from {cache_file}")
		try:
			cached = torch.load(cache_file, map_location='cpu')
			all_image_embeds = cached['image_embeds']
			cached_labels = cached['labels']
			
			# Validate cache compatibility
			expected_labels = _prepare_labels_tensor(validation_loader, num_samples, n_classes, device)
			
			if _validate_cache_compatibility(cached_labels, expected_labels):
				all_labels = cached_labels.to(device)
				cache_loaded = True
				if verbose:
					print("Cache validation successful")
			else:
				if verbose:
					print("Cache incompatible, recomputing...")
				cache_loaded = False			
		except Exception as e:
			if verbose:
				print(f"Cache loading failed: {e}. Recomputing...")
			cache_loaded = False
	
	if not cache_loaded:
		all_image_embeds, all_labels = get_embeddings(
			model=model, 
			validation_loader=validation_loader,
			device=device,
			cache_file=cache_file,
			verbose=verbose,
		)

	# Step 3 & Step 4: Compute class embeddings and similarity/logit matrices
	device_image_embeds = all_image_embeds.to(device, non_blocking=True)
	device_labels = all_labels.to(device, non_blocking=True)
	device_active_mask = active_mask.to(device=device, dtype=torch.bool) if active_mask is not None else None

	if use_probe_logits:
		if not hasattr(model, "probe"):
			raise AttributeError(
				f"use_probe_logits=True requires model to have a '.probe' head, got {type(model)}."
			)

		# Use the post-checkpoint-reload probe weights & biases directly:
		# logits = model.probe(image_embeds) / temperature = (x @ W.T + b) / temperature
		i2t_similarity = chunked_probe_logit_computation(
			image_embeds=device_image_embeds,
			probe_head=model.probe,
			temperature=temperature,
			chunk_size=chunk_size,
		)
		# Closed-set T2I score matrix is the exact transpose of probe logits [C, N]
		t2i_similarity = i2t_similarity.T.contiguous()

		# Keep raw probe weight matrix solely for embedding-geometry diagnostics
		device_class_text_embeds = model.weight.detach().to(device, non_blocking=True).float()

		if verbose:
			w_raw = model.weight.detach().float()
			b_raw = model.bias.detach().float()
			w_norms = w_raw.norm(dim=1)
			print(f"\n[PROBE EVAL — EXACT TRAINED LOGITS]")
			print(f"  ├─ Scoring fn       : (x @ W.T + b) / temperature (temperature={temperature})")
			print(f"  ├─ Probe head       : {model.probe}")
			print(f"  ├─ W shape / norms  : {tuple(w_raw.shape)} (min, max): ({w_norms.min().item():.4f}, {w_norms.max().item():.4f}) μ±σ: {w_norms.mean().item():.4f} ± {w_norms.std().item():.4f}")
			print(f"  ├─ b shape / values : {tuple(b_raw.shape)} (min, max): ({b_raw.min().item():.4f}, {b_raw.max().item():.4f}) μ±σ: {b_raw.mean().item():.4f} ± {b_raw.std().item():.4f}")
			if device_active_mask is not None:
				b_act = b_raw[device_active_mask]
				b_inact = b_raw[~device_active_mask]
				sim_act = i2t_similarity[:, device_active_mask]
				sim_inact = i2t_similarity[:, ~device_active_mask]
				print(
					f"  ├─ b | ACTIVE   (n={b_act.numel():5d}): "
					f"(min, max): ({b_act.min().item():.4f}, {b_act.max().item():.4f}) "
					f"μ±σ: {b_act.mean().item():.4f} ± {b_act.std().item():.4f}"
				)
				if b_inact.numel() > 0:
					print(
						f"  ├─ b | INACTIVE (n={b_inact.numel():5d}): "
						f"(min, max): ({b_inact.min().item():.4f}, {b_inact.max().item():.4f}) "
						f"μ±σ: {b_inact.mean().item():.4f} ± {b_inact.std().item():.4f}"
					)
				print(
					f"  ├─ Logits | ACTIVE  : "
					f"(min, max): ({sim_act.min().item():.3f}, {sim_act.max().item():.3f}) "
					f"μ±σ: {sim_act.mean().item():.3f} ± {sim_act.std().item():.3f} "
					f"(median: {sim_act.median().item():.3f}) | frac(>0): {(sim_act > 0).float().mean().item():.5f}"
				)
				if sim_inact.numel() > 0:
					print(
						f"  └─ Logits | INACTIVE: "
						f"(min, max): ({sim_inact.min().item():.3f}, {sim_inact.max().item():.3f}) "
						f"μ±σ: {sim_inact.mean().item():.3f} ± {sim_inact.std().item():.3f} "
						f"| frac(>0): {(sim_inact > 0).float().mean().item():.5f}"
					)
			else:
				print(
					f"  └─ Logits (all)     : "
					f"(min, max): ({i2t_similarity.min().item():.3f}, {i2t_similarity.max().item():.3f}) "
					f"μ±σ: {i2t_similarity.mean().item():.3f} ± {i2t_similarity.std().item():.3f} "
					f"| frac(>0): {(i2t_similarity > 0).float().mean().item():.5f}"
				)
	elif use_tip_logits:
		if not hasattr(model, "tip_adapter"):
			raise AttributeError(
				f"use_tip_logits=True requires model to have a '.tip_adapter' head, got {type(model)}."
			)

		i2t_similarity = chunked_tip_adapter_logit_computation(
			image_embeds=device_image_embeds,
			tip_adapter_head=model.tip_adapter,
			temperature=temperature,
			chunk_size=chunk_size,
		)
		t2i_similarity = i2t_similarity.T.contiguous()
		device_class_text_embeds = model.tip_adapter.text_features.detach().to(device, non_blocking=True).float()

		if verbose:
			print(f"\n[TIP-ADAPTER EVAL — EXACT LOGIT-SPACE SCORING]")
			print(f"  ├─ Scoring fn  : (f_norm @ W_c.T + alpha * exp(-beta*(1 - f_norm @ K_norm.T)) @ L_val)/temp + b")
			print(f"  ├─ Cache keys  : {tuple(model.tip_adapter.cache_keys.shape)} (trainable={model.tip_adapter.trainable_keys})")
			print(f"  ├─ Cache vals  : {tuple(model.tip_adapter.cache_values.shape)}")
			print(
				f"  ├─ alpha, beta : alpha={model.tip_adapter.alpha.item():.4f}, "
				f"beta={model.tip_adapter.beta.item():.4f}, "
				f"logit_bias={model.tip_adapter.logit_bias.item():.4f}, temp={temperature}"
			)
			print(
				f"  └─ Logits      : (min, max)=({i2t_similarity.min().item():.3f}, {i2t_similarity.max().item():.3f}) "
				f"μ±σ={i2t_similarity.mean().item():.3f}±{i2t_similarity.std().item():.3f}"
			)
	else:
		eval_amp_dtype = torch.float32
		if torch.cuda.is_available() and torch.device(device).type == "cuda":
			cuda_cap = torch.cuda.get_device_capability()
			eval_amp_dtype = torch.bfloat16 if (cuda_cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16

		if class_embeds_override is not None:
			# Legacy override path (L2-normalized custom class embeddings)
			class_text_embeds = torch.nn.functional.normalize(class_embeds_override.float(), dim=-1).to(device)
			if verbose:
				print(f"class_text_embeds [override]: {class_text_embeds.shape} {class_text_embeds.dtype} {class_text_embeds.device}")
		else:
			# Standard path: encode class names with text encoder (including text adapter if active)
			text_batch_size = validation_loader.batch_size
			if verbose:
				print(f"Pre-encoding {n_classes} labels (batch_size={text_batch_size})")

			class_text_embeds = []
			model.eval()
			with torch.no_grad():
				with torch.amp.autocast(
					device_type=torch.device(device).type,
					enabled=torch.cuda.is_available() and torch.device(device).type == "cuda",
					dtype=eval_amp_dtype,
				):
					for i in tqdm(range(0, n_classes, text_batch_size), desc="Encoding batched labels"):
						end_idx = min(i + text_batch_size, n_classes)
						batch_class_names = class_names[i:end_idx]
						batch_class_texts = clip.tokenize(batch_class_names).to(device)
						batch_embeds = model.encode_text(batch_class_texts)
						batch_embeds = torch.nn.functional.normalize(batch_embeds.float(), dim=-1)
						class_text_embeds.append(batch_embeds.cpu())

						del batch_class_texts, batch_embeds
						torch.cuda.empty_cache()

			class_text_embeds = torch.cat(class_text_embeds, dim=0).to(device)

			if verbose:
				print(f"class_text_embeds: {type(class_text_embeds)} {class_text_embeds.shape} {class_text_embeds.dtype} {class_text_embeds.device}")

		device_class_text_embeds = class_text_embeds.to(device, non_blocking=True).float()
		device_image_embeds = device_image_embeds.float()

		i2t_similarity = chunked_similarity_computation(
			device_image_embeds, 
			device_class_text_embeds, 
			chunk_size=chunk_size,
			temperature=temperature
		)

		t2i_similarity = chunked_similarity_computation(
			device_class_text_embeds, 
			device_image_embeds, 
			chunk_size=chunk_size,
			temperature=temperature
		)

	# Step 4.5: Embedding Geometry Diagnostics
	diagnose_embedding_geometry(
		image_embeds=device_image_embeds,
		class_text_embeds=device_class_text_embeds,
		class_names=class_names,
		i2t_similarity=i2t_similarity,
		t2i_similarity=t2i_similarity,
		min_number_samples=min_number_samples,
		verbose=verbose,
	)

	# Step 5: Compute full-set metrics
	full_metrics = compute_full_set_metrics_from_cache(
		i2t_similarity=i2t_similarity,
		t2i_similarity=t2i_similarity,
		labels=device_labels,
		n_classes=n_classes,
		topK_values=topK_values,
		device=device,
		device_image_embeds=device_image_embeds,
		device_class_text_embeds=device_class_text_embeds,
		temperature=temperature,
		use_precomputed_logits=(use_probe_logits or use_tip_logits),
		active_mask=device_active_mask if use_probe_logits else None,
		verbose=verbose,
	)
	
	# Step 6: Compute retrieval metrics
	cache_key_base = (
		f"{finetune_strategy}_"
		f"{model_arch_name.replace('/', '_')}"
	)
	if use_probe_logits:
		cache_key_base += "_probe_logits"
	if use_tip_logits:
		cache_key_base += "_tip_logits"
	if model_hash:
		cache_key_base += f"_{model_hash}"

	val_sig = hashlib.md5(
		(str(class_names) + str(tuple(topK_values))).encode() + device_labels.cpu().numpy().tobytes()
	).hexdigest()[:10]
	cache_key_base += f"_val_{val_sig}"

	if lora_params:
		lora_rank = lora_params.get("lora_rank")
		lora_alpha = lora_params.get("lora_alpha")
		lora_dropout = lora_params.get("lora_dropout")

		# LoRA+ has additional parameters
		lora_plus_lambda = lora_params.get("lora_plus_lambda", None)

		cache_key_base += f"_lora_r_{lora_rank}_a_{lora_alpha}_d_{lora_dropout}"
		if lora_plus_lambda is not None:
			cache_key_base += f"_lmbd_{lora_plus_lambda}"
	
	# Prepare class counts for single-label datasets
	class_counts = None
	if len(device_labels.shape) == 1:  # Single-label
		if verbose:
			print(f"Single-label dataset detected. class counts with bincount...")
		class_counts = torch.bincount(device_labels.long(), minlength=n_classes)

	img2txt_metrics = compute_retrieval_metrics_from_similarity(
		similarity_matrix=i2t_similarity,
		query_labels=device_labels,
		candidate_labels=torch.arange(n_classes, device=device),
		topK_values=topK_values,
		mode="Image-to-Text",
		cache_dir=cache_dir,
		cache_key=f"{cache_key_base}_i2t",
		is_training=is_training,
		chunk_size=chunk_size,
		verbose=False, # debugging retrieval metrics
	)

	txt2img_metrics = compute_retrieval_metrics_from_similarity(
		similarity_matrix=t2i_similarity,
		query_labels=torch.arange(n_classes, device=device),
		candidate_labels=device_labels,
		topK_values=topK_values,
		mode="Text-to-Image",
		class_counts=class_counts,
		cache_dir=cache_dir,
		cache_key=f"{cache_key_base}_t2i",
		is_training=is_training,
		chunk_size=chunk_size,
		verbose=False, # debugging retrieval metrics
	)

	if verbose:
		# print(f"{type(model)} I2T: {type(img2txt_metrics)} T2I: {type(txt2img_metrics)}")
		print(f"\n[Validation ELAPSED TIME] {time.time() - start_time:.1f} sec")

	results = {
		"full_metrics": full_metrics,
		"img2txt_metrics": img2txt_metrics,
		"txt2img_metrics": txt2img_metrics,
		"i2t_similarity": i2t_similarity,
		"t2i_similarity": t2i_similarity,
		"device_labels": device_labels,
	}

	return results

def compute_full_set_metrics_from_cache(
		i2t_similarity: torch.Tensor,
		t2i_similarity: torch.Tensor,
		labels: torch.Tensor,
		n_classes: int,
		topK_values: List[int],
		device: str,
		device_image_embeds: torch.Tensor,
		device_class_text_embeds: torch.Tensor,
		temperature: float,
		use_precomputed_logits: bool = False,
		active_mask: Optional[torch.Tensor] = None,
		verbose: bool = False,
) -> Dict:
		"""
		Compute comprehensive full-set metrics with proper multi-label support and memory optimization.
		"""
		num_samples = i2t_similarity.shape[0]
		
		# Determine if multi-label
		is_multi_label = len(labels.shape) == 2 and labels.shape[1] == n_classes
		
		# Validate shapes
		if is_multi_label:
				assert labels.shape == (num_samples, n_classes), \
						f"Multi-label shape mismatch: {labels.shape} vs expected ({num_samples}, {n_classes})"
		else:
				assert labels.shape == (num_samples,), \
						f"Single-label shape mismatch: {labels.shape} vs expected ({num_samples},)"
				# Ensure proper integer type for indexing
				labels = labels.long()
		
		valid_k_values = [k for k in topK_values if k <= n_classes]
		
		# Compute Image-to-Text metrics
		if is_multi_label:
				img2txt_acc, img2txt_topk_acc = _compute_multilabel_i2t_accuracy(
						i2t_similarity, labels, valid_k_values, n_classes
				)
		else:
				img2txt_acc, img2txt_topk_acc = _compute_singlelabel_i2t_accuracy(
						i2t_similarity, labels, valid_k_values
				)
		
		# Compute Text-to-Image metrics  
		txt2img_topk_acc = _compute_t2i_accuracy(
				t2i_similarity, labels, topK_values, is_multi_label, num_samples, n_classes
		)
		txt2img_acc = txt2img_topk_acc.get(1, 0.0)
		
		# Compute MRR
		if is_multi_label:
				img2txt_mrr = compute_multilabel_mrr(
						i2t_similarity, labels, torch.arange(n_classes, device=device), "Image-to-Text"
				)
		else:
				img2txt_mrr = _compute_singlelabel_mrr(i2t_similarity, labels)
		
		# Alignment score
		if is_multi_label:
			alignment_score = get_multilabel_alignment_score(
				image_embeds=device_image_embeds,
				all_class_embeds=device_class_text_embeds,
				labels=labels,
				temperature=temperature,
				topk=5,
				logits_override=i2t_similarity if use_precomputed_logits else None,
				active_mask=active_mask,
				verbose=verbose,
			)
			cos_sim = None  # no longer computed for multi-label
		else:
				alignment_score = None
				cos_sim = get_matched_cosine_similarity(
						image_embeds=device_image_embeds,
						text_embeds=device_class_text_embeds,
						labels=labels,
						is_multi_label=False,
						verbose=verbose,
				)

		# Additional multi-label metrics
		hamming_loss = None
		partial_acc = None 
		f1_score_val = None
		
		if is_multi_label:
			# Get optimal threshold for predictions
			i2t_probs = torch.sigmoid(i2t_similarity)
			threshold = 0.5
			
			# Make predictions
			i2t_preds = (i2t_probs > threshold).float()

			# Restrict classification metrics to active classes when provided (e.g. Linear Probe)
			if active_mask is not None:
				eval_mask = active_mask.to(device=i2t_preds.device, dtype=torch.bool)
				eval_preds = i2t_preds[:, eval_mask]
				eval_labels = labels[:, eval_mask]
				if verbose:
					inact_fp = i2t_preds[:, ~eval_mask].sum().item() if (~eval_mask).any() else 0.0
					inact_total = i2t_preds[:, ~eval_mask].numel() if (~eval_mask).any() else 0
					print(
						f"\n[FULL-SET CLASSIFICATION METRICS — ACTIVE MASKED] "
						f"active={int(eval_mask.sum().item())}/{n_classes} | "
						f"inactive FP(>0.5)={int(inact_fp)}/{inact_total}"
					)
			else:
				eval_preds = i2t_preds
				eval_labels = labels
			
			# Compute additional metrics
			hamming_loss = (eval_preds != eval_labels).float().mean().item()
			partial_acc = (eval_preds == eval_labels).float().mean().item()
			
			try:
				f1_score_val = f1_score(
					eval_labels.cpu().numpy(), 
					eval_preds.cpu().numpy(), 
					average='weighted',
					zero_division=0
				)
			except Exception as e:
				print(f"Error computing F1 score: {e}")
				f1_score_val = None
			if verbose and active_mask is not None:
				print(
					f"  ├─ Hamming Loss (active): {hamming_loss:.6f}\n"
					f"  ├─ Partial Acc  (active): {partial_acc:.6f}\n"
					f"  └─ Weighted F1  (active): {f1_score_val if f1_score_val is not None else 'N/A'}"
				)
		
		return {
				"img2txt_acc": float(img2txt_acc),
				"txt2img_acc": float(txt2img_acc), 
				"img2txt_topk_acc": {str(k): float(v) for k, v in img2txt_topk_acc.items()},
				"txt2img_topk_acc": {str(k): float(v) for k, v in txt2img_topk_acc.items()},
				"mean_reciprocal_rank": float(img2txt_mrr),
				"cosine_similarity": float(cos_sim) if cos_sim is not None else None,
				"alignment_score": float(alignment_score) if alignment_score is not None else None,
				"hamming_loss": float(hamming_loss) if hamming_loss is not None else None,
				"partial_acc": float(partial_acc) if partial_acc is not None else None,
				"f1_score": float(f1_score_val) if f1_score_val is not None else None,
		}

def _prepare_labels_tensor(
	validation_loader: torch.utils.data.DataLoader,
	num_samples: int,
	n_classes: int,
	device: str,
) -> torch.Tensor:
	"""
	Prepare labels tensor for validation metrics computation.
	Handles both single-label and multi-label datasets.

	Multi-label sources, chosen ONCE for the whole dataset, in this order:
		1. data_frame['label_vector']          — precomputed vectors (fastest)
		2. dataset.labels + dataset.label_dict  — parse label lists (cheap)
		3. dataset[i]                           — __getitem__ (slow: decodes every image)
	Any sample that fails extraction raises at the end; rows are never
	silently left as zeros.
	"""
	dataset = validation_loader.dataset

	is_multi_label = (
		(hasattr(dataset, 'label_dict') and dataset.label_dict is not None)
		or 'MultiLabel' in dataset.__class__.__name__
	) and not hasattr(dataset, 'labels_int')

	# ── Single-label: integer class indices [num_samples] ────────────────────
	if not is_multi_label:
		if not hasattr(dataset, 'labels_int'):
			raise AttributeError(
				f"Single-label dataset {type(dataset)} missing 'labels_int' attribute. "
				"This attribute should contain integer class indices."
			)
		sample_label = dataset.labels_int[0]
		if not isinstance(sample_label, (int, np.integer)):
			raise ValueError(f"Unexpected label type in single-label dataset: {type(sample_label)}")
		all_labels = torch.as_tensor(
			[int(dataset.labels_int[i]) for i in range(num_samples)],
			dtype=torch.long,
		)
		return all_labels.to(device)

	# ── Multi-label: choose the label source once ────────────────────────────
	if hasattr(dataset, 'data_frame') and 'label_vector' in dataset.data_frame.columns:
		source = "label_vector"
		label_vectors = dataset.data_frame['label_vector'].tolist()
	elif hasattr(dataset, 'labels') and getattr(dataset, 'label_dict', None) is not None:
		source = "label_strings"
	else:
		source = "getitem"

	all_labels = torch.zeros(num_samples, n_classes, dtype=torch.float32)
	failures = []     # (sample index, error message)
	n_unknown = 0     # label strings not present in label_dict

	for i in range(num_samples):
		try:
			if source == "label_vector":
				vec = torch.as_tensor(label_vectors[i], dtype=torch.float32).flatten()

			elif source == "label_strings":
				raw = dataset.labels[i]
				labels = ast.literal_eval(raw) if isinstance(raw, str) else list(raw)
				vec = torch.zeros(n_classes, dtype=torch.float32)
				for label in labels:
					idx = dataset.label_dict.get(label)
					if idx is None:
						n_unknown += 1
					else:
						vec[idx] = 1.0

			else:  # getitem
				_, _, vec = dataset[i]
				vec = torch.as_tensor(vec, dtype=torch.float32).flatten()

			if vec.shape != (n_classes,):
				raise ValueError(f"label vector has shape {tuple(vec.shape)}, expected ({n_classes},)")

			all_labels[i] = vec

		except Exception as e:
			failures.append((i, f"{type(e).__name__}: {e}"))

	if failures:
		preview = "; ".join(f"[{i}] {msg}" for i, msg in failures[:5])
		raise RuntimeError(
			f"Label extraction failed for {len(failures)}/{num_samples} samples "
			f"(source={source}). First failures: {preview}"
		)

	if n_unknown:
		print(f"[WARNING] {n_unknown} label occurrences not found in label_dict (source={source}); they were ignored.")

	n_empty = int((all_labels.sum(dim=1) == 0).sum())
	if n_empty:
		print(f"[WARNING] {n_empty}/{num_samples} samples have no positive labels.")

	return all_labels.to(device)

def _validate_cache_compatibility(
	cached_labels: torch.Tensor,
	expected_labels: torch.Tensor,
) -> bool:
	return (
		cached_labels.shape == expected_labels.shape
		and cached_labels.dtype == expected_labels.dtype
		and torch.equal(cached_labels.cpu(), expected_labels.cpu())
	)

def get_embeddings(
	model: torch.nn.Module,
	validation_loader: torch.utils.data.DataLoader,
	device: torch.device,
	cache_file: Optional[str] = None,
	max_batches=None,
	verbose: bool=False,
):
	if verbose:
		print("[EMBEDDINGS] from scratch")

	t0 = time.time()
	all_image_embeds, all_labels = list(), list()
	model = model.to(device)
	model.eval()

	batch_count = 0
	with torch.no_grad():
		for images, _, labels_indices in validation_loader:
			if max_batches and batch_count >= max_batches:
				if verbose:
					print(f"Stopping at batch {batch_count} due to max_batches limit")
				break

			if batch_count % 50 == 0:
				high_mem = monitor_memory_usage(operation_name=f"Batch {batch_count}")
				if high_mem:
					torch.cuda.empty_cache()

			images = images.to(device, non_blocking=True)
			eval_amp_dtype = torch.float32
			if torch.cuda.is_available() and torch.device(device).type == "cuda":
				cuda_cap = torch.cuda.get_device_capability()
				eval_amp_dtype = torch.bfloat16 if (cuda_cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16

			with torch.amp.autocast(
				device_type=torch.device(device).type, 
				dtype=eval_amp_dtype,
				enabled=torch.cuda.is_available() and torch.device(device).type == "cuda",
			):
				image_embeds = model.encode_image(images)
				image_embeds = torch.nn.functional.normalize(image_embeds.float(), dim=-1)

			# offload to CPU
			image_embeds = image_embeds.cpu()

			all_image_embeds.append(image_embeds)
			all_labels.append(labels_indices.cpu())

			# Explicit cleanup
			del images, image_embeds, labels_indices
			if batch_count % 100 == 0:
				torch.cuda.empty_cache()

			batch_count += 1

	if not all_image_embeds:
		raise RuntimeError("No image embeddings computed — possible failure in all batches.")

	all_image_embeds = torch.cat(all_image_embeds, dim=0)
	all_labels = torch.cat(all_labels, dim=0)

	if verbose:
		print(f"Elapsed: {time.time() - t0:.1f} s")

	# ========== DISK SPACE CHECK & SAVE CACHE ==========
	if cache_file:
		cache_dir = os.path.dirname(os.path.abspath(cache_file))
		should_save = True

		try:
			# 1. Calculate exact tensor footprint in bytes
			tensor_bytes = (
				(all_image_embeds.numel() * all_image_embeds.element_size()) +
				(all_labels.numel() * all_labels.element_size())
			)

			# 2. Add 25% safety margin + 300MB buffer for temp file during save
			estimated_bytes = int(tensor_bytes * 1.25 + 300 * 1024**2)
			estimated_gb = estimated_bytes / (1024 ** 3)

			# 3. Check free space on the target directory
			free_bytes = shutil.disk_usage(cache_dir).free

			# 4. Account for existing file that will be overwritten
			if os.path.exists(cache_file):
				existing_size = os.path.getsize(cache_file)
				free_bytes += existing_size
				if verbose:
					print(f"[DISK CHECK] Existing cache file will be overwritten: {existing_size / (1024**3):.2f} GB freed")

			free_gb = free_bytes / (1024 ** 3)

			if verbose:
				print(f"[DISK CHECK] Est. cache size: {estimated_gb:.2f} GB | Effective free space: {free_gb:.2f} GB")

			# 5. If free space is below the required threshold, SKIP saving
			if free_bytes < estimated_bytes:
				if verbose:
					print(f"[DISK CHECK] ⚠️ Skipping cache save: Insufficient disk space "
						  f"(Need ~{estimated_gb:.2f} GB, have {free_gb:.2f} GB free at {cache_dir}).")
				should_save = False

		except OSError as e:
			# If OS-level check fails, warn but attempt to save anyway
			if verbose:
				print(f"[DISK CHECK] Warning: Could not verify disk space ({e}). Proceeding with save attempt...")

		# ========== SAVE CACHE ==========
		if should_save:
			try:
				torch.save({'image_embeds': all_image_embeds, 'labels': all_labels}, cache_file)
				if verbose:
					print(f"[SAVED] {cache_file}")
			except Exception as e:
				if verbose:
					print(f"<!> ERROR Cache saving failed mid-write: {e}. Continuing without cache.")
		else:
			if verbose:
				print(f"[SKIP] Cache file intentionally NOT saved to disk: {cache_file}")

	return all_image_embeds, all_labels

def _compute_multilabel_i2t_accuracy(i2t_similarity, labels, valid_k_values, n_classes):
		"""Compute image-to-text accuracy for multi-label datasets."""
		# Use optimal thresholding
		i2t_probs = torch.sigmoid(i2t_similarity)
		threshold = 0.5
		i2t_preds = (i2t_probs > threshold).float()
		
		# Exact match accuracy (all labels must match)
		img2txt_acc = (i2t_preds == labels).all(dim=1).float().mean().item()
		
		# Top-K accuracy
		img2txt_topk_acc = {}
		for k in valid_k_values:
				# For each sample, check if top-k predictions include all true labels
				topk_indices = i2t_similarity.topk(k, dim=1)[1]
				topk_preds = torch.zeros_like(i2t_probs).scatter_(1, topk_indices, 1.0)
				
				# Check if all true labels are in top-k (subset relation)
				correct = (labels <= topk_preds).all(dim=1).float().mean().item()
				img2txt_topk_acc[k] = correct
		
		return img2txt_acc, img2txt_topk_acc

def _compute_singlelabel_i2t_accuracy(i2t_similarity, labels, valid_k_values):
		"""Compute image-to-text accuracy for single-label datasets."""
		img2txt_preds = torch.argmax(i2t_similarity, dim=1)
		img2txt_acc = (img2txt_preds == labels).float().mean().item()
		
		img2txt_topk_acc = {}
		for k in valid_k_values:
				topk_indices = i2t_similarity.topk(k, dim=1)[1]
				correct = (topk_indices == labels.unsqueeze(1)).any(dim=1).float().mean().item()
				img2txt_topk_acc[k] = correct
		
		return img2txt_acc, img2txt_topk_acc

def _compute_t2i_accuracy(t2i_similarity, labels, topK_values, is_multi_label, num_samples, n_classes):
	"""Compute text-to-image accuracy."""
	txt2img_topk_acc = {}
	n_eval = int((labels.sum(dim=0) > 0).sum()) if is_multi_label else int((torch.bincount(labels.long(), minlength=n_classes) > 0).sum())
	for k in topK_values:
		effective_k = min(k, num_samples)
		topk_indices = t2i_similarity.topk(effective_k, dim=1)[1]
		
		class_correct = 0
		for class_idx in range(n_classes):
				retrieved_samples = topk_indices[class_idx]
				
				if is_multi_label:
						retrieved_labels = labels[retrieved_samples]
						if retrieved_labels[:, class_idx].any():
								class_correct += 1
				else:
						retrieved_labels = labels[retrieved_samples]
						if class_idx in retrieved_labels:
								class_correct += 1
		
		txt2img_topk_acc[k] = class_correct / max(n_eval, 1)
	
	return txt2img_topk_acc

def get_matched_cosine_similarity(
	image_embeds,
	text_embeds,
	labels,
	is_multi_label,
	verbose=False,
):
	if verbose:
		print(f"\n[CosSim DEBUG] Input shapes and health")
		print(f"  image_embeds  : {image_embeds.shape} dtype={image_embeds.dtype} device={image_embeds.device}")
		print(f"  text_embeds   : {text_embeds.shape} dtype={text_embeds.dtype} device={text_embeds.device}")
		print(f"  labels        : {labels.shape} dtype={labels.dtype}")
		print(f"  image_embeds  — nan={torch.isnan(image_embeds).any().item()} inf={torch.isinf(image_embeds).any().item()}")
		print(f"  text_embeds   — nan={torch.isnan(text_embeds).any().item()} inf={torch.isinf(text_embeds).any().item()}")

		# Check normalisation — CLIP embeddings should be unit norm
		img_norms = image_embeds.norm(dim=1)
		txt_norms = text_embeds.norm(dim=1)
		print(f"\n  image_embeds norms — min={img_norms.min():.6f} max={img_norms.max():.6f} mean={img_norms.mean():.6f}")
		print(f"  text_embeds  norms — min={txt_norms.min():.6f} max={txt_norms.max():.6f} mean={txt_norms.mean():.6f}")
		print(f"  Are image_embeds normalised (norm≈1)? {torch.allclose(img_norms, torch.ones_like(img_norms), atol=1e-3)}")
		print(f"  Are text_embeds  normalised (norm≈1)? {torch.allclose(txt_norms, torch.ones_like(txt_norms), atol=1e-3)}")

		# Check value ranges
		print(f"\n  image_embeds values — min={image_embeds.min():.6f} max={image_embeds.max():.6f} mean={image_embeds.mean():.6f}")
		print(f"  text_embeds  values — min={text_embeds.min():.6f} max={text_embeds.max():.6f} mean={text_embeds.mean():.6f}")

		# Label statistics
		if is_multi_label:
			pos_per_sample = labels.sum(dim=1)
			print(f"\n  Labels — positives per sample: min={pos_per_sample.min().item():.0f} max={pos_per_sample.max().item():.0f} mean={pos_per_sample.mean().item():.2f}")
			print(f"Samples with zero positive labels: {(pos_per_sample == 0).sum().item()}")

	if is_multi_label:
		matched_text_embeds = torch.zeros_like(image_embeds)
		positive_counts = []
		for i in range(len(labels)):
			positive_indices = torch.where(labels[i] == 1)[0]
			if positive_indices.numel() > 0:
				matched_text_embeds[i] = text_embeds[positive_indices].mean(dim=0)
				positive_counts.append(positive_indices.numel())
			else:
				matched_text_embeds[i] = text_embeds.mean(dim=0)
				positive_counts.append(0)
	else:
		matched_text_embeds = text_embeds[labels]
		positive_counts = [1] * len(labels)

	if verbose:
			matched_norms = matched_text_embeds.norm(dim=1)
			print(f"\n  matched_text_embeds — shape={matched_text_embeds.shape}")
			print(f"  matched_text_embeds — nan={torch.isnan(matched_text_embeds).any().item()} inf={torch.isinf(matched_text_embeds).any().item()}")
			print(f"  matched_text_embeds norms — min={matched_norms.min():.6f} max={matched_norms.max():.6f} mean={matched_norms.mean():.6f}")
			print(f"  NOTE: averaged embeddings are NOT unit norm even if inputs are")
			print(f"  Positive label counts — min={min(positive_counts)} max={max(positive_counts)} mean={sum(positive_counts)/len(positive_counts):.2f}")
			
			# Raw dot products before normalisation — key diagnostic
			# If dot products are negative, the embeddings are fundamentally misaligned
			dot_products = (image_embeds * matched_text_embeds).sum(dim=1)
			print(f"\n  Raw dot products (before norm division):")
			print(f"    min={dot_products.min():.6f} max={dot_products.max():.6f} mean={dot_products.mean():.6f}")
			print(f"    negative fraction: {(dot_products < 0).float().mean().item():.3f}")
			
			# Per-sample cosine similarity distribution
			img_n = torch.nn.functional.normalize(image_embeds, dim=1)
			txt_n = torch.nn.functional.normalize(matched_text_embeds, dim=1)
			per_sample_cos = (img_n * txt_n).sum(dim=1)
			print(f"\n  Per-sample CosSim (normalised):")
			print(f"    min={per_sample_cos.min():.6f} max={per_sample_cos.max():.6f} mean={per_sample_cos.mean():.6f}")
			print(f"    positive fraction: {(per_sample_cos > 0).float().mean().item():.3f}")
			print(f"    >0.1 fraction    : {(per_sample_cos > 0.1).float().mean().item():.3f}")
			print(f"    <-0.1 fraction   : {(per_sample_cos < -0.1).float().mean().item():.3f}")
			
			# Check if the issue is averaging — compare single-label vs averaged
			# Take first sample with exactly 1 positive label as reference
			single_label_samples = [i for i, c in enumerate(positive_counts) if c == 1]
			multi_label_samples  = [i for i, c in enumerate(positive_counts) if c > 1]
			if single_label_samples:
				sl_cos = per_sample_cos[single_label_samples]
				print(f"\n  Single-positive samples ({len(single_label_samples)} samples):")
				print(f"    CosSim — min={sl_cos.min():.6f} max={sl_cos.max():.6f} mean={sl_cos.mean():.6f}")
			if multi_label_samples:
				ml_cos = per_sample_cos[multi_label_samples]
				print(f"  Multi-positive samples ({len(multi_label_samples)} samples):")
				print(f"    CosSim — min={ml_cos.min():.6f} max={ml_cos.max():.6f} mean={ml_cos.mean():.6f}")
			
			# Check text_embeds passed in — are these class embeddings or something else?
			print(f"\n  text_embeds origin check:")
			print(f"    shape[0]={text_embeds.shape[0]} — expected num_classes=4669")
			print(f"    shape[1]={text_embeds.shape[1]} — expected embed_dim=768")

	# Guard: NaN/Inf check
	if torch.isnan(image_embeds).any() or torch.isnan(matched_text_embeds).any():
		if verbose:
			print(f"\n  [GUARD] NaN detected — returning float('nan')")
		
		return float('nan')

	# Guard: zero-norm mask
	img_norms = image_embeds.norm(dim=1, keepdim=True)
	txt_norms = matched_text_embeds.norm(dim=1, keepdim=True)
	valid_mask = (img_norms.squeeze() > 1e-8) & (txt_norms.squeeze() > 1e-8)
	if valid_mask.sum() == 0:
		if verbose:
			print(f"\n  [GUARD] No valid pairs — returning float('nan')")
		return float('nan')

	# Normalise matched embeddings before cosine similarity
	img_n = torch.nn.functional.normalize(image_embeds[valid_mask], dim=1)
	txt_n = torch.nn.functional.normalize(matched_text_embeds[valid_mask], dim=1)
	cos_sim = torch.nn.functional.cosine_similarity(img_n, txt_n, dim=1)
	result = cos_sim.mean().item()

	if verbose:
		print(f"\n  Final CosSim (valid pairs={valid_mask.sum().item()}/{len(valid_mask)}): {result:.6f}")

	return result

def get_multilabel_alignment_score(
	image_embeds: torch.Tensor,       # [N, D] — L2 normalised
	all_class_embeds: torch.Tensor,   # [C, D] — L2 normalised
	labels: torch.Tensor,             # [N, C] — binary, long
	temperature: float,
	topk: int,
	min_number_samples: int = 5000,
	logits_override: Optional[torch.Tensor] = None,
	active_mask: Optional[torch.Tensor] = None,
	verbose: bool = False,
) -> float:

	if logits_override is not None:
		logits_has_nan = torch.isnan(logits_override).any()
		logits_has_inf = torch.isinf(logits_override).any()
		if logits_has_nan or logits_has_inf:
			if verbose:
				print(f"\n[GUARD] NaN/Inf detected in logits_override:")
				print(f"    logits_override — NaN: {str(logits_has_nan.item()):7} Inf: {str(logits_has_inf.item())}")
			return float('nan')
		logits = logits_override.clone().float()
		score_source = "precomputed probe logits (x @ W.T + b) / temperature"
	else:
		# Guard: NaN/Inf check with detailed diagnostics
		image_has_nan = torch.isnan(image_embeds).any()
		image_has_inf = torch.isinf(image_embeds).any()
		class_has_nan = torch.isnan(all_class_embeds).any()
		class_has_inf = torch.isinf(all_class_embeds).any()
		
		if image_has_nan or class_has_nan or image_has_inf or class_has_inf:
			if verbose:
				print(f"\n[GUARD] NaN/Inf detected in embeddings:")
				print(f"    image_embeds — NaN: {str(image_has_nan.item()):7} Inf: {str(image_has_inf.item())}")
				print(f"    class_embeds — NaN: {str(class_has_nan.item()):7} Inf: {str(class_has_inf.item())}")
				
				if image_has_nan:
					nan_mask = torch.isnan(image_embeds)
					nan_rows = nan_mask.any(dim=1).nonzero(as_tuple=True)[0]
					nan_cols = nan_mask.any(dim=0).nonzero(as_tuple=True)[0]
					print(f"    image_embeds NaN locations:")
					print(f"      Affected samples    (rows): {nan_rows.tolist()[:10]} {'...' if len(nan_rows) > 10 else ''} (total: {len(nan_rows)})")
					print(f"      Affected dimensions (cols): {nan_cols.tolist()[:10]} {'...' if len(nan_cols) > 10 else ''} (total: {len(nan_cols)})")
				
				if class_has_nan:
					nan_mask = torch.isnan(all_class_embeds)
					nan_rows = nan_mask.any(dim=1).nonzero(as_tuple=True)[0]
					nan_cols = nan_mask.any(dim=0).nonzero(as_tuple=True)[0]
					print(f"    class_embeds NaN locations:")
					print(f"      Affected labels     (rows): {nan_rows.tolist()[:10]} {'...' if len(nan_rows) > 10 else ''} (total: {len(nan_rows)})")
					print(f"      Affected dimensions (cols): {nan_cols.tolist()[:10]} {'...' if len(nan_cols) > 10 else ''} (total: {len(nan_cols)})")
				
				if image_has_inf:
					inf_mask = torch.isinf(image_embeds)
					inf_count = inf_mask.sum().item()
					print(f"    image_embeds Inf count: {inf_count}")
				
				if class_has_inf:
					inf_mask = torch.isinf(all_class_embeds)
					inf_count = inf_mask.sum().item()
					print(f"    class_embeds Inf count: {inf_count}")
			
			return float('nan')
		
		# [N, C] cosine similarity
		# Positive temperature scaling does not change Top-K rankings.
		# It is retained only for consistency with the evaluation protocol.
		image_embeds_n = torch.nn.functional.normalize(image_embeds, dim=1)
		all_class_embeds_n = torch.nn.functional.normalize(all_class_embeds, dim=1)

		logits = (image_embeds_n @ all_class_embeds_n.T) / temperature
		score_source = "cosine similarity (normalize(img) @ normalize(cls).T) / temperature"

	# Optional active-class mask (prevents untrained inactive classes from polluting top-K ranks)
	if active_mask is not None:
		eval_active_mask = active_mask.to(device=logits.device, dtype=torch.bool)
		n_active_cls = int(eval_active_mask.sum().item())
		n_inactive_cls = int((~eval_active_mask).sum().item())
		logits_stats_view = logits[:, eval_active_mask]
		logits[:, ~eval_active_mask] = float("-inf")
		effective_k = min(topk, max(n_active_cls, 1))
	else:
		eval_active_mask = None
		n_active_cls = logits.shape[1]
		n_inactive_cls = 0
		logits_stats_view = logits
		effective_k = min(topk, logits.shape[1])
	
	# [N, K] top-K class indices per image
	topk_indices = logits.topk(effective_k, dim=1).indices
	
	# Vectorised hit detection — no Python loop
	# Scatter top-K indices into a binary hit matrix [N, C]
	topk_mask = torch.zeros_like(logits, dtype=torch.bool)
	topk_mask.scatter_(1, topk_indices, True)
	
	# A hit occurs when any true class appears in the top-K mask
	# labels is long — cast to bool for AND operation
	hits = (topk_mask & labels.bool()).any(dim=1)  # [N]
	score = hits.float().mean().item()
	
	if verbose:
		print(f"\nAlignment Score @ top-{effective_k} Temperature: {temperature}")
		print(f"  ├─ Source: {score_source}")
		if eval_active_mask is not None:
			print(f"  ├─ Active-class mask: {n_active_cls} active / {n_inactive_cls} inactive masked to -inf")
		print(f"logits (evaluated classes):")
		print(f"  ├─ {type(logits_stats_view)} {logits_stats_view.shape} {logits_stats_view.dtype} {logits_stats_view.device}")
		print(f"  ├─ (min, max): ({logits_stats_view.min().item():.2f}, {logits_stats_view.max().item():.2f})")
		print(f"  ├─ μ±σ: {logits_stats_view.mean().item():.2f} ± {logits_stats_view.std().item():.2f} (median: {logits_stats_view.median().item()})")

		per_class_hits = (topk_mask & labels.bool()).sum(dim=0).float()  # [C]
		per_class_support_raw = labels.sum(dim=0).float()                # [C]
		per_class_hit_rate = per_class_hits / per_class_support_raw.clamp(min=1)
		if eval_active_mask is not None:
			supported_active = eval_active_mask & (per_class_support_raw > 0)
			candidate_idx = torch.where(supported_active)[0]
			if candidate_idx.numel() > 0:
				k_worst = min(10, candidate_idx.numel())
				worst_rel = per_class_hit_rate[candidate_idx].topk(k_worst, largest=False)
				worst_global_idx = candidate_idx[worst_rel.indices].tolist()
				print(
					f"{k_worst} worst-recalled active supported classes (idx, hit_rate): "
					f"{list(zip(worst_global_idx, worst_rel.values.round(decimals=3).tolist()))}"
				)
		else:
			worst_classes = per_class_hit_rate.topk(10, largest=False)
			print(
				f"{worst_classes.values.numel()} worst-recalled classes (idx, hit_rate): "
				f"{list(zip(worst_classes.indices.tolist(), worst_classes.values.round(decimals=3).tolist()))}"
			)

		print(
			f"Samples with ≥1 true class in top-{effective_k}: "
			f"{hits.sum().item()} / {len(hits)} "
			f"({hits.float().mean().item()*100:.1f}%)"
		)
		print(f"Alignment score: {score}")

		# breakdown by positive label count
		pos_counts = labels.sum(dim=1).long()
		for n_pos in sorted(pos_counts.unique().tolist()):
			mask = pos_counts == n_pos
			if mask.sum() > 0:
				group_score = hits[mask].float().mean().item()
				print(f"  └─ {n_pos:3d} positive labels ({mask.sum().item():6d} samples): {group_score:.3f}")

		# breakdown by class frequency tier
		# Requires class_freq to be passed in — add as optional parameter
		# This shows whether degradation is concentrated in head vs rare classes
		print(f"\n[AlignScore breakdown by hit type]")

		# For each image that IS a hit, which rank did the first correct class appear?
		hit_indices = hits.nonzero(as_tuple=True)[0]
		if len(hit_indices) > 0:
			# Find rank of first correct class for hit images
			hit_topk = topk_indices[hit_indices]    # [n_hits, K]
			hit_labels = labels[hit_indices].bool() # [n_hits, C]
			first_hit_ranks = []
			for i in range(min(len(hit_indices), min_number_samples)):  # cap at N for speed
				for rank, cls_idx in enumerate(hit_topk[i].tolist()):
					if hit_labels[i, cls_idx]:
						first_hit_ranks.append(rank + 1)
						break
			if first_hit_ranks:
				first_hit_ranks_t = torch.tensor(first_hit_ranks, dtype=torch.float32)
				print(f"First correct class rank (hit images only):")
				print(f"μ±σ: {first_hit_ranks_t.mean():.2f} ± {first_hit_ranks_t.std():.2f} (median={first_hit_ranks_t.median()})")
				print(f"rank=1: {(first_hit_ranks_t == 1).float().mean():.3f}")
				print(f"rank≤3: {(first_hit_ranks_t <= 3).float().mean():.3f}")

		# Miss analysis — for non-hit images, how close was the nearest true class?
		miss_indices = (~hits).nonzero(as_tuple=True)[0]
		if len(miss_indices) > 0:
			n_miss_sample = min(len(miss_indices), min_number_samples)
			miss_sample = miss_indices[:n_miss_sample]
			miss_sims_all = logits[miss_sample]          # [n_miss, C]
			miss_labels_all = labels[miss_sample].bool() # [n_miss, C]
			
			# For each miss image, what rank did its true classes achieve?
			miss_true_ranks = []
			sorted_miss = miss_sims_all.argsort(dim=1, descending=True)
			for i in range(n_miss_sample):
				true_cls = miss_labels_all[i].nonzero(as_tuple=True)[0]
				if len(true_cls) == 0:
					continue
				
				# Find rank of highest-ranked true class
				ranks_of_true = []
				for tc in true_cls.tolist():
					rank = (sorted_miss[i] == tc).nonzero(as_tuple=True)[0].item() + 1
					ranks_of_true.append(rank)
				miss_true_ranks.append(min(ranks_of_true))
			
			if miss_true_ranks:
				miss_ranks_t = torch.tensor(miss_true_ranks, dtype=torch.float32)
				print(f"\nBest true label rank for MISS images (sample of {n_miss_sample}):")
				print(f"μ±σ: {miss_ranks_t.mean():.1f} ± {miss_ranks_t.std():.1f} (median={miss_ranks_t.median()})")
				print(f"rank≤10 : {(miss_ranks_t <= 10).float().mean():.3f}")
				print(f"rank≤50 : {(miss_ranks_t <= 50).float().mean():.3f}")
				print(f"rank≤100: {(miss_ranks_t <= 100).float().mean():.3f}")

				if miss_ranks_t.mean() > 100:
					print(f"[HIGH] (μ = {miss_ranks_t.mean():.1f} >>100) label embeddings geometrically far from image embeddings.")
				elif miss_ranks_t.mean() <= 50:
					print(f"[LOW] (μ = {miss_ranks_t.mean():.1f} ≤50) images close but other classes rank higher (inter-class confusion).")
				else:
					print(f"[MODERATE] (50 < μ = {miss_ranks_t.mean():.1f} < 100) images close but other classes rank higher (inter-class confusion).")
				print()

	return score

def map_tier_spec_to_class_masks(
	shared_protocol: Dict,
	class_names: List[str],
	device: str,
	verbose: bool = True,
) -> Dict[str, torch.Tensor]:
	"""
	Map the static shared_vocab_tier_spec.json label lists onto THIS run's
	class index space. By construction, shared_vocab is the intersection
	of llm/vlm/multimodal vocabularies, so every shared label must exist
	in class_names — a mismatch here signals a bug upstream, not a
	normal condition.
	"""
	name_to_idx = {name: i for i, name in enumerate(class_names)}
	num_classes = len(class_names)

	if verbose:
		print("\nBuilding shared masks from Shared Protocol")
		# print(json.dumps(shared_protocol, indent=2, ensure_ascii=False))

	shared_vocab = shared_protocol["intersection_labels"]
	protocol_head_mask = shared_protocol["head_mask"]
	protocol_rare_mask = shared_protocol["rare_mask"]

	if len(protocol_head_mask) != len(shared_vocab):
		raise ValueError(
			"Shared protocol schema error: head_mask length does not match "
			f"intersection_labels length: "
			f"{len(protocol_head_mask)} != {len(shared_vocab)}"
		)
	if len(protocol_rare_mask) != len(shared_vocab):
		raise ValueError(
			"Shared protocol schema error: rare_mask length does not match "
			f"intersection_labels length: "
			f"{len(protocol_rare_mask)} != {len(shared_vocab)}"
		)
	protocol_overlap = [
		label
		for label, is_head, is_rare in zip(
			shared_vocab,
			protocol_head_mask,
			protocol_rare_mask,
		)
		if bool(is_head) and bool(is_rare)
	]
	if protocol_overlap:
		raise ValueError(
			"Shared protocol JSON contains overlapping head/rare labels: "
			f"{protocol_overlap}. "
			"Regenerate shared_vocab_tier_spec.json using the disjoint builder."
		)

	head_labels  = {
		label 
		for label, is_head in zip(shared_vocab, protocol_head_mask)
		if is_head
	}
	rare_labels  = {
		label 
		for label, is_rare in zip(shared_vocab, protocol_rare_mask)
		if is_rare
	}

	shared_mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
	head_mask   = torch.zeros(num_classes, dtype=torch.bool, device=device)
	rare_mask   = torch.zeros(num_classes, dtype=torch.bool, device=device)

	missing = []
	for label in shared_vocab:
		idx = name_to_idx.get(label)

		if idx is None:
			missing.append(label)
			continue

		shared_mask[idx] = True

		if label in head_labels:
			head_mask[idx] = True

		if label in rare_labels:
			rare_mask[idx] = True

	if missing:
		raise ValueError(f"{len(missing)}/{len(shared_vocab)} shared labels missing from this run: {missing[:20]}")

	if verbose:
		print(f"\n[Shared masked labels from Shared Protocol]")
		print(f"  ├─ Shared labels in JSON      : {len(shared_vocab)}")
		print(f"  ├─ Shared labels in this run  : {shared_mask.sum().item()}")
		print(f"  ├─ Shared head labels         : {head_mask.sum().item()}")
		print(f"  ├─ Shared rare labels         : {rare_mask.sum().item()}")
		print(f"  ├─ Head/rare overlap          : {(head_mask & rare_mask).sum().item()}")
		print(f"  └─ Labels missing from run    : {len(missing)}")

		if head_mask.sum().item() == 0:
			print("  [WARNING] Shared head mask is empty in this run.")

		if rare_mask.sum().item() == 0:
			print("  [WARNING] Shared rare mask is empty in this run.")


		protocol_freq = shared_protocol.get("shared_train_freq")
		if protocol_freq is not None:
			diagnose_tier_masks(
				class_names=class_names,
				freq=[
					protocol_freq[shared_vocab.index(label)]
					if label in shared_vocab else 0.0
					for label in class_names
				],
				head_mask=head_mask,
				rare_mask=rare_mask,
				active_mask=shared_mask,
				tag="SHARED EVAL PROTOCOL — CONSUMER",
			)

	masks = {
		"shared_mask": shared_mask, 
		"head_mask": head_mask, 
		"rare_mask": rare_mask
	}

	return masks

def evaluate_on_shared_tiers(
	i2t_similarity: torch.Tensor,
	t2i_similarity: torch.Tensor,
	device_labels: torch.Tensor,
	class_names: List[str],
	shared_protocol: Dict,
	topk_values: List[int],
	device: str,
	use_fixed_masks: bool,
	verbose: bool = True,
) -> Tuple[Dict, Dict]:
	"""
	R1-C compliant evaluation: score this model's similarity matrices
	restricted to the fixed shared vocabulary (identical labels and
	identical head/rare membership across all three supervision runs).
	"""
	if verbose:
		print(f"\n[EVALUATION] shared protocol")

	masks = map_tier_spec_to_class_masks(
		shared_protocol=shared_protocol,
		class_names=class_names,
		device=device,
		verbose=verbose,
	)

	if masks["shared_mask"].sum().item() == 0:
		raise RuntimeError(
			"Shared protocol evaluation has zero matched labels. "
			"Check intersection_labels and this run's class_names."
		)

	if masks["head_mask"].sum().item() == 0:
		raise RuntimeError(
			"Shared protocol contains no head labels for this run. "
			"Check the JSON head_mask and its alignment with intersection_labels."
		)

	if masks["rare_mask"].sum().item() == 0:
		raise RuntimeError(
			"Shared protocol contains no rare labels for this run. "
			"Check the JSON rare_mask and its alignment with intersection_labels."
		)

	overlap_mask = masks["head_mask"] & masks["rare_mask"]

	if bool(overlap_mask.any()):
		overlap_indices = torch.nonzero(overlap_mask).flatten().tolist()
		overlap_labels = [
			class_names[index]
			for index in overlap_indices
		]
		raise RuntimeError(
			"Shared protocol has overlapping head and rare masks after "
			"mapping into the current run's class space.\n"
			f"  Overlap count : {len(overlap_labels)}\n"
			f"  Labels        : {overlap_labels}\n"
			f"  Protocol      : {shared_protocol.get('protocol_name', 'unknown')}\n"
			"Regenerate the protocol using the disjoint tier builder."
		)

	if verbose:
		print("\n[SHARED PROTOCOL EVALUATION]")
		print(f"  ├─ {shared_protocol.get('protocol_name', 'unknown')}")
		print(f"  ├─ Shared classes      : {int(masks['shared_mask'].sum().item())}")
		print(f"  ├─ Head classes        : {int(masks['head_mask'].sum().item())}")
		print(f"  ├─ Rare classes        : {int(masks['rare_mask'].sum().item())}")
		print(f"  ├─ Head/rare overlap   : {int(overlap_mask.sum().item())}")
		print(f"  └─ Fixed masks         : {use_fixed_masks}")

	shared_tiered_i2t = compute_tiered_retrieval_metrics(
		similarity_matrix=i2t_similarity,
		query_labels=device_labels,
		topK_values=topk_values,
		head_mask=masks["head_mask"],
		rare_mask=masks["rare_mask"],
		active_mask=masks["shared_mask"],
		mode="Image-to-Text",
		use_fixed_masks=use_fixed_masks, # no adaptive min_val_support, fixed at 1
		class_names=class_names,
		protocol_label="SHARED PROTOCOL",
		verbose=verbose,
	)

	shared_tiered_t2i = compute_tiered_retrieval_metrics(
		similarity_matrix=t2i_similarity,
		query_labels=device_labels,
		topK_values=topk_values,
		head_mask=masks["head_mask"],
		rare_mask=masks["rare_mask"],
		active_mask=masks["shared_mask"],
		mode="Text-to-Image",
		use_fixed_masks=use_fixed_masks, # no adaptive min_val_support, fixed at 1
		class_names=class_names,
		protocol_label="SHARED PROTOCOL",
		verbose=verbose,
	)

	return shared_tiered_i2t, shared_tiered_t2i

def translate_state_dict_keys(state_dict: dict, key_mappings: dict) -> dict:
	"""
	Rename checkpoint keys by replacing the first matching prefix.

	Mappings are applied longest-prefix-first, so 'probe.clip_model.' wins
	over 'clip_model.' and a key is never rewritten twice.
	"""
	ordered = sorted(key_mappings.items(), key=lambda kv: len(kv[0]), reverse=True)
	translated = {}
	for key, value in state_dict.items():
		new_key = key
		for old_prefix, new_prefix in ordered:
			if key.startswith(old_prefix):
				new_key = new_prefix + key[len(old_prefix):]
				break
		translated[new_key] = value
	return translated

def _load_state_dict_checked(model, state_dict, min_match: float = 0.5):
	res = model.load_state_dict(state_dict, strict=False)
	matched = len(state_dict) - len(res.unexpected_keys)
	if matched == 0 or matched / len(state_dict) < min_match:
			raise RuntimeError(
					f"Checkpoint matched only {matched}/{len(state_dict)} keys "
					f"(unexpected e.g. {res.unexpected_keys[:5]}); check key_mappings."
			)
	return res, matched

def evaluate_best_model(
	model: torch.nn.Module,
	validation_loader: torch.utils.data.DataLoader,
	active_mask: torch.Tensor,
	head_mask: torch.Tensor,
	rare_mask: torch.Tensor,
	device: Union[torch.device, str],
	cache_dir: str,
	temperature: float,
	use_fixed_masks: bool,
	topk_values: list[int],
	early_stopping: Optional[EarlyStopping]=None,
	finetune_strategy: Optional[str] = None,
	checkpoint_path: Optional[str] = None,
	embeddings_cache=None,
	lora_params: Optional[Dict] = None,
	class_embeds_override: Optional[torch.Tensor] = None,
	use_probe_logits: bool = False,
	use_tip_logits: bool = False,
	tier_spec_path: str = None,
	test_loader: Optional[torch.utils.data.DataLoader] = None,
	verbose: bool = False,
):
	model_source = "current"
	dataset_name = getattr(validation_loader, 'name', 'unknown_dataset')
	if verbose:
		print("-"*100)
		print(f"\n[BEST MODEL EVALUATION]")
		print(f"  ├─ {dataset_name}")
		print(f"  ├─  {type(model)} {model.__class__.__name__} {model.name}")
		if finetune_strategy:
			print(f"  ├─  Finetune strategy: {finetune_strategy}")
		print(f"  └─  Checkpoint path: {checkpoint_path}")

	if checkpoint_path is not None and os.path.exists(checkpoint_path):
		if verbose:
			print(f"\n[LOADING] {checkpoint_path}")

		key_mappings = {
			'clip_model.': 'clip.',  # Map clip_model.* to clip.*
			'probe.clip_model.': 'clip.',  # Map probe.clip_model.* to clip.*
			'probe.probe.': 'probe.',  # Map probe.probe.* to probe.*
		}

		try:
			checkpoint = torch.load(checkpoint_path, map_location=device)

			if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
				state_dict = checkpoint['model_state_dict']
				best_epoch = checkpoint.get('epoch')
				ep_str = best_epoch + 1 if isinstance(best_epoch, int) else 'unknown'
				best_val = checkpoint.get('best_val_loss', 'unknown')
			elif isinstance(checkpoint, dict) and 'epoch' not in checkpoint:
				state_dict, ep_str, best_val = checkpoint, 'n/a', 'n/a'    # raw state dict
			else:
				raise ValueError(
					"Unrecognized checkpoint format "
				  "(expected 'model_state_dict' or a raw state dict)."
				)

			if verbose:
				print(f"[CKPT KEYS] {len(state_dict)} keys, e.g. {list(state_dict.keys())[:5]}")
				print(f"[MODEL KEYS] e.g. {list(model.state_dict().keys())[:5]}")

			translated_state_dict = translate_state_dict_keys(state_dict, key_mappings)
			_, matched = _load_state_dict_checked(model, translated_state_dict)
			model_source = "checkpoint"
			if verbose:
				print(f"[LOADED] checkpoint weights (ep: {ep_str}), "
				      f"matched {matched}/{len(translated_state_dict)} keys, best_val_loss: {best_val}")
		except Exception as e:
			raise RuntimeError(f"Failed to load checkpoint {checkpoint_path}: {e}") from e

	else:
		if verbose:
			if checkpoint_path is None:
				print("No checkpoint path provided. Proceeding with current model weights.")
			else:
				print(f"Checkpoint not found at {checkpoint_path}. Proceeding with current model weights.")

	# Restore best weights from early stopping if available
	if (
		model_source == "current" 
		and early_stopping 
		and early_stopping.restore_best_weights 
		and early_stopping.best_weights is not None
	):
		try:
			if verbose:
				print(f"[LOADED] weights from early stopping (epoch: {early_stopping.best_epoch+1})")
			model.load_state_dict(
				{
					k: v.to(device, non_blocking=True) 
					for k, v in early_stopping.best_weights.items()
				}
			)
			model_source = "early_stopping"
		except Exception as e:
			if verbose:
				print(f"<!> Error loading weights from early stopping: {e}")
				print("Proceeding with current model weights.")

	if verbose:
		param_count = sum(p.numel() for p in model.parameters())
		print(f"\n{type(model)} {model.__class__.__name__} {model.name} Parameters: {param_count:,}")
		if use_probe_logits and hasattr(model, "probe"):
			w_loaded = model.weight.detach().float()
			b_loaded = model.bias.detach().float()
			print(f"[POST-LOAD PROBE VERIFICATION] source={model_source}")
			print(
				f"  ├─ loaded W norms: (min, max): ({w_loaded.norm(dim=1).min().item():.4f}, "
				f"{w_loaded.norm(dim=1).max().item():.4f}) μ±σ: "
				f"{w_loaded.norm(dim=1).mean().item():.4f} ± {w_loaded.norm(dim=1).std().item():.4f}"
			)
			print(
				f"  └─ loaded b vals : (min, max): ({b_loaded.min().item():.4f}, "
				f"{b_loaded.max().item():.4f}) μ±σ: "
				f"{b_loaded.mean().item():.4f} ± {b_loaded.std().item():.4f}"
			)
			if class_embeds_override is not None:
				print("  [NOTE] Ignoring legacy class_embeds_override because use_probe_logits=True uses loaded model.probe directly.")

	validation_results = get_validation_metrics(
		model=model,
		validation_loader=validation_loader,
		device=device,
		topK_values=topk_values,
		finetune_strategy=finetune_strategy,
		cache_dir=cache_dir,
		embeddings_cache=embeddings_cache if (model_source == "current" or use_tip_logits) else None,
		lora_params=lora_params,
		is_training=False, # Use cache for final evaluation/inference
		temperature=temperature,
		class_embeds_override=None if (use_probe_logits or use_tip_logits) else class_embeds_override,
		use_probe_logits=use_probe_logits,
		use_tip_logits=use_tip_logits,
		active_mask=active_mask if use_probe_logits else None,
		verbose=verbose,
	)

	# Extract the validation results
	full_metrics = validation_results["full_metrics"]
	i2t_similarity = validation_results["i2t_similarity"]
	t2i_similarity = validation_results["t2i_similarity"]
	device_labels  = validation_results["device_labels"]

	# Extract class names once for both standard-tier diagnostics and shared protocol
	try:
		class_names = validation_loader.dataset.dataset.classes
	except AttributeError:
		class_names = validation_loader.dataset.unique_labels

	tiered_i2t = compute_tiered_retrieval_metrics(
		similarity_matrix=i2t_similarity,
		query_labels=device_labels,
		topK_values=topk_values,
		head_mask=head_mask,
		rare_mask=rare_mask,
		active_mask=active_mask,
		mode="Image-to-Text",
		use_fixed_masks=use_fixed_masks,
		class_names=class_names,
		protocol_label="STANDARD (PER-RUN)",
		verbose=verbose,
	)

	tiered_t2i = compute_tiered_retrieval_metrics(
		similarity_matrix=t2i_similarity,
		query_labels=device_labels,
		topK_values=topk_values,
		head_mask=head_mask,
		rare_mask=rare_mask,
		active_mask=active_mask,
		mode="Text-to-Image",
		use_fixed_masks=use_fixed_masks,
		class_names=class_names,
		protocol_label="STANDARD (PER-RUN)",
		verbose=verbose,
	)

	if tier_spec_path:
		# load json file:
		with open(tier_spec_path, "r") as f:
			shared_protocol = json.load(f)

		if verbose:
			k=15
			print("-"*120)
			print("[FIXED SHARED LABEL PROTOCOL]")
			print(f"  ├─ {tier_spec_path}")
			print(f"  ├─ {shared_protocol.get('protocol_name')}")
			print(f"  ├─ n_classes         : {shared_protocol.get('n_classes')}")
			print(f"  ├─ n_head_classes    : {shared_protocol.get('n_head_classes')}")
			print(f"  ├─ n_rare_classes    : {shared_protocol.get('n_rare_classes')}")
			print(f"  ├─ tiers_disjoint    : {shared_protocol.get('tiers_disjoint')}")
			print(f"  ├─ head_labels [:{k}] : {shared_protocol.get('head_labels')[:k]}")
			print(f"  └─ rare_labels [:{k}] : {shared_protocol.get('rare_labels')[:k]}")

		# get the shared protocol:
		shared_tiered_i2t, shared_tiered_t2i = evaluate_on_shared_tiers(
			i2t_similarity=i2t_similarity,
			t2i_similarity=t2i_similarity,
			device_labels=device_labels,
			class_names=class_names,
			shared_protocol=shared_protocol,
			topk_values=topk_values,
			device=device,
			use_fixed_masks=use_fixed_masks,
			verbose=verbose,
		)
	else:
		shared_tiered_i2t = None
		shared_tiered_t2i = None

	# Clean up large tensors immediately after use
	del i2t_similarity, t2i_similarity
	torch.cuda.empty_cache()

	# E3: If an independent held-out test_loader is provided (or attached on validation_loader),
	# evaluate the EXACT loaded best checkpoint ONCE on the unseen Test set.
	effective_test_loader = test_loader if test_loader is not None else getattr(validation_loader, "test_loader", None)
	test_eval = None
	if effective_test_loader is not None:
		if verbose:
			print("\n" + "#" * 100)
			print(f"[HELD-OUT TEST EVALUATION] {getattr(effective_test_loader, 'name', 'TEST')} (source={model_source})")
			print("#" * 100)

		test_results = get_validation_metrics(
			model=model,
			validation_loader=effective_test_loader,
			device=device,
			topK_values=topk_values,
			finetune_strategy=finetune_strategy,
			cache_dir=cache_dir,
			embeddings_cache=None,
			force_recompute=True,
			lora_params=lora_params,
			is_training=False,
			temperature=temperature,
			class_embeds_override=None if (use_probe_logits or use_tip_logits) else class_embeds_override,
			use_probe_logits=use_probe_logits,
			use_tip_logits=use_tip_logits,
			active_mask=active_mask if use_probe_logits else None,
			verbose=verbose,
		)
		t_i2t_sim = test_results["i2t_similarity"]
		t_t2i_sim = test_results["t2i_similarity"]
		t_labels = test_results["device_labels"]

		test_tiered_i2t = compute_tiered_retrieval_metrics(
			similarity_matrix=t_i2t_sim,
			query_labels=t_labels,
			topK_values=topk_values,
			head_mask=head_mask,
			rare_mask=rare_mask,
			active_mask=active_mask,
			mode="Image-to-Text",
			use_fixed_masks=use_fixed_masks,
			class_names=class_names,
			protocol_label="TEST STANDARD (PER-RUN)",
			verbose=verbose,
		)
		test_tiered_t2i = compute_tiered_retrieval_metrics(
			similarity_matrix=t_t2i_sim,
			query_labels=t_labels,
			topK_values=topk_values,
			head_mask=head_mask,
			rare_mask=rare_mask,
			active_mask=active_mask,
			mode="Text-to-Image",
			use_fixed_masks=use_fixed_masks,
			class_names=class_names,
			protocol_label="TEST STANDARD (PER-RUN)",
			verbose=verbose,
		)
		if tier_spec_path:
			test_shared_i2t, test_shared_t2i = evaluate_on_shared_tiers(
				i2t_similarity=t_i2t_sim,
				t2i_similarity=t_t2i_sim,
				device_labels=t_labels,
				class_names=class_names,
				shared_protocol=shared_protocol,
				topk_values=topk_values,
				device=device,
				use_fixed_masks=use_fixed_masks,
				verbose=verbose,
			)
		else:
			test_shared_i2t, test_shared_t2i = None, None

		del t_i2t_sim, t_t2i_sim
		torch.cuda.empty_cache()

		test_eval = {
			"full_metrics":      test_results["full_metrics"],
			"img2txt_metrics":   test_results["img2txt_metrics"],
			"txt2img_metrics":   test_results["txt2img_metrics"],
			"tiered_i2t":        test_tiered_i2t,
			"tiered_t2i":        test_tiered_t2i,
			"shared_tiered_i2t": test_shared_i2t,
			"shared_tiered_t2i": test_shared_t2i,
			"model_loaded_from": model_source,
		}

	results = {
		"full_metrics":      full_metrics,
		"img2txt_metrics":   validation_results["img2txt_metrics"],
		"txt2img_metrics":   validation_results["txt2img_metrics"],
		"tiered_i2t":        tiered_i2t,
		"tiered_t2i":        tiered_t2i,
		"shared_tiered_i2t": shared_tiered_i2t,
		"shared_tiered_t2i": shared_tiered_t2i,
		"model_loaded_from": model_source,
		"test_eval":         test_eval,
	}

	return results
