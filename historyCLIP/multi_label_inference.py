import os
import sys
HOME, USER = os.getenv('HOME'), os.getenv('USER')
IMACCESS_PROJECT_WORKSPACE = os.path.join(HOME, "WS_Farid", "ImACCESS")

CLIP_DIR = os.path.join(IMACCESS_PROJECT_WORKSPACE, "clip")
# sys.path.insert(0, CLIP_DIR)
sys.path.append(CLIP_DIR)

MISC_DIR = os.path.join(IMACCESS_PROJECT_WORKSPACE, "misc")
# sys.path.insert(0, MISC_DIR)
sys.path.append(MISC_DIR)

print(f"sys.path: {sys.path}")

from utils import *
from historyXN_dataset_loader import (
	get_single_label_dataloaders,
	get_multi_label_dataloaders,
	get_preprocess,
)


# from clip directory:
import clip
from clip_peft import get_injected_peft_clip, get_adapter_peft_clip
from probe import get_probe_clip
from loss import compute_loss_masks
from evals import evaluate_best_model, get_validation_metrics, compute_tiered_retrieval_metrics
import visualize as viz
import label_statistics as stats

# "https://pbs.twimg.com/media/GowwFwkbQAAaMs-?format=jpg"
# "https://pbs.twimg.com/media/Gowu5zDaYAAZ2YK?format=jpg"
# "https://pbs.twimg.com/media/Go0qRhvWEAAIxpn?format=png"
# "https://pbs.twimg.com/media/Go2T7FJbIAApElq?format=jpg"
# https://pbs.twimg.com/media/GowwFwkbQAAaMs-?format=jpg

# # run in local and Puhti for all fine-tuned models with image and label:
# local:
# $ python multi_label_inference.py -pth_dir /home/farid/datasets/WW_DATASETs/SMU_1900-01-01_1970-12-31/multimodal_canonical_labels/ -a 'ViT-B/32' -v

# Roihu:
# $ python multi_label_inference.py -pth_dir /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/multimodal_canonical_labels -a 'ViT-L/14@336px' -v

# $ python multi_label_inference.py -pth_dir /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/outputs/multimodal_canonical_labels/seed_42 -a 'ViT-L/14@336px' --eval_split test --quantitative_only -v

def get_multi_label_head_torso_tail_samples(
	metadata_path: str,
	metadata_train_path: str,
	metadata_val_path: str,
	col:str,
	num_samples_per_segment: int = 5,
	seed: int = 42,  # Add seed parameter
) -> Tuple[List[Dict], List[str], Dict]:
	"""
	Sample from head, torso, tail distributions for multi-label datasets.
	Fully deterministic with seed parameter.
	"""
	try:
			# Create a local random generator for this function only
			local_rng = random.Random(seed)
			
			df_val = pd.read_csv(
					filepath_or_buffer=metadata_val_path, 
					on_bad_lines='skip', 
					dtype=dtypes, 
					low_memory=False
			)
			
			# Sort dataframe by index to ensure consistent iteration order
			df_val = df_val.sort_index()
			
			print(f"VAL: {type(df_val)} {df_val.shape} {list(df_val.columns)}")
			
			# For multi-label, we need to count label frequencies differently
			all_labels = []
			label_to_images = {}  # Track which images have which labels
			
			# Iterate in sorted order for consistency
			for idx, row in df_val.iterrows():
					try:
							labels = ast.literal_eval(row[col])
							# Sort labels for consistency
							labels = sorted(labels)
							all_labels.extend(labels)
							
							# Build reverse index
							for label in labels:
									if label not in label_to_images:
											label_to_images[label] = []
									label_to_images[label].append({
											'image_path': row['img_path'],
											'row_index': idx,
											'all_labels': labels
									})
					except Exception as e:
							continue
			
			# Count label frequencies - use stable sort
			label_counts = pd.Series(all_labels).value_counts()
			
			# Sort label_counts index for consistency
			label_counts = label_counts.sort_index()
			
			# Calculate distribution statistics
			total_labels = len(label_counts)
			total_frequency = label_counts.sum()
			
			# Define head, torso, tail based on frequency distribution
			head_threshold = int(total_labels * 0.2)  # Top 20%
			tail_threshold = int(total_labels * 0.8)   # Bottom 20%
			
			# Get head labels (most frequent)
			head_labels = set(label_counts.head(head_threshold).index)
			
			# Get tail labels (least frequent) - need to sort tail properly
			tail_labels = set(label_counts.tail(total_labels - tail_threshold).index)
			
			# Torso is the remainder
			torso_labels = set(label_counts.index) - head_labels - tail_labels
			
			# Convert to sorted lists for deterministic iteration
			head_labels = sorted(head_labels)
			torso_labels = sorted(torso_labels)
			tail_labels = sorted(tail_labels)
			
			# Calculate frequency statistics for each segment
			head_freq = label_counts[head_labels].sum() if head_labels else 0
			torso_freq = label_counts[torso_labels].sum() if torso_labels else 0
			tail_freq = label_counts[tail_labels].sum() if tail_labels else 0
			
			# Compile detailed distribution info
			distribution_info = {
				'label_counts': label_counts.to_dict(),
				'segment_info': {
					'head': {
						'count': len(head_labels),
						'percentage': len(head_labels) / total_labels * 100 if total_labels > 0 else 0,
						'frequency': head_freq,
						'frequency_percentage': head_freq / total_frequency * 100 if total_frequency > 0 else 0,
						'labels': head_labels,
						'frequency_range': {
							'min': label_counts[head_labels].min() if head_labels else 0,
							'max': label_counts[head_labels].max() if head_labels else 0,
							'mean': label_counts[head_labels].mean() if head_labels else 0
						}
					},
					'torso': {
						'count': len(torso_labels),
						'percentage': len(torso_labels) / total_labels * 100 if total_labels > 0 else 0,
						'frequency': torso_freq,
						'frequency_percentage': torso_freq / total_frequency * 100 if total_frequency > 0 else 0,
						'labels': torso_labels,
						'frequency_range': {
							'min': label_counts[torso_labels].min() if torso_labels else 0,
							'max': label_counts[torso_labels].max() if torso_labels else 0,
							'mean': label_counts[torso_labels].mean() if torso_labels else 0
						}
					},
					'tail': {
						'count': len(tail_labels),
						'percentage': len(tail_labels) / total_labels * 100 if total_labels > 0 else 0,
						'frequency': tail_freq,
						'frequency_percentage': tail_freq / total_frequency * 100 if total_frequency > 0 else 0,
						'labels': tail_labels,
						'frequency_range': {
							'min': label_counts[tail_labels].min() if tail_labels else 0,
							'max': label_counts[tail_labels].max() if tail_labels else 0,
							'mean': label_counts[tail_labels].mean() if tail_labels else 0
						}
					}
				},
				'total_labels': total_labels,
				'total_frequency': total_frequency,
				'head_threshold': head_threshold,
				'tail_threshold': tail_threshold,
				'seed_used': seed  # Track which seed was used
			}
			
			print("\nLABEL DISTRIBUTION ANALYSIS")
			print(f"Total unique labels: {total_labels}")
			print(f"Total label occurrences: {total_frequency}")
			print(f"Using seed: {seed}")
			print(f"\nHead threshold (top 20%): {head_threshold} labels")
			print(f"Tail threshold (bottom 20%): {total_labels - tail_threshold} labels")
			
			print("\nHEAD (most frequent)")
			head_info = distribution_info['segment_info']['head']
			print(f"Count: {head_info['count']} labels ({head_info['percentage']:.1f}%)")
			print(f"Frequency: {head_info['frequency']} occurrences ({head_info['frequency_percentage']:.1f}%)")
			print(f"Frequency range: {head_info['frequency_range']['min']} - {head_info['frequency_range']['max']} (mean: {head_info['frequency_range']['mean']:.1f})")
			print(f"Sample head labels: {head_labels[:10]}")
			
			print("\nTORSO (medium frequency)")
			torso_info = distribution_info['segment_info']['torso']
			print(f"Count: {torso_info['count']} labels ({torso_info['percentage']:.1f}%)")
			print(f"Frequency: {torso_info['frequency']} occurrences ({torso_info['frequency_percentage']:.1f}%)")
			print(f"Frequency range: {torso_info['frequency_range']['min']} - {torso_info['frequency_range']['max']} (mean: {torso_info['frequency_range']['mean']:.1f})")
			print(f"Sample torso labels: {torso_labels[:10]}")
			
			print("\nTAIL (least frequent)")
			tail_info = distribution_info['segment_info']['tail']
			print(f"Count: {tail_info['count']} labels ({tail_info['percentage']:.1f}%)")
			print(f"Frequency: {tail_info['frequency']} occurrences ({tail_info['frequency_percentage']:.1f}%)")
			print(f"Frequency range: {tail_info['frequency_range']['min']} - {tail_info['frequency_range']['max']} (mean: {tail_info['frequency_range']['mean']:.1f})")
			print(f"Sample tail labels: {tail_labels[:10]}")
			
			# Sample images with head, torso, tail labels
			i2t_samples = []
			t2i_samples = []
			
			# Image sampling (image-to-text)
			print("\nSAMPLING IMAGES (I2T)")
			
			# Process segments in fixed order
			for segment_name, segment_labels in [("head", head_labels), ("torso", torso_labels), ("tail", tail_labels)]:
				segment_samples = []
				
				# Find all images with labels from this segment
				# Iterate through labels in sorted order
				for label in sorted(segment_labels):
					if label in label_to_images:
						# Sort images by path for consistency
						images_for_label = sorted(label_to_images[label], key=lambda x: x['image_path'])
						segment_samples.extend(images_for_label)
				
				# Remove duplicates while preserving order (use OrderedDict for deterministic behavior)
				unique_samples = {}
				for sample in segment_samples:
					if sample['image_path'] not in unique_samples:
						unique_samples[sample['image_path']] = sample
				
				segment_samples = list(unique_samples.values())
				
				print(f"\n{segment_name.upper()} segment:")
				print(f"  Total unique images available: {len(segment_samples)}")
				
				# Randomly sample from this segment using local RNG
				if len(segment_samples) >= num_samples_per_segment:
					# Sort segment_samples by image path for deterministic selection before sampling
					segment_samples = sorted(segment_samples, key=lambda x: x['image_path'])
					sampled = local_rng.sample(segment_samples, num_samples_per_segment)
					
					for sample in sampled:
						sample['segment'] = segment_name
						i2t_samples.append(sample)
					
					print(f"  Sampled {num_samples_per_segment} images:")
					for i, sample in enumerate(sampled, 1):
						# Get which specific labels from this segment are in this image
						image_labels = set(sample['all_labels'])
						segment_labels_in_image = image_labels & set(segment_labels)
						
						print(f"    {i}. {os.path.basename(sample['image_path'])}")
						print(f"       All labels: {sample['all_labels']}")
						print(f"       {segment_name} labels: {sorted(segment_labels_in_image)}")
				else:
					print(f"  WARNING: Only {len(segment_samples)} images available, need {num_samples_per_segment}")
					if segment_samples:
						# Sort for consistency
						segment_samples = sorted(segment_samples, key=lambda x: x['image_path'])
						sampled = segment_samples  # Take all available
						for sample in sampled:
							sample['segment'] = segment_name
							i2t_samples.append(sample)
						print(f"  Using all {len(segment_samples)} available images instead")
			
			# Sort final i2t_samples for consistency
			i2t_samples = sorted(i2t_samples, key=lambda x: x['image_path'])
			
			# Sample text queries from head, torso, tail
			print("\nSAMPLING TEXT QUERIES (T2I)")
			
			for segment_name, segment_labels in [("head", head_labels), ("torso", torso_labels), ("tail", tail_labels)]:
				segment_label_list = list(segment_labels)
				
				print(f"\n{segment_name.upper()} segment:")
				print(f"  Total labels available: {len(segment_label_list)}")
				
				if len(segment_label_list) >= num_samples_per_segment:
					# Sort for deterministic selection
					segment_label_list = sorted(segment_label_list)
					sampled_labels = local_rng.sample(segment_label_list, num_samples_per_segment)
					t2i_samples.extend(sampled_labels)
					
					print(f"  Sampled {num_samples_per_segment} labels:")
					for i, label in enumerate(sampled_labels, 1):
						freq = label_counts[label]
						print(f"    {i}. '{label}' (frequency: {freq})")
						
						# Show sample images with this label
						if label in label_to_images:
							sample_images = sorted(label_to_images[label], key=lambda x: x['image_path'])[:2]
							print(f"       Example images: {[os.path.basename(img['image_path']) for img in sample_images]}")
				else:
					print(f"[WARNING] Only {len(segment_label_list)} labels available, need {num_samples_per_segment}")
					if segment_label_list:
						t2i_samples.extend(sorted(segment_label_list))
						print(f"  Using all {len(segment_label_list)} available labels instead")
			
			# Sort final t2i_samples for consistency
			t2i_samples = sorted(t2i_samples)
			
			print(f">> TOTAL SAMPLES: {len(i2t_samples)} images, {len(t2i_samples)} text queries")
			
			return i2t_samples, t2i_samples
			
	except Exception as e:
		print(f"Error in multi-label sampling: {e}")
		import traceback
		traceback.print_exc()
		return [], []

def _parse_checkpoint_strategy(ft_path: str) -> Tuple[str, Dict]:
	fname = os.path.basename(ft_path)
	# Strip optional leading CLIP architecture prefix (e.g. "ViT-L-14-336px_", "ViT-B-32_", "RN50_")
	stem = re.sub(r'^(?:ViT-[A-Za-z0-9-]+|RN[A-Za-z0-9-]+)_', '', fname)
	
	# Order matters — more specific patterns before general ones
	if stem.startswith("zero_shot"):
		strategy = "zero_shot"
	elif stem.startswith("lora_plus"):
		strategy = "lora_plus"
	elif stem.startswith("rslora"):
		strategy = "rslora"
	elif stem.startswith("lora"):
		strategy = "lora"
	elif stem.startswith("dora"):
		strategy = "dora"
	elif stem.startswith("vera"):
		strategy = "vera"
	elif stem.startswith("ia3"):
		strategy = "ia3"
	elif stem.startswith("clip_adapter_vt"):
		strategy = "clip_adapter_vt"
	elif stem.startswith("clip_adapter_t"):
		strategy = "clip_adapter_t"
	elif stem.startswith("clip_adapter_v"):
		strategy = "clip_adapter_v"
	elif stem.startswith("tip_adapter_f"):
		strategy = "tip_adapter_f"
	elif stem.startswith("tip_adapter"):
		strategy = "tip_adapter"
	elif stem.startswith("probe"):
		strategy = "probe"
	elif stem.startswith("full"):
		strategy = "full"
	else:
		strategy = "unknown"

	# Extract hyperparams from filename if present
	params = {}
	batch_size = re.search(r'bs_(\d+)', fname) # Batch size
	lor_match = re.search(r'lor_(\d+)', fname) # LoRA rank
	loa_match = re.search(r'loa_([\d.]+)', fname) # LoRA alpha
	lod_match = re.search(r'lod_([\d.]+)', fname) # LoRA dropout
	lmbd_match = re.search(r'lmbd_([\d.]+)', fname) # LoRA+ lambda
	cbd_match = re.search(r'cbd_(\d+)', fname) # Bottleneck dim
	act_match = re.search(r'act_(\w+?)_', fname)
	init_alpha_match = re.search(r'init_alpha_([\d.]+)', fname)
	init_beta_match = re.search(r'init_beta_([\d.]+)', fname)

	if batch_size:
		params["batch_size"] = int(batch_size.group(1))
	if lor_match:
		params["lora_rank"]    = int(lor_match.group(1))
	if loa_match:
		params["lora_alpha"]   = float(loa_match.group(1))
	if lod_match:
		params["lora_dropout"] = float(lod_match.group(1))
	if lmbd_match:
		params["lora_plus_lambda"] = float(lmbd_match.group(1))
	if cbd_match:
		params["bottleneck_dim"] = int(cbd_match.group(1))
	if act_match:
		params["activation"] = act_match.group(1)
	if init_alpha_match:
		params["init_alpha"] = float(init_alpha_match.group(1))
	if init_beta_match:
		params["init_beta"] = float(init_beta_match.group(1))

	return strategy, params

def _load_checkpoint_into_model(
	model: torch.nn.Module,
	ft_path: str,
	device: torch.device,
	verbose: bool = False,
) -> torch.nn.Module:
	checkpoint = torch.load(ft_path, map_location=device)
	state_dict = checkpoint.get('model_state_dict', checkpoint)

	print(f"Loading {ft_path} into {type(model)} ({len(state_dict)} ckpt keys)")
	try:
		missing, unexpected = model.load_state_dict(state_dict, strict=False)
		matched = len(state_dict) - len(unexpected)
		print(
			f"  [CKPT LOAD] matched={matched}/{len(state_dict)} "
			f"| missing={len(missing)} | unexpected={len(unexpected)}"
		)
		if verbose and (missing or unexpected):
			if missing:
				print(f"    missing[:10]   : {missing[:10]}")
			if unexpected:
				print(f"    unexpected[:10]: {unexpected[:10]}")
	except Exception as e:
		print(f"[WARNING] load_state_dict failed:\n{e}")

	return model


def print_quantitative_debug_report(
	all_results: Dict[str, Dict],
	all_results_std: Optional[Dict[str, Dict]] = None,
	eval_split: str = "test",
	metric: str = "mAP",
) -> None:
	"""
	Print comprehensive quantitative debugging tables across all strategies,
	all 6 panels (I2T/T2I x Overall/Head/Tail), and all cutoffs K, including
	#1/#2 strategy per cutoff (cutoff-invariance audit) and K=1->5->10->20 trends.
	"""
	if not all_results:
		return

	std_map = all_results_std or {}
	strat_order = [
		"zero_shot", "probe", "full", "clip_adapter_v", "tip_adapter_f",
		"lora", "lora_plus", "rslora", "dora", "vera", "ia3",
	]
	strats = [s for s in strat_order if s in all_results] + [
		s for s in all_results if s not in strat_order
	]

	print("\n" + "=" * 116)
	print(f"[QUANTITATIVE DEBUG REPORT — {eval_split.upper()} SPLIT | {metric}@K (3-seed mean ± std)]")
	print("=" * 116)

	for dr in ("i2t", "t2i"):
		for tier in ("overall", "head", "rare"):
			ks = sorted(
				{
					k
					for st in strats
					for k in all_results.get(st, {}).get(dr, {}).get(tier, {}).get(metric, {}).keys()
				},
				key=lambda x: int(x),
			)
			if not ks:
				continue
			tier_label = "TAIL (rare)" if tier == "rare" else tier.upper()
			print(f"\n--- {dr.upper()} | {tier_label} ({metric}@K) ---")
			hdr = f"{'Strategy':<16} | " + " | ".join(f"{'K=' + k:^15}" for k in ks) + " | Trend (K1->Kmax)"
			print(hdr)
			print("-" * len(hdr))
			for st in strats:
				m_dict = all_results.get(st, {}).get(dr, {}).get(tier, {}).get(metric, {})
				s_dict = std_map.get(st, {}).get(dr, {}).get(tier, {}).get(metric, {})
				cells = []
				vals = []
				for k in ks:
					if k in m_dict:
						mv = float(m_dict[k])
						sv = float(s_dict.get(k, 0.0))
						cells.append(f"{mv:6.4f} ± {sv:6.4f}")
						vals.append(mv)
					else:
						cells.append(f"{'n/a':^15}")
				trend = f"{vals[0]:.3f} -> {vals[-1]:.3f} ({vals[-1] - vals[0]:+.3f})" if len(vals) >= 2 else "n/a"
				print(f"{st:<16} | " + " | ".join(cells) + f" | {trend}")

			# Cutoff-invariance check: top-3 methods at each K
			print("  Top-3 by cutoff:")
			top1_by_k = []
			for k in ks:
				ranked = sorted(
					[
						(st, float(all_results[st][dr][tier][metric][k]))
						for st in strats
						if k in all_results.get(st, {}).get(dr, {}).get(tier, {}).get(metric, {})
					],
					key=lambda x: x[1],
					reverse=True,
				)[:3]
				if ranked:
					top1_by_k.append((k, ranked[0][0]))
				rstr = ", ".join(f"#{idx+1} {st} ({val:.4f})" for idx, (st, val) in enumerate(ranked))
				print(f"    K={k:<2}: {rstr}")
			if top1_by_k:
				winners = {w for _, w in top1_by_k}
				if len(winners) == 1:
					print(f"  => Top-1 cutoff invariance: INVARIANT ({top1_by_k[0][1]} leads at all K={ks})")
				else:
					seq = " -> ".join(f"K={k}:{w}" for k, w in top1_by_k)
					print(f"  => Top-1 cutoff invariance: VARIES ({seq})")

	# Cross-tier diagnostic table at primary cutoff K=10 (Head vs Tail & gain vs Zero-Shot)
	print(f"\n--- CROSS-TIER SUMMARY AT K=10 ({metric}@10: Head/Tail Gap & Gain vs Zero-Shot) ---")
	for dr in ("i2t", "t2i"):
		zs_ov = all_results.get("zero_shot", {}).get(dr, {}).get("overall", {}).get(metric, {}).get("10")
		zs_hd = all_results.get("zero_shot", {}).get(dr, {}).get("head", {}).get(metric, {}).get("10")
		zs_tl = all_results.get("zero_shot", {}).get(dr, {}).get("rare", {}).get(metric, {}).get("10")
		print(f"\n  [{dr.upper()} @10]")
		print(
			f"  {'Strategy':<16} | {'Overall':>8} {'(vs ZS)':>13} | "
			f"{'Head':>8} {'(vs ZS)':>13} | {'Tail':>8} {'(vs ZS)':>13} | "
			f"{'Hd-Tl':>7} {'Hd/Tl':>7}"
		)
		print("  " + "-" * 108)
		for st in strats:
			ov = all_results.get(st, {}).get(dr, {}).get("overall", {}).get(metric, {}).get("10")
			hd = all_results.get(st, {}).get(dr, {}).get("head", {}).get(metric, {}).get("10")
			tl = all_results.get(st, {}).get(dr, {}).get("rare", {}).get(metric, {}).get("10")
			if ov is None and hd is None and tl is None:
				continue
			def _rel(v, z):
				if v is None or z is None or z <= 0:
					return f"{'n/a':>13}"
				return f"{v - z:+.3f} ({v / z:4.2f}x)"
			hd_tl_diff = f"{hd - tl:+.4f}" if (hd is not None and tl is not None) else "    n/a"
			hd_tl_ratio = f"{hd / tl:6.2f}x" if (hd is not None and tl is not None and tl > 0) else "    inf"
			print(
				f"  {st:<16} | "
				f"{(f'{ov:.4f}' if ov is not None else 'n/a'):>8} {_rel(ov, zs_ov):>13} | "
				f"{(f'{hd:.4f}' if hd is not None else 'n/a'):>8} {_rel(hd, zs_hd):>13} | "
				f"{(f'{tl:.4f}' if tl is not None else 'n/a'):>8} {_rel(tl, zs_tl):>13} | "
				f"{hd_tl_diff:>7} {hd_tl_ratio:>7}"
			)
	print("=" * 116)


def print_qualitative_debug_report(
	qualitative_results: Dict[str, Dict],
	i2t_strategies: List[str],
	t2i_strategies: List[str],
	train_label_freq: Optional[Dict[str, int]] = None,
	eval_split: str = "test",
	i2t_topk: int = 3,
	t2i_topk: int = 1,
) -> None:
	"""
	Print comprehensive per-sample and aggregate qualitative diagnostics for
	both I2T and T2I tail retrieval (exact GT ranks, tail-label ranks,
	first-hit gallery ranks, top-5 predictions, archive & title metadata).
	"""
	tfreq = train_label_freq or {}

	# ── 1) I2T DETAILED AUDIT ────────────────────────────────────────────────
	active_i2t = [s for s in i2t_strategies if s in qualitative_results]
	if active_i2t:
		ref_i2t = qualitative_results[active_i2t[0]]["i2t"]
		print("\n" + "=" * 116)
		print(f"[QUALITATIVE I2T DEBUG AUDIT — {eval_split.upper()} | Top-{i2t_topk} | Strategies: {active_i2t}]")
		print("=" * 116)

		strat_tot_hits = {s: 0 for s in active_i2t}
		strat_tail_hits = {s: 0 for s in active_i2t}
		strat_hit10_imgs = {s: 0 for s in active_i2t}
		strat_tail_hit10_imgs = {s: 0 for s in active_i2t}
		strat_best_tail_ranks = {s: [] for s in active_i2t}

		for qi, ref in enumerate(ref_i2t, 1):
			gt = ref.get("ground_truth", [])
			tail_gt = ref.get("tail_labels", [])
			tail_set = set(tail_gt)
			gt_fmt = [
				f"{lb} (f_tr={tfreq.get(lb, '?')}{', TAIL' if lb in tail_set else ''})"
				for lb in gt
			]
			print(f"\n[I2T Query {qi}/{len(ref_i2t)}] {os.path.basename(ref['image_path'])}")
			if ref.get("archive"):
				print(f"  Archive     : {ref['archive']}")
			if ref.get("title"):
				print(f"  Title       : {ref['title'][:140]}")
			print(f"  GT ({len(gt):>2} lbls): {', '.join(gt_fmt)}")
			print(f"  Tail GT     : {tail_gt}")

			for st in active_i2t:
				match = next(
					(x for x in qualitative_results[st]["i2t"] if x["image_path"] == ref["image_path"]),
					None,
				)
				if not match:
					continue
				preds = match["retrieved_labels"][:i2t_topk]
				scores = match["retrieved_scores"][:i2t_topk]
				gt_set = set(gt)
				formatted = []
				for lbl, sc in zip(preds, scores):
					is_hit = lbl in gt_set
					is_tail = lbl in tail_set
					tag = "TAIL-HIT" if (is_hit and is_tail) else ("HIT" if is_hit else "miss")
					if is_hit:
						strat_tot_hits[st] += 1
					if is_hit and is_tail:
						strat_tail_hits[st] += 1
					formatted.append(f"'{lbl}' ({sc:+.3f}, {tag})")
				tail_ranks = match.get("tail_label_ranks", {})
				gt_ranks = match.get("gt_label_ranks", {})
				gt_ranks_sorted = sorted(gt_ranks.items(), key=lambda kv: kv[1])
				best_gt_r = match.get("best_gt_rank")
				best_tail_r = match.get("best_tail_rank")
				if best_gt_r is not None and best_gt_r <= 10:
					strat_hit10_imgs[st] += 1
				if best_tail_r is not None:
					strat_best_tail_ranks[st].append(best_tail_r)
					if best_tail_r <= 10:
						strat_tail_hit10_imgs[st] += 1
				top10 = match.get("top10_labels", [])
				print(f"    {st:<14} Top-{i2t_topk}: " + " | ".join(formatted))
				print(
					f"                   best_GT_rank={best_gt_r} | tail_GT_ranks={tail_ranks} "
					f"| top4..10={top10[i2t_topk:10]}"
				)
				if gt_ranks_sorted:
					gt_r_str = ", ".join(f"{lb}:#{rk}" for lb, rk in gt_ranks_sorted)
					print(f"                   all_GT_ranks={gt_r_str}")

		n_slots = len(ref_i2t) * i2t_topk
		n_imgs = max(len(ref_i2t), 1)
		print("\n  --- I2T Qualitative Summary ---")
		for st in active_i2t:
			med_tr = float(np.median(strat_best_tail_ranks[st])) if strat_best_tail_ranks[st] else float("nan")
			print(
				f"    {st:<14}: P@{i2t_topk}={strat_tot_hits[st]:>2}/{n_slots} ({100.0*strat_tot_hits[st]/max(n_slots,1):5.1f}%) "
				f"| exact_tail_hits@{i2t_topk}={strat_tail_hits[st]} "
				f"| img_Hit@10={strat_hit10_imgs[st]}/{n_imgs} | tail_Hit@10={strat_tail_hit10_imgs[st]}/{n_imgs} "
				f"| median_best_tail_rank={med_tr:.1f}"
			)

	# ── 2) T2I DETAILED AUDIT ────────────────────────────────────────────────
	active_t2i = [s for s in t2i_strategies if s in qualitative_results]
	if active_t2i:
		ref_t2i = qualitative_results[active_t2i[0]]["t2i"]
		print("\n" + "=" * 116)
		print(f"[QUALITATIVE T2I DEBUG AUDIT — {eval_split.upper()} | Top-{t2i_topk} | Strategies: {active_t2i}]")
		print("=" * 116)

		strat_p1 = {s: 0 for s in active_t2i}
		strat_r5 = {s: 0 for s in active_t2i}
		strat_mrr = {s: [] for s in active_t2i}

		for qi, ref in enumerate(ref_t2i, 1):
			qlbl = ref["query_label"]
			print(
				f"\n[T2I Query {qi}/{len(ref_t2i)}] '{qlbl}' "
				f"(f_train={ref.get('train_freq', '?')}, test_gallery_positives={ref.get('test_gallery_positives', '?')})"
			)
			for st in active_t2i:
				match = next(
					(x for x in qualitative_results[st]["t2i"] if x["query_label"] == qlbl),
					None,
				)
				if not match:
					continue
				hit1 = bool(match["hits"][0]) if match.get("hits") else False
				top5_hits = match.get("top5_hits", match.get("hits", []))
				any_hit5 = any(top5_hits[:5])
				first_r = match.get("first_true_hit_rank")
				if hit1:
					strat_p1[st] += 1
				if any_hit5:
					strat_r5[st] += 1
				if first_r is not None and first_r > 0:
					strat_mrr[st].append(1.0 / first_r)
				img0 = os.path.basename(match["retrieved_paths"][0]) if match.get("retrieved_paths") else "N/A"
				sc0 = match["retrieved_scores"][0] if match.get("retrieved_scores") else float("nan")
				gt0 = match["retrieved_labels"][0] if match.get("retrieved_labels") else []
				arch0 = (match.get("retrieved_archives") or [""])[0]
				title0 = (match.get("retrieved_titles") or [""])[0]
				true_ranks_top5 = match.get("true_hit_ranks_top5", [])
				print(
					f"    {st:<14}: {'HIT ' if hit1 else 'MISS'} (s={sc0:+.3f}) | "
					f"1st_true_rank={str(first_r):<6} | true_pos_ranks[:5]={true_ranks_top5} "
					f"| top5_hits={sum(top5_hits[:5])}/5 | img={img0}"
				)
				if arch0 or title0:
					print(f"                    archive={arch0} | title={title0[:120]}")
				print(f"                    retrieved_GT={gt0}")
				top5_paths = match.get("top5_retrieved_paths", [])
				top5_scores = match.get("top5_retrieved_scores", [])
				top5_lbls = match.get("top5_retrieved_labels", [])
				if len(top5_paths) > 1:
					nbrs = []
					for rk_i in range(1, min(3, len(top5_paths))):
						h_tag = "HIT" if (rk_i < len(top5_hits) and top5_hits[rk_i]) else "miss"
						sc_i = top5_scores[rk_i] if rk_i < len(top5_scores) else float("nan")
						lb_i = (top5_lbls[rk_i] if rk_i < len(top5_lbls) else [])[:4]
						nbrs.append(f"#{rk_i+1}:{h_tag}({sc_i:+.3f})[{', '.join(lb_i)}]")
					print(f"                    next_top_candidates: " + " | ".join(nbrs))

		n_q = max(len(ref_t2i), 1)
		print("\n  --- T2I Qualitative Summary ---")
		for st in active_t2i:
			mrr = float(np.mean(strat_mrr[st])) if strat_mrr[st] else 0.0
			print(
				f"    {st:<14}: P@1={strat_p1[st]}/{n_q} ({100.0*strat_p1[st]/n_q:5.1f}%) "
				f"| Hit@5={strat_r5[st]}/{n_q} ({100.0*strat_r5[st]/n_q:5.1f}%) | MRR={mrr:.4f}"
			)
	print("=" * 116)

def _load_multiseed_quantitative_results(
	dataset_dir: str,
	column: str,
	eval_split: str = "test",
	protocol: str = "standard",
) -> Tuple[Dict[str, Dict], Dict[str, Dict], List[str]]:
	"""
	Aggregate per-K retrieval metrics (mean and sample std) across all available
	seed_*_{test_}performance.json files in <dataset_dir>/outputs/.
	"""
	outputs_dir = os.path.join(dataset_dir, "outputs")
	if eval_split == "test":
		pattern = os.path.join(outputs_dir, "seed_*_test_performance.json")
	else:
		pattern = os.path.join(outputs_dir, "seed_*_performance.json")

	seed_files = sorted(
		f for f in glob.glob(pattern)
		if (eval_split == "test" or not f.endswith("_test_performance.json"))
	)
	if not seed_files:
		return {}, {}, []

	loaded = []
	for sf in seed_files:
		with open(sf) as f:
			loaded.append(json.load(f))

	strategies = []
	for d in loaded:
		for st in d.get(column, {}).keys():
			if st not in strategies:
				strategies.append(st)

	mean_results: Dict[str, Dict] = {}
	std_results: Dict[str, Dict] = {}
	for st in strategies:
		per_seed_blocks = [
			d[column][st][protocol]
			for d in loaded
			if st in d.get(column, {}) and protocol in d[column][st]
		]
		if not per_seed_blocks:
			continue

		mean_st: Dict[str, Dict] = {}
		std_st: Dict[str, Dict] = {}
		for dr in ("i2t", "t2i"):
			mean_st[dr] = {}
			std_st[dr] = {}
			for tier in ("overall", "head", "rare"):
				mean_st[dr][tier] = {}
				std_st[dr][tier] = {}
				for metric in ("mAP", "Recall"):
					all_ks = sorted(
						{
							k
							for blk in per_seed_blocks
							for k in blk.get(dr, {}).get(tier, {}).get(metric, {}).keys()
						},
						key=lambda x: int(x),
					)
					if not all_ks:
						continue
					mean_st[dr][tier][metric] = {}
					std_st[dr][tier][metric] = {}
					for k in all_ks:
						vals = [
							float(blk[dr][tier][metric][k])
							for blk in per_seed_blocks
							if k in blk.get(dr, {}).get(tier, {}).get(metric, {})
						]
						if vals:
							mean_st[dr][tier][metric][k] = float(np.mean(vals))
							std_st[dr][tier][metric][k] = (
								float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
							)
		mean_results[st] = mean_st
		std_results[st] = std_st

	return mean_results, std_results, seed_files

def get_tail_only_samples(
	metadata_val_path: str,
	col: str,
	num_samples: int = 5,
	seed: int = 42,
	metadata_train_path: Optional[str] = None,
) -> Tuple[List[Dict], List[str]]:
	"""
	Sample exclusively from the tail distribution (bottom 20% by Train-only frequency).
	Frequencies are computed strictly from the training split (E2 leak-free protocol)
	when metadata_train_path exists; image/query sampling is restricted to metadata_val_path
	(typically the held-out test split under E3).
	"""
	local_rng = random.Random(seed)
	print(f"\n>> Getting {num_samples} Tail sample(s) for I2T & T2I")

	# ── Step 1: Compute label frequencies strictly from TRAIN split (E2) ─
	if metadata_train_path is None:
		cand_train = re.sub(r'_(val|test)\.csv$', '_train.csv', metadata_val_path)
		metadata_train_path = cand_train if os.path.exists(cand_train) else re.sub(r'_(val|test)\.csv$', '.csv', metadata_val_path)
	print(f"Computing label frequencies strictly from train split: {metadata_train_path}")

	all_labels_full = []
	for _, row in pd.read_csv(metadata_train_path, on_bad_lines='skip', low_memory=False).iterrows():
		try:
			all_labels_full.extend(ast.literal_eval(row[col]))
		except Exception:
			continue

	# sort_values(ascending=True): index 0 = rarest, index -1 = most frequent
	label_counts_full = pd.Series(all_labels_full).value_counts().sort_values(ascending=True)
	total_labels_full = len(label_counts_full)
	print(f"Train split: {total_labels_full} unique canonical labels")

	# ── Step 2: Build val-split image index ──────────────────────────────
	# label_to_images maps each canonical label → list of val images containing it.
	# This is used for I2T candidate pool construction.
	df_val = pd.read_csv(
		filepath_or_buffer=metadata_val_path,
		on_bad_lines='skip',
		low_memory=False,
	).sort_index()

	all_labels_val  = []
	label_to_images = {}
	for idx, row in df_val.iterrows():
		try:
			labels = sorted(ast.literal_eval(row[col]))
			all_labels_val.extend(labels)
			for label in labels:
				label_to_images.setdefault(label, []).append({
					'image_path': row['img_path'],
					'row_index':  idx,
					'all_labels': labels,
					'segment':    'tail',
				})
		except Exception:
			continue

	val_label_set = set(all_labels_val)
	print(
		f"Val split   : {len(val_label_set)} unique canonical labels "
		f"({len(val_label_set) / total_labels_full * 100:.1f}% of full vocab)"
	)
	print(f"Train-only  : {total_labels_full - len(val_label_set)} labels absent from val")

	# ── Step 3: Define tail tier with progressive fallback ────────────────
	# Start at bottom 20%. If fewer than num_samples val-present tail labels
	# exist (common for small datasets like SMU where rare labels land entirely
	# in training), widen the threshold progressively until enough are found.
	tail_labels      = []
	tail_labels_full = set()
	used_pct         = None

	for pct in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
		cutoff           = int(total_labels_full * pct)
		tail_labels_full = set(label_counts_full.iloc[:cutoff].index)   # rarest `cutoff` labels
		tail_labels      = sorted(tail_labels_full & val_label_set)
		used_pct         = pct
		if pct > 0.20:
			print(f"[WIDENING] bottom {pct*100:.0f}%\t{len(tail_labels_full)} labels total, {len(tail_labels)} val-present")
		
		if len(tail_labels) >= num_samples:
			break

	# Last-resort fallback: take the rarest val-present labels regardless of tier
	if len(tail_labels) < num_samples:
		print(
			f"[FALLBACK] Insufficient tail labels after widening — "
			f"using {num_samples * 4} rarest val-present labels"
		)
		tail_labels      = sorted(
			val_label_set,
			key=lambda l: label_counts_full.get(l, 0)
		)[:num_samples * 4]
		tail_labels_full = set(tail_labels)
		used_pct         = None   # marks that no standard tier was used

	# Diagnostics
	print(f"\nFrequency distribution around tail boundary (full dataset):")
	max_tail_freq    = label_counts_full[list(tail_labels_full)].max() if tail_labels_full else 0
	boundary_min     = max(1, max_tail_freq - 4)
	boundary_max     = max_tail_freq + 5
	boundary_counts  = label_counts_full[
		(label_counts_full >= boundary_min) & (label_counts_full <= boundary_max)
	]
	freq_distribution = boundary_counts.value_counts().sort_index()
	for freq, count in freq_distribution.items():
		marker = " ← tail boundary" if freq == max_tail_freq else ""
		print(f"  freq={freq:>4}: {count:>5} labels{marker}")

	head_start_freq = label_counts_full.iloc[int(total_labels_full * 0.8)]
	print(
		f"\nHead tier starts at freq ≥ {head_start_freq} "
		f"(top 20% of {total_labels_full} labels)"
	)
	print(
		f"Tail tier ends   at freq ≤ {max_tail_freq} "
		f"({'bottom ' + f'{used_pct*100:.0f}%' if used_pct else 'fallback'} "
		f"of {total_labels_full} labels)"
	)
	print(
		f"\nTail tier ({('bottom ' + f'{used_pct*100:.0f}%') if used_pct else 'fallback'}): "
		f"{len(tail_labels_full)} labels"
	)

	print(
		f"Tail labels present in val          : {len(tail_labels)} "
		f"({len(tail_labels) / max(len(tail_labels_full), 1) * 100:.1f}%)"
	)
	if tail_labels:
		print(
			f"Tail freq range (full dataset)      : "
			f"{label_counts_full[tail_labels].min()}–"
			f"{label_counts_full[tail_labels].max()}, "
			f"mean={label_counts_full[tail_labels].mean():.1f}"
		)

	# Sanity check: no high-frequency labels should have leaked into tail
	suspicious = [
		(l, label_counts_full[l])
		for l in tail_labels
		if label_counts_full[l] > 50
	]
	if suspicious:
		print(f"\n[WARNING] {len(suspicious)} tail labels have full-dataset freq > 50 "
			  f"— possible threshold issue:")
		for label, freq in sorted(suspicious, key=lambda x: -x[1])[:10]:
			print(f"  {label:<40} freq={freq}")
	else:
		print(f"[OK] Tail label frequencies look correct")

	# ── Step 5: I2T candidate pool ────────────────────────────────────────
	# Include any val image that contains at least one tail label.
	# Annotate each sample with which of its labels are tail labels.
	tail_label_set = set(tail_labels)
	candidate_pool = {}
	for label in tail_labels:
		for entry in sorted(label_to_images.get(label, []), key=lambda x: x['image_path']):
			candidate_pool.setdefault(entry['image_path'], entry)
	candidates = sorted(candidate_pool.values(), key=lambda x: x['image_path'])

	if len(candidates) >= num_samples:
		i2t_samples = local_rng.sample(candidates, num_samples)
	else:
		print(f"[WARNING] Only {len(candidates)} tail images available; using all.")
		i2t_samples = candidates

	i2t_samples = sorted(i2t_samples, key=lambda x: x['image_path'])
	for sample in i2t_samples:
		sample['tail_labels'] = [l for l in sample['all_labels'] if l in tail_label_set]

	# ── Step 6: T2I query labels ──────────────────────────────────────────
	# Sample from val-present tail labels only (guarantees a non-empty retrieval pool).
	if len(tail_labels) >= num_samples:
		t2i_samples = sorted(local_rng.sample(tail_labels, num_samples))
	else:
		print(f"[WARNING] Only {len(tail_labels)} tail labels available; using all.")
		t2i_samples = list(tail_labels)

	# ── Step 7: Print summary ─────────────────────────────────────────────
	print(f"\n{len(i2t_samples)} Query Images from Tail Distribution:")
	for s in i2t_samples:
		print(f"  {s['image_path']}")
		print(f"    All labels   : {s['all_labels']}")
		print(f"    Tail label(s): {s['tail_labels']}")

	print(f"\n{len(t2i_samples)} Query Labels from Tail Distribution: {t2i_samples}")
	print("-" * 130)

	return i2t_samples, t2i_samples

def get_top_k_strategies(
	results_json_path: Optional[str],
	top_k: int,
	distribution: str = "rare", # overall, head, rare
	metric_key: str = "mAP", # mAP, Recall
	k_value: int = 10,
	mode: str = "i2t", # i2t, t2i
	all_results: Optional[Dict[str, Dict]] = None,
	pth_dir: Optional[str] = None,
	preferred_seed: int = 42,
) -> Tuple[List[str], List[str]]:

	assert mode in ["i2t", "t2i"], f"Invalid mode: {mode}"
	assert distribution in ["overall", "head", "rare"], f"Invalid distribution: {distribution}"
	assert metric_key in ["mAP", "Recall"], f"Invalid metric_key: {metric_key}"

	if all_results is None:
		if not results_json_path or not os.path.exists(results_json_path):
			print(f"WARNING: {results_json_path} not found.")
			return [], []
		with open(results_json_path) as f:
			all_results = json.load(f)

	direction = mode.lower()   # "i2t" or "t2i"
	scores = {}
	used_k = str(k_value)
	# Pick nearest available K if exact k_value (e.g. 3) is absent from saved metrics (e.g. {1,5,10,20})
	sample_m = next(iter(all_results.values()), {})
	avail_ks = list(sample_m.get(direction, {}).get(distribution, {}).get(metric_key, {}).keys())
	if avail_ks and used_k not in avail_ks:
		used_k = "10" if "10" in avail_ks else min(avail_ks, key=lambda x: abs(int(x) - int(k_value)))
		print(f"  [INFO] k={k_value} not in saved keys {avail_ks}; ranking by k={used_k} instead.")

	print(f"\n>> Ranking {len(all_results)} strategies — {direction.upper()} {distribution} {metric_key}@{used_k}")
	for strategy, metrics in all_results.items():
		try:
			scores[strategy] = metrics[direction][distribution][metric_key][used_k]
		except KeyError:
			scores[strategy] = -1.0
	
	sorted_strategies = sorted(scores, key=scores.get, reverse=True)[:top_k]
	print(f"\nTop-{len(sorted_strategies)} ({direction.upper()} {distribution}):")
	for i, s in enumerate(sorted_strategies):
		print(f"  {i+1}. {s:<20} ({metric_key}@{used_k}: {scores[s]:.4f})")
	print("-" * 60)

	if pth_dir is None and results_json_path:
		pth_dir = os.path.dirname(results_json_path)

	checkpoints = []
	seed_tag = f"seed_{preferred_seed}"
	all_pths = sorted(f for f in os.listdir(pth_dir) if f.endswith('.pth')) if pth_dir and os.path.isdir(pth_dir) else []
	
	for strategy in sorted_strategies:
		matches = []
		for f in all_pths:
			detected_strategy, _ = _parse_checkpoint_strategy(f)
			if detected_strategy == strategy:
				matches.append(f)

		valid_match = next((f for f in matches if seed_tag in f), matches[0] if matches else None)
		if valid_match:
			checkpoints.append(os.path.join(pth_dir, valid_match))
		else:
			print(f"WARNING: no checkpoint for '{strategy}' in {pth_dir}")
	return sorted_strategies, checkpoints

def run_qualitative_retrieval(
	model: torch.nn.Module,
	i2t_samples: List[Dict],
	t2i_samples: List[str],
	class_names: List[str],
	val_image_labels: Dict[str, List[str]],
	preprocess,
	device: torch.device,
	i2t_topk: int = 3,
	t2i_topk: int = 1,
	canonical_class_names: List[str] = None,
	probe_train_freq: Optional[dict] = None,
	train_label_freq: Optional[Dict[str, int]] = None,
	val_image_meta: Optional[Dict[str, Dict[str, str]]] = None,
	temperature: float = 0.07,
	text_batch_size: int = 256,   # chunk size for text encoding
	image_batch_size: int = 32,   # chunk size for image encoding
	verbose: bool = False,
) -> Dict:

	model.eval()

	is_probe = hasattr(model, 'probe') and hasattr(model, 'clip_model')
	is_tip = hasattr(model, 'tip_adapter')
	img_meta = val_image_meta or {}
	tfreq = train_label_freq or {}

	if is_probe:
		print(
			f"[qualitative] Probe detected — using trained W ({model.probe.weight.shape}) "
			f"and bias ({model.probe.bias.shape if model.probe.bias is not None else None})."
		)
		all_text_embeds = torch.nn.functional.normalize(model.probe.weight.detach().float(), dim=-1).cpu()
		label_vocab = canonical_class_names if canonical_class_names is not None else class_names

		if probe_train_freq is not None and canonical_class_names is not None:
			active_indices = torch.tensor([
				i for i, name in enumerate(canonical_class_names)
				if probe_train_freq.get(name, 0) > 0
			], dtype=torch.long)
			all_text_embeds_active = all_text_embeds[active_indices]
			label_vocab_active     = [canonical_class_names[i] for i in active_indices.tolist()]
			print(
				f"[qualitative] Probe active classes: {len(active_indices)}/{len(canonical_class_names)} "
				f"(excluded {len(canonical_class_names)-len(active_indices)} zero-freq classes)"
			)
		else:
			active_indices         = None
			all_text_embeds_active = all_text_embeds
			label_vocab_active     = label_vocab
	elif is_tip:
		print(
			f"[qualitative] Tip-Adapter detected — using logit-space cache head "
			f"(keys={tuple(model.tip_adapter.cache_keys.shape)}, "
			f"alpha={model.tip_adapter.alpha.item():.3f}, beta={model.tip_adapter.beta.item():.3f})."
		)
		all_text_embeds = model.tip_adapter.text_features.detach().float().cpu()
		label_vocab = class_names
		all_text_embeds_active = all_text_embeds
		label_vocab_active = label_vocab
	else:
		all_text_embeds = []
		for start in range(0, len(class_names), text_batch_size):
			chunk = class_names[start: start + text_batch_size]
			with torch.no_grad():
				tokens = clip.tokenize(chunk, truncate=True).to(device)
				chunk_embeds = torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=-1)
			all_text_embeds.append(chunk_embeds.cpu())
			del tokens, chunk_embeds
			torch.cuda.empty_cache()

		all_text_embeds = torch.cat(all_text_embeds, dim=0)
		label_vocab = class_names
		all_text_embeds_active = all_text_embeds
		label_vocab_active = label_vocab

	vocab_to_idx = {name: idx for idx, name in enumerate(label_vocab_active)}

	# ── I2T retrieval + full exact GT / tail-label rank diagnostics ──────────
	i2t_results = []
	for sample in i2t_samples:
		img = Image.open(sample['image_path']).convert('RGB')
		image = preprocess(img).unsqueeze(0).to(device)
		with torch.no_grad():
			img_embed = torch.nn.functional.normalize(model.encode_image(image).float(), dim=-1)
			if is_tip:
				sims = model.tip_adapter(img_embed).squeeze(0).cpu()
			elif is_probe:
				logits = (model.probe(img_embed) / temperature).squeeze(0).cpu()
				sims = logits[active_indices] if active_indices is not None else logits
			else:
				sims = (img_embed.cpu() @ all_text_embeds_active.T).squeeze(0)  # [C_active]

		order = torch.argsort(sims, descending=True)
		rank_of_idx = torch.empty_like(order)
		rank_of_idx[order] = torch.arange(1, len(order) + 1)

		topk_idx = order[:i2t_topk].tolist()
		top10_idx = order[:min(10, len(order))].tolist()
		gt_labels = list(sample['all_labels'])
		tail_labels = list(sample.get('tail_labels', []))

		gt_ranks = {
			lb: int(rank_of_idx[vocab_to_idx[lb]].item())
			for lb in gt_labels if lb in vocab_to_idx
		}
		tail_ranks = {
			lb: int(rank_of_idx[vocab_to_idx[lb]].item())
			for lb in tail_labels if lb in vocab_to_idx
		}
		meta = img_meta.get(sample['image_path'], {})

		i2t_results.append(
			{
				'image_path':       sample['image_path'],
				'ground_truth':     gt_labels,
				'tail_labels':      tail_labels,
				'segment':          sample['segment'],
				'archive':          meta.get('archive', ''),
				'title':            meta.get('title', ''),
				'retrieved_labels': [label_vocab_active[j] for j in topk_idx],
				'retrieved_scores': [float(sims[j].item()) for j in topk_idx],
				'top10_labels':     [label_vocab_active[j] for j in top10_idx],
				'top10_scores':     [float(sims[j].item()) for j in top10_idx],
				'gt_label_ranks':   gt_ranks,
				'tail_label_ranks': tail_ranks,
				'best_gt_rank':     min(gt_ranks.values()) if gt_ranks else None,
				'best_tail_rank':   min(tail_ranks.values()) if tail_ranks else None,
			}
		)
		del image, img_embed
		torch.cuda.empty_cache()

	# ── T2I: tail label → full eval gallery retrieval + exact first-hit rank ─
	all_val_image_paths = list(val_image_labels.keys())
	all_img_embeds = []   # accumulate on CPU
	for start in range(0, len(all_val_image_paths), image_batch_size):
		batch_paths = all_val_image_paths[start : start + image_batch_size]
		imgs = torch.stack(
			[
				preprocess(Image.open(p).convert('RGB'))
				for p in batch_paths
			]
		).to(device)
		with torch.no_grad():
			embs = torch.nn.functional.normalize(model.encode_image(imgs).float(), dim=-1)

		all_img_embeds.append(embs.cpu())

		del imgs, embs
		torch.cuda.empty_cache()

	all_img_embeds = torch.cat(all_img_embeds, dim=0)  # [N_eval, D] on CPU

	if is_probe or is_tip:
		label_to_embed_idx = {name: i for i, name in enumerate(label_vocab_active)}

	tip_val_logits = None
	if is_tip:
		tip_chunks = []
		with torch.no_grad():
			for start in range(0, all_img_embeds.shape[0], 512):
				chunk_f = all_img_embeds[start : start + 512].to(device)
				tip_chunks.append(model.tip_adapter(chunk_f).cpu())
		tip_val_logits = torch.cat(tip_chunks, dim=0)  # [N_eval, C]

	# Precompute lowercase label sets per gallery image for fast positive-rank audit
	gallery_lower_sets = [
		{lb.lower() for lb in val_image_labels.get(p, [])}
		for p in all_val_image_paths
	]

	t2i_results = []
	for query_label in t2i_samples:
		if is_tip and query_label in label_to_embed_idx:
			idx = label_to_embed_idx[query_label]
			sims = tip_val_logits[:, idx]
		elif is_probe:
			if query_label in label_to_embed_idx:
				idx = label_to_embed_idx[query_label]
				txt_embed = all_text_embeds_active[idx].unsqueeze(0)
			else:
				print(f"  [probe T2I] '{query_label}' not in active vocab — falling back to ZS text encoder")
				with torch.no_grad():
					token = clip.tokenize([query_label], truncate=True).to(device)
					txt_embed = torch.nn.functional.normalize(model.clip_model.encode_text(token).float(), dim=-1).cpu()
			sims = (txt_embed @ all_img_embeds.T).squeeze(0)
		else:
			with torch.no_grad():
				token = clip.tokenize([query_label], truncate=True).to(device)
				txt_embed = torch.nn.functional.normalize(model.encode_text(token).float(), dim=-1).cpu()
			sims = (txt_embed @ all_img_embeds.T).squeeze(0)

		q_low = query_label.lower()
		order = torch.argsort(sims, descending=True)
		topk_idx = order[:t2i_topk].tolist()
		top5_idx = order[:min(5, len(order))].tolist()

		# Compute exact 1-based gallery ranks of all true positive images
		pos_indices = [i for i, lset in enumerate(gallery_lower_sets) if q_low in lset]
		if pos_indices:
			rank_of_img = torch.empty_like(order)
			rank_of_img[order] = torch.arange(1, len(order) + 1)
			pos_ranks = sorted(int(rank_of_img[pi].item()) for pi in pos_indices)
			first_hit_rank = pos_ranks[0]
		else:
			pos_ranks = []
			first_hit_rank = None

		t2i_results.append(
			{
				'query_label':            query_label,
				'train_freq':             int(tfreq[query_label]) if query_label in tfreq else None,
				'test_gallery_positives': len(pos_indices),
				'first_true_hit_rank':    first_hit_rank,
				'true_hit_ranks_top5':    pos_ranks[:5],
				'retrieved_paths':        [all_val_image_paths[j] for j in topk_idx],
				'retrieved_scores':       [float(sims[j].item()) for j in topk_idx],
				'retrieved_labels':       [val_image_labels.get(all_val_image_paths[j], []) for j in topk_idx],
				'retrieved_archives':     [img_meta.get(all_val_image_paths[j], {}).get('archive', '') for j in topk_idx],
				'retrieved_titles':       [img_meta.get(all_val_image_paths[j], {}).get('title', '') for j in topk_idx],
				'hits':                   [q_low in gallery_lower_sets[j] for j in topk_idx],
				'top5_retrieved_paths':   [all_val_image_paths[j] for j in top5_idx],
				'top5_retrieved_scores':  [float(sims[j].item()) for j in top5_idx],
				'top5_retrieved_labels':  [val_image_labels.get(all_val_image_paths[j], []) for j in top5_idx],
				'top5_hits':              [q_low in gallery_lower_sets[j] for j in top5_idx],
			}
		)

	if verbose:
		print(f"{len(i2t_results)} {type(i2t_results)} i2t_results")
		print(f"{len(t2i_results)} {type(t2i_results)} t2i_results")

	return {'i2t': i2t_results, 't2i': t2i_results}

def _load_models(
	checkpoint_path: str,
	model_architecture: str,
	device: torch.device,
	dataset_directory: str,
	validation_loader: torch.utils.data.DataLoader,
	class_names: List[str],
	column: str = "multimodal_canonical_labels",
	verbose: bool = False,
):
	fine_tuned_models = {}
	ft_start = time.time()
	probe_class_names = None   # populated only for probe strategy
	probe_train_freq = None

	strategy, params = _parse_checkpoint_strategy(checkpoint_path)
	print(f"\nStrategy: {strategy} Params: {params}")
	print(f"Loading {checkpoint_path}")

	# Fresh base model for each checkpoint
	base_model, _ = clip.load(
		name=model_architecture,
		device=device,
		download_root=get_model_directory(path=dataset_directory),
	)
	base_model = base_model.float()
	base_model.name = model_architecture

	try:
		if strategy == "zero_shot":
			ft_model = base_model
		elif strategy in ("lora", "lora_plus", "dora", "rslora"):
			rank    = params.get("lora_rank")
			alpha   = params.get("lora_alpha")
			dropout = params.get("lora_dropout")

			ft_model = get_injected_peft_clip(
				clip_model=base_model,
				method=strategy,
				rank=rank,
				alpha=alpha,
				dropout=dropout,
				lora_plus_lambda=params.get("lora_plus_lambda"),
				target_text_modules=[],
				target_vision_modules=["in_proj", "out_proj", "c_fc", "c_proj"],
				verbose=verbose,
			)
		elif strategy in ("ia3", "vera"):
			rank    = params.get("lora_rank")
			alpha   = params.get("lora_alpha")
			dropout = params.get("lora_dropout")
			ft_model = get_injected_peft_clip(
					clip_model=base_model,
					method=strategy,
					rank=rank,
					alpha=alpha,
					dropout=dropout,
					target_text_modules=[],
					target_vision_modules=["in_proj", "out_proj", "c_fc", "c_proj"],
					verbose=verbose,
			)
		elif strategy in ("clip_adapter_v", "clip_adapter_t", "clip_adapter_vt"):
				bottleneck_dim = params.get("bottleneck_dim")
				activation = params.get("activation")
				ft_model = get_adapter_peft_clip(
					clip_model=base_model,
					method=strategy,
					bottleneck_dim=bottleneck_dim,
					activation=activation,
					verbose=verbose,
				)
		elif strategy in ("tip_adapter", "tip_adapter_f"):
			ft_model = get_adapter_peft_clip(
				clip_model=base_model,
				method=strategy,
				bottleneck_dim=None,
				activation=None,
				initial_beta=params.get("init_beta", 5.5),
				initial_alpha=params.get("init_alpha", 1.0),
				verbose=verbose,
			)
			# Peek at checkpoint to resize dynamic cache tensors before load_state_dict
			checkpoint = torch.load(checkpoint_path, map_location=device)
			state_dict = checkpoint.get('model_state_dict', checkpoint)

			if "tip_adapter.cache_keys" in state_dict:
				ck_shape = state_dict["tip_adapter.cache_keys"].shape
				cv_shape = state_dict["tip_adapter.cache_values"].shape
				tf_shape = state_dict["tip_adapter.text_features"].shape
				adapter_module = ft_model.tip_adapter
				if adapter_module.trainable_keys:
					adapter_module.cache_keys = torch.nn.Parameter(
						torch.zeros(ck_shape, device=device, dtype=torch.float32),
						requires_grad=False,
					)
				else:
					adapter_module.cache_keys = torch.zeros(ck_shape, device=device, dtype=torch.float32)
				adapter_module.cache_values = torch.zeros(cv_shape, device=device, dtype=torch.float32)
				adapter_module.text_features = torch.zeros(tf_shape, device=device, dtype=torch.float32)
				if verbose:
					print(
						f"  Resized Tip-Adapter cache buffers: keys={tuple(ck_shape)}, "
						f"values={tuple(cv_shape)}, text_features={tuple(tf_shape)}"
					)
			del checkpoint, state_dict
		elif strategy == "probe":
			# ── Peek at checkpoint to get the correct probe output size ──────────
			_ckpt = torch.load(checkpoint_path, map_location=device)
			_sd   = _ckpt.get('model_state_dict', _ckpt)
			# probe weight shape: [num_classes, feature_dim]
			probe_weight_key = next(
					(k for k in _sd if k.endswith('probe.weight') or k.endswith('probe.bias')), 
					None
			)
			if probe_weight_key and probe_weight_key.endswith('probe.weight'):
					ckpt_num_classes = _sd[probe_weight_key].shape[0]
					if verbose:
							print(f"  Checkpoint probe output size: {ckpt_num_classes}")
			else:
					# Fallback: derive from validation loader
					ckpt_num_classes = None
					if verbose:
							print("  Could not detect probe size from checkpoint — using validation loader")
			del _ckpt, _sd  # free memory before building model

			ft_model = get_probe_clip(
				clip_model=base_model,
				validation_loader=validation_loader,
				device=device,
				num_classes_override=ckpt_num_classes, # checkpoint size
				verbose=verbose,
			)
		elif strategy == "full":
			ft_model = base_model  # weights loaded directly below
		else:
			print(f"  [SKIP] Unknown strategy '{strategy}' for {checkpoint_path}")
			return {}, None, None

		ft_model = ft_model.to(device).float()
		ft_model.name = model_architecture
		ft_model = _load_checkpoint_into_model(
			model=ft_model, 
			ft_path=checkpoint_path, 
			device=device, 
			verbose=verbose
		)

		# Probe W-matrix geometry diagnostics
		if strategy == "probe" and hasattr(ft_model, "probe"):
			W_raw = ft_model.probe.weight.detach().float()
			W     = torch.nn.functional.normalize(W_raw, dim=-1)
			C, D  = W.shape
			
			# Reconstruct canonical class names from dataset metadata
			full_meta_path = os.path.join(
				dataset_directory,
				"metadata_multi_label_multimodal.csv",
			)
			train_meta_path = os.path.join(
				dataset_directory,
				"metadata_multi_label_multimodal_train.csv",
			)

			canonical_vocab = set()
			for _, row in pd.read_csv(full_meta_path, on_bad_lines='skip', low_memory=False).iterrows():
					try:
							canonical_vocab.update(ast.literal_eval(row[column]))
					except Exception:
							continue
			probe_class_names = sorted(canonical_vocab)[:C]
			print(f"  [probe] Reconstructed {len(probe_class_names)} canonical class names from {full_meta_path} ({column})")

			# Training frequencies from train split only
			all_train_labels = []
			for _, row in pd.read_csv(train_meta_path, on_bad_lines='skip', low_memory=False).iterrows():
					try:
							all_train_labels.extend(ast.literal_eval(row[column]))
					except Exception:
							continue
			probe_train_freq = pd.Series(all_train_labels).value_counts()
			print(f"  [probe] Train frequency computed from {len(probe_train_freq)} unique canonical classes")

			inter_sim = W @ W.T
			mask      = ~torch.eye(C, dtype=torch.bool, device=W.device)
			off_diag  = inter_sim[mask]
			print(f"\n[PROBE DIAGNOSTICS] W shape: [{C} classes × {D} dims]")
			print(f"  Inter-row cosine sim : mean={off_diag.mean():.4f}  "
						f"std={off_diag.std():.4f}  max={off_diag.max():.4f}")
			print(f"  (Healthy: mean≈0.0, std≈0.3 | Collapsed: mean>0.8, std<0.05)")
			raw_norms = W_raw.norm(dim=-1)
			print(f"  Raw W row norms      : mean={raw_norms.mean():.4f}  "
						f"std={raw_norms.std():.4f}  "
						f"min={raw_norms.min():.4f}  max={raw_norms.max():.4f}")
			print(f"  (Healthy: high std | Collapsed: all norms similar, low std)")
			try:
					_, S, _ = torch.svd(W)
					cumvar  = (S / S.sum()).cumsum(0)
					dims_90 = int((cumvar < 0.90).sum().item()) + 1
					dims_99 = int((cumvar < 0.99).sum().item()) + 1
					print(f"  Effective rank       : "
								f"{dims_90} dims → 90% variance, "
								f"{dims_99} dims → 99% variance")
					print(f"  (Healthy: 50+ dims for 90% | Collapsed: 1–5 dims for 90%)")
			except Exception as e:
					print(f"  [SVD failed: {e}]")
			# 4. Drift from zero-shot initialization
			try:
					zs_embeds = []
					with torch.no_grad():
							for start in range(0, len(probe_class_names), 64):
									chunk  = probe_class_names[start: start + 64]
									tokens = clip.tokenize(chunk, truncate=True).to(device)
									zs_chunk = torch.nn.functional.normalize(
											ft_model.clip_model.encode_text(tokens).float(), dim=-1
									).cpu()
									zs_embeds.append(zs_chunk)
					zs_embeds     = torch.cat(zs_embeds, dim=0)          # [C, D]
					W_norm        = torch.nn.functional.normalize(W_raw.cpu(), dim=-1)
					per_class_sim = (W_norm * zs_embeds).sum(dim=-1)     # [C]
					print(f"  ZS init alignment    : mean={per_class_sim.mean():.4f}  "
								f"std={per_class_sim.std():.4f}  "
								f"min={per_class_sim.min():.4f}  max={per_class_sim.max():.4f}")
					print(f"  (mean≈1.0 = no learning | mean<0.5 = significant drift)")
					del zs_embeds, W_norm, per_class_sim
			except Exception as e:
					print(f"  [ZS alignment failed: {e}]")
			# del W_raw, W, inter_sim, mask, off_diag, raw_norms
			print()

			# 5. Per-tier drift analysis — requires label frequency info
			# Add inside the probe diagnostics block, after ZS alignment
			try:
					# Recompute per_class_sim before this block (or keep it in scope)
					zs_embeds_check = []
					with torch.no_grad():
							for start in range(0, len(probe_class_names), 64):
									chunk  = probe_class_names[start: start + 64]
									tokens = clip.tokenize(chunk, truncate=True).to(device)
									zs_chunk = torch.nn.functional.normalize(
											ft_model.clip_model.encode_text(tokens).float(), dim=-1
									).cpu()
									zs_embeds_check.append(zs_chunk)
					zs_embeds_check = torch.cat(zs_embeds_check, dim=0)
					W_norm_check    = torch.nn.functional.normalize(W_raw.cpu(), dim=-1)
					per_class_sim   = (W_norm_check * zs_embeds_check).sum(dim=-1)  # [C]
					# Sort by alignment score to find which classes drifted most/least
					sorted_idx   = per_class_sim.argsort()                  # ascending = most drifted first
					most_drifted = [(probe_class_names[i], per_class_sim[i].item()) for i in sorted_idx[:5]]
					least_drifted= [(probe_class_names[i], per_class_sim[i].item()) for i in sorted_idx[-5:]]
					print(f"  Most drifted classes (learned most from data):")
					for name, sim in most_drifted:
							print(f"    {name:<30} ZS-align={sim:.4f}")
					print(f"  Least drifted classes (stayed close to ZS init):")
					for name, sim in least_drifted:
							print(f"    {name:<30} ZS-align={sim:.4f}")
					del zs_embeds_check, W_norm_check, per_class_sim, sorted_idx
			except Exception as e:
					print(f"  [Per-tier drift failed: {e}]")

			# 6. Cross-reference drift with training frequency
			try:
					# Load training label frequencies from the loss masks
					# (already computed during training via compute_loss_masks)
					# Alternative: recompute from train_loader directly
					train_metadata = pd.read_csv(
							os.path.join(dataset_directory, "metadata_multi_label_multimodal_train.csv"),
							on_bad_lines='skip',
							low_memory=False,
					)
					all_train_labels = []
					for _, row in train_metadata.iterrows():
							try:
									labels = sorted(ast.literal_eval(row[column]))
									all_train_labels.extend(labels)
							except Exception:
									continue
					print(f"\n  Drift vs. frequency cross-reference:")
					print(f"  {'Class':<30} {'ZS-align':>10} {'Train freq':>12} {'Tier':>8}")
					print(f"  {'-'*62}")
					# Recompute per_class_sim for all probe classes
					zs_tmp = []
					with torch.no_grad():
							for start in range(0, len(probe_class_names), 64):
									chunk  = probe_class_names[start: start + 64]
									tokens = clip.tokenize(chunk, truncate=True).to(device)
									zs_chunk = torch.nn.functional.normalize(
											ft_model.clip_model.encode_text(tokens).float(), dim=-1
									).cpu()
									zs_tmp.append(zs_chunk)
					zs_tmp  = torch.cat(zs_tmp, dim=0)
					W_tmp   = torch.nn.functional.normalize(W_raw.cpu(), dim=-1)
					sim_all = (W_tmp * zs_tmp).sum(dim=-1)  # [C]
					# Show top-5 most drifted with their frequencies
					sorted_idx = sim_all.argsort()
					for idx in sorted_idx[:10]:
							cname = probe_class_names[idx]
							freq  = probe_train_freq.get(cname, 0)
							total = len(all_train_labels)
							n_classes = len(probe_train_freq)
							pct_rank  = (probe_train_freq.rank(ascending=False).get(cname, n_classes)) / n_classes
							tier = "head" if pct_rank <= 0.2 else ("tail" if pct_rank >= 0.8 else "torso")
							print(f"  {cname:<30} {sim_all[idx].item():>10.4f} {freq:>12} {tier:>8}")
					del zs_tmp, W_tmp, sim_all, sorted_idx
			except Exception as e:
					print(f"  [Drift-frequency cross-ref failed: {e}]")


			# Extended: full drift-frequency table saved to file
			try:
					zs_full = []
					with torch.no_grad():
						for start in range(0, len(probe_class_names), 64):
							chunk  = probe_class_names[start: start + 64]
							tokens = clip.tokenize(chunk, truncate=True).to(device)
							zs_chunk = torch.nn.functional.normalize(ft_model.clip_model.encode_text(tokens).float(), dim=-1).cpu()
							zs_full.append(zs_chunk)
					zs_full  = torch.cat(zs_full, dim=0)
					W_tmp    = torch.nn.functional.normalize(W_raw.cpu(), dim=-1)
					sim_all  = (W_tmp * zs_full).sum(dim=-1)   # [C]
					
					# Build full table
					rows = []
					for idx in range(len(probe_class_names)):
							cname    = probe_class_names[idx]
							freq     = probe_train_freq.get(cname, 0)
							n_classes = len(probe_train_freq)
							rank     = probe_train_freq.rank(ascending=False).get(cname, n_classes)
							pct_rank = rank / n_classes
							tier     = "head" if pct_rank <= 0.2 else ("tail" if pct_rank >= 0.8 else "torso")
							rows.append({
									'class':      cname,
									'zs_align':   sim_all[idx].item(),
									'probe_train_freq': freq,
									'tier':       tier,
									'pct_rank':   pct_rank,
							})
					df_drift = pd.DataFrame(rows).sort_values('zs_align')

					# Summary statistics per tier
					print(f"\n  Drift summary by tier:")
					print(f"  {'Tier':<8} {'N':>5} {'mean ZS-align':>15} {'mean freq':>12} {'zero-freq classes':>18}")
					print(f"  {'-'*60}")
					for tier in ['head', 'torso', 'tail']:
						sub = df_drift[df_drift['tier'] == tier]
						zero_freq = (sub['probe_train_freq'] == 0).sum()
						print(
							f"  {tier:<8} {len(sub):>5} {sub['zs_align'].mean():>15.4f} "
							f"{sub['probe_train_freq'].mean():>12.1f} {zero_freq:>18}"
						)
					
					# Save full table
					drift_csv = os.path.join(
						os.path.dirname(checkpoint_path),
						"inference",
						"probe_drift_analysis.csv"
					)
					df_drift.to_csv(drift_csv, index=False)
					print(f"\n  Full drift table saved → {drift_csv}")
					viz.plot_semantic_drift_analysis(
						csv_path=drift_csv,
						output_dir=os.path.join(os.path.dirname(checkpoint_path), "inference"),
					)
					del zs_full, W_tmp, sim_all
			except Exception as e:
					print(f"  [Full drift table failed: {e}]")


		# Use strategy as key — append index if duplicate (e.g. two lora checkpoints)
		key = strategy
		if key in fine_tuned_models:
			key = f"{strategy}_{i}"
		fine_tuned_models[key] = ft_model
		print(f"[OK] Loaded {key} in {time.time()-ft_start:.1f}s")
	except Exception as e:
		print(f"[ERROR] Failed to load {checkpoint_path}: {e}")
		return {}, None, None

	return fine_tuned_models, probe_class_names, probe_train_freq.to_dict() if probe_train_freq is not None else None

def run_inference(
	pth_files_directory: str,
	model_architecture: str,
	metadata_csv: str,
	device: torch.device,
	batch_size: int,
	num_workers: int,
	dataset_dir: str,
	inference_dir: str,
	i2t_topk: int = 3,
	t2i_topk: int = 1,
	temperature: float = 0.07,
	eval_split: str = "test",
	quantitative_only: bool = False,
	from_qualitative_json: Optional[str] = None,
	seed: int = 42,
	column: Optional[str] = None,
	verbose: bool = True,
):
	dataset_name = os.path.basename(dataset_dir)
	if not column:
		base = os.path.basename(pth_files_directory)
		column = os.path.basename(os.path.dirname(pth_files_directory)) if re.match(r'^seed_\d+$', base) else base

	# list of all available checkpoints in directory of file.pth:
	available_checkpoints = glob.glob(os.path.join(pth_files_directory, "*.pth"))
	if not quantitative_only and not from_qualitative_json:
		assert len(available_checkpoints) > 0, f"No checkpoints found in {pth_files_directory}"

	if verbose and available_checkpoints:
		print(f"\n{len(available_checkpoints)} Available checkpoints:")
		for i, ft_path in enumerate(sorted(available_checkpoints)):
			print(f"Checkpoint[{i}]: {ft_path}")

	# ['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
	# print(clip.available_models()) # ViT-[size]/[patch_size][@resolution] or RN[depth]x[width_multiplier]
	print(f"\n{model_architecture} configuration:")
	model_config = clip.get_config(architecture=model_architecture)
	print(json.dumps(model_config, indent=4, ensure_ascii=False))

	####################################### Quantitative Analysis #######################################
	if verbose:
		print(f"\nQuantitative Analysis (eval_split={eval_split})")

	results_json_path = os.path.join(pth_files_directory, f"retrieval_metrics_accumulated.json")
	all_results, all_results_std, seed_files = _load_multiseed_quantitative_results(
		dataset_dir=dataset_dir,
		column=column,
		eval_split=eval_split,
		protocol="standard",
	)
	if all_results:
		print(
			f"[MULTI-SEED {eval_split.upper()}] Aggregated {len(all_results)} methods "
			f"across {len(seed_files)} seed file(s): {[os.path.basename(s) for s in seed_files]}"
		)
		for _metric_name in ("mAP", "Recall"):
			print_quantitative_debug_report(
				all_results=all_results,
				all_results_std=all_results_std,
				eval_split=eval_split,
				metric=_metric_name,
			)
		viz.plot_quantitative_retrieval(
			all_results=all_results,
			all_results_std=all_results_std,
			output_dir=inference_dir,
			dataset_name=dataset_name,
			adaptive_ylim=True,
			print_summary=True,
		)
	elif os.path.exists(results_json_path):
		print(f"[FALLBACK] Multi-seed {eval_split} JSONs not found; reading {results_json_path}")
		with open(results_json_path) as f:
			all_results = json.load(f)

		print(f"{len(all_results)} methods: {list(all_results.keys())}")
		for _metric_name in ("mAP", "Recall"):
			print_quantitative_debug_report(
				all_results=all_results,
				all_results_std=None,
				eval_split=eval_split,
				metric=_metric_name,
			)
		viz.plot_quantitative_retrieval(
			all_results=all_results,
			output_dir=inference_dir,
			dataset_name=dataset_name,
			adaptive_ylim=True,
			print_summary=True,
		)
	else:
		print(f"WARNING: Neither multi-seed {eval_split} JSONs nor {results_json_path} found. Skipping plotting...")

	if quantitative_only:
		print(f"[DONE] --quantitative_only enabled; plots saved to {inference_dir}")
		return

	# Fast CPU-only replot mode from cached qualitative JSON
	if from_qualitative_json:
		print(f"\n[CACHE REPLOT] Loading cached qualitative results from: {from_qualitative_json}")
		with open(from_qualitative_json, "r", encoding="utf-8") as cf:
			cache_payload = json.load(cf)
		qualitative_results = cache_payload["qualitative_results"]
		i2t_strategies = cache_payload["i2t_strategies"]
		t2i_strategies = cache_payload["t2i_strategies"]
		train_label_freq = cache_payload.get("train_label_freq", {})
		print_qualitative_debug_report(
			qualitative_results=qualitative_results,
			i2t_strategies=i2t_strategies,
			t2i_strategies=t2i_strategies,
			train_label_freq=train_label_freq,
			eval_split=cache_payload.get("eval_split", eval_split),
			i2t_topk=i2t_topk,
			t2i_topk=t2i_topk,
		)
		viz.plot_qualitative_retrieval_i2t(
			results_by_strategy={s: qualitative_results[s] for s in i2t_strategies if s in qualitative_results},
			output_dir=inference_dir,
			topk=i2t_topk,
			verbose=verbose,
		)
		viz.plot_qualitative_retrieval_t2i(
			results_by_strategy={s: qualitative_results[s] for s in t2i_strategies if s in qualitative_results},
			output_dir=inference_dir,
			topk=t2i_topk,
			verbose=verbose,
		)
		viz.plot_score_distribution_kde(
			results_by_strategy={s: qualitative_results[s] for s in i2t_strategies if s in qualitative_results},
			output_dir=inference_dir,
			directions=["i2t"],
			verbose=verbose,
		)
		viz.plot_score_distribution_kde(
			results_by_strategy={s: qualitative_results[s] for s in t2i_strategies if s in qualitative_results},
			output_dir=inference_dir,
			directions=["t2i"],
			verbose=verbose,
		)
		print(f"[DONE] Replotted qualitative figures from cache → {inference_dir}")
		return

	performance_fpath = os.path.join(dataset_dir, "outputs", "performance.json")
	if os.path.exists(performance_fpath):
		with open(performance_fpath) as f:
			perf = json.load(f)

		if verbose:
			print(f"{len(perf)} methods: {list(perf.keys())}")

		df = pd.read_csv(
			filepath_or_buffer=os.path.join(dataset_dir, "metadata_multi_label_multimodal.csv"),
			on_bad_lines='skip', 
			dtype=dtypes,
			low_memory=False,
			# usecols=[
			# 	'doc_url', 
			# 	'img_path', 
			# 	'title', 
			# 	'description', 
			# 	'llm_based_labels', 
			# 	'vlm_based_labels', 
			# 	'multimodal_labels',
			# ]
		)

		stats.entropy_vs_performance(
			df=df,
			performance=perf,
			label_columns=["llm_canonical_labels", "vlm_canonical_labels", "multimodal_canonical_labels"],
			# perf_strategy="dora", # explicit
			perf_k=10,
			verbose=True,
		)
	else:
		print(f"WARNING: {performance_fpath} not found. Skipping...")

	####################################### Quantitative Analysis #######################################


	####################################### Qualitative Analysis #######################################
	if verbose:
		print(f"\nQualitative Analysis (eval_split={eval_split}, seed={seed})")
	train_loader, validation_loader = get_multi_label_dataloaders(
		metadata_fpth=metadata_csv,
		batch_size=batch_size,
		num_workers=num_workers,
		input_resolution=model_config["image_resolution"],
		col=column,
	)

	eval_loader = validation_loader
	eval_csv_path = metadata_csv.replace('.csv', f'_{eval_split}.csv')
	if (
		eval_split == "test"
		and hasattr(validation_loader, "test_loader")
		and validation_loader.test_loader is not None
		and os.path.exists(eval_csv_path)
	):
		eval_loader = validation_loader.test_loader
		print(f"[E3] Qualitative retrieval using independent HELD-OUT TEST split: {eval_csv_path}")
	else:
		eval_csv_path = metadata_csv.replace('.csv', '_val.csv')
		print(f"[FALLBACK] Qualitative retrieval using validation split: {eval_csv_path}")

	print_loader_info(loader=train_loader)
	print_loader_info(loader=eval_loader)

	customized_preprocess = get_preprocess(
		dataset_dir=dataset_dir, 
		input_resolution=model_config["image_resolution"],
	)

	try:
		class_names = eval_loader.dataset.unique_labels
	except AttributeError:
		try:
			class_names = eval_loader.dataset.dataset.classes
		except Exception:
			class_names = train_loader.dataset.unique_labels
	print(f"Number of classes: {len(class_names)}")

	i2t_samples, t2i_samples = get_tail_only_samples(
		metadata_val_path=eval_csv_path,
		metadata_train_path=metadata_csv.replace('.csv', '_train.csv'),
		col=column,
		num_samples=5,
		seed=seed,
	)

	# ── Build image_path → canonical labels & metadata lookup + train freqs ──
	train_csv_path = metadata_csv.replace('.csv', '_train.csv')
	train_label_freq: Dict[str, int] = {}
	if os.path.exists(train_csv_path):
		_df_tr_freq = pd.read_csv(train_csv_path, usecols=[column], on_bad_lines='skip', low_memory=False)
		for _cell in _df_tr_freq[column].dropna():
			try:
				for _lb in ast.literal_eval(_cell):
					train_label_freq[_lb] = train_label_freq.get(_lb, 0) + 1
			except Exception:
				continue
		del _df_tr_freq
		print(f"train_label_freq: {len(train_label_freq)} unique canonical labels counted from {train_csv_path}")

	val_image_labels: Dict[str, List[str]] = {}
	val_image_meta: Dict[str, Dict[str, str]] = {}
	_df_val_meta = pd.read_csv(
		eval_csv_path,
		on_bad_lines='skip',
		low_memory=False,
	)
	print(f"_df_eval_meta ({eval_split}): {type(_df_val_meta)} {_df_val_meta.shape}")
	has_ds_col = 'dataset' in _df_val_meta.columns
	has_title_col = 'title' in _df_val_meta.columns
	for _, _row in _df_val_meta.iterrows():
		try:
			_p = _row['img_path']
			val_image_labels[_p] = sorted(ast.literal_eval(_row[column]))
			val_image_meta[_p] = {
				'archive': str(_row['dataset']) if has_ds_col and pd.notna(_row['dataset']) else '',
				'title': str(_row['title']) if has_title_col and pd.notna(_row['title']) else '',
			}
		except Exception:
			continue
	print(f"eval_image_labels: {type(val_image_labels)} {len(val_image_labels)} images indexed")
	del _df_val_meta

	# Separate top-K strategies selection (both ranked consistently by primary metric mAP@10)
	i2t_strategies, i2t_checkpoints = get_top_k_strategies(
		results_json_path=results_json_path,
		all_results=all_results if all_results else None,
		pth_dir=pth_files_directory,
		preferred_seed=seed,
		top_k=3,
		distribution="rare",
		metric_key="mAP",
		k_value=10,
		mode="i2t",
	)

	t2i_strategies, t2i_checkpoints = get_top_k_strategies(
		results_json_path=results_json_path,
		all_results=all_results if all_results else None,
		pth_dir=pth_files_directory,
		preferred_seed=seed,
		top_k=3,
		distribution="rare",
		metric_key="mAP",
		k_value=10,
		mode="t2i",
	)

	# Union of checkpoints to avoid loading the same model twice
	all_checkpoints = dict.fromkeys(i2t_checkpoints + t2i_checkpoints)
	if verbose:
		print(f"{len(i2t_checkpoints)} i2t_checkpoints:\n{json.dumps(i2t_checkpoints, indent=2)}\n")
		print(f"{len(t2i_checkpoints)} t2i_checkpoints:\n{json.dumps(t2i_checkpoints, indent=2)}\n")
		print(f"all_checkpoints: {len(all_checkpoints)} (Duplicates are removed!)")
		print(json.dumps(all_checkpoints, indent=4, ensure_ascii=False))

	qualitative_results = {}
	for ckpt_path in all_checkpoints:
		strategy_name, _ = _parse_checkpoint_strategy(ckpt_path)

		model_dict, canonical_class_names, probe_train_freq = _load_models(
			checkpoint_path=ckpt_path,
			model_architecture=model_architecture,
			device=device,
			dataset_directory=dataset_dir,
			validation_loader=eval_loader,
			class_names=class_names,
			column=column,
			verbose=verbose,
		)
		
		if not model_dict:
			continue
		
		ft_model = list(model_dict.values())[0]
		
		qualitative_results[strategy_name] = run_qualitative_retrieval(
			model=ft_model,
			i2t_samples=i2t_samples,
			t2i_samples=t2i_samples,
			class_names=class_names,
			val_image_labels=val_image_labels,
			preprocess=customized_preprocess,
			device=device,
			i2t_topk=i2t_topk,
			t2i_topk=t2i_topk,
			canonical_class_names=canonical_class_names,  # None for non-probe, correct for probe
			probe_train_freq=probe_train_freq,
			train_label_freq=train_label_freq,
			val_image_meta=val_image_meta,
			temperature=temperature,
			text_batch_size=128,
			image_batch_size=32,
			verbose=verbose,
		)

		del ft_model, model_dict
		torch.cuda.empty_cache()

	# Save full qualitative cache JSON for instant CPU replotting & offline auditing
	cache_json_path = os.path.join(inference_dir, "qualitative_results_cache.json")
	cache_payload = {
		"dataset_dir": dataset_dir,
		"column": column,
		"eval_split": eval_split,
		"seed": seed,
		"model_architecture": model_architecture,
		"i2t_topk": i2t_topk,
		"t2i_topk": t2i_topk,
		"i2t_strategies": i2t_strategies,
		"t2i_strategies": t2i_strategies,
		"i2t_samples": i2t_samples,
		"t2i_samples": t2i_samples,
		"train_label_freq": {
			lb: train_label_freq[lb]
			for lb in (
				set(t2i_samples)
				| {l for s in i2t_samples for l in s.get("all_labels", [])}
			)
			if lb in train_label_freq
		},
		"qualitative_results": qualitative_results,
	}
	with open(cache_json_path, "w", encoding="utf-8") as cf:
		json.dump(cache_payload, cf, indent=2, ensure_ascii=False)
	print(f"\n[QUALITATIVE CACHE] Saved → {cache_json_path}")

	# Comprehensive structured qualitative audit report
	print_qualitative_debug_report(
		qualitative_results=qualitative_results,
		i2t_strategies=i2t_strategies,
		t2i_strategies=t2i_strategies,
		train_label_freq=train_label_freq,
		eval_split=eval_split,
		i2t_topk=i2t_topk,
		t2i_topk=t2i_topk,
	)

	# Plot I2T qualitative results (only top-K I2T strategies)
	viz.plot_qualitative_retrieval_i2t(
		results_by_strategy={s: qualitative_results[s] for s in i2t_strategies if s in qualitative_results},
		output_dir=inference_dir,
		topk=i2t_topk,
		verbose=verbose,
	)

	# Plot T2I qualitative results (only top-K T2I strategies)
	viz.plot_qualitative_retrieval_t2i(
		results_by_strategy={s: qualitative_results[s] for s in t2i_strategies if s in qualitative_results},
		output_dir=inference_dir,
		topk=t2i_topk,
		verbose=verbose,
	)

	# Plot I2T score distribution (only top-K I2T strategies)
	viz.plot_score_distribution_kde(
		results_by_strategy={s: qualitative_results[s] for s in i2t_strategies if s in qualitative_results},
		output_dir=inference_dir,
		directions=["i2t"],
		verbose=verbose,
	)

	# Plot T2I score distribution (only top-K T2I strategies)
	viz.plot_score_distribution_kde(
		results_by_strategy={s: qualitative_results[s] for s in t2i_strategies if s in qualitative_results},
		output_dir=inference_dir,
		directions=["t2i"],
		verbose=verbose,
	)

	####################################### Qualitative Analysis #######################################

@measure_execution_time
def main():
	set_seeds(seed=42)

	parser = argparse.ArgumentParser(description="Evaluate CLIP for Historical Archives Dataset [Inference]")
	parser.add_argument('--pth_files_directory', '-pth_dir', type=str, required=True, help='Directory containing the .pth files')
	parser.add_argument('--model_architecture', '-a', type=str, required=True, help='CLIP architecture')
	parser.add_argument('--batch_size', '-bs', type=int, default=8, help='Batch size for training')
	parser.add_argument('--device', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help='Device (cuda or cpu)')
	parser.add_argument('--num_workers', '-nw', type=int, default=4, help='Number of CPUs')

	parser.add_argument('--query_image', '-qi', type=str, default=None, help='image path for zero shot classification')
	parser.add_argument('--query_label', '-ql', type=str, default=None, help='image path for zero shot classification')
	parser.add_argument('--t2i_topk', type=int, default=1, help='TopK results for Text-to-Image retrieval')
	parser.add_argument('--i2t_topk', type=int, default=3, help='TopK results for Image-to-Text retrieval')
	parser.add_argument('--topK_values', '-k', type=int, nargs='+', default=[1, 3, 5, 10, 15, 20], help='Top K values for retrieval metrics')

	parser.add_argument('--temperature', '-t', type=float, default=0.07, help='Temperature for evaluation')
	parser.add_argument('--sampling', '-s', type=str, default="stratified_random", choices=["stratified_random", "kfold_stratified"], help='Sampling method')
	parser.add_argument('--eval_split', type=str, default="test", choices=["test", "val"], help='Evaluation split for quantitative & qualitative plots (default: test)')
	parser.add_argument('--quantitative_only', action='store_true', help='Regenerate quantitative mAP@K / Recall@K plots only (CPU-fast, no model loading)')
	parser.add_argument('--from_qualitative_json', type=str, default=None, help='Re-print debug audit & re-plot qualitative figures from a cached qualitative_results_cache.json (CPU-fast)')
	parser.add_argument('--seed', type=int, default=42, help='Seed for qualitative sampling and preferred checkpoint selection')
	parser.add_argument('--column', type=str, default=None, help='Label column name (auto-detected from -pth_dir if omitted)')
	parser.add_argument('--verbose', '-v', action='store_true', help='Verbose mode')

	args, unknown = parser.parse_known_args()

	args.device = torch.device(args.device)
	args.pth_files_directory = os.path.normpath(args.pth_files_directory)
	print_args_table(args=args, parser=parser)
	print(args)

	# Auto-detect dataset root (supports both <dataset>/<col> and <dataset>/outputs/<col>/seed_<S>)
	dataset_type = "multi_label"
	meta_fname = f"metadata_{dataset_type}_multimodal.csv"
	DATASET_DIRECTORY = None
	probe_dir = args.pth_files_directory
	for _ in range(5):
		if os.path.exists(os.path.join(probe_dir, meta_fname)):
			DATASET_DIRECTORY = probe_dir
			break
		parent = os.path.dirname(probe_dir)
		if parent == probe_dir:
			break
		probe_dir = parent
	if DATASET_DIRECTORY is None:
		DATASET_DIRECTORY = os.path.dirname(args.pth_files_directory)

	# Auto-detect label column (handles .../outputs/<col>/seed_<S> and .../<col>)
	detected_column = args.column
	if not detected_column:
		parts = args.pth_files_directory.split(os.sep)
		for part in reversed(parts):
			if part.endswith("_labels"):
				detected_column = part
				break
	if not detected_column:
		base = os.path.basename(args.pth_files_directory)
		detected_column = (
			os.path.basename(os.path.dirname(args.pth_files_directory))
			if re.match(r'^seed_\d+$', base)
			else base
		)

	print(f"DATASET_DIRECTORY: {DATASET_DIRECTORY} | COLUMN: {detected_column}")
	
	metadata_csv = os.path.join(DATASET_DIRECTORY, meta_fname)
	assert os.path.exists(metadata_csv), f"{metadata_csv} not found!"

	INFERENCE_DIRECTORY = os.path.join(args.pth_files_directory, "inference")
	os.makedirs(INFERENCE_DIRECTORY, exist_ok=True)

	run_inference(
		pth_files_directory=args.pth_files_directory,
		model_architecture=args.model_architecture,
		metadata_csv=metadata_csv,
		device=args.device,
		batch_size=args.batch_size,
		num_workers=args.num_workers,
		dataset_dir=DATASET_DIRECTORY,
		inference_dir=INFERENCE_DIRECTORY,
		i2t_topk=args.i2t_topk,
		t2i_topk=args.t2i_topk,
		temperature=args.temperature,
		eval_split=args.eval_split,
		quantitative_only=args.quantitative_only,
		from_qualitative_json=args.from_qualitative_json,
		seed=args.seed,
		column=detected_column,
		verbose=args.verbose,
	)

if __name__ == "__main__":
	main()