import sys
import os
HOME, USER = os.getenv('HOME'), os.getenv('USER')
IMACCESS_PROJECT_WORKSPACE = os.path.join(HOME, "WS_Farid", "ImACCESS")

CLIP_DIR = os.path.join(IMACCESS_PROJECT_WORKSPACE, "clip")
sys.path.insert(0, CLIP_DIR)

MISC_DIR = os.path.join(IMACCESS_PROJECT_WORKSPACE, "misc")
sys.path.insert(0, MISC_DIR)

for p in sys.path:
	print(p)

from utils import *
from gt_kws_vlm import get_vlm_based_labels
from gt_kws_llm import get_llm_based_labels
import visualize as viz
import exploratory_data_analysis as eda
import label_statistics as stats
from nlp_utils import (
	_post_process_,
	load_spacy_cache, 
	save_spacy_cache,
)
from clustering import get_canonical_labels, CUSTOM_ENCODE_INSTRUCTION
from data_prep import get_multi_label_stratified_split, build_shared_vocab_tier_spec

# LLM models:
# Qwen/Qwen3-4B-Instruct-2507
# Qwen/Qwen3-30B-A3B-Instruct-2507 # multi-gpu required
# mistralai/Mistral-7B-Instruct-v0.3
# microsoft/Phi-4-mini-instruct
# NousResearch/Hermes-2-Pro-Llama-3-8B  # Best for structured output
# NousResearch/Hermes-2-Pro-Mistral-7B
# google/flan-t5-xxl

# VLM models:
# llava-hf/llava-v1.6-vicuna-13b-hf
# Qwen/Qwen3-VL-2B-Instruct
# Qwen/Qwen3-VL-4B-Instruct
# Qwen/Qwen3-VL-8B-Instruct # only fits Puhti and Mahti

# how to run [local] interactive:
# $ python gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/test.csv -llm "Qwen/Qwen3.5-4B" -llm_qb 4 -llm_bs 12 -vlm "Qwen/Qwen3.5-4B" -vlm_qb 4 -vlm_bs 6 -nw 12 -v
# $ python gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/test.csv -llm "empero-ai/Qwen3.8-2B-Distill" -llm_bs 4 -vlm "empero-ai/Qwen3.8-2B-Distill" -vlm_bs 6 -nw 4 -v

# nohup:
# SMU
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/SMU_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3.5-4B" -llm_qb 4 -llm_bs 8 -vlm "Qwen/Qwen3.5-4B" -vlm_qb 4 -vlm_bs 6 -nw 12 -v > logs/mm_annot_smu.txt & 
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/SMU_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3.5-2B" -llm_bs 4 -vlm "Qwen/Qwen3.5-2B" -vlm_bs 2 -nw 12 -v > logs/mm_annot_smu.txt & 

# EUROPEANA:
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3.5-4B" -llm_qb 4 -llm_bs 8 -vlm "Qwen/Qwen3.5-4B" -vlm_qb 4 -vlm_bs 6 -nw 12 -v > logs/mm_annot_europeana.txt & 
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "empero-ai/Qwen3.8-2B-Distill" -llm_bs 8 -vlm "empero-ai/Qwen3.8-2B-Distill" -vlm_bs 6 -nw 12 -v > logs/mm_annot_europeana.txt & 
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3.5-2B" -llm_bs 8 -vlm "Qwen/Qwen3.5-2B" -vlm_bs 6 -nw 12 -v > logs/mm_annot_europeana.txt & 

# wwii_small
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/test.csv -llm "Qwen/Qwen3.5-4B" -llm_qb 4 -llm_bs 8 -vlm "Qwen/Qwen3.5-4B" -vlm_qb 4 -vlm_bs 6 -nw 12 -v > logs/mm_annot_wwii_small.txt & 
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/metadata_multi_label.csv -llm "Qwen/Qwen3.5-2B" -llm_bs 8 -vlm "Qwen/Qwen3.5-2B" -vlm_bs 6 -nw 12 -v > logs/mm_annot_ww2.txt & 

# one chunk:
# $ nohup python -u gt_kws_multimodal.py -csv /home/farid/datasets/WW_DATASETs/HISTORY_X4/metadata_multi_label_chunk_0.csv  -llm "Qwen/Qwen3.5-4B" -llm_qb 4 -llm_bs 2 -vlm "Qwen/Qwen3.5-4B" -vlm_qb 4 -vlm_bs 6 -nw 12 -v > logs/multimodal_annotation_chunk_0.txt & 

# how to run [Pouta]:
# $ nohup python -u gt_kws_multimodal.py -csv /media/volume/ImACCESS/datasets/WW_DATASETs/HISTORY_X4/metadata_multi_label.csv -llm "Qwen/Qwen3-4B-Instruct-2507" -vlm "Qwen/Qwen3-VL-4B-Instruct" -vlm_bs 16 -llm_bs 18 -nw 54 -v > /media/volume/ImACCESS/trash/multimodal_annotation_h4.txt &
# $ nohup python -u gt_kws_multimodal.py -csv /media/volume/ImACCESS/datasets/WW_DATASETs/NATIONAL_ARCHIVE_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3-4B-Instruct-2507" -vlm "Qwen/Qwen3-VL-4B-Instruct" -vlm_bs 16 -llm_bs 16 -nw 32 -v > /media/volume/ImACCESS/trash/multimodal_annotation_na.txt &
# $ nohup python -u gt_kws_multimodal.py -csv /media/volume/ImACCESS/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3-4B-Instruct-2507" -vlm "Qwen/Qwen3-VL-4B-Instruct" -vlm_bs 12 -llm_bs 16 -nw 54 -v > /media/volume/ImACCESS/trash/multimodal_annotation_eu.txt &
# $ nohup python -u gt_kws_multimodal.py -csv /media/volume/ImACCESS/datasets/WW_DATASETs/SMU_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3-4B-Instruct-2507" -vlm "Qwen/Qwen3-VL-4B-Instruct" -vlm_bs 10 -llm_bs 20 -nw 54 -v > /media/volume/ImACCESS/trash/multimodal_annotation_smu.txt &

# How to run [Roihu]
# $ srun -J gpu_interactive_test --account=project_2014707 --partition=gputest --gres=gpu:gh200:4 --time=0-00:15:00 --mem=64G --cpus-per-task=40 --pty /bin/bash -i
# $ nohup python -u gt_kws_multimodal.py -csv /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/metadata_multi_label.csv -v > /scratch/project_2004072/ImACCESS/trash/logs/language_check.txt &

# $ python gt_kws_multimodal.py -csv /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/metadata_multi_label.csv -llm "Qwen/Qwen3-4B-Instruct-2507" -vlm "Qwen/Qwen3-VL-8B-Instruct" -vlm_bs 32 -llm_bs 96 -nw 40 -v

# large models:
# $ python gt_kws_multimodal.py -csv /scratch/project_2004072/ImACCESS/WW_DATASETs/SMU_1900-01-01_1970-12-31/metadata_multi_label.csv -llm "Qwen/Qwen3.5-4B" -vlm "Qwen/Qwen3.5-4B" -vlm_bs 16 -llm_bs 96 -nw 40 -v

def merge_labels(
	llm_based_labels: List[List[str]], 
	vlm_based_labels: List[List[str]], 
	verbose: bool = False,
):
	"""Naive Combination of LLM and VLM labels"""
	assert len(llm_based_labels) == len(vlm_based_labels), "Label lists must have same length"
	t0 = time.time()
	num_samples = min(len(vlm_based_labels), 5)
	if verbose:
		print("-"*100)
		print(f"[NAIVE CONCATINATION]")
		print(f"  ├─ LLM {type(llm_based_labels)} {len(llm_based_labels)}")
		for lbl in llm_based_labels[:num_samples]:
			print(f"  │   ├─ {lbl}")
		print(f"  ├─ VLM {type(vlm_based_labels)} {len(vlm_based_labels)}")
		for lbl in vlm_based_labels[:num_samples]:
			print(f"  │   ├─ {lbl}")

	multimodal_labels = []
	for llm_labels, vlm_labels in zip(llm_based_labels, vlm_based_labels):
		# Handle None, NaN, and non-list values
		if not isinstance(llm_labels, list):
			if pd.isna(llm_labels):
				llm_labels = []
			elif isinstance(llm_labels, str):
				try:
					llm_labels = ast.literal_eval(llm_labels)  # Parse string representation of list
				except:
					llm_labels = []
			else:
				llm_labels = []
		
		if not isinstance(vlm_labels, list):
			if pd.isna(vlm_labels):
				vlm_labels = []
			elif isinstance(vlm_labels, str):
				try:
					vlm_labels = ast.literal_eval(vlm_labels)  # Parse string representation of list
				except:
					vlm_labels = []
			else:
				vlm_labels = []
		
		# Combine, deduplicate and sort the labels for this sample
		# combined = list(set(llm_labels + vlm_labels))
		combined = sorted(set(llm_labels + vlm_labels))

		multimodal_labels.append(combined)

	if verbose:
		print(f"  ├─ Multimodal {type(multimodal_labels)} {len(multimodal_labels)}")
		for lbl in multimodal_labels[:num_samples]:
			print(f"  │   └─ {lbl}")
		print(f"  └─ TOTAL ELAPSED TIME: {time.time() - t0:.2f} sec")
		print("-"*100)

	return multimodal_labels

def get_multimodal_annotation(
	csv_file: str,
	llm_model_id: str,
	llm_batch_size: int,
	llm_max_generated_tks: int,
	vlm_model_id: str,
	vlm_batch_size: int,
	vlm_max_generated_tks: int,
	embedding_model_id: str,
	clip_architecture: str,
	max_keywords: int,
	device: Union[str, torch.device],
	batch_size: int,
	num_workers: int,
	intra_sim: float,
	min_consolidation: float,
	max_consolidation: float,
	digit_filtering: str,
	llm_quantization_bits: Optional[int] = None,
	vlm_quantization_bits: Optional[int] = None,
	nc: Optional[int] = None,
	verbose: bool = False,
):
	output_csv = csv_file.replace(".csv", "_multimodal.csv")
	OUTPUT_DIR = os.path.join(os.path.dirname(csv_file), "outputs")
	os.makedirs(OUTPUT_DIR, exist_ok=True)
		
	llm_based_labels = get_llm_based_labels(
		csv_file=csv_file,
		model_id=llm_model_id,
		device=device,
		batch_size=llm_batch_size,
		max_generated_tks=llm_max_generated_tks,
		max_kws=max_keywords,
		num_workers=num_workers,
		quantization_bits=llm_quantization_bits,
		verbose=verbose,
	)

	vlm_based_labels = get_vlm_based_labels(
		csv_file=csv_file,
		model_id=vlm_model_id,
		num_workers=num_workers,
		batch_size=vlm_batch_size,
		max_kws=max_keywords,
		max_generated_tks=vlm_max_generated_tks,
		quantization_bits=vlm_quantization_bits,
		verbose=verbose,
	)

	if len(llm_based_labels) != len(vlm_based_labels):
		raise ValueError(
			f"LLM and VLM labels must have same length: "
			f"LLM: {len(llm_based_labels)} != VLM: {len(vlm_based_labels)}"
		)
	
	multimodal_labels = merge_labels(
		llm_based_labels=llm_based_labels,
		vlm_based_labels=vlm_based_labels,
		verbose=verbose,
	)

	df = pd.read_csv(
		filepath_or_buffer=csv_file,
		on_bad_lines='skip',
		dtype=dtypes,
		low_memory=False,
		usecols=[
			'doc_url',
			'img_path',
			'title',
			'description',
			# 'user_query', # not necessary
			# 'enriched_document_description', # misleading
		],
	)

	if torch.cuda.is_available():
		torch.cuda.empty_cache()

	# post processing for both chunked and full dataset:
	# 1. Load cache from disk once at script start
	cache_file = os.path.join(OUTPUT_DIR, "spacy_ner_cache.json")
	load_spacy_cache(cache_file)
	try:
		# ── Call 1: Multimodal ──
		# Populates the in-memory cache for all shared image concepts
		multimodal_labels = _post_process_(
			labels_list=multimodal_labels, 
			col="multimodal_labels",
			digit_filtering=digit_filtering,
			verbose=verbose
		)
		# ── Call 2: LLM ──
		# Almost all duplicate labels hit the in-memory cache instantaneously!
		llm_based_labels = _post_process_(
			labels_list=llm_based_labels, 
			col="llm_based_labels",
			digit_filtering=digit_filtering,
			verbose=False,
		)
		# ── Call 3: VLM ──
		# Same instant cache hits
		vlm_based_labels = _post_process_(
			labels_list=vlm_based_labels, 
			col="vlm_based_labels", 
			digit_filtering=digit_filtering,
			verbose=False,
		)
	finally:
		# 2. Persist to disk so future pipeline runs are instantaneous
		save_spacy_cache(cache_file)

	valid_mask = pd.Series(True, index=df.index) # default: keep all rows
	is_full_dataset = "_chunk_" not in os.path.basename(csv_file)
	if is_full_dataset:
		if verbose:
			print(f"[FULL DATASET] {csv_file} post processing [might take a while...]")

		multimodal_canonical_labels, _ = get_canonical_labels(
			labels=multimodal_labels,
			model_id=embedding_model_id,
			label_source="multimodal_labels",
			output_dir=OUTPUT_DIR,
			batch_size=batch_size,
			device=device,
			cluster_intra_similarity_threshold=intra_sim,
			min_consolidation=min_consolidation,
			max_consolidation=max_consolidation,
			nc=nc,
			encode_prompt=CUSTOM_ENCODE_INSTRUCTION,
			verbose=verbose,
		)
		llm_canonical_labels, _ = get_canonical_labels(
			labels=llm_based_labels,
			label_source="llm_based_labels",
			model_id=embedding_model_id,
			output_dir=OUTPUT_DIR,
			batch_size=batch_size,
			device=device,
			cluster_intra_similarity_threshold=intra_sim,
			min_consolidation=min_consolidation,
			max_consolidation=max_consolidation,
			nc=nc,
			encode_prompt=CUSTOM_ENCODE_INSTRUCTION,
			verbose=False,
		)
		vlm_canonical_labels, _ = get_canonical_labels(
			labels=vlm_based_labels,
			label_source="vlm_based_labels",
			model_id=embedding_model_id,
			output_dir=OUTPUT_DIR,
			batch_size=batch_size,
			device=device,
			cluster_intra_similarity_threshold=intra_sim,
			min_consolidation=min_consolidation,
			max_consolidation=max_consolidation,
			nc=nc,
			encode_prompt=CUSTOM_ENCODE_INSTRUCTION,
			verbose=False,
		)

		# check length of each before setting into column:
		if verbose:
			print(f"\n[SUMMARY] Canonical labels")
			print(f"LLM:        {type(llm_canonical_labels)} {len(llm_canonical_labels)}")
			print(f"VLM:        {type(vlm_canonical_labels)} {len(vlm_canonical_labels)}")
			print(f"Multimodal: {type(multimodal_canonical_labels)} {len(multimodal_canonical_labels)}")

		df['llm_canonical_labels'] = llm_canonical_labels
		df['vlm_canonical_labels'] = vlm_canonical_labels
		df['multimodal_canonical_labels'] = multimodal_canonical_labels

		canonical_cols = [
			'llm_canonical_labels',
			'vlm_canonical_labels',
			'multimodal_canonical_labels',
		]
		if verbose:
			for col in canonical_cols:
				# Create boolean series for empty labels
				empty_labels = df[col].apply(lambda x: len(x) if x is not None else 0) == 0
				
				# Print message and rows if any empty labels found
				if empty_labels.any():
					print(f"{col:<30} rows with empty labels: {len(df[empty_labels])}")
					# print(
					# 	df[empty_labels][
					# 		[
					# 			'doc_url', 
					# 			# 'title', 
					# 			# 'description', 
					# 			'llm_canonical_labels', 
					# 			'vlm_canonical_labels', 
					# 			'multimodal_canonical_labels'
					# 		]
					# 	].head(50))

		before_count = len(df)

		# Create mask for valid samples (those with canonical labels)
		valid_mask = df['multimodal_canonical_labels'].apply(lambda x: len(x) if x is not None else 0) > 0

		# Filter dataframe
		df = df[valid_mask].copy()
		after_count = len(df)

		if verbose:
			print(f"Canonical Mapping ({before_count:,} -> {after_count:,})")
			if before_count != after_count:
				removed = before_count - after_count
				print(f"   Removed {removed:,} samples with no valid labels ({removed/before_count*100:.2f}%)")
			
			# Show some statistics
			label_counts = df['multimodal_canonical_labels'].apply(len)
			print(f"Labels per sample:")
			print(f"  ├─ (min, max) ({label_counts.min()}, {label_counts.max()})")
			print(f"  ├─ μ±σ        {label_counts.mean():.2f} ± {label_counts.std():.2f}")
			print(f"  ├─ Median     {label_counts.median()}")
				
		# helper to handle None values
		def safe_dedup(labels):
			if labels is None:
				return None
			return list(dict.fromkeys(labels))

		# Deduplicate canonical labels safely
		if verbose:
			print(f"\n>> Deduplicating canonical labels...")

		for col in canonical_cols:
			df[col] = df[col].apply(safe_dedup)
			assert sum(1 for labels in df[col] if labels is not None and len(labels) != len(set(labels))) == 0, f"Deduplication failed for {col}"

		if verbose:
			print(f"   ✓ Deduplication complete")
			for col in canonical_cols:
				duplicate_count = sum(1 for labels in df[col] if labels is not None and len(labels) != len(set(labels)))
				print(f"{col:<30} has {duplicate_count} row(s) with duplicate labels after deduplication ({duplicate_count / len(df) * 100:.2f}%)")

	# Filter label lists to match
	llm_based_labels = [label for label, valid in zip(llm_based_labels, valid_mask) if valid]
	vlm_based_labels = [label for label, valid in zip(vlm_based_labels, valid_mask) if valid]
	multimodal_labels = [label for label, valid in zip(multimodal_labels, valid_mask) if valid]

	df['llm_based_labels'] = llm_based_labels
	df['vlm_based_labels'] = vlm_based_labels
	df['multimodal_labels'] = multimodal_labels

	# REARRANGE COLUMNS FOR BETTER DEBUGGING
	desired_cols_order = [
		'doc_url', 
		'img_path', 
		'title', 
		'description', 
		'llm_based_labels', 
		'vlm_based_labels', 
		'multimodal_labels', 
		'llm_canonical_labels', 
		'vlm_canonical_labels', 
		'multimodal_canonical_labels'
	]
	# Only select columns that actually exist in df (prevents crash on chunked runs)
	ordered_cols = [col for col in desired_cols_order if col in df.columns]
	# In case there are other unexpected columns, append them to the end
	extra_cols = [col for col in df.columns if col not in ordered_cols]
	
	df = df[ordered_cols + extra_cols]

	df.to_csv(output_csv, index=False)

	# empty cache
	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	gc.collect()

	if verbose:
		print(f"\n[SAVED] {type(df)} {df.shape} to {output_csv}\n{list(df.columns)}")
		print(df.info(verbose=verbose, memory_usage="deep"))
		print()

	stats.get_singletons(
		df=df, 
		embedding_model_id=embedding_model_id,
		device=device,
		output_dir=OUTPUT_DIR,
	)
	# sys.exit()

	stats.compute_entropy_vs_performance(df=df, verbose=verbose)
	stats.get_cgd_taxonomy_supervision(
		df=df,
		embedding_model_id=embedding_model_id,
		architecture=clip_architecture,
		num_workers=num_workers,
		batch_size=batch_size,
		device=device,
		output_directory=OUTPUT_DIR, 
		verbose=verbose,
	)

	# EDA, tier cardinality and stratified split only for full datasets:
	if is_full_dataset:
		eda.multilabel_eda(
			df=df,
			output_dir=OUTPUT_DIR,
			label_column="multimodal_canonical_labels",
			verbose=verbose,
		)

		for idx, col in enumerate(canonical_cols):
			print(idx, col)
			viz.plot_tier_cardinality_distribution(
				df=df,
				label_col=col,
				output_dir=OUTPUT_DIR,
				head_pct=0.10,
				tail_pct=0.50,
				verbose=verbose,
			)
			print("="*100)

		######################################################################
		#TODO: [FUTURE_WORK] human expert eval
		# one script with two args: sampler/metric(or eval)
		# sampler: generate N samples for experts to annotate,
		#       how to obtain N samples is an interesting point to find out!
		# metric (or eval): we evaluate the quality of the machine-generated labels
		######################################################################

		train_df, val_df = get_multi_label_stratified_split(
			df=df,
			val_split_pct=0.35,
			csv_file=output_csv,
			label_col='multimodal_canonical_labels',
			verbose=verbose,
		)

		build_shared_vocab_tier_spec(
			train_df=train_df,
			output_dir=OUTPUT_DIR,
			verbose=verbose,
		)

	return multimodal_labels

@measure_execution_time
def main():
	parser = argparse.ArgumentParser(description="Multimodal (LLM + VLM) annotation for Historical Archives Dataset")
	parser.add_argument("--csv_file", '-csv', type=str, required=True, help="Path to the metadata CSV file")
	parser.add_argument("--num_workers", '-nw', type=int, default=16, help="Number of workers for parallel processing")
	parser.add_argument("--batch_size", '-bs', type=int, default=512, help="Batch size for multimodal processing")
	parser.add_argument("--device", '-dv', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device to run models on ('cuda:0' or 'cpu')")
	parser.add_argument("--llm_model_id", '-llm', type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="HuggingFace Text-Language model ID")
	parser.add_argument("--llm_batch_size", '-llm_bs', type=int, default=2, help="Batch size for textual processing using LLM (adjust based on GPU memory)")
	parser.add_argument("--llm_max_generated_tks", '-llm_mgt', type=int, default=128, help="Max number of generated tokens using LLM")
	parser.add_argument("--llm_quantization_bits", '-llm_qb', type=int, default=None, help="LLM Quantization bits")
	parser.add_argument("--vlm_model_id", '-vlm', type=str, default="Qwen/Qwen2-VL-2B-Instruct", help="HuggingFace Vision-Language model ID")
	parser.add_argument("--vlm_max_generated_tks", '-vlm_mgt', type=int, default=96, help="Max number of generated tokens using VLM")
	parser.add_argument("--vlm_batch_size", '-vlm_bs', type=int, default=2, help="Batch size for visual processing using VLM (adjust based on GPU memory)")
	parser.add_argument("--vlm_quantization_bits", '-vlm_qb', type=int, default=None, help="LLM Quantization bits")
	parser.add_argument("--digit_filtering", '-dig_flt', type=str, default="strategic", help="'aggressive' or 'strategic' filtering of digitized keywords")
	parser.add_argument("--embedding_model_id", '-emb_id', type=str, default="Octen/Octen-Embedding-0.6B", help="Embedding model ID")
	parser.add_argument("--clip_architecture", '-clip_arch', type=str, default="ViT-B/32", help="CLIP architecture [Default: ViT-B/32]")
	parser.add_argument("--max_keywords", '-mkw', type=int, default=3, help="Max number of keywords to extract")
	parser.add_argument("--num_clusters", '-nc', type=int, default=None, help="Number of clusters")
	parser.add_argument("--intra_similarity", '-isim', type=float, default=0.69, help="Cluster intra similarity")
	parser.add_argument("--min_consolidation", '-min_con', type=float, default=4.0, help="min consolidation")
	parser.add_argument("--max_consolidation", '-max_con', type=float, default=8.0, help="min consolidation")
	parser.add_argument("--verbose", '-v', action='store_true', help="Verbose output")
	parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility [Default: 42]")

	args = parser.parse_args()
	if isinstance(args.device, str):
		args.device = torch.device(args.device)

	if args.verbose:
		print_args_table(args=args, parser=parser)
		print(args)
	set_seeds(seed=args.seed)

	get_multimodal_annotation(
		csv_file=args.csv_file,
		llm_model_id=args.llm_model_id,
		vlm_model_id=args.vlm_model_id,
		device=args.device,
		intra_sim=args.intra_similarity,
		min_consolidation=args.min_consolidation,
		max_consolidation=args.max_consolidation,
		num_workers=args.num_workers,
		batch_size=args.batch_size,
		llm_batch_size=args.llm_batch_size,
		llm_max_generated_tks=args.llm_max_generated_tks,
		vlm_batch_size=args.vlm_batch_size,
		vlm_max_generated_tks=args.vlm_max_generated_tks,
		max_keywords=args.max_keywords,
		digit_filtering=args.digit_filtering,
		embedding_model_id=args.embedding_model_id,
		clip_architecture=args.clip_architecture,
		llm_quantization_bits=args.llm_quantization_bits,
		vlm_quantization_bits=args.vlm_quantization_bits,
		nc=args.num_clusters,
		verbose=args.verbose,
	)

if __name__ == "__main__":
	main()