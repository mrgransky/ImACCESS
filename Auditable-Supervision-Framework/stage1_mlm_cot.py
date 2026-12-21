import os
import sys
HOME, USER = os.getenv('HOME'), os.getenv('USER')
IMACCESS_PROJECT_WORKSPACE = os.path.join(HOME, "WS_Farid", "ImACCESS")

CLIP_DIR = os.path.join(IMACCESS_PROJECT_WORKSPACE, "clip")
sys.path.insert(0, CLIP_DIR)

MISC_DIR = os.path.join(IMACCESS_PROJECT_WORKSPACE, "misc")
sys.path.insert(0, MISC_DIR)

from utils import *
from nlp_utils import get_enriched_description

# how to run:
# local:
# one sample:
# python stage1_mlm_cot.py -i /home/farid/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/images/SLASH282SLASHgab5620.jpg -c "VAL GENOVA/A HIKER AT THE SPINDLE SHELTER WITH A GROUP OF LOVERS IN THE BACKGROUND." -mlm "Qwen/Qwen3.5-4B" -qb 4 -v
# python stage1_mlm_cot.py -i /home/farid/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/images/SLASH282SLASHgab5620.jpg -c "VAL GENOVA/A HIKER AT THE SPINDLE SHELTER WITH A GROUP OF LOVERS IN THE BACKGROUND." -mlm "Qwen/Qwen3.5-2B" -v

# python stage1_mlm_cot.py -i /home/farid/datasets/WW_DATASETs/NATIONAL_ARCHIVE_1900-01-01_1970-12-31/images/348551054.jpg -c "Edwin Pauley Confers on a Train during the U.S. Reparations Tour. Edwin Pauley confers on a train during the U.S. Reparations tour. Military officer is in the group. Edwin Pauley was the U.S. Ambassador on the Allied Reparations Committee from 1945-47." -mlm "Qwen/Qwen3.5-4B" -qb 4 -v

# python stage1_mlm_cot.py -i /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/images/M4_3reg_hussars_9tank_brig_7jul44.jpg -c "Sherman of 3rd Hussars, 9th Armoured Brigade 7 July 1944. M4 Sherman." -mlm "empero-ai/Qwen3.8-2B-Distill" -v

# csv input:
# python stage1_mlm_cot.py -csv /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/test.csv -mlm "Qwen/Qwen3.5-4B" -qb 4 -bs 6 -v
# python stage1_mlm_cot.py -csv /home/farid/datasets/WW_DATASETs/WWII_1939-09-01_1945-09-02/test.csv -mlm "Qwen/Qwen3.5-2B" -bs 6 -v

# with nohup:
# nohup python -u stage1_mlm_cot.py -csv /home/farid/datasets/WW_DATASETs/SMU_1900-01-01_1970-12-31/metadata_multi_label_multimodal.csv -mlm "Qwen/Qwen3.5-4B" -qb 4 -bs 6 -v > logs/mlm_cot.log 2>&1 &

# HPC:
# one sample:
# $ python stage1_mlm_cot.py -i /scratch/project_2004072/ImACCESS/WW_DATASETs/WWII_1939-09-01_1945-09-02/images/SBC-3_tail_wheel_extended.jpg -c "SBC-3 tail wheel extended. SBC-3 Helldiver tail wheel extended. SBC Helldiver." -mlm "google/gemma-4-31B-it" -v

DEFAULT_PROMPT_FILE = os.path.join(
	os.path.dirname(os.path.abspath(__file__)),
	"prompt_template_mlm.txt",
)
PROMPT_TEMPLATE = load_prompt_template(DEFAULT_PROMPT_FILE)

# Controlled vocabularies the extracted concepts must be grounded in.
# Order = routing precedence. Override per dataset/domain via --taxonomy.
# NOTE: only use example IDs verified against the dumps.
DEFAULT_TAXONOMY = (
	'  - WordNet 3.0 (NLTK synset names), for generic objects, actions, and occupations: '
	'"<lemma> [wn:<synset_name>]", where <lemma> is one of the synset\'s lemmas with '
	'underscores replaced by spaces (e.g., "tank [wn:tank.n.01]")\n'
	'  - Library of Congress Thesaurus for Graphic Materials (TGM), for photographic or '
	'documentary subject terms not covered by WordNet: '
	'"<preferred_label> [tgm:tgm<6-digit id>]"\n'
	'  - Getty Art & Architecture Thesaurus (AAT), for materials, object types, and '
	'cultural-heritage concepts not covered by WordNet or TGM: '
	'"<preferred_label> [aat:300<6-digit id>]"\n'
	'  - Iconclass, ONLY for scene-level or iconographic subjects: '
	'"<preferred_label> [iconclass:<notation>]"'
)

# Default text injected for the {candidates} prompt placeholder when no
# verified candidate list is supplied (--candidate_list).
# DEFAULT_CANDIDATES_TEXT = ("    (none provided — you have no lookup tool; rely only on identifiers you are confidently certain of, and omit any concept you cannot verify)")
DEFAULT_CANDIDATES_TEXT = ("    (unavailable — you have no lookup tool; rely only on identifiers you can confidently validate and discard unverified concepts)")

# Runtime grounding-validation settings (populated from CLI args in main()).
# WordNet IDs are validated with NLTK when available; AAT/Iconclass IDs are
# validated only when a local id->label vocabulary file is supplied.
GROUNDING_CONFIG: Dict[str, Any] = {
	"aat_vocab": None,
	"tgm_vocab": None,
	"iconclass_vocab": None,
	"allowed_concepts": None,
	"require_verified": False,
	"validate_wordnet": True,
}

# Getty AAT label lookup: aat_id -> preferred label, built once and cached on disk.
AAT_RECORD_URL = "https://vocab.getty.edu/aat/{aat_id}.json"
AAT_LABEL_CACHE_FILE = os.path.join(str(cache_directory), "aat_id_to_label.json")
_AAT_LABEL_CACHE: Optional[Dict[str, Optional[str]]] = None

# Library of Congress TGM label lookup: tgm_id -> label, built once and cached on disk.
TGM_RECORD_URL = "https://id.loc.gov/vocabulary/graphicMaterials/{tgm_id}.json"
TGM_LABEL_CACHE_FILE = os.path.join(str(cache_directory), "tgm_id_to_label.json")
_TGM_LABEL_CACHE: Optional[Dict[str, Optional[str]]] = None

def _check_path(p):
	if isinstance(p, str) and os.path.exists(p):
		return p
	return None

def _check_url(u):
	return u if isinstance(u, str) else None

def _check_desc(d):
	return d if (d and isinstance(d, str)) else None

def is_empty_concepts(concepts: Optional[Dict[str, Any]]) -> bool:
	if not concepts or not isinstance(concepts, dict):
		return True
	return (
		not concepts.get("text_concepts") and
		not concepts.get("visual_concepts") and
		not concepts.get("fused_concepts")
	)

def flush_jsonl_state(jsonl_path: str, state: Dict[int, Dict[str, Any]], verbose: bool = False):
	"""
	Atomically rewrite JSONL so there is exactly one row per id.
	"""
	tmp_path = f"{jsonl_path}.tmp"

	with open(tmp_path, "w", encoding="utf-8") as f:
		for sid in sorted(state.keys(), key=str):
			f.write(json.dumps(state[sid], ensure_ascii=False) + "\n")

	os.replace(tmp_path, jsonl_path)

	if verbose:
		print(f"[SAVE] Compacted JSONL written to: {jsonl_path} ({len(state)} rows)")

def load_jsonl_state(
	jsonl_path: str, 
	column: str, 
	verbose: bool = False
) -> Dict[str, Dict[str, Any]]:
	state: Dict[str, Dict[str, Any]] = {}
	if not os.path.exists(jsonl_path):
		if verbose:
			print(f"[WARN] {jsonl_path} not found => Return empty state dict.")
		return state

	with open(jsonl_path, "r", encoding="utf-8") as f:
		for line_no, line in enumerate(f, start=1):
			line = line.strip()
			if not line:
				continue
			try:
				rec = json.loads(line)
				sid = rec.get("doc_url")
				if sid is None:
					continue
				# Skip legacy int-keyed rows
				if isinstance(sid, int) or (isinstance(sid, str) and sid.lstrip('-').isdigit()):
					if verbose:
						print(f"[WARN] Skipping legacy int-keyed row: {sid}")
					continue
				
				# Upgrade legacy rows whose lists still hold '[vocab:id]' strings.
				_normalize_legacy_concepts(rec, column)

				# Non-empty wins: only overwrite if incoming record is non-empty
				# or if the key has never been seen before
				incoming_concepts = rec.get(column, {})
				if sid not in state:
					state[sid] = rec
				elif not is_empty_concepts(incoming_concepts):
					state[sid] = rec  # upgrade empty → non-empty
				# else: keep existing non-empty, discard incoming empty
			except Exception as e:
				if verbose:
					print(f"[WARN] Skipping malformed JSONL line {line_no}: {e}")
				continue
	
	if verbose:
		n_empty = sum(1 for r in state.values() if is_empty_concepts(r.get(column, {})))
		print(f"[LOAD] {len(state)} unique ids | {n_empty} empty (will retry)")
	
	return state

def _load_mlm_(
	model_id: str,
	quantization_bits: Optional[int] = None,  # None => no quantization; 4 or 8 => quantize
	inference_overhead: float = 1.1,
	force_multi_gpu: bool = False,
	verbose: bool = False,
) -> Tuple[tfs.PreTrainedTokenizerBase, torch.nn.Module]:
	"""
	Load a Multimodal-Language Model (MLM) with optimal settings.
	
	Implements intelligent device strategy (aligned with _load_llm_ and _load_vlm_):
	1. For small models (<20GB): Single GPU for speed
	2. For large models (>=20GB): Multi-GPU distribution
	3. Adaptive VRAM buffering based on GPU size
	4. Quantization-aware memory allocation
	5. Model-aware attention & dtype selection with automatic fallback
	6. Avoids disk offloading at all costs
	
	Args:
		model_id: HuggingFace model identifier
		quantization_bits: None (no quant), or 4 / 8 for bitsandbytes quantization
		inference_overhead: Multiplicative VRAM overhead factor (default: 1.1)
		force_multi_gpu: Force multi-GPU distribution (for large models)
		verbose: Enable verbose logging
	
	Returns:
		Tuple of (processor, model)
	"""
	if quantization_bits is not None and quantization_bits not in (4, 8):
		raise ValueError(f"quantization_bits must be None, 4, or 8 (got {quantization_bits})")
	if verbose:
		print(f"\n{'='*110}")
		print(f"[MODEL] Loading {model_id} on cache_dir: {cache_directory}")

	# ========== Version and CUDA info ==========
	n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
	if verbose:
		print(f"[VERSIONS] torch : {torch.__version__} transformers: {tfs.__version__}")
		print(f"[INFO] CUDA available?        : {torch.cuda.is_available()} {n_gpus} GPU(s) available: {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}")
		if torch.cuda.is_available():
			cur = torch.cuda.current_device()
			major, minor = torch.cuda.get_device_capability(cur)
			print(f"[INFO] Compute capability     : {major}.{minor}")
			print(f"[INFO] BF16 support?          : {torch.cuda.is_bf16_supported()}")
			print(f"[INFO] CUDA memory allocated  : {torch.cuda.memory_allocated(cur)//(1024**2)} MiB")
			print(f"[INFO] CUDA memory reserved   : {torch.cuda.memory_reserved(cur)//(1024**2)} MiB")
		else:
			print("[INFO] Running on CPU only")
	
	# ========== HuggingFace login ==========
	try:
		if verbose:
			print(f"[INFO] Logging in to HuggingFace Hub...")
		hf_token = os.getenv("HUGGINGFACE_TOKEN")
		if hf_token:
			huggingface_hub.login(token=hf_token)
		elif verbose:
			print("[INFO] HUGGINGFACE_TOKEN not set — proceeding without Hub login.")
	except Exception as e:
		print(f"<!> Failed to login to HuggingFace Hub: {e}")
		raise e
	
	# ========== Load config ==========
	config = tfs.AutoConfig.from_pretrained(model_id, trust_remote_code=True)
	# ROCm: Disable grouped_mm for MoE models on AMD GPUs
	if getattr(torch.version, "hip", None) is not None:
		config._experts_implementation = "eager"
		if hasattr(config, "text_config") and config.text_config is not None:
			config.text_config._experts_implementation = "eager"

	# FP8 support (guard against None layer_overrides)
	q_cfg = getattr(config, "quantization_config", None)
	if q_cfg is not None:
		if isinstance(q_cfg, dict):
			if q_cfg.get("layer_overrides") is None:
				q_cfg["layer_overrides"] = {}
		elif hasattr(q_cfg, "layer_overrides"):
			if q_cfg.layer_overrides is None:
				q_cfg.layer_overrides = {}

	if verbose:
		print(f"[INFO] {model_id}")
		print(config)
		print("-"*120)
	
	# ========== Determine model class ==========
	model_cls = None
	if config.architectures:
		cls_name = config.architectures[0]
		if hasattr(tfs, cls_name):
			model_cls = getattr(tfs, cls_name)
	
	if model_cls is None:
		if verbose:
			print(f"[INFO] Architecture {config.architectures} not natively in transformers. Checking auto_map for remote code...")
		
		# For custom models requiring trust_remote_code=True, find the correct Auto class
		auto_map = getattr(config, "auto_map", {})
		if "AutoModelForImageTextToText" in auto_map:
			model_cls = getattr(tfs, "AutoModelForImageTextToText", tfs.AutoModelForCausalLM)
		elif "AutoModelForCausalLM" in auto_map:
			model_cls = tfs.AutoModelForCausalLM
		elif "AutoModel" in auto_map:
			model_cls = tfs.AutoModel
		else:
			if verbose:
				print(f"[WARN] No specific auto_map found. Defaulting to AutoModelForCausalLM.")
			model_cls = tfs.AutoModelForCausalLM

	if verbose:
		print(f"[INFO] Using model class: {model_cls.__name__}")

	# ========== Model-aware attention & dtype (from utils.get_model_kwargs) ==========
	attention, dtype = get_model_kwargs(model_cls=model_cls, verbose=verbose)
	
	# ========== Quantization config ==========
	quantization_config = None
	if quantization_bits is not None:
		if quantization_bits == 8:
			quantization_config = tfs.BitsAndBytesConfig(
				load_in_8bit=True,
				bnb_8bit_compute_dtype=dtype,
				llm_int8_enable_fp32_cpu_offload=False,
			)
		elif quantization_bits == 4:
			quantization_config = tfs.BitsAndBytesConfig(
				load_in_4bit=True,
				bnb_4bit_quant_type="nf4",
				bnb_4bit_compute_dtype=dtype,
				bnb_4bit_use_double_quant=True,
			)
		else:
			raise ValueError(f"quantization_bits must be 4, 8, or None, got {quantization_bits}")
		
		if verbose:
			print(f"[INFO] {model_id} Quantization enabled: {quantization_bits}-bit")
	
	# ========== Processor loading ==========
	processor = tfs.AutoProcessor.from_pretrained(
		model_id,
		trust_remote_code=True,
		cache_dir=str(cache_directory),
		token=hf_token,
		quantization_config=quantization_config,
	)
	if verbose:
		print(f"[INFO] {model_id} Processor: {processor.__class__.__name__}")
	
	# Extract tokenizer
	if hasattr(processor, "tokenizer"):
		tokenizer = processor.tokenizer
	elif hasattr(processor, "text_tokenizer"):
		tokenizer = processor.text_tokenizer
	else:
		raise ValueError("Unable to locate tokenizer in processor")
	if hasattr(tokenizer, "padding_side") and tokenizer.padding_side is not None:
		tokenizer.padding_side = "left"

	def get_estimated_gb_size(model_id: str) -> float:
		try:
			info = huggingface_hub.model_info(model_id, token=hf_token, files_metadata=True)
		except Exception as e:
			raise ValueError(f"Failed to fetch model info for {model_id}: {e}")

		disk_bytes = 0
		param_count = None

		# 1. Sum actual file sizes (most reliable when available; exclude alternate quant formats)
		if info.siblings:
			valid_files = [
				s for s in info.siblings
				if s.size and (s.rfilename.endswith(".safetensors") or s.rfilename.endswith(".bin"))
				and not any(x in s.rfilename.lower() for x in ['int8', 'int4', 'fp8', 'gguf', 'onnx', 'awq', 'gptq'])
			]
			if not valid_files:
				valid_files = [
					s for s in info.siblings
					if s.size and (s.rfilename.endswith(".safetensors") or s.rfilename.endswith(".bin"))
				]
			disk_bytes = sum(s.size for s in valid_files)

		# 2. Try safetensors metadata (parameter count)
		if hasattr(info, "safetensors") and info.safetensors:
			safet = info.safetensors
			if isinstance(safet, dict):
				param_count = safet.get("total")
			elif hasattr(safet, "total"):
				param_count = safet.total

		# 3. Choose best source and apply realistic multiplier (matches _load_llm_ and _load_vlm_)
		if disk_bytes > 0:
			return (disk_bytes * 1.01) / (1024 ** 3)

		if param_count:
			return (param_count * 2.0 * 1.22) / (1024 ** 3)

		raise ValueError(
			f"No usable size info for {model_id}. "
			"No file sizes, parameter count, or safetensors metadata available."
		)

	estimated_size_gb = get_estimated_gb_size(model_id)
	
	if verbose:
		print(f"[INFO] {model_id} Estimated size: {estimated_size_gb:.2f} GB (fp16)")
	
	# ========== Dynamic Device Strategy with Adaptive VRAM Buffering ==========
	max_memory = {}
	
	if n_gpus > 0:
		total_vram_available = 0
		gpu_vram = []
		
		for i in range(n_gpus):
			props = torch.cuda.get_device_properties(i)
			if verbose:
				print(f"GPU {i}: {props}")

			vram_gb = props.total_memory / (1024**3)
			gpu_vram.append(vram_gb)
			total_vram_available += vram_gb
		
		# ADAPTIVE BUFFER: Scale based on GPU size (matches _load_llm_ and _load_vlm_)
		if gpu_vram[0] < 10: vram_buffer_gb = 0.5
		elif gpu_vram[0] < 20: vram_buffer_gb = 2.0
		else: vram_buffer_gb = 3.0

		if verbose:
			print(f"[INFO] VRAM buffer: {vram_buffer_gb:.2f} GB")

		# For quantization, reduce buffer further
		if quantization_bits is not None:
			vram_buffer_gb = max(0.5, vram_buffer_gb * 0.5)
			if verbose:
				print(f"[INFO] Quantization enabled - reducing VRAM buffer to {vram_buffer_gb:.1f} GB")
				
		# Adjust estimated size for quantization
		adjusted_size = estimated_size_gb
		if quantization_bits is not None:
			if quantization_bits == 8:
				adjusted_size = estimated_size_gb * 0.5
			elif quantization_bits == 4:
				adjusted_size = estimated_size_gb * 0.25
			
			if verbose:
				print(f"[INFO] Adjusted size for {quantization_bits}-bit quantization: {adjusted_size:.1f} GB")
		
		# ========== PRE-FLIGHT VRAM VALIDATION ==========
		required_vram = adjusted_size * inference_overhead
		usable_vram = total_vram_available - (n_gpus * vram_buffer_gb)

		if verbose:
			print(f"\n[VRAM CHECK] Pre-flight validation:")
			print(f"\t• Estimated Model size (fp16): {adjusted_size:.2f} GB (with {inference_overhead}x overhead): {required_vram:.2f} GB")
			print(f"\t• Available VRAM (total):      {total_vram_available:.2f} GB")
			print(f"\t• Available VRAM (usable):     {usable_vram:.2f} GB ({n_gpus}x GPU(s), {vram_buffer_gb:.2f} GB buffer per GPU)")

		# Check if model will fit
		if required_vram > usable_vram:
			print("\n" + "="*80)
			print("❌ INSUFFICIENT VRAM ERROR")
			print("="*80)
			print(f"\nModel: {model_id}")
			print(f"Estimated Model size: {adjusted_size:.1f} GB")
			print(f"Required VRAM (with overhead): {required_vram:.1f} GB")
			print(f"Available VRAM: {usable_vram:.1f} GB ({n_gpus}x GPUs)")
			print(f"\nDeficit: {required_vram - usable_vram:.1f} GB SHORT")
			print("\nSOLUTIONS:")
			
			if not quantization_bits:
				print("\n1. ✅ ENABLE QUANTIZATION (Recommended):")
				print("   quantization_bits=8")
				quant8_size = estimated_size_gb * 0.5
				quant8_required = quant8_size * inference_overhead
				quant8_fits = "✅ YES" if quant8_required < usable_vram else "❌ NO, try 4-bit"
				print(f"   → Reduces size to ~{quant8_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant8_required:.1f} GB")
				print(f"   → Will fit: {quant8_fits}")
				
				print("\n2. ⚠️  ENABLE 4-BIT QUANTIZATION (More aggressive):")
				print("   quantization_bits=4")
				quant4_size = estimated_size_gb * 0.25
				quant4_required = quant4_size * inference_overhead
				print(f"   → Reduces size to ~{quant4_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				print(f"   → Will fit: ✅ YES")
			else:
				if quantization_bits == 8:
					print("\n1. ⚠️  TRY 4-BIT QUANTIZATION:")
					print("   quantization_bits=4")
					quant4_size = estimated_size_gb * 0.25
					quant4_required = quant4_size * inference_overhead
					print(f"   → Reduces size to ~{quant4_size:.1f} GB")
					print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				
				print("\n2. 🔄 USE LARGER GPU:")
				print("   • A100 80GB available")
				print("   • Switch to Mahti gpusmall partition")
				
				print("\n3. 📉 USE SMALLER MODEL:")
				print("   • Qwen3-VL-8B-Instruct (~16 GB)")
				print("   • Qwen2.5-VL-7B-Instruct (~14 GB)")
			
			print("\n" + "="*80 + "\n")
			
			raise RuntimeError(
				f"Model requires {required_vram:.2f} GB but only {usable_vram:.2f} GB available. "
				f"Enable quantization or use larger GPU."
			)

		if verbose:
			print(f"[VRAM] PASSED: Model will fit!")

		# Decision: Single GPU vs Multi GPU
		single_gpu_capacity = gpu_vram[0] - vram_buffer_gb
		is_large_model = adjusted_size >= 20

		if verbose:
			print(f"\t• Single GPU capacity: {single_gpu_capacity:.2f} GB (GPU VRAM: {gpu_vram[0]:.2f} GB - {vram_buffer_gb:.2f} GB buffer)")
			print(f"\t• is {model_id} Large? (adjusted_size: {adjusted_size:.2f} > 20GB) : {is_large_model}")

		use_single_gpu = (
			not force_multi_gpu and
			not is_large_model and
			adjusted_size < single_gpu_capacity * 0.8 and
			(n_gpus == 1 or adjusted_size < 20)
		)
		
		if use_single_gpu:
			max_memory[0] = f"{max(1, single_gpu_capacity):.0f}GB"
			strategy_desc = f"Single GPU (GPU 0, limit: {max_memory[0]})"
		else:
			# Multi-GPU distribution [Model Parallelism]
			for i in range(n_gpus):
				if gpu_vram[i] < 10:
					buffer = vram_buffer_gb if i == 0 else 0.5
				else:
					buffer = vram_buffer_gb if i == 0 else 2
				
				if quantization_bits is not None:
					buffer = buffer * 0.5
				
				max_memory[i] = f"{max(1, gpu_vram[i] - buffer):.0f}GB"
			
			total_usable = sum(float(v.replace('GB', '')) for v in max_memory.values())
			strategy_desc = (
				f"{model_id} is too large ({adjusted_size:.2f} GB "
				f"+ {inference_overhead}x overhead = "
				f"{required_vram:.2f} GB) to fit in a single GPU "
				f"({single_gpu_capacity:.2f} GB) => Multi-GPU [Model Parallelism] "
				f"({n_gpus} Available GPUs, {total_usable:.0f}GB total)"
			)
			
			if verbose:
				print(f"[INFO] Using multi-GPU strategy:")
				print(f"• Estimated model size: {estimated_size_gb:.1f} GB (fp16)")
				if quantization_bits is not None:
					print(f"• Adjusted for quantization: {adjusted_size:.1f} GB")
				print(f"• Single GPU capacity: {single_gpu_capacity:.1f} GB")
				print(f"• Total VRAM: {total_vram_available:.1f} GB")
				if force_multi_gpu:
					print(f"• Reason: force_multi_gpu=True")
	else:
		strategy_desc = "CPU (no GPUs)"
	
	if verbose:
		print(f"\n[INFO] {strategy_desc}")
		if max_memory:
			print(f"Max memory per GPU: {max_memory}")
	
	# ========== Base Model Loading Kwargs ==========
	model_kwargs: Dict[str, Any] = {
		"config": config,
		"low_cpu_mem_usage": True,
		"trust_remote_code": True,
		"token": hf_token,
		"cache_dir": str(cache_directory),
		"attn_implementation": attention,
		"dtype": dtype,
	}
	
	if quantization_bits is not None:
		model_kwargs["quantization_config"] = quantization_config
	
	if n_gpus > 0:
		model_kwargs.update(device_map="auto", max_memory=max_memory)

	if verbose:
		print(f"\n[LOADING] {model_id}")
		print(f"{pprint.pformat(model_kwargs)}\n")

	# ========== Load Model with Attention Fallback ==========
	model = None
	while True:
		try:
			curr_attn = model_kwargs.get("attn_implementation")
			config._attn_implementation = curr_attn
			if hasattr(config, "text_config") and config.text_config is not None:
				config.text_config._attn_implementation = curr_attn

			model = model_cls.from_pretrained(model_id, **model_kwargs)
			break
		except (ImportError, ValueError) as e:
			err_text = str(e).lower()
			curr_attn = model_kwargs.get("attn_implementation")
			if any(term in err_text for term in ["kernel", "flash", "attn"]) and curr_attn != "eager":
				fallback = "sdpa" if curr_attn == "flash_attention_2" else "eager"
				if verbose:
					print(f"\n[WARN] Failed with attn_implementation='{curr_attn}'. Retrying with '{fallback}'...")
				model_kwargs["attn_implementation"] = fallback
			else:
				if verbose:
					print(f"[ERROR] Failed to load {model_id}\n{e}")
				raise e
	
	model.eval()
	
	# ========== Model Info & Verification ==========
	if verbose:
		print(f"\n[MODEL] {model_id} {model.__class__.__name__}")
		try:
			first_param = next(model.parameters())
			print(f"   • First parameter dtype: {first_param.dtype}")
			print(f"   • First parameter device: {first_param.device}")
		except StopIteration:
			pass
		
		total_params = sum(p.numel() for p in model.parameters())
		approx_fp16_gb = total_params * 2 / (1024 ** 3)
		approx_fp8_gb = total_params * 1 / (1024 ** 3)
		approx_fp4_gb = total_params * 0.5 / (1024 ** 3)
		
		print(f"   • Total parameters: {total_params:,}")
		print(f"   • Actual model size (fp16): {approx_fp16_gb:.2f} GB")
		if quantization_bits is not None:
			if quantization_bits == 8:
				print(f"   • Actual model size (int8): {approx_fp8_gb:.2f} GB")
			elif quantization_bits == 4:
				print(f"   • Actual model size (int4): {approx_fp4_gb:.2f} GB")
		
		# Validate estimation
		estimation_error = abs(estimated_size_gb - approx_fp16_gb) / approx_fp16_gb * 100
		if estimation_error > 50:
			print(f"   ⚠️  WARNING: Size estimation was off by {estimation_error:.0f}%!")
			print(f"      Estimated: {estimated_size_gb:.1f} GB, Actual: {approx_fp16_gb:.1f} GB")
		
		if hasattr(model, "hf_device_map"):
			dm = model.hf_device_map
			
			# Check for disk offloading
			disk_layers = [k for k, v in dm.items() if v == "disk"]
			cpu_layers = [k for k, v in dm.items() if v == "cpu"]
			
			if disk_layers:
				print(f"\n{'='*70}")
				print(f"❌ CRITICAL WARNING: {len(disk_layers)} layers on DISK!")
				print(f"{'='*70}")
				print(f"This will cause 100-1000x slowdown!")
				print(f"\nSOLUTIONS:")
				print(f"  1. Use quantization: ex) quantization_bits=8")
				print(f"  2. Force multi-GPU: force_multi_gpu=True")
				print(f"  3. Use smaller model variant")
				print(f"  4. Use 4-bit quantization for even more memory savings")
				print(f"{'='*70}\n")
			
			if cpu_layers:
				print(f"\n⚠️  WARNING: {len(cpu_layers)} layers on CPU (slower than GPU)")
			
			# Count GPU distribution
			gpu_counts = {}
			for layer_name, device in dm.items():
				if isinstance(device, int):
					gpu_counts[device] = gpu_counts.get(device, 0) + 1
			
			if gpu_counts:
				print(f"\n[INFO] GPU Distribution:")
				total_gpu_layers = sum(gpu_counts.values())
				for gpu_id in sorted(gpu_counts.keys()):
					count = gpu_counts[gpu_id]
					pct = count / total_gpu_layers * 100 if total_gpu_layers > 0 else 0
					print(f"   • GPU {gpu_id}: {count} layers ({pct:.1f}%)")
			
			# Show device map only if there are issues
			if disk_layers or cpu_layers:
				print(f"\n[INFO] Device map (showing problematic layers):")
				for k, v in dm.items():
					if v in ["disk", "cpu"]:
						print(f"   {k}: {v}")
			elif not disk_layers and not cpu_layers:
				print(f"\nAll layers on GPU - optimal performance!")
		
		# print(f"\n[LOADED] {model_id}\n{model.config}")
		print(f"\n{model_id}")
		print(processor)
	
	return processor, model

def build_safe_gen_kwargs(
	model,
	processor,
	max_generated_tks: int,
	verbose: bool=False,
):
	"""
	Build safe generation kwargs by inspecting the model's generation_config.
	Returns a clean dictionary ready to be passed to model.generate().
	"""
	if verbose:
			print("=" * 80)
			print("MODEL GENERATION CONFIG INSPECTION")
			print("=" * 80)
	gen_config = getattr(model, "generation_config", None)

	# ── Inspection ─────────────────────────────────────────────────────
	if gen_config is not None:
			if verbose:
					print("Declared in model's generation_config:")
					declared = {k: v for k, v in vars(gen_config).items()
											if not k.startswith("_") and v is not None}
					for k, v in sorted(declared.items()):
							print(f"  • {k:25} = {v}")
	else:
			if verbose:
					print("No generation_config found.")
	if verbose:
			print("-" * 60)
			print(f"Tokenizer eos_token_id : {getattr(processor.tokenizer, 'eos_token_id', None)}")
			print(f"Tokenizer pad_token_id : {getattr(processor.tokenizer, 'pad_token_id', None)}")
			print("=" * 80)

	# Build gen_kwargs
	gen_kwargs = {
		"max_new_tokens": max_generated_tks,
		"use_cache": True,
	}

	# eos_token_id - prefer model's config
	if gen_config is not None and getattr(gen_config, "eos_token_id", None) is not None:
			gen_kwargs["eos_token_id"] = gen_config.eos_token_id
			if verbose:
					print(f"✓ Using model's eos_token_id     = {gen_config.eos_token_id}")
	else:
			gen_kwargs["eos_token_id"] = processor.tokenizer.eos_token_id
			if verbose:
					print(f"→ Using tokenizer eos_token_id   = {processor.tokenizer.eos_token_id}")
	# pad_token_id
	if hasattr(processor.tokenizer, "pad_token_id") and processor.tokenizer.pad_token_id is not None:
			gen_kwargs["pad_token_id"] = processor.tokenizer.pad_token_id
			if verbose:
					print(f"✓ Using tokenizer pad_token_id   = {processor.tokenizer.pad_token_id}")

	# Sampling parameters
	sampling_params = {
		"temperature": 0.0, # removes randomness. Best for strict output format.
		"top_p": 1.0, # No nucleus sampling — full vocabulary is considered, but greedy takes over.
		"top_k": 1, # consider single most probable token (works with greedy).
		"do_sample": False, # greedy decoding, deterministic mode. Critical for JSON.
	}

	for param, desired_value in sampling_params.items():
		current_value = getattr(gen_config, param, None) if gen_config is not None else None
		
		if current_value is not None:
			if verbose:
				print(f"✓ Found default: {param:12} = {current_value}")
			if current_value != desired_value:
				gen_kwargs[param] = desired_value
				if verbose:
					print(f"  → Overriding to: {desired_value}")
			else:
				if verbose:
					print(f"  → Keeping model's default")
		else:
			gen_kwargs[param] = desired_value
			if verbose:
				print(f"⚠️  Setting (was None): {param:12} = {desired_value}")
	
	if verbose:
		print(f"\nFINAL gen_kwargs: {gen_kwargs}\n")

	return gen_kwargs

def verify(p: str):
	if p is None or not os.path.exists(p):
		return None

	try:
		with open(p, 'rb') as f:
			header = f.read(3)
			if header == b'\xff\xd8\xff':  # Valid JPEG SOI marker
				return p
		return None
	except Exception:
		return None

_GROUNDED_ITEM_RE = re.compile(
	r"^\s*(?P<label>.+?)\s*\[\s*(?P<vocab>wn|wordnet|tgm|aat|iconclass)\s*:\s*(?P<id>[^\]]+?)\s*\]\s*$",
	re.IGNORECASE,
)

_WORDNET = None
_WORDNET_LOADED = False

def _norm_label(s: str) -> str:
	s = str(s).strip().lower().replace("_", " ").replace("-", " ")
	s = re.sub(r"\s+", " ", s)
	return s.strip(" .,;:'\"")

def _split_grounded_item(item: str) -> Optional[Dict[str, str]]:
	"""Parse '<label> [<vocab>:<id>]' into its parts, or None if malformed."""
	if not isinstance(item, str):
		return None
	m = _GROUNDED_ITEM_RE.match(item)
	if not m:
		return None
	vocab = m.group("vocab").lower()
	if vocab == "wordnet":
		vocab = "wn"
	return {
		"label": m.group("label").strip(),
		"vocab": vocab,
		"id": m.group("id").strip(),
	}

def _get_wordnet():
	global _WORDNET, _WORDNET_LOADED
	if _WORDNET_LOADED:
		return _WORDNET
	_WORDNET_LOADED = True
	try:
		from nltk.corpus import wordnet as wn
		wn.synset("dog.n.01")  # force corpus load
		_WORDNET = wn
	except Exception as e:
		_WORDNET = None
		print(f"[WARN] WordNet validation unavailable ({type(e).__name__}: {e}). WordNet IDs will be marked unverified.")
	return _WORDNET

def _load_vocab_map(path: Optional[str]) -> Optional[Dict[str, str]]:
	"""Load an id->label map from a JSON dict/list or a TSV/CSV file."""
	if not path:
		return None
	if not os.path.exists(path):
		print(f"[WARN] Vocabulary file not found: {path}")
		return None
	try:
		if path.lower().endswith(".json"):
			with open(path, "r", encoding="utf-8") as f:
				data = json.load(f)
			if isinstance(data, dict):
				return {str(k).strip(): str(v).strip() for k, v in data.items()}
			if isinstance(data, list):
				out = {}
				for row in data:
					if isinstance(row, dict) and "id" in row and "label" in row:
						out[str(row["id"]).strip()] = str(row["label"]).strip()
				return out
		else:
			out = {}
			with open(path, "r", encoding="utf-8") as f:
				for line in f:
					line = line.rstrip("\n")
					if not line or line.startswith("#"):
						continue
					parts = line.split("\t") if "\t" in line else line.split(",", 1)
					if len(parts) < 2:
						continue
					k, v = parts[0].strip(), parts[1].strip()
					if k.lower() in ("id", "notation", "concept_id"):
						continue
					out[k] = v
			return out
	except Exception as e:
		print(f"[WARN] Failed to load vocabulary file {path}: {e}")
		return None
	return None

def get_aat_label(aat_id: str, cache_path: Optional[str] = None, timeout: int = 15) -> Optional[str]:
	"""Return the preferred Getty AAT label for an extracted AAT ID, or None.

	The aat_id -> label map is loaded once from a JSON cache file and updated
	on cache misses by fetching the record from Getty's Linked Art JSON
	endpoint (https://vocab.getty.edu/aat/<id>.json). 404s are cached as None.
	"""
	global _AAT_LABEL_CACHE
	cache_file = cache_path or AAT_LABEL_CACHE_FILE
	if _AAT_LABEL_CACHE is None:
		_AAT_LABEL_CACHE = {}
		if os.path.exists(cache_file):
			try:
				with open(cache_file, "r", encoding="utf-8") as f:
					_AAT_LABEL_CACHE = json.load(f)
			except Exception as e:
				print(f"[WARN] Failed to load AAT label cache {cache_file}: {e}")
				_AAT_LABEL_CACHE = {}

	key = str(aat_id).strip()
	if key.lower().startswith("aat:"):
		key = key[4:]
	key = key.rstrip("/").rsplit("/", 1)[-1]
	if key.lower().endswith(".json"):
		key = key[:-5]
	if not key.isdigit():
		return None

	if key in _AAT_LABEL_CACHE:
		return _AAT_LABEL_CACHE[key]

	label = None
	try:
		r = requests.get(AAT_RECORD_URL.format(aat_id=key), timeout=timeout)
		if r.status_code == 200:
			record = r.json()
			for node in record.get("identified_by", []) or []:
				if not isinstance(node, dict) or node.get("type") != "Name":
					continue
				roles = {c.get("_label") for c in node.get("classified_as", []) or [] if isinstance(c, dict)}
				if "preferred term" in roles and node.get("content"):
					label = str(node["content"]).strip()
					break
			if label is None and record.get("_label"):
				label = str(record["_label"]).strip()
		elif r.status_code != 404:
			print(f"[WARN] Getty AAT lookup failed for {key}: HTTP {r.status_code}")
			return None
	except Exception as e:
		print(f"[WARN] Getty AAT lookup failed for {key}: {type(e).__name__}: {e}")
		return None

	_AAT_LABEL_CACHE[key] = label
	try:
		with open(cache_file, "w", encoding="utf-8") as f:
			json.dump(_AAT_LABEL_CACHE, f, ensure_ascii=False, indent=1, sort_keys=True)
	except Exception as e:
		print(f"[WARN] Failed to write AAT label cache {cache_file}: {e}")
	return label

def _jsonld_literal(value: Any) -> Optional[str]:
	"""Return the first '@value' string from a JSON-LD literal or list of literals."""
	if isinstance(value, list):
		for v in value:
			lit = _jsonld_literal(v)
			if lit:
				return lit
		return None
	if isinstance(value, dict):
		v = value.get("@value")
		return str(v).strip() if v is not None else None
	if isinstance(value, str):
		return value.strip()
	return None

def get_tgm_label(tgm_id: str, cache_path: Optional[str] = None, timeout: int = 15) -> Optional[str]:
	"""Return the Library of Congress TGM label for an extracted TGM ID, or None.

	The tgm_id -> label map is loaded once from a JSON cache file and updated
	on cache misses by fetching the record from id.loc.gov
	(https://id.loc.gov/vocabulary/graphicMaterials/<id>.json). 404s are cached
	as None. Variant (nonpostable) records return their own variant label; use
	the 'useInstead' authority ID for the preferred term.
	"""
	global _TGM_LABEL_CACHE
	cache_file = cache_path or TGM_LABEL_CACHE_FILE
	if _TGM_LABEL_CACHE is None:
		_TGM_LABEL_CACHE = {}
		if os.path.exists(cache_file):
			try:
				with open(cache_file, "r", encoding="utf-8") as f:
					_TGM_LABEL_CACHE = json.load(f)
			except Exception as e:
				print(f"[WARN] Failed to load TGM label cache {cache_file}: {e}")
				_TGM_LABEL_CACHE = {}

	key = str(tgm_id).strip().lower()
	if key.startswith("tgm:"):
		key = key[4:]
	key = key.rstrip("/").rsplit("/", 1)[-1]
	if key.endswith(".json"):
		key = key[:-5]
	if key.isdigit():
		key = f"tgm{int(key):06d}"
	if not re.fullmatch(r"tgm\d+", key):
		return None

	if key in _TGM_LABEL_CACHE:
		return _TGM_LABEL_CACHE[key]

	label = None
	try:
		r = requests.get(TGM_RECORD_URL.format(tgm_id=key), timeout=timeout)
		if r.status_code == 200:
			graph = r.json()
			if isinstance(graph, dict):
				graph = [graph]
			record = None
			for node in graph or []:
				if isinstance(node, dict) and str(node.get("@id", "")).rstrip("/").endswith("/" + key):
					record = node
					break
			if record is not None:
				for field in (
					"http://www.w3.org/2004/02/skos/core#prefLabel",
					"http://www.loc.gov/mads/rdf/v1#authoritativeLabel",
					"http://www.w3.org/2008/05/skos-xl#literalForm",
				):
					label = _jsonld_literal(record.get(field))
					if label:
						break
		elif r.status_code != 404:
			print(f"[WARN] TGM lookup failed for {key}: HTTP {r.status_code}")
			return None
	except Exception as e:
		print(f"[WARN] TGM lookup failed for {key}: {type(e).__name__}: {e}")
		return None

	_TGM_LABEL_CACHE[key] = label
	try:
		with open(cache_file, "w", encoding="utf-8") as f:
			json.dump(_TGM_LABEL_CACHE, f, ensure_ascii=False, indent=1, sort_keys=True)
	except Exception as e:
		print(f"[WARN] Failed to write TGM label cache {cache_file}: {e}")
	return label

def _load_candidate_list(path: Optional[str]) -> Optional[Dict[tuple, Dict[str, str]]]:
	"""Load a verified candidate list of '<label> [<vocab>:<id>]' entries.

	Accepts a text file with one entry per line (same format as model output)
	or a JSON list of such strings / {"label", "vocab", "id"} objects.
	Returns {(vocab, id_lower): {"label", "vocab", "id"}} or None.
	"""
	if not path:
		return None
	if not os.path.exists(path):
		print(f"[WARN] Candidate list file not found: {path}")
		return None
	try:
		with open(path, "r", encoding="utf-8") as f:
			raw = f.read()
		rows: List[Any]
		if path.lower().endswith(".json"):
			data = json.loads(raw)
			rows = data if isinstance(data, list) else []
		else:
			rows = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
		entries: Dict[tuple, Dict[str, str]] = {}
		for row in rows:
			item: Optional[Dict[str, str]]
			if isinstance(row, str):
				item = _split_grounded_item(row)
			elif isinstance(row, dict):
				item = {
					"label": str(row.get("label", "")).strip(),
					"vocab": str(row.get("vocab", "")).lower().strip(),
					"id": str(row.get("id", row.get("notation", ""))).strip(),
				}
				if item["vocab"] == "wordnet":
					item["vocab"] = "wn"
				if not (item["label"] and item["vocab"] and item["id"]):
					item = None
			else:
				item = None
			if item is None:
				continue
			entries[(item["vocab"], item["id"].lower())] = item
		if not entries:
			print(f"[WARN] No valid candidate entries loaded from {path}")
			return None
		return entries
	except Exception as e:
		print(f"[WARN] Failed to load candidate list {path}: {e}")
		return None

def _format_candidate_list(entries: Optional[Dict[tuple, Dict[str, str]]]) -> str:
	"""Render the verified candidate list for the {candidates} prompt placeholder."""
	if not entries:
		return DEFAULT_CANDIDATES_TEXT
	lines = [
		"    You MUST pick every concept from this verified list; any identifier not in it is invalid:",
	]
	for item in entries.values():
		lines.append(f"    - {item['label']} [{item['vocab']}:{item['id']}]")
	return "\n".join(lines)

def _validate_grounded_item(item: Dict[str, str], cfg: Dict[str, Any]) -> Dict[str, Any]:
	"""
	Attach 'verified' (True/False/None) and canonicalize the label when possible.

	verified=True  : ID exists and label matches (candidate list, WordNet, or vocab dump)
	verified=False : ID invalid / not in candidate list / label mismatch (see 'reason')
	verified=None  : could not be checked (no WordNet, or no dump for that vocabulary)
	"""
	vocab, ident, label = item["vocab"], item["id"].strip(), item["label"]
	result = dict(item)
	result["verified"] = None

	# ---------- 1) Per-sample / global candidate whitelist (authoritative) ----------
	allowed = cfg.get("allowed_concepts")
	if allowed:
		allowed_item = allowed.get((vocab, ident.lower()))
		if allowed_item is None:
			result["verified"] = False
			result["reason"] = "not_in_candidate_list"
			return result
		if _norm_label(label) != _norm_label(allowed_item["label"]):
			result["verified"] = False
			result["reason"] = "label_mismatch"
			return result
		result["verified"] = True
		result["label"] = allowed_item["label"]
		return result

	# ---------- 2) WordNet (validated via NLTK) ----------
	if vocab == "wn":
		if not cfg.get("validate_wordnet", True):
			return result
		wn = _get_wordnet()
		if wn is None:
			return result
		try:
			syn = wn.synset(ident)
		except Exception:
			result["verified"] = False
			result["reason"] = "invalid_synset"
			return result

		lemmas = {_norm_label(l) for l in syn.lemma_names()}
		norm = _norm_label(label)
		variants = {norm}
		# Morphological base form (suffix-aware, unlike rstrip): "soldiers" -> "soldier"
		pos = "a" if syn.pos() == "s" else syn.pos()   # morphy has no 's' (satellite adj)
		try:
			base = wn.morphy(norm.replace(" ", "_"), pos)
		except Exception:
			base = None
		if base:
			variants.add(_norm_label(base))

		if variants & lemmas:
			result["verified"] = True
			result["label"] = syn.lemma_names()[0].replace("_", " ")  # canonical display label
		else:
			result["verified"] = False
			result["reason"] = "label_mismatch"
		return result

	# ---------- 3) TGM / AAT / Iconclass (validated only if a dump is supplied) ----------
	vocab_map = {
		"tgm": cfg.get("tgm_vocab"),
		"aat": cfg.get("aat_vocab"),
		"iconclass": cfg.get("iconclass_vocab"),
	}.get(vocab)

	if vocab_map is None:
		if vocab not in ("tgm", "aat", "iconclass"):
			result["verified"] = False
			result["reason"] = "unknown_vocab"
		return result  # known vocab but no dump loaded -> unverified (None)

	# Tolerate case differences in IDs (e.g., 'TGM000123' vs 'tgm000123')
	ref_label = vocab_map.get(ident)
	if ref_label is None:
		ref_label = vocab_map.get(ident.lower())
	if ref_label is None:
		result["verified"] = False
		result["reason"] = "invalid_id"
		return result

	if _norm_label(label) != _norm_label(ref_label):
		result["verified"] = False
		result["reason"] = "label_mismatch"
		return result

	result["verified"] = True
	result["label"] = ref_label
	return result

def _ground_concepts(
	parsed: Dict[str, Any],
	cfg: Optional[Dict[str, Any]] = None,
	verbose: bool = False,
) -> Dict[str, Any]:
	"""
	Split '<label> [<vocab>:<id>]' items into plain labels (for downstream
	embedding/NLI) plus a parallel '<key>_grounded' audit list.

	Enforces: valid format, optional vocabulary validation, one ID = one label,
	one concept = one ID, and per-list deduplication.
	"""
	cfg = cfg or GROUNDING_CONFIG
	stats = {
		"kept": 0,
		"dropped_malformed": 0,
		"dropped_invalid": 0,
		"dropped_unverified": 0,
		"dropped_conflict": 0,
		"dropped_fused_copy": 0,
	}
	id_to_label: Dict[tuple, str] = {}
	label_to_id: Dict[str, tuple] = {}
	other_labels: set = set()

	for key in ("text_concepts", "visual_concepts", "fused_concepts"):
		raw_items = parsed.get(key, []) or []
		if not isinstance(raw_items, list):
			raw_items = [raw_items]
		plain: List[str] = []
		grounded: List[Dict[str, Any]] = []
		seen_labels: set = set()

		for raw in raw_items:
			item = _split_grounded_item(raw)
			if item is None:
				stats["dropped_malformed"] += 1
				continue
			item = _validate_grounded_item(item, cfg)
			if item.get("verified") is False:
				stats["dropped_invalid"] += 1
				continue
			if cfg.get("require_verified") and item.get("verified") is not True:
				stats["dropped_unverified"] += 1
				continue

			ident_key = (item["vocab"], item["id"].lower())
			label_key = _norm_label(item["label"])
			if ident_key in id_to_label and _norm_label(id_to_label[ident_key]) != label_key:
				stats["dropped_conflict"] += 1
				continue
			if label_key in label_to_id and label_to_id[label_key] != ident_key:
				stats["dropped_conflict"] += 1
				continue
			# fused_concepts must be a genuine joint inference, not a copy.
			if key == "fused_concepts" and label_key in other_labels:
				stats["dropped_fused_copy"] += 1
				continue
			id_to_label[ident_key] = item["label"]
			label_to_id[label_key] = ident_key

			if label_key in seen_labels:
				continue
			seen_labels.add(label_key)
			plain.append(item["label"])
			grounded.append({
				"label": item["label"],
				"vocab": item["vocab"],
				"id": item["id"],
				"verified": item.get("verified"),
			})
			stats["kept"] += 1

		parsed[key] = plain
		parsed[f"{key}_grounded"] = grounded
		if key in ("text_concepts", "visual_concepts"):
			other_labels.update(seen_labels)

	if verbose:
		print(
			f"[GROUNDING] kept={stats['kept']} "
			f"dropped_malformed={stats['dropped_malformed']} "
			f"dropped_invalid={stats['dropped_invalid']} "
			f"dropped_unverified={stats['dropped_unverified']} "
			f"dropped_conflict={stats['dropped_conflict']} "
			f"dropped_fused_copy={stats['dropped_fused_copy']}"
		)
	return parsed

def _normalize_legacy_concepts(rec: Dict[str, Any], column: str) -> None:
	"""Upgrade old JSONL rows whose concept lists still contain '[vocab:id]' strings."""
	concepts = rec.get(column)
	if not isinstance(concepts, dict):
		return
	keys = ("text_concepts", "visual_concepts", "fused_concepts")
	has_legacy = any(
		isinstance(concepts.get(k), list)
		and any(isinstance(x, str) and _GROUNDED_ITEM_RE.match(x) for x in concepts.get(k, []))
		for k in keys
	)
	if not has_legacy:
		return
	tmp = {k: concepts.get(k, []) for k in keys}
	tmp = _ground_concepts(tmp, verbose=False)
	for k in keys:
		concepts[k] = tmp[k]
		concepts[f"{k}_grounded"] = tmp[f"{k}_grounded"]

def _parse_(model_id: str, response: str, verbose: bool=False) -> Optional[Dict[str, Any]]:
	if not response or not isinstance(response, str):
		if verbose:
			print("ERROR: Invalid response input.")
			print(f"  Type: {type(response)}")
			print(f"  Value: {response}")
		return None

	response = response.strip()

	if verbose:
		print(f"\nParsing {model_id} raw response (Total length: {len(response)} characters):")
		print(response)
		print()

	# Step 1a: Remove leading assistant prefix if present
	if response.lower().startswith("assistant"):
		response = response[len("assistant"):].strip()
		if verbose:
			print("[STEP 1a] Removed 'assistant' prefix")
	
	# Step 1b: Remove markdown fences only
	response = re.sub(r"```json\s*", "", response, flags=re.IGNORECASE)
	response = re.sub(r"```python\s*", "", response, flags=re.IGNORECASE)
	response = re.sub(r"```\s*", "", response)
	
	# if verbose:
	# 	print(f"[STEP 1b] After removing markdown fences: {len(response)} characters")

	required_keys = {"text_concepts", "visual_concepts", "fused_concepts"}

	def _extract_balanced_json_objects(text: str) -> List[str]:
		objects = []
		start_idx = None
		depth = 0
		in_string = False
		escape_next = False
		for i, ch in enumerate(text):
			if escape_next:
				escape_next = False
				continue
			
			if ch == "\\":
				escape_next = True
				continue
			
			if ch == '"':
				in_string = not in_string
				continue
			
			if in_string:
				continue
			
			if ch == "{":
				if depth == 0:
					start_idx = i
				depth += 1
			elif ch == "}":
				if depth > 0:
					depth -= 1
					if depth == 0 and start_idx is not None:
						objects.append(text[start_idx:i + 1])
						start_idx = None

		return objects

	# Step 2: Extract all complete balanced JSON objects
	candidates = _extract_balanced_json_objects(response)
	
	if not candidates:
		if verbose:
			print("[ERROR]: No complete JSON object found in response.")
		return None

	if verbose:
		print(f"[STEP 2] Found {len(candidates)} balanced JSON candidate(s):")

	parsed_candidates = []
	for idx, json_str in enumerate(candidates):
		# Clean common JSON issues
		json_str = re.sub(r",\s*}", "}", json_str)
		json_str = re.sub(r",\s*]", "]", json_str)
		
		try:
			parsed = json.loads(json_str)
			if isinstance(parsed, dict):
				parsed_candidates.append(parsed)
				if verbose:
					print(f"Candidate[{idx}]: {parsed}")
		except json.JSONDecodeError as e:
			if verbose:
				print(f"  Candidate {idx}: invalid JSON ({e})")
	
	if not parsed_candidates:
		if verbose:
			print("[ERROR] No valid JSON dict could be parsed.")
		return None
	
	# Prefer the last dict that contains any required key; otherwise last dict
	selected = None
	for parsed in reversed(parsed_candidates):
			if required_keys & set(parsed.keys()):
					selected = parsed
					break
	if selected is None:
			selected = parsed_candidates[-1]

	if verbose:
		print(f"\n[STEP 3] Parsed {type(selected)} {len(selected)} object(s): {selected}")

	# Step 4: Normalize required keys
	for key in required_keys:
		if key not in selected:
			if verbose:
				print(f"  ⚠ Missing {key} - adding empty list []")
			selected[key] = []
		else:
			raw_value = selected[key]
			raw_list = raw_value if isinstance(raw_value, list) else [raw_value]
			cleaned = [
				str(item).strip()
				for item in raw_list
				if item is not None and str(item).strip()
			]
			selected[key] = cleaned

	if verbose:
		print(f"[RESULT]")
		for k, v in selected.items():
			print(f"  {k:<17}{len(v):<3}{v}")

	# Split '<label> [<vocab>:<id>]' into plain labels + grounded audit metadata.
	selected = _ground_concepts(selected, verbose=verbose)

	if verbose:
		print(f"[RESULT][GROUNDED]")
		for k in ("text_concepts", "visual_concepts", "fused_concepts"):
			print(f"  {k + '_grounded':<26}{selected.get(k + '_grounded', [])}")

	return selected

def get_mlm_cot_labels_single(
	model_id: str,
	image_path: str,
	max_generated_tks: int,
	max_kws: int,
	caption: str,
	img_resized_shape: int,
	quantization_bits: Optional[int]=None,
	taxonomy: str = DEFAULT_TAXONOMY,
	candidates: str = DEFAULT_CANDIDATES_TEXT,
	verbose: bool = False,
):
	# ========== Load image ==========
	if verbose:
		print(f"[LOADING] {image_path}")
		print(f"[CAPTION] {caption}")

	img = None
	try:
		img = Image.open(image_path)
	except Exception as e:
		if verbose: 
			print(f"{e}\n=> retry via URL")

		try:
			r = requests.get(image_path, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}, stream=True)
			r.raise_for_status()

			img = Image.open(io.BytesIO(r.content))

		except Exception as e2:
			if verbose: print(f"[ERROR] URL fetch failed => {e2}")
			return None

	if img is None:
		if verbose: 
			print(f"[ERROR] Failed to load image: {image_path}")
		return None

	try:
		img = img.convert("RGB")
	except Exception as e:
		if verbose: 
			print(f"[ERROR] Failed to convert image to RGB: {e}")
		return None

	try:
		img_copy = img.copy()
		img_copy.thumbnail((img_resized_shape, img_resized_shape), resample=Image.Resampling.LANCZOS)
		img = img_copy
	except Exception as e:
		if verbose: 
			print(f"[ERROR] Failed to resize image: {e}")
		return None

	if verbose:
		print(f"\n[IMAGE] {image_path}")
		print(f"[IMAGE] {type(img)} {img.size} {img.mode}")

		arr = np.array(img)
		print(
			f"[IMAGE] {type(arr)} {arr.shape} {arr.dtype} (Min, Max): ({arr.min()}, {arr.max()}) "
			f"NaN: {np.isnan(arr).any()} Inf: {np.isinf(arr).any()} Size: {arr.nbytes/(1024**2):.1f} MB\n")

	if img.size[0] == 0 or img.size[1] == 0:
		if verbose: 
			print("[ERROR] Invalid image size")
		return None

	# load model and processor
	processor, model = _load_mlm_(
		model_id=model_id, 
		quantization_bits=quantization_bits,
		verbose=verbose
	)

	gen_kwargs = build_safe_gen_kwargs(
		model=model,
		processor=processor,
		max_generated_tks=max_generated_tks,
		verbose=verbose
	)

	messages = [
		{"role": "system", "content": "You are an expert annotator producing taxonomy-grounded multi-label concepts for historical photographs. Follow the user's instructions exactly; do not infer concepts from this system role."},
		{
			"role": "user",
			"content": [
				{"type": "text", "text": PROMPT_TEMPLATE.format(caption=caption, k=max_kws, taxonomy=taxonomy, candidates=candidates)},
				{"type": "image", "image": img},
			],
		}
	]
	
	chat_prompt = processor.apply_chat_template(
		messages,
		tokenize=False,
		add_generation_prompt=True,
		enable_thinking=False,
	)
	
	input_single = processor(
		images=img,
		text=chat_prompt,
		padding=True,
		return_tensors="pt"
	).to(next(model.parameters()).device)

	if verbose:
		print(f"[INPUT] Pixel: {input_single.pixel_values.shape} {input_single.pixel_values.dtype} {input_single.pixel_values.device}")

	if input_single.pixel_values.numel() == 0:
		raise ValueError(f"Pixel values of {image_path} are empty: {input_single.pixel_values.shape}")

	# ========== Generate response ==========
	tt = time.time()
	with torch.no_grad():
		outputs = model.generate(**input_single, **gen_kwargs)
	generation_time = time.time() - tt

	if verbose:
		print(f"[RESPONSE] {type(outputs)} {outputs.shape}")
		breakdown = get_token_breakdown(input_single, outputs)
		print(f"   • Generation time:   {generation_time:.2f}s")
		print(f"   • Generation ratio:  {breakdown['generated_tokens'] / breakdown['input_tokens']:.2%}")
		print(f"   • Time per token:    {generation_time / breakdown['generated_tokens']:.3f}s")
		print(f"   • Tokens per second: {breakdown['generated_tokens'] / generation_time:.1f}")
		print("-"*100)

	# Decode response (generated tokens only; decoding the full sequence would
	# echo the prompt, including the worked-example JSON, into the parser)
	response = processor.decode(
		outputs[0][input_single["input_ids"].shape[1]:],
		skip_special_tokens=True
	)

	parsed = _parse_(
		model_id=model_id,
		response=response,
		verbose=verbose,
	)

	if verbose:
		print(f"Parsed Response: {type(parsed)}")
		print(json.dumps(parsed, indent=2, ensure_ascii=False))

	return [parsed]

def get_mlm_cot_labels(
	model_id: str,
	batch_size: int,
	num_workers: int,
	max_generated_tks: int,
	max_kws: int,
	csv_file: str,
	column: str="mlm_cot_raw",
	mem_cleanup_th: int=95, # reserved memory threshold
	mem_allocated_th: int = 80,  # Allocated memory threshold
	do_dedup: bool=True,
	quantization_bits: Optional[int]=None,
	taxonomy: str = DEFAULT_TAXONOMY,
	candidates: str = DEFAULT_CANDIDATES_TEXT,
	verbose: bool=False,
):
	t0 = time.time()
	output_jsonl = csv_file.replace(".csv", "_mlm_cot.jsonl")
	# ========== Load data ==========
	if verbose:
		print(f"[PREP] Loading data (col: enriched_document_description) from {csv_file}...")
	wanted_cols = {
		'doc_url',
		'title',
		'description',
		'keywords', # SMU dataset
		'img_path',
		'enriched_document_description',
	}

	try:
		df = pd.read_csv(
			filepath_or_buffer=csv_file,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = lambda c: c in wanted_cols, # automatically skips missing cols
		)
	except Exception as e:
		raise ValueError(f"Error loading CSV file: {e}")
	
	if verbose:
		print(f"[LOADED] {type(df)} {df.shape} {list(df.columns)}")

	# regenerate enriched_document_description
	df = get_enriched_description(df=df, verbose=verbose)
	if verbose:
		print(f"[READY] {type(df)} {df.shape} {list(df.columns)} ({time.time() - t0:.2f}s)")
		print(df.info(verbose=True, memory_usage=True))
		print(df.head())
	
	# Time-consuming validation of paths/urls/descriptions
	# doc_urls = [
	# 	url 
	# 	if isinstance(url, str) else None 
	# 	for url in df["doc_url"]
	# ]
	# image_paths = [
	# 	p 
	# 	if isinstance(p, str) and os.path.exists(p) else None 
	# 	for p in df["img_path"]
	# ]
	# descriptions = [
	# 	desc 
	# 	if desc and isinstance(desc, str) else None 
	# 	for desc in df["enriched_document_description"]
	# ]

	print(f"[PREP] Parallel path/url/desc validation with {num_workers} threads...")
	raw_urls  = df["doc_url"].tolist()
	raw_paths = df["img_path"].tolist()
	raw_descs = df["enriched_document_description"].tolist()
	chunks = 2 ** 12
	with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
		doc_urls    = list(ex.map(_check_url,  raw_urls,  chunksize=chunks))
		image_paths = list(ex.map(_check_path, raw_paths, chunksize=chunks)) # slow
		descriptions = list(ex.map(_check_desc, raw_descs, chunksize=chunks))

	assert len(image_paths) == len(descriptions), f"Length mismatch: {len(image_paths)} != {len(descriptions)}"
	n_total = len(image_paths)
	
	if verbose:
		print(f"[LOADED] {n_total} image paths from {csv_file}")
		print(f"IMAGES: {len(image_paths)} | DESCRIPTIONS: {len(descriptions)} | URLS: {len(doc_urls)}")
		print(f"ELAPSED TIME: {time.time() - t0:.2f}s")
		print("-"*100)

	# ========== Prepare inputs (dedup + verification) ==========
	if do_dedup:
		uniq_map: Dict[str, int] = {}
		uniq_inputs: List[Optional[str]] = []
		orig_to_uniq: List[int] = []
		for path in image_paths:
			key = str(path) if path else "__NULL__"
			if key not in uniq_map:
				uniq_map[key] = len(uniq_inputs)
				uniq_inputs.append(path if path else None)
			orig_to_uniq.append(uniq_map[key])
	else:
		uniq_inputs = image_paths
		orig_to_uniq = list(range(n_total))

	if verbose:
		print(f"[DEDUP] {len(uniq_inputs)} unique images after deduplication ({len(image_paths)} total)")

	results: List[Optional[List[str]]] = [None] * len(uniq_inputs)
	with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
		verified_paths = list(
			tqdm(
				ex.map(verify, uniq_inputs), 
				total=len(uniq_inputs), 
				desc=f"parallel image verification (nw: {num_workers})"
			)
		)
	valid_indices = [i for i, v in enumerate(verified_paths) if v is not None]
	if verbose:
		print(f"[INIT] {len(valid_indices)} verified images")

	# ========== JSONL Resume Logic (1 row per id, atomic rewrite) ==========
	# Load JSONL into a dict keyed by id. Last occurrence wins for any duplicates
	# from previous crash-restart cycles. Empty-concept entries are NOT restored
	# into processed_ids so they will be retried and overwritten in-place.
	jsonl_state: Dict[str, Dict[str, Any]] = load_jsonl_state(
		jsonl_path=output_jsonl, 
		column=column, 
		verbose=verbose
	)

	processed_ids: set[int] = set()
	retry_ids: set[int] = set()

	# Build reverse map: doc_url → uniq_idx
	url_to_idx: Dict[str, int] = {
		(doc_urls[i] or f"__unknown_{i}__"): i
		for i in range(len(uniq_inputs))
	}

	for url_key, rec in jsonl_state.items():
		idx = url_to_idx.get(url_key)
		if idx is None:
			continue
		concepts = rec.get(column, {})
		if is_empty_concepts(concepts):
			retry_ids.add(idx)
		else:
			results[idx] = concepts
			processed_ids.add(idx)

	if verbose:
		n_unseen = len([i for i in valid_indices if (doc_urls[i] or f"__unknown_{i}__") not in jsonl_state])
		print(f"[RESUME] JSONL loaded: {len(jsonl_state)} unique ids found")
		print(f"         ✅ Restored (non-empty) : {len(processed_ids)}")
		print(f"         🔄 Will retry (empty)   : {len(retry_ids)}")
		print(f"         🆕 Never seen           : {n_unseen}")

	# Only skip ids with confirmed non-empty results
	valid_indices = [i for i in valid_indices if i not in processed_ids]
	if not valid_indices:
		return

	if verbose:
		print(f"[RESUME] {len(valid_indices)} images remaining to process")
	# ========== End Resume Logic ==========

	# # MEMORY INTENSIVE! (DO NOT USE)
	# valid_imgs = [Image.open(p).convert("RGB") for p in verified_paths if p is not None]
	# print(len(valid_imgs), len(valid_indices), len(verified_paths))
	# print(type(valid_imgs[0]), valid_imgs[0].size, valid_imgs[0].mode)

	# ========== Load model ==========
	processor, model = _load_mlm_(
		model_id=model_id,
		quantization_bits=quantization_bits,
		verbose=verbose,
	)

	gen_kwargs = build_safe_gen_kwargs(
		model=model,
		processor=processor,
		max_generated_tks=max_generated_tks,
		verbose=verbose
	)

	# ========== Process batches ==========
	def _load_(p: str) -> Optional[Image.Image]:
		try:
			with Image.open(p) as im:
				im = im.convert("RGB")
				return im.copy()
		except Exception as e:
			print(f"Error loading image {p}: {e}")
			return None

	total_batches = math.ceil(len(valid_indices) / batch_size)

	if verbose:
		print(
			f"BATCHED PARALLEL OPTIMIZED (nw: {num_workers}) "
			f"{len(valid_indices)} valid unique images → {total_batches} batches of {batch_size} samples each."
		)
		print(f"[INITIALIZATION] total elapsed time: {time.time() - t0:.1f}")
		print("-"*100)

	batch_max_tokens = []
	all_image_tokens = []

	for b in range(total_batches):
		start_time = time.time()
		print(f"\n[BATCH] {b}/{total_batches}")
		batch_indices = valid_indices[b * batch_size:(b + 1) * batch_size]
		batch_paths = [verified_paths[i] for i in batch_indices]
		batch_descs = [descriptions[i] if descriptions[i] else "No caption available." for i in batch_indices]

		# Parallel Image Loading
		with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
			batch_imgs = list(ex.map(_load_, batch_paths))
		
		valid_pairs = [
			(i, img, desc)
			for i, img, desc in zip(batch_indices, batch_imgs, batch_descs)
			if img
		]
		
		if not valid_pairs:
			if verbose:
				print(f"[BATCH {b}]: No valid images in batch => skipping")
			continue
		else:
			if verbose:
				print(f"[BATCH {b}] {len(valid_pairs)} valid images")

		# Build per-sample messages
		messages = [
			[
				{"role": "system", "content": "You are an annotator producing taxonomy-grounded multi-label concepts for historical photographs. Follow the user's instructions exactly; do not infer concepts from this system role."},
				{
					"role": "user",
					"content": [
						{"type": "text", "text": PROMPT_TEMPLATE.format(caption=desc, k=max_kws, taxonomy=taxonomy, candidates=candidates)},
						{"type": "image", "image": img},
					],
				}
			]
			for idx, img, desc in valid_pairs
		]
		
		try:
			# Build chat templates and process batch
			chat_texts = [
				processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False,)
				for m in messages
			]
			if verbose:
				print(f"[BATCH {b}] Chat templates built: {type(chat_texts)} {len(chat_texts)} => Processing batch inputs in {next(model.parameters()).device}...")

			inputs = processor(
				text=chat_texts,
				images=[img for _, img,_ in valid_pairs],
				return_tensors="pt",
				padding=True,
			).to(next(model.parameters()).device)

			if verbose:
				print(f"[BATCH {b}] Generating responses for {len(valid_pairs)} samples [takes a while]...")

			# Generate response
			tt = time.time()
			with torch.no_grad():
				outputs = model.generate(**inputs, **gen_kwargs)
			generation_time = time.time() - tt

			breakdown = get_token_breakdown(inputs, outputs)

			# Determine input length (handle both 1D and 2D input_ids safely)
			input_len = inputs.input_ids.shape[1] if inputs.input_ids.dim() > 1 else inputs.input_ids.shape[0]
			
			# 1. Batch-level stats (Maximum generated tokens in this batch due to padding)
			batch_max_generated = outputs.shape[1] - input_len
			batch_max_tokens.append(batch_max_generated)
			
			# 2. Per-image stats (Actual generated tokens per image, excluding padding)
			generated_sequences = outputs[:, input_len:]
			
			pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
			eos_token_id = getattr(processor.tokenizer, "eos_token_id", None)
			
			if pad_token_id is not None:
					# Accurately count non-padding tokens for each image in the batch
					per_image_counts = (generated_sequences != pad_token_id).sum(dim=1).cpu().tolist()
			elif eos_token_id is not None:
					# Count up to the first EOS token if no pad token is defined
					per_image_counts = []
					for seq in generated_sequences:
							eos_mask = (seq == eos_token_id)
							if eos_mask.any():
									# argmax finds the first True value (first EOS token)
									per_image_counts.append(eos_mask.float().argmax().item() + 1) 
							else:
									per_image_counts.append(seq.shape[0])
			else:
					# Fallback: assume no padding was applied
					per_image_counts = [generated_sequences.shape[1]] * generated_sequences.shape[0]
					
			all_image_tokens.extend(per_image_counts)

			if verbose: 
				print(f"[BATCH {b}]")
				print(f"   • Inputs:            {type(inputs)} {type(inputs.input_ids)} {inputs.input_ids.shape}")
				print(f"   • Outputs:           {type(outputs)} {outputs.shape}")
				print(f"   • Generation time:   {generation_time:.2f}s")
				print(f"   • Time per token:    {generation_time / breakdown['generated_tokens']:.3f}s")
				print(f"   • Tokens per second: {breakdown['generated_tokens'] / generation_time:.1f}")

			# Decode generated tokens only (slicing off the prompt echo)
			decoded = processor.batch_decode(
				outputs[:, input_len:],
				skip_special_tokens=True
			)

			if verbose:
				print(f"[BATCH {b}] Decoded responses: {type(decoded)} {len(decoded)} first element: {type(decoded[0])}")

			# Sequential parsing
			for (idx, _, _), resp in zip(valid_pairs, decoded):
				try:
					parsed = _parse_(
						model_id=model_id,
						response=resp,
						verbose=verbose,
					)
					results[idx] = parsed
					
					# Update in-memory state (flushed atomically to disk after the batch)
					doc_url = doc_urls[idx] or f"__unknown_{idx}__"
					empty_listed_result = {"text_concepts": [], "visual_concepts": [], "fused_concepts": []}
					jsonl_state[doc_url] = {"doc_url": doc_url, column: parsed if parsed else empty_listed_result}
				except Exception as e:
					if verbose:
						print(f"[WARN] Parse error for idx {idx}: {e}")
					results[idx] = None

			# Clean up batch tensors immediately after use
			try:
				del inputs, outputs, decoded, valid_pairs, messages, chat_texts
			except NameError:
				pass

		except Exception as e_batch:
			print(f"\n[BATCH {b}]: {e_batch}\n")

			if verbose:
				print(f"Cleaning up after batch failure...")
			if torch.cuda.is_available():
				torch.cuda.empty_cache()
			gc.collect()

			if verbose:
				print(f"\tFalling back to SEQUENTIAL processing for {len(valid_pairs)} images in this batch.")
			
			for uniq_idx, img, desc in tqdm(valid_pairs, desc="Processing batch images [SEQUENTIAL]", ncols=150):
				if verbose:
					print(f"\n[Fallback] Processing image {uniq_idx}: {type(img)} {img.size} {img.mode}\n")

				single_message = [
					{"role": "system", "content": "You are an expert annotator producing taxonomy-grounded multi-label concepts for historical photographs. Follow the user's instructions exactly; do not infer concepts from this system role."},
					{
						"role": "user",
						"content": [
							{"type": "text", "text": PROMPT_TEMPLATE.format(caption=desc, k=max_kws, taxonomy=taxonomy, candidates=candidates)},
							{"type": "image", "image": img},
						],
					}
				]

				try:
					chat_single = processor.apply_chat_template(
						single_message,
						tokenize=False,
						add_generation_prompt=True,
						enable_thinking=False,
					)

					input_single = processor(
						text=[chat_single],
						images=[img],
						return_tensors="pt",
						padding=True,
					).to(next(model.parameters()).device)
					
					if verbose:
						print(f"[INPUT] Pixel: {input_single.pixel_values.shape} {input_single.pixel_values.dtype} {input_single.pixel_values.device}")

					if input_single.pixel_values.numel() == 0:
						raise ValueError(f"Pixel values of {uniq_idx} are empty: {input_single.pixel_values.shape}")

					with torch.no_grad():
						out_single = model.generate(**input_single, **gen_kwargs)

					decoded_single = processor.decode(
						out_single[0][input_single["input_ids"].shape[1]:],
						skip_special_tokens=True
					)

					if verbose:
						print(f"\n[Sequential Fallback] image {uniq_idx}:\n{type(decoded_single)} {len(decoded_single)}\n")

					parsed = _parse_(
						model_id=model_id,
						response=decoded_single,
						verbose=verbose,
					)
					results[uniq_idx] = parsed
					doc_url = doc_urls[uniq_idx] or f"__unknown_{idx}__"
					jsonl_state[doc_url] = {
						"doc_url": doc_url,
						column: parsed if parsed else {
							"text_concepts": [], "visual_concepts": [], "fused_concepts": []
						}
					}
				except Exception as e_fallback:
					print(f"\n[Sequential Fallback] image {uniq_idx}:\n{e_fallback}\nNO keywords extracted.\n")
					results[uniq_idx] = None
				
				if verbose:
					print(f"\n[BATCH {b} Sequential Fallback] Deleting sequential fallback tensors for image: {uniq_idx}...")
				try:
					del single_message, chat_single, input_single, out_single, decoded_single
				except NameError:
					pass
				
				if verbose:
					print(f"\n[BATCH {b} Sequential Fallback] Clearing cache for image: {uniq_idx}...")
				if torch.cuda.is_available():
					torch.cuda.empty_cache()
				gc.collect()

		check_and_cleanup_gpu_memory(
			batch_idx=b,
			reserved_threshold=mem_cleanup_th,
			allocated_threshold=mem_allocated_th,
			verbose=verbose
		)

		# Atomically rewrite JSONL: exactly one row per id, no duplicates
		flush_jsonl_state(output_jsonl, jsonl_state, verbose=verbose)
		if verbose:
			print(f"[BATCH {b}] with {len(batch_indices)} samples, elapsed time: {time.time() - start_time:.1f} sec")
			print("="*150)

	# Final flush to ensure any last-batch updates are persisted
	flush_jsonl_state(output_jsonl, jsonl_state, verbose=verbose)

	# Map back to original ordering
	final = [results[i] for i in orig_to_uniq]
	df["mlm_cot_labels"] = final

	# Check for empty concepts
	total_empty_concepts = 0
	for url_key, rec in jsonl_state.items():
		idx = url_to_idx.get(url_key)
		if idx is None:
			continue
		concepts = rec.get(column, {})
		if is_empty_concepts(concepts):
			total_empty_concepts += 1

	if verbose:
		print(df.head())
		print(df.info(verbose=True, memory_usage=True))
		print(f'mlm_cot_labels column contains {total_empty_concepts} empty concepts (failed).')		

	# df.to_csv(output_csv, index=False)
	# try:
	# 	df.to_excel(output_csv.replace('.csv', '.xlsx'), index=False)
	# except Exception as e:
	# 	print(f"Failed to write Excel file: {e}")
	# elapsed = time.time() - t0

	if verbose:
		# print(f"[SAVE] Results written to: {output_csv}")
		n_ok = sum(1 for r in final if r)
		print(f"[SUCCESS] {n_ok}/{len(final)}")
		
		print(f"\n{len(batch_max_tokens)} Total Batches")
		if batch_max_tokens:
			print(f"\nBatch Max Tokens (padded)")
			print(f"   ├─ (min, max): ({np.min(batch_max_tokens)}, {np.max(batch_max_tokens)})")
			print(f"   ├─ mean: {np.mean(batch_max_tokens):.2f} ± {np.std(batch_max_tokens):.2f}")
			print(f"   ├─ median: {np.median(batch_max_tokens):.2f}")
			print(f"   ├─ 95%: {np.percentile(batch_max_tokens, 95):.2f}")
			print(f"   └─ 99%: {np.percentile(batch_max_tokens, 99):.2f}")

		print(f"\n{len(all_image_tokens)} Total Images")
		if all_image_tokens:
			print(f"Statistics:")
			print(f"   ├─ (min, max): ({min(all_image_tokens)}, {max(all_image_tokens)})")
			print(f"   ├─ mean: {np.mean(all_image_tokens):.2f} ± {np.std(all_image_tokens):.2f}")
			print(f"   ├─ median: {np.median(all_image_tokens):.2f}")
			print(f"   ├─ 95%: {np.percentile(all_image_tokens, 95):.2f}")
			print(f"   └─ 99%: {np.percentile(all_image_tokens, 99):.2f}")

		# Count how many hit the max token limit
		hits_max = sum(1 for t in all_image_tokens if t >= max_generated_tks)
		print(f"Hit (max generated tokens={max_generated_tks}): {hits_max}/{len(all_image_tokens)} ({hits_max/len(all_image_tokens)*100:.2f}%)")
		print("-"*100)
	
	return final

@measure_execution_time
def main():
	parser = argparse.ArgumentParser(description="VLLM-instruct-based keyword annotation for Historical Dataset")

	parser.add_argument("--csv_file", '-csv', type=str, default=None, help="Path to the metadata CSV file")
	parser.add_argument("--image_path", '-i', type=str, default=None, help="img path [or URL]")
	parser.add_argument("--caption", '-c', type=str, default=None, help="caption")
	parser.add_argument("--model_id", '-mlm', type=str, default="Qwen/Qwen3.5-2B", help="HuggingFace Vision-Language model ID")
	parser.add_argument("--device", '-dv', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device('cuda:0' or 'cpu')")
	parser.add_argument("--num_workers", '-nw', type=int, default=8, help="Number of workers for parallel processing")
	parser.add_argument("--batch_size", '-bs', type=int, default=2, help="Batch size for processing")
	parser.add_argument("--max_keywords", '-mkw', type=int, default=3, help="Max number of keywords to extract")
	parser.add_argument("--max_generated_tks", '-mgt', type=int, default=512, help="Max number of generated tokens")
	parser.add_argument("--quantization_bits", '-qb', type=int, default=None, help="Quantization bits")
	parser.add_argument("--prompt_file", '-pf', type=str, default=DEFAULT_PROMPT_FILE, help="Path to the prompt template .txt file")
	parser.add_argument("--taxonomy", '-tx', type=str, default=DEFAULT_TAXONOMY, help="Controlled vocabularies the extracted concepts must be grounded in")
	parser.add_argument("--aat_vocab", type=str, default=None, help="Optional TSV/JSON mapping AAT concept IDs to preferred labels for grounding validation")
	parser.add_argument("--iconclass_vocab", type=str, default=None, help="Optional TSV/JSON mapping Iconclass notations to labels for grounding validation")
	parser.add_argument("--candidate_list", '-cl', type=str, default=None, help="Optional file of verified candidate concepts ('<label> [<vocab>:<id>]' per line or JSON) injected into the prompt and enforced as a whitelist")
	parser.add_argument("--require_verified_grounding", action='store_true', help="Drop concepts whose taxonomy ID could not be verified against WordNet or a supplied vocab file")
	parser.add_argument("--no_wordnet_validation", action='store_true', help="Disable WordNet synset validation")
	parser.add_argument("--verbose", '-v', action='store_true', help="Verbose output")
	parser.add_argument("--tgm_vocab", type=str, default=None, help="Optional TSV/JSON mapping TGM IDs to preferred labels")

	args = parser.parse_args()

	if args.prompt_file != DEFAULT_PROMPT_FILE:
		global PROMPT_TEMPLATE
		PROMPT_TEMPLATE = load_prompt_template(args.prompt_file)

	GROUNDING_CONFIG["aat_vocab"] = _load_vocab_map(args.aat_vocab)
	GROUNDING_CONFIG["iconclass_vocab"] = _load_vocab_map(args.iconclass_vocab)
	candidate_entries = _load_candidate_list(args.candidate_list)
	GROUNDING_CONFIG["allowed_concepts"] = candidate_entries
	candidate_text = _format_candidate_list(candidate_entries)
	GROUNDING_CONFIG["require_verified"] = args.require_verified_grounding
	GROUNDING_CONFIG["validate_wordnet"] = not args.no_wordnet_validation
	GROUNDING_CONFIG["tgm_vocab"] = _load_vocab_map(args.tgm_vocab)
	
	set_seeds(seed=42)
	args.device = torch.device(args.device)
	args.num_workers = min(args.num_workers, os.cpu_count())
	print(args)

	if not args.image_path and not args.csv_file:
		raise ValueError("Either --image_path or --csv_file must be provided")

	if args.image_path:
		keywords = get_mlm_cot_labels_single(
			model_id=args.model_id,
			image_path=args.image_path,
			max_kws=args.max_keywords,
			caption=args.caption,
			img_resized_shape=1024,
			max_generated_tks=args.max_generated_tks,
			quantization_bits=args.quantization_bits,
			taxonomy=args.taxonomy,
			candidates=candidate_text,
			verbose=args.verbose,
		)
	else:
		if not args.csv_file.endswith('.csv'):
			raise ValueError("The input file must be a CSV file")
		keywords = get_mlm_cot_labels(
			model_id=args.model_id,
			csv_file=args.csv_file,
			num_workers=args.num_workers,
			batch_size=args.batch_size,
			max_kws=args.max_keywords,
			max_generated_tks=args.max_generated_tks,
			quantization_bits=args.quantization_bits,
			taxonomy=args.taxonomy,
			candidates=candidate_text,
			verbose=args.verbose,
		)

	if args.verbose and keywords:
		print(f"{len(keywords)} {type(keywords)} Extracted keywords")
		# for i, kw in enumerate(keywords):
		# 	print(f"{i:06d}. {kw}")

if __name__ == "__main__":
	main()