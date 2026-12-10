from utils import *

# llama:
# model_id = "meta-llama/Llama-4-Scout-17B-16E-Instruct"

# LLAVA 1.5x collection:
# model_id = "llava-hf/llava-1.5-7b-hf"
# model_id = "llava-hf/llava-1.5-13b-hf"
# model_id =  "llava-hf/bakLlava-v1-hf"

# LLaVa-NeXT (1.6x) collection:
# model_id = "llava-hf/llava-v1.6-mistral-7b-hf"
# model_id = "llava-hf/llava-v1.6-vicuna-7b-hf"
# model_id = "llava-hf/llava-v1.6-vicuna-13b-hf"
# model_id = "llava-hf/llama3-llava-next-8b-hf"

# Qwen 3 VL collection:
# Qwen/Qwen3-VL-2B-Instruct
# Qwen/Qwen3-VL-4B-Instruct
# Qwen/Qwen3-VL-8B-Instruct # only fits Puhti and Mahti
# Qwen/Qwen3-VL-32B-Instruct # multiple gpus required
# Qwen/Qwen3-VL-30B-A3B-Instruct # multiple gpus required
#############
# how to run
#############

# local:
# one image:
# python gt_kws_vlm.py -i /home/farid/datasets/WW_DATASETs/NATIONAL_ARCHIVE_1900-01-01_1970-12-31/images/283745.jpg -vlm "Qwen/Qwen3.5-4B" -qb 4 -v

# csv:
# python gt_kws_vlm.py -csv /home/farid/datasets/WW_DATASETs/EUROPEANA_1900-01-01_1970-12-31/test.csv -vlm "Qwen/Qwen3.5-4B" -qb 4 -v

# Roihu:
# python gt_kws_vlm.py -i /scratch/project_2004072/ImACCESS/WW_DATASETs/NATIONAL_ARCHIVE_1900-01-01_1970-12-31/images/31483442.jpg -vlm "Qwen/Qwen3.6-27B" -v
# python gt_kws_vlm.py -i /scratch/project_2004072/ImACCESS/WW_DATASETs/WWII_1939-09-01_1945-09-02/images/Ki-44_Shoki_Tojo.jpg -vlm "Qwen/Qwen3.6-35B-A3B" -v

# LUMI:
# python gt_kws_vlm.py -i /scratch/project_462001213/ImACCESS/WW_DATASETs/NATIONAL_ARCHIVE_1900-01-01_1970-12-31/images/26382063.jpg -vlm "Qwen/Qwen3.5-122B-A10B" -v

SYSTEM_PROMPT = (
	"You are an expert archivist and visual annotator specializing in identifying "
	"concrete, visually observable subject matter in 20th-century historical photographs. "
	"Never output proper names of individual people, historical figures, political or "
	"military leaders, titled individuals, or named locations."
)

PROMPT_TEMPLATE = """Extract no more than {k} prominent, concrete and visually grounded concepts (objects, tools, machinery, vehicles, vessels, aircraft, weapons, clothing, animals, occupations, activities, ceremonies, scenes, infrastructure, natural features) from the image.
Prioritize multi-word concepts whenever possible.
If the image lacks visually distinct concepts within these rules, returning fewer concepts or even an empty list [] is better than outputting excluded concepts.

STRICT PROHIBITION:
  - Never derive a concept that is misspelled or malformed. If the concept looks corrupted, skip it.
  - NEVER identify or name any individual person, portrait subject, historical figure, monarch, or political or military leader, even if visually recognizable from appearance alone or from visible lettering.
  - NEVER derive a concept from any written text, lettering, inscription, or marking visible in the image.
    - This includes names painted on hulls or fuselages, carved or engraved inscriptions, dedications, signage, labels, plates, banners, watermarks, and captions.
  - Never name an object or place merely because an inscription or label identifies it. Describe only what is visually recognizable.
  - Discard any candidate concept that matches or paraphrases visible lettering before output.

Constraints (STRICTLY CRITICAL):
  - Exclude proper names of individual people in any form: full names, initials, standalone surnames, mononyms, honorifics, or rank-plus-name combinations
  - Exclude historical figures, public officials, or military commanders even when recognizable by face or appearance; describe only observable clothing, uniforms, equipment, occupations, roles, or activities instead
  - Exclude generic human category nouns, classifications, and family relationship terms lacking visual or occupational specificity
  - Avoid typographical error, misprints, or irregular orthography
  - Exclude geographical place, country, commune, neighborhood, municipality, island, district, borough, or town
  - Exclude locations, routes, or directional terms
  - Exclude geographical names
  - Exclude dates, times, years, decades, or any temporal references
  - Exclude generic concepts for image characteristics
  - Refrain from using common environmental details
  - Refrain from using underscores, snake_case, camelCase, kebab-case, slashes, or punctuation to join words
  - Refrain from using counting expressions
  - Avoid vague and generic descriptor or container nouns which lack detail
  - Avoid purely demographic descriptors without contextual role.

Reminder: return [] if no eligible concepts remain; never output text visible anywhere in the image or any proper name of a person.

Output ONLY a Python list of double-quoted strings containing concepts derived from the visual content of the image."""

def _load_vlm_(
	model_id: str,
	quantization_bits: Optional[int] = None,  # None => no quantization; 4 or 8 => quantize
	inferece_overhead: float = 1.1,
	force_multi_gpu: bool = False,
	verbose: bool = False,
) -> Tuple[tfs.PreTrainedTokenizerBase, torch.nn.Module]:
	"""
	Load a Vision-Language Model (VLM) with optimal settings.
	
	Implements intelligent device strategy:
	1. For small models (<20GB): Single GPU for speed
	2. For large models (>=20GB): Multi-GPU distribution
	3. Adaptive VRAM buffering based on GPU size
	4. Quantization-aware memory allocation
	5. Avoids disk offloading at all costs
	
	Args:
		model_id: HuggingFace model identifier
		quantization_bits: None (no quant), or 4 / 8 for bitsandbytes quantization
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
		huggingface_hub.login(token=os.getenv("HUGGINGFACE_TOKEN"))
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
	
	# ========== Determine model class ==========
	model_cls = None
	if config.architectures:
		cls_name = config.architectures[0]
		if hasattr(tfs, cls_name):
			model_cls = getattr(tfs, cls_name)
	
	if model_cls is None:
		raise ValueError(f"Unable to locate model class for architecture(s): {config.architectures}")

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
		# use_fast=True,
		trust_remote_code=True,
		cache_dir=cache_directory,
		token=os.getenv("HUGGINGFACE_TOKEN"),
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
			info = huggingface_hub.model_info(model_id, token=os.getenv("HUGGINGFACE_TOKEN"), files_metadata=True)
		except Exception as e:
			raise ValueError(f"Failed to fetch model info for {model_id}: {e}")

		# print("="*100)
		# print(type(info))
		# print(info)
		# print("="*100)

		disk_bytes = 0
		param_count = None

		# 1. Sum actual file sizes (most reliable when available)
		if info.siblings:
			for s in info.siblings:
				if s.size and (s.rfilename.endswith(".safetensors") or s.rfilename.endswith(".bin")):
					disk_bytes += s.size

		# 2. Try safetensors metadata (parameter count)
		if hasattr(info, "safetensors") and info.safetensors:
			safet = info.safetensors
			if isinstance(safet, dict):
				param_count = safet.get("total")
			elif hasattr(safet, "total"):
				param_count = safet.total

		# 3. Choose best source and apply realistic multiplier
		if disk_bytes > 0:
			# print(f"disk_bytes: {disk_bytes}")
			# Disk size already in target dtype → small overhead (1%) (alignment, buffers)
			est_gb = (disk_bytes * 1.01) / (1024 ** 3)

			return est_gb

		if param_count:
			# print(f"param_count: {param_count}")
			# fp16/bf16 = 2 bytes/param + 18–25% overhead
			est_bytes = param_count * 2.0 * 1.22
			est_gb = est_bytes / (1024 ** 3)

			return est_gb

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
		
		# ADAPTIVE BUFFER: Scale based on GPU size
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
		# Account for overhead: model weights + activations + gradients + overhead
		# Rule of thumb: need X.Xx model size for inference (2x for training)
		required_vram = adjusted_size * inferece_overhead
		usable_vram = total_vram_available - (n_gpus * vram_buffer_gb)

		if verbose:
			print(f"\n[VRAM CHECK] Pre-flight validation:")
			print(f"\t• Estimated Model size (fp16): {adjusted_size:.2f} GB (with {inferece_overhead}x overhead): {required_vram:.2f} GB")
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
				quant8_required = quant8_size * inferece_overhead
				quant8_fits = "✅ YES" if quant8_required < usable_vram else "❌ NO, try 4-bit"
				print(f"   → Reduces size to ~{quant8_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant8_required:.1f} GB")
				print(f"   → Will fit: {quant8_fits}")
				
				print("\n2. ⚠️  ENABLE 4-BIT QUANTIZATION (More aggressive):")
				print("   quantization_bits=4")
				quant4_size = estimated_size_gb * 0.25
				quant4_required = quant4_size * inferece_overhead
				print(f"   → Reduces size to ~{quant4_size:.1f} GB")
				print(f"   → Required VRAM: ~{quant4_required:.1f} GB")
				print(f"   → Will fit: ✅ YES")
			else:
				if quantization_bits == 8:
					print("\n1. ⚠️  TRY 4-BIT QUANTIZATION:")
					print("   quantization_bits=4")
					quant4_size = estimated_size_gb * 0.25
					quant4_required = quant4_size * inferece_overhead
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
			not is_large_model and  # Don't use single GPU for large models
			adjusted_size < single_gpu_capacity * 0.8 and  # 80% safety margin
			(n_gpus == 1 or adjusted_size < 20)
		)
		
		if use_single_gpu:
			max_memory[0] = f"{max(1, single_gpu_capacity):.0f}GB"
			strategy_desc = f"Single GPU (GPU 0, limit: {max_memory[0]})"
		else:
			# Multi-GPU distribution [Model Parallelism]
			for i in range(n_gpus):
				# Smaller buffer on secondary GPUs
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
				f"+ {inferece_overhead}x overhead = "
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
		"cache_dir": cache_directory,
		"attn_implementation": attention,
		"dtype": dtype,
	}
	
	if quantization_bits is not None:
		model_kwargs["quantization_config"] = quantization_config
	
	# ========== Load Model ==========
	model = None
	if n_gpus > 0:
		model_kwargs.update(device_map="auto", max_memory=max_memory)

	if verbose:
		print(f"\n[LOADING] {model_id}")
		print(f"{pprint.pformat(model_kwargs)}\n")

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
		print(f"[MODEL] Loading of {model_id} complete!")

		# print(model.config)
		if hasattr(model, "generation_config"):
			print(f"\n[DEFAULT GEN CONFIG] {type(model.generation_config)}\n{model.generation_config}")

	return processor, model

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

def parse_vlm_response(
	model_id: str,
	raw_response: str,
	verbose: bool = False,
) -> Optional[List[str]]:
	"""
	Extract a keyword list from a VLM response.

	Parsing is attempted in three escalating tiers:
	  1. strict  : ast.literal_eval on the candidate list
	  2. repaired: ast.literal_eval after normalizing quote defects
	  3. split   : structural comma split (quoting-agnostic, cannot
	               fail on apostrophes or bare identifiers)

	Tier 3 exists because instruction-tuned VLMs routinely emit
	list-SHAPED text that is not valid Python:
	  - ['Children's Home']  -> unterminated string literal
	  - [automobile, door]   -> ast.Name, not a str literal
	Discarding these is a silent annotation-loss bug, not a
	correctness safeguard.
	"""
	if not isinstance(raw_response, str):
		if verbose:
			print(f"[VLM: {model_id}] [ERROR] Output is not a string. Skipping...")
		return None

	if verbose:
		nl = '' if isinstance(ast.literal_eval(raw_response), list) else '\n'
		print(f"\n{model_id} VLM RESPONSE: {nl}{raw_response}\n")

	# ------------------------------------------------------------------
	# Step 0: strip reasoning blocks so <think>...</think> content can
	# never contribute a candidate list.
	# ------------------------------------------------------------------
	cleaned_response = re.sub(
		r"<think>.*?</think>",
		" ",
		raw_response,
		flags=re.DOTALL | re.IGNORECASE,
	)

	if verbose and cleaned_response != raw_response:
		print("[DEBUG] Removed <think>...</think> block(s) before matching")

	# ------------------------------------------------------------------
	# Step 1: locate candidate bracketed spans
	# ------------------------------------------------------------------
	list_pattern = r"\[[^\[\]]*\]"
	matches = re.findall(list_pattern, cleaned_response, re.DOTALL)

	if verbose:
		print(f"[DEBUG] Found {len(matches)} list-like pattern(s)")
		for index, match in enumerate(matches):
			print(f"[DEBUG]   Match {index}: {match}")
		print()

	if not matches:
		if verbose:
			print("[ERROR] No list pattern found in response")
		return None

	# The assistant's answer always follows the echoed prompt, so the
	# LAST bracketed span is the answer. Selecting the longest span is
	# unsafe: prompt text may contain longer bracketed content.
	primary = matches[-1].strip()

	if verbose:
		print(f"[DEBUG] Selected primary list ({len(primary)} chars): {primary}\n")

	inner = primary[1:-1].strip()

	if not inner:
		if verbose:
			print("[ERROR] Selected list is empty")
		return None

	parsed_items: Optional[List[str]] = None
	parse_tier: Optional[str] = None

	# ------------------------------------------------------------------
	# Tier 1: strict literal_eval
	# ------------------------------------------------------------------
	try:
		candidate = ast.literal_eval(primary)
		if isinstance(candidate, (list, tuple, set)):
			parsed_items = [str(item) for item in candidate]
			parse_tier = "strict"
			if verbose:
				print(f"[SUCCESS] Tier 1 (strict): {parsed_items}")
	except Exception as e:
		if verbose:
			print(f"[FAILED] Tier 1 (strict) {type(e).__name__}: {e}")

	# ------------------------------------------------------------------
	# Tier 2: repaired literal_eval
	#
	# Normalize smart quotes, then re-quote each comma-separated field
	# with double quotes after escaping internal double quotes. This
	# repairs apostrophe defects such as 'Children's Home'.
	# ------------------------------------------------------------------
	if parsed_items is None:
		normalized = (
			inner
			.replace("\u2018", "'")
			.replace("\u2019", "'")
			.replace("\u201c", '"')
			.replace("\u201d", '"')
		)

		fields = [field.strip() for field in normalized.split(",")]
		repaired_fields = []

		for field in fields:
			if not field:
				continue

			# Remove one symmetric layer of surrounding quotes, if present.
			if len(field) >= 2 and field[0] == field[-1] and field[0] in {"'", '"'}:
				field = field[1:-1]

			field = field.strip()
			if not field:
				continue

			repaired_fields.append('"' + field.replace('"', '\\"') + '"')

		repaired = "[" + ", ".join(repaired_fields) + "]"

		if verbose:
			print(f"[DEBUG] Tier 2 repaired candidate: {repaired}")

		try:
			candidate = ast.literal_eval(repaired)
			if isinstance(candidate, list):
				parsed_items = [str(item) for item in candidate]
				parse_tier = "repaired"
				if verbose:
					print(f"[SUCCESS] Tier 2 (repaired): {parsed_items}")
		except Exception as e:
			if verbose:
				print(f"[FAILED] Tier 2 (repaired): {type(e).__name__}: {e}")

	# ------------------------------------------------------------------
	# Tier 3: structural comma split (never invokes the Python parser)
	# ------------------------------------------------------------------
	if parsed_items is None:
		parsed_items = [field.strip() for field in inner.split(",")]
		parse_tier = "split"
		if verbose:
			print(f"[DEBUG] ✓ Tier 3 (split) applied: {parsed_items}")

	# ------------------------------------------------------------------
	# Step 2: clean, filter, de-duplicate
	# ------------------------------------------------------------------
	keywords = []
	seen = set()

	for index, item in enumerate(parsed_items):
		keyword = str(item).strip()

		# Strip residual quotes/brackets left by tier 3.
		keyword = keyword.strip("'\"`[]").strip()

		# Collapse internal whitespace.
		keyword = re.sub(r"\s+", " ", keyword)

		if not keyword:
			if verbose:
				print(f"[DEBUG] Item {index}: skipped (empty after cleaning)")
			continue

		dedup_key = keyword.casefold()

		if dedup_key in seen:
			if verbose:
				print(f"[DEBUG] Item {index}: {keyword!r} skipped (duplicate)")
			continue

		seen.add(dedup_key)
		keywords.append(keyword)

		if verbose:
			print(f"[DEBUG] Item {index}: {keyword!r} kept")

	if verbose:
		print(
			f"\n[FINAL] tier={parse_tier}, "
			f"{len(keywords)} unique keyword(s): {keywords}\n"
		)

	return keywords if keywords else None

def get_vlm_based_labels_single(
	model_id: str,
	image_path: str,
	max_generated_tks: int,
	max_kws: int,
	img_resized_shape: int = 512,
	quantization_bits: Optional[int]=None,
	verbose: bool = False,
):
	# ========== Load image ==========
	if verbose:
		print(f"[LOAD] {image_path}")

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
		if verbose: print("[ERROR] Invalid image size")
		return None

	# load model and processor
	processor, model = _load_vlm_(
		model_id=model_id, 
		quantization_bits=quantization_bits,
		verbose=verbose
	)
	device = next(model.parameters()).device

	messages = [
		# {"role": "system", "content": "You are an expert image tagger and function as an archivist whose expertise lies in the 20th century."},
		{"role": "system", "content": SYSTEM_PROMPT},
		{
			"role": "user",
			"content": [
				{"type": "text", "text": PROMPT_TEMPLATE.format(k=max_kws)},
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
	).to(device)

	if verbose:
		print(f"[INPUT] {type(input_single)} {list(input_single.keys())}")
		print(f"Pixel: {input_single.pixel_values.shape} {input_single.pixel_values.dtype} {input_single.pixel_values.device}")
		print(f"input_ids: {input_single.input_ids.shape} {input_single.input_ids.dtype} {input_single.input_ids.device}")

	if input_single.pixel_values.numel() == 0:
		raise ValueError(f"Pixel values of {image_path} are empty: {input_single.pixel_values.shape}")

	prompt_len = input_single.input_ids.shape[1]

	# ========== Generate response ==========
	# Build and inspect the exact merged configuration
	effective_gen_config = copy.deepcopy(model.generation_config)

	gen_kwargs = dict(
		max_new_tokens=max_generated_tks, 
		use_cache=True,
		# eos_token_id=processor.tokenizer.eos_token_id,
		# pad_token_id=processor.tokenizer.pad_token_id,
		do_sample=False, # Disables sampling for deterministic output (triggers Greedy Search)
		# temperature=None,
		# top_p=None,
		# top_k=None,
	)
	effective_gen_config.update(**gen_kwargs)
	if verbose:
		print(f"[USER ASSIGNED GENERATION CONFIG] {gen_kwargs}")
		print("[RESOLVED EFFECTIVE GENERATION CONFIG]")
		print(effective_gen_config)

	tt = time.time()
	with torch.inference_mode(), torch.amp.autocast(
		device_type=device.type, 
		enabled=torch.cuda.is_available(),
		dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
	):
		outputs = model.generate(
			**input_single, 
			generation_config=effective_gen_config
		)
	
	generation_time = time.time() - tt

	if verbose:
		print(f"[RESPONSE] {type(outputs)} {outputs.shape}")
		breakdown = get_token_breakdown(input_single, outputs, verbose=verbose)
		print(f"   • Generation time:   {generation_time:.2f} sec")
		print(f"   • Generation ratio:  {breakdown['generated_tokens'] / breakdown['input_tokens']:.2%}")
		print(f"   • Time per token:    {generation_time / breakdown['generated_tokens']:.3f}s")
		print(f"   • Tokens per second: {breakdown['generated_tokens'] / generation_time:.1f}")
		print("="*100)

	# # Decode response (with prompt)
	# response = processor.decode(outputs[0], skip_special_tokens=True)

	# Critical: Slice off prompt tokens to decode ONLY newly generated text
	generated_tokens = outputs[0, prompt_len:]
	response = processor.decode(generated_tokens, skip_special_tokens=True)

	# ========== Parse the response ==========
	try:
		parsed = parse_vlm_response(
			model_id=model_id,
			raw_response=response,
			verbose=verbose,
		)
		if verbose and parsed: print(f"✅ Parsed keywords: {parsed}")
	except Exception as e:
		if verbose: print(f"⚠️ Parsing error for image {image_path} {e}")
		return None

	return [parsed]

def get_vlm_based_labels(
	model_id: str,
	batch_size: int,
	num_workers: int,
	max_generated_tks: int,
	max_kws: int,
	csv_file: str,
	mem_cleanup_th: int=95,
	do_dedup: bool=True,
	quantization_bits: Optional[int]=None,
	verbose: bool=False,
):
	t0 = time.time()
	output_csv = csv_file.replace(".csv", "_vlm_keywords.csv")
	base_prompt = PROMPT_TEMPLATE.format(k=max_kws)

	try:
		df = pd.read_csv(
			filepath_or_buffer=output_csv,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['vlm_keywords'],
		)
		return df['vlm_keywords'].tolist()
	except Exception as e:
		print(f"{e} Generating from scratch...")
	
	# ========== Load data ==========
	if verbose:
		print(f"[PREP] Loading data (col: img_path) from {csv_file}...")
	try:
		df = pd.read_csv(
			filepath_or_buffer=csv_file,
			on_bad_lines='skip',
			dtype=dtypes,
			low_memory=False,
			usecols = ['doc_url', 'img_path'],
		)
	except Exception as e:
		raise ValueError(f"Error loading CSV file: {e}")

	image_paths = [p if isinstance(p, str) and os.path.exists(p) else None for p in df["img_path"]]
	n_total = len(image_paths)
	if verbose:
		print(f"[DATA] Loaded {type(df)} {df.shape} with {n_total} image paths from CSV ({time.time() - t0:.2f}s)")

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
		print(f"[INIT] Deduplication: {len(uniq_inputs)} unique images")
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
		print(f"[INIT] Verification: {len(valid_indices)} verified images")

	# # MEMORY INTENSIVE! (DO NOT USE)
	# valid_imgs = [Image.open(p).convert("RGB") for p in verified_paths if p is not None]
	# print(len(valid_imgs), len(valid_indices), len(verified_paths))
	# print(type(valid_imgs[0]), valid_imgs[0].size, valid_imgs[0].mode)

	# ========== Load model ==========
	processor, model = _load_vlm_(
		model_id=model_id,
		quantization_bits=quantization_bits,
		verbose=verbose,
	)

	device = next(model.parameters()).device

	# ========== Prepare generation kwargs ==========
	# FORCE deterministic (greedy) decoding to prevent label drift between runs
	# Build and inspect the exact merged configuration
	effective_gen_config = copy.deepcopy(model.generation_config)

	gen_kwargs = dict(
		max_new_tokens=max_generated_tks, 
		use_cache=True,
		eos_token_id=processor.tokenizer.eos_token_id,
		pad_token_id=processor.tokenizer.pad_token_id,
		do_sample=False, # CRITICAL: Disables sampling for deterministic output
		# Note: Do NOT set `temperature` when do_sample=False. 
		# HuggingFace ignores it or throws a warning when sampling is disabled.
	)
	effective_gen_config.update(**gen_kwargs)
	if verbose:
		print(f"[USER ASSIGNED GENERATION CONFIG] {gen_kwargs}")
		print("[RESOLVED EFFECTIVE GENERATION CONFIG]")
		print(effective_gen_config)
			
	# ========== Process batches ==========
	def _load_(p: str) -> Optional[Image.Image]:
		try:
			with Image.open(p) as im:
				im = im.convert("RGB")
				return im.copy()
		except Exception as e:
			print(f"Error loading image {p}: {e}")
			return None

	# num_workers = min(8, num_workers)
	if verbose:
		print(f"[INIT] BATCHED PARALLEL OPTIMIZED VLM processing with {num_workers} workers")

	total_batches = math.ceil(len(valid_indices) / batch_size)
	if verbose:
		print(f"[INFO] {len(valid_indices)} valid unique images → {total_batches} batches of {batch_size}")

	gen_tks = list()
	for b in tqdm(range(total_batches), desc="Processing (visual) batches", ncols=120):
		batch_indices = valid_indices[b * batch_size:(b + 1) * batch_size]
		batch_paths = [verified_paths[i] for i in batch_indices]

		with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as ex:
			batch_imgs = list(ex.map(_load_, batch_paths))
		
		valid_pairs = [
			(i, img)
			for i, img in zip(batch_indices, batch_imgs)
			if img
		]
		
		if not valid_pairs:
			if verbose:
				print(f"\n[BATCH {b}]: No valid images in batch => skipping")
			continue
		else:
			if verbose:
				print(f"\n[BATCH {b}] contains {len(valid_pairs)} valid images.")

		# Build per-sample messages
		messages = [
			[
				{"role": "system", "content": SYSTEM_PROMPT},
				{
					"role": "user",
					"content": [
						{"type": "text", "text": base_prompt},
						{"type": "image", "image": img},
					],
				}
			]
			for _, img in valid_pairs
		]
		
		try:
			# Build chat templates and process batch
			chat_texts = [
				processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False,)
				for m in messages
			]
			# if verbose:
			# 	print(f"\n[BATCH {b}] Chat templates built: {type(chat_texts)} {len(chat_texts)} => Processing batch inputs in {device}...")

			inputs = processor(
				text=chat_texts,
				images=[img for _, img in valid_pairs],
				return_tensors="pt",
				padding=True,
			).to(device)

			prompt_len = inputs.input_ids.shape[1]

			# Generate response
			# if verbose:
			# 	print(f"\n[BATCH {b}] Generating responses for {len(valid_pairs)} images [takes a while]...")

			# tt = time.time()
			with torch.inference_mode(), torch.amp.autocast(
				device_type=device.type, 
				enabled=torch.cuda.is_available(),
				dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
			):
				outputs = model.generate(
					**inputs, 
					generation_config=effective_gen_config
				)

			# generation_time = time.time() - tt
			breakdown = get_token_breakdown(inputs, outputs)
			gen_tks.append(breakdown['generated_tokens'])

			# if verbose:
			# 	print(f"\n[BATCH {b}]")
			# 	print(f"[RESPONSE] {type(outputs)} {outputs.shape}")
			# 	print(f"   • Generation time:   {generation_time:.2f}s")
			# 	print(f"   • Generation ratio:  {breakdown['generated_tokens'] / breakdown['input_tokens']:.2%}")
			# 	print(f"   • Time per token:    {generation_time / breakdown['generated_tokens']:.3f}s")
			# 	print(f"   • Tokens per second: {breakdown['generated_tokens'] / generation_time:.1f}")

			# # Decode response (with prompt)
			# decoded = processor.batch_decode(outputs, skip_special_tokens=True)

			# Critical: Slice off prompt tokens to decode ONLY newly generated text
			generated_tokens = outputs[:, prompt_len:]
			decoded = processor.batch_decode(generated_tokens, skip_special_tokens=True)

			if verbose:
				print(f"\n[BATCH {b}] Decoded responses: {type(decoded)} {len(decoded)}\n")

			# Sequential parsing
			for (idx, _), resp in zip(valid_pairs, decoded):
				try:
					results[idx] = parse_vlm_response(
						model_id=model_id,
						raw_response=resp,
						verbose=verbose,
					)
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
			for uniq_idx, img in tqdm(valid_pairs, desc="Processing batch images [SEQUENTIAL]", ncols=150):
				if verbose:
					print(f"\n[Fallback] Processing image {uniq_idx}: {type(img)} {img.size} {img.mode}\n")

				single_message = [
					{"role": "system", "content": SYSTEM_PROMPT},
					{
						"role": "user",
						"content": [
							{"type": "text", "text": base_prompt},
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
					).to(device)
					
					if verbose:
						print(f"[INPUT] Pixel: {input_single.pixel_values.shape} {input_single.pixel_values.dtype} {input_single.pixel_values.device}")

					if input_single.pixel_values.numel() == 0:
						raise ValueError(f"Pixel values of {uniq_idx} are empty: {input_single.pixel_values.shape}")

					prompt_len = input_single.input_ids.shape[1]

					with torch.inference_mode(), torch.amp.autocast(
						device_type=device.type, 
						enabled=torch.cuda.is_available(),
						dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
					):
						out_single = model.generate(
							**input_single, 
							generation_config=effective_gen_config
						)

					# # with prompt
					# decoded_single = processor.decode(out_single[0], skip_special_tokens=True)

					# Critical: Slice off prompt tokens to decode ONLY newly generated text
					generated_tokens = out_single[0, prompt_len:]
					decoded_single = processor.decode(generated_tokens, skip_special_tokens=True)

					if verbose:
						print(f"\n[Sequential Fallback] image {uniq_idx}:\n{type(decoded_single)} {len(decoded_single)}\n")

					results[uniq_idx] = parse_vlm_response(
						model_id=model_id,
						raw_response=decoded_single,
						verbose=verbose,
					)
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

		# memory management
		need_cleanup = False
		memory_consumed_percent = 0
		if verbose:
			print(f"[MEM] Batch {b}")
		for device_idx in range(torch.cuda.device_count()):
			mem_total = torch.cuda.get_device_properties(device_idx).total_memory / (1024**3) 
			mem_allocated = torch.cuda.memory_allocated(device_idx) / (1024**3)
			mem_reserved = torch.cuda.memory_reserved(device_idx) / (1024**3)	
			mem_usage_pct = (mem_reserved / mem_total) * 100 if mem_total > 0 else 0
			if verbose:
				print(
					f"  └─ GPU [{device_idx}] {mem_usage_pct:.2f}% usage: "
					f"{mem_allocated:.2f}GB alloc / {mem_reserved:.2f}GB reserved (Total: {mem_total:.1f}GB)"
				)
			if mem_usage_pct > mem_cleanup_th: 
				need_cleanup = True
				memory_consumed_percent += mem_usage_pct

		if need_cleanup:
			print(f"\n[WARN] High memory usage ({memory_consumed_percent:.1f}% > {mem_cleanup_th}%) => Clearing cache...")
			torch.cuda.empty_cache() # clears all GPUs
			gc.collect()

	# ========== Map back to original ordering ==========
	final = [results[i] for i in orig_to_uniq]
	df["vlm_keywords"] = final

	df.to_csv(output_csv, index=False)

	elapsed = time.time() - t0

	if verbose:
		print("-"*100)
		n_ok = sum(1 for r in final if r)
		print(f"[STATS] Success {n_ok}/{len(final)} ({n_ok/len(final)*100:.2f}%)")
		print(f"[TIME] {elapsed/3600:.2f}h | avg {len(final)/elapsed:.2f}/s")
		print(f"[SAVE] {output_csv}")
		print(
			f"Generated Tokens in {len(gen_tks)} batches: "
			f"(min, max): ({min(gen_tks)}, {max(gen_tks)}) "
			f"μ±σ: {np.mean(gen_tks):.2f} ± {np.std(gen_tks):.2f}"
		)
		print("-"*100)

	return final

@measure_execution_time
def main():
	parser = argparse.ArgumentParser(description="VLLM-instruct-based keyword annotation for Historical Dataset")
	parser.add_argument("--csv_file", '-csv', type=str, default=None, help="Path to the metadata CSV file")
	parser.add_argument("--image_path", '-i', type=str, default=None, help="img path [or URL]")
	parser.add_argument("--model_id", '-vlm', type=str, default="Qwen/Qwen2-VL-2B-Instruct", help="HuggingFace Vision-Language model ID")
	parser.add_argument("--device", '-dv', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="Device('cuda:0' or 'cpu')")
	parser.add_argument("--num_workers", '-nw', type=int, default=12, help="Number of workers for parallel processing")
	parser.add_argument("--batch_size", '-bs', type=int, default=2, help="Batch size for processing")
	parser.add_argument("--max_keywords", '-mkw', type=int, default=3, help="Max number of keywords to extract")
	parser.add_argument("--max_generated_tks", '-mgt', type=int, default=64, help="Batch size for processing")
	parser.add_argument("--quantization_bits", '-qb', type=int, default=None, help="Quantization bits")
	parser.add_argument("--verbose", '-v', action='store_true', help="Verbose output")
	parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility [Default: 42]")
	# parser.add_argument("--debug", '-d', action='store_true', help="Debug mode")

	args = parser.parse_args()
	args.device = torch.device(args.device)
	if args.verbose:
		print_args_table(args=args, parser=parser)
		print(args)
	set_seeds(seed=args.seed)

	if args.image_path:
		keywords = get_vlm_based_labels_single(
			model_id=args.model_id,
			image_path=args.image_path,
			max_kws=args.max_keywords,
			img_resized_shape=1024,
			max_generated_tks=args.max_generated_tks,
			quantization_bits=args.quantization_bits,
			verbose=args.verbose,
		)
	else:
		keywords = get_vlm_based_labels(
			model_id=args.model_id,
			csv_file=args.csv_file,
			num_workers=args.num_workers,
			batch_size=args.batch_size,
			max_kws=args.max_keywords,
			max_generated_tks=args.max_generated_tks,
			quantization_bits=args.quantization_bits,
			verbose=args.verbose,
		)

	if args.verbose and keywords:
		print(f"{len(keywords)} {type(keywords)} Extracted keywords")
		# for i, kw in enumerate(keywords):
		# 	print(f"{i:06d}. {kw}")

if __name__ == "__main__":
	main()