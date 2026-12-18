#!/usr/bin/env python3
"""
Computational Efficiency & Latency Profiler across All PEFT Strategies (JOCCH R2-2)
===================================================================================

Measures on the target GPU (e.g., Roihu GH200) for every adaptation strategy:
  1. Vision encoder trainable parameters (absolute count & % of vision backbone)
  2. Adapter/checkpoint weight footprint (MB in fp32)
  3. Training step peak GPU VRAM (GiB) & step latency (ms/batch at BS=16, 336x336, K classes)
  4. Inference latency (ms/image) and throughput (images/sec) at BS=1 and BS=64:
     - Unmerged forward pass (as implemented during training/evaluation)
     - Merged-weight forward pass note for linear-reparameterizable methods
       (LoRA, LoRA+, rsLoRA, DoRA, VeRA, (IA)^3 -> zero inference overhead once merged into W0!)

Usage (Roihu):
    python historyCLIP/benchmark_efficiency.py \
        --architecture "ViT-L/14@336px" \
        --num_classes 6000 \
        --train_bs 16 \
        --lora_rank 64 \
        --vera_rank 256 \
        --out_json /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/outputs/efficiency_benchmark.json
"""

import argparse
import copy
import gc
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
CLIP_DIR = os.path.join(REPO_ROOT, "clip")
MISC_DIR = os.path.join(REPO_ROOT, "misc")
for p in (CLIP_DIR, MISC_DIR):
	if p not in sys.path:
		sys.path.insert(0, p)

import clip
from clip_peft import get_injected_peft_clip, get_adapter_peft_clip


def sync_cuda(device: torch.device):
	if device.type == "cuda":
		torch.cuda.synchronize(device)


def benchmark_vision_inference(
	fn,
	x: torch.Tensor,
	device: torch.device,
	n_warmup: int = 10,
	n_iters: int = 50,
) -> Dict[str, float]:
	amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
	with torch.no_grad():
		for _ in range(n_warmup):
			with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
				_ = fn(x)
		sync_cuda(device)

		times_ms = []
		for _ in range(n_iters):
			t0 = time.perf_counter()
			with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
				_ = fn(x)
			sync_cuda(device)
			times_ms.append((time.perf_counter() - t0) * 1000.0)

	bs = x.shape[0]
	mean_ms = float(np.mean(times_ms))
	std_ms = float(np.std(times_ms))
	return {
		"batch_ms_mean": round(mean_ms, 3),
		"batch_ms_std": round(std_ms, 3),
		"ms_per_image": round(mean_ms / bs, 4),
		"images_per_sec": round((bs * 1000.0) / max(mean_ms, 1e-6), 2),
	}


def benchmark_train_step(
	model: nn.Module,
	forward_logits_fn,
	x: torch.Tensor,
	y: torch.Tensor,
	device: torch.device,
	n_warmup: int = 3,
	n_iters: int = 10,
) -> Dict[str, float]:
	trainable = [p for p in model.parameters() if p.requires_grad]
	if not trainable:
		return {"train_step_ms": 0.0, "train_peak_vram_gib": 0.0}

	optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-2)
	criterion = nn.BCEWithLogitsLoss()
	amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

	model.train()
	if device.type == "cuda":
		torch.cuda.empty_cache()
		torch.cuda.reset_peak_memory_stats(device)

	times_ms = []
	for step in range(n_warmup + n_iters):
		sync_cuda(device)
		t0 = time.perf_counter()
		optimizer.zero_grad(set_to_none=True)
		with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
			logits = forward_logits_fn(x)
			loss = 0.5 * criterion(logits, y) + 0.5 * criterion(logits.T, y.T)
		loss.backward()
		torch.nn.utils.clip_grad_norm_(trainable, 1.0)
		optimizer.step()
		sync_cuda(device)
		if step >= n_warmup:
			times_ms.append((time.perf_counter() - t0) * 1000.0)

	peak_gib = (
		torch.cuda.max_memory_allocated(device) / (1024 ** 3)
		if device.type == "cuda"
		else 0.0
	)
	del optimizer
	return {
		"train_step_ms": round(float(np.mean(times_ms)), 3),
		"train_peak_vram_gib": round(peak_gib, 3),
	}


def main():
	parser = argparse.ArgumentParser(description="Benchmark PEFT computational efficiency & latency (JOCCH R2-2)")
	parser.add_argument("--architecture", "-a", type=str, default="ViT-L/14@336px")
	parser.add_argument("--num_classes", "-k", type=int, default=6000)
	parser.add_argument("--train_bs", type=int, default=16)
	parser.add_argument("--infer_bs", type=int, default=64)
	parser.add_argument("--lora_rank", type=int, default=64)
	parser.add_argument("--vera_rank", type=int, default=256)
	parser.add_argument("--bottleneck_dim", type=int, default=256)
	parser.add_argument("--support_cache_size", type=int, default=16384, help="Representative Tip-Adapter-F cache keys")
	parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
	parser.add_argument("--download_root", type=str, default=None)
	parser.add_argument("--out_json", type=str, default="efficiency_benchmark.json")
	args = parser.parse_args()

	device = torch.device(args.device)
	base_model, _ = clip.load(
		name=args.architecture,
		device=device,
		jit=False,
		download_root=args.download_root,
	)
	base_model.eval()

	img_res = base_model.visual.input_resolution
	embed_dim = base_model.text_projection.shape[1]
	total_vis_params = sum(p.numel() for p in base_model.visual.parameters())

	# Synthetic inputs matching ViT-L/14@336px + K frozen text anchors
	x_bs1 = torch.randn(1, 3, img_res, img_res, device=device)
	x_bs_inf = torch.randn(args.infer_bs, 3, img_res, img_res, device=device)
	x_train = torch.randn(args.train_bs, 3, img_res, img_res, device=device)
	y_train = (torch.rand(args.train_bs, args.num_classes, device=device) < 0.001).float()
	T_frozen = torch.nn.functional.normalize(
		torch.randn(args.num_classes, embed_dim, device=device), dim=-1
	)
	temp = 0.07

	strategies = [
		"zero_shot",
		"probe",
		"full",
		"clip_adapter_v",
		"tip_adapter_f",
		"lora",
		"lora_plus",
		"rslora",
		"dora",
		"vera",
		"ia3",
	]

	results: List[Dict] = []

	for st in strategies:
		gc.collect()
		if device.type == "cuda":
			torch.cuda.empty_cache()

		m = copy.deepcopy(base_model).to(device)
		for p in m.parameters():
			p.requires_grad = False

		mergeable = False
		extra_module = None

		if st == "zero_shot":
			pass
		elif st == "probe":
			extra_module = nn.Linear(embed_dim, args.num_classes, bias=True).to(device)
			for p in extra_module.parameters():
				p.requires_grad = True
		elif st == "full":
			for p in m.visual.parameters():
				p.requires_grad = True
		elif st == "clip_adapter_v":
			m = get_adapter_peft_clip(
				clip_model=m,
				method="clip_adapter_v",
				bottleneck_dim=args.bottleneck_dim,
				activation="relu",
				verbose=False,
			).to(device)
		elif st == "tip_adapter_f":
			# Frozen visual encoder + trainable cache keys (M x d) + trainable scalar logit_bias
			# (alpha & beta are non-trainable buffers tuned via validation grid search, matching TipAdapterFLinear)
			cache_keys = nn.Parameter(
				torch.nn.functional.normalize(torch.randn(args.support_cache_size, embed_dim, device=device), dim=-1)
			)
			cache_vals = torch.zeros(args.support_cache_size, args.num_classes, device=device, dtype=torch.float16)
			# Sparse realistic labels (~4 per support sample)
			idx_c = torch.randint(0, args.num_classes, (args.support_cache_size, 4), device=device)
			cache_vals.scatter_(1, idx_c, 1.0)
			extra_module = nn.Module()
			extra_module.cache_keys = cache_keys
			extra_module.register_buffer("cache_vals", cache_vals)
			extra_module.register_buffer("alpha", torch.tensor(1.0, device=device))
			extra_module.register_buffer("beta", torch.tensor(5.5, device=device))
			extra_module.logit_bias = nn.Parameter(torch.tensor(0.0, device=device))
		else:
			rk = args.vera_rank if st == "vera" else args.lora_rank
			# Match multi_label_trainer.py exact target_vision_modules:
			# (IA)^3 targets attention K, V (in_proj) + post-GELU FFN (c_proj) only (48 scales = 147,456 params)
			target_vis = ["in_proj", "c_proj"] if st == "ia3" else ["in_proj", "out_proj", "c_fc", "c_proj"]
			m = get_injected_peft_clip(
				clip_model=m,
				method=st,
				rank=rk,
				alpha=16.0,
				dropout=0.0,
				lora_plus_lambda=4.0 if st == "lora_plus" else None,
				target_text_modules=[],
				target_vision_modules=target_vis,
				verbose=False,
			).to(device)
			mergeable = st in ("lora", "lora_plus", "rslora", "dora", "vera", "ia3")

		# Count trainable params
		if extra_module is not None:
			n_trainable = sum(p.numel() for p in extra_module.parameters() if p.requires_grad)
		else:
			n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
		pct_vis = round(n_trainable / total_vis_params * 100.0, 4)
		ckpt_mb = round((n_trainable * 4) / (1024 ** 2), 3)

		# Define forward scoring functions
		if st == "probe":
			with torch.no_grad():
				cached_feats = torch.nn.functional.normalize(m.encode_image(x_train).float(), dim=-1)
			train_fn = lambda _x: extra_module(cached_feats)
			infer_fn = lambda x: extra_module(torch.nn.functional.normalize(m.encode_image(x).float(), dim=-1))
			train_mod = extra_module
		elif st == "tip_adapter_f":
			with torch.no_grad():
				cached_feats = torch.nn.functional.normalize(m.encode_image(x_train).float(), dim=-1)

			def _tip_score(f_norm):
				k_norm = torch.nn.functional.normalize(extra_module.cache_keys.float(), dim=-1)
				aff = torch.exp(-extra_module.beta * (1.0 - f_norm @ k_norm.T).clamp(min=0.0))
				cache_logits = aff @ extra_module.cache_vals.float()
				return (f_norm @ T_frozen.T + extra_module.alpha * cache_logits) / temp + extra_module.logit_bias

			train_fn = lambda _x: _tip_score(cached_feats)
			infer_fn = lambda x: _tip_score(torch.nn.functional.normalize(m.encode_image(x).float(), dim=-1))
			train_mod = extra_module
		else:
			train_fn = lambda x: (torch.nn.functional.normalize(m.encode_image(x).float(), dim=-1) @ T_frozen.T) / temp
			infer_fn = train_fn
			train_mod = m

		train_stats = benchmark_train_step(train_mod, train_fn, x_train, y_train, device)
		m.eval()
		if extra_module is not None:
			extra_module.eval()
		inf_bs1 = benchmark_vision_inference(infer_fn, x_bs1, device, n_warmup=10, n_iters=50)
		inf_bs64 = benchmark_vision_inference(infer_fn, x_bs_inf, device, n_warmup=5, n_iters=25)

		rec = {
			"strategy": st,
			"trainable_params": n_trainable,
			"trainable_pct_vision": pct_vis,
			"delta_ckpt_mb_fp32": ckpt_mb,
			"mergeable_zero_infer_overhead": mergeable,
			"train_step_ms_bs16": train_stats["train_step_ms"],
			"train_peak_vram_gib": train_stats["train_peak_vram_gib"],
			"infer_bs1_ms_per_img": inf_bs1["ms_per_image"],
			"infer_bs64_ms_per_img": inf_bs64["ms_per_image"],
			"infer_bs64_imgs_per_sec": inf_bs64["images_per_sec"],
		}
		results.append(rec)
		print(
			f"{st:15s} | params={n_trainable:11,} ({pct_vis:6.3f}%) | "
			f"ckpt={ckpt_mb:7.2f} MB | train_step={rec['train_step_ms_bs16']:7.2f} ms | "
			f"VRAM={rec['train_peak_vram_gib']:5.2f} GiB | "
			f"inf(bs=1)={rec['infer_bs1_ms_per_img']:6.2f} ms | "
			f"inf(bs={args.infer_bs})={rec['infer_bs64_imgs_per_sec']:7.1f} img/s | "
			f"mergeable={mergeable}"
		)

		del m, extra_module
		gc.collect()
		if device.type == "cuda":
			torch.cuda.empty_cache()

	payload = {
		"gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
		"architecture": args.architecture,
		"vision_total_params": total_vis_params,
		"num_classes": args.num_classes,
		"train_bs": args.train_bs,
		"infer_bs": args.infer_bs,
		"lora_rank": args.lora_rank,
		"vera_rank": args.vera_rank,
		"results": results,
	}
	os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
	with open(args.out_json, "w") as f:
		json.dump(payload, f, indent=2)
	print(f"\n[SAVED] {args.out_json}")


if __name__ == "__main__":
	main()
