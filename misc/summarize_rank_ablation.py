#!/usr/bin/env python3
"""
Summarize R2-1 Rank Sensitivity Ablation runs into console + LaTeX table rows.

Usage:
	python misc/summarize_rank_ablation.py --ablation_dir /scratch/project_2004072/ImACCESS/WW_DATASETs/HISTORY_X4/leak_free/rank_ablation --split test_standard
"""

import argparse
import glob
import json
import os


def get_m(block, direction, subset, k="10"):
	if not block:
		return None
	try:
		return float(block[direction][subset]["mAP"][str(k)])
	except (KeyError, TypeError):
		return None


def main():
	parser = argparse.ArgumentParser(description="Summarize R2-1 rank ablation results")
	parser.add_argument("--ablation_dir", type=str, required=True)
	parser.add_argument("--split", choices=["test_standard", "standard", "test_shared", "shared"], default="test_standard")
	parser.add_argument("--k", type=str, default="10")
	args = parser.parse_args()

	paths = sorted(glob.glob(os.path.join(args.ablation_dir, "*", "run_metrics.json")))
	if not paths:
		raise FileNotFoundError(f"No run_metrics.json files found under {args.ablation_dir}")

	rows = []
	for p in paths:
		with open(p) as f:
			d = json.load(f)
		hp = d.get("hyperparameters", {})
		blk = d.get(args.split) or d.get("standard")
		rows.append({
			"strategy": d.get("strategy"),
			"rank": hp.get("lora_rank"),
			"status": d.get("status"),
			"i2t_ov": get_m(blk, "i2t", "overall", args.k),
			"i2t_hd": get_m(blk, "i2t", "head", args.k),
			"i2t_tl": get_m(blk, "i2t", "rare", args.k),
			"t2i_ov": get_m(blk, "t2i", "overall", args.k),
			"t2i_hd": get_m(blk, "t2i", "head", args.k),
			"t2i_tl": get_m(blk, "t2i", "rare", args.k),
			"wall_min": round(float(d.get("elapsed_sec", 0.0)) / 60.0, 1),
			"vram_gib": d.get("peak_vram_alloc_gib", 0.0),
		})

	order = {"lora": 0, "lora_plus": 1, "rslora": 2, "dora": 3, "vera": 4}
	rows.sort(key=lambda r: (order.get(r["strategy"], 99), r["rank"] or 0))

	print(f"\n=== R2-1 Rank Sensitivity Ablation ({args.split}, mAP@{args.k}) ===")
	hdr = f"{'Strategy':<12} {'Rank':>5} | {'I2T Ov':>7} {'I2T Hd':>7} {'I2T Tl':>7} | {'T2I Ov':>7} {'T2I Hd':>7} {'T2I Tl':>7} | {'Min':>6} {'VRAM':>6}"
	print(hdr)
	print("-" * len(hdr))
	for r in rows:
		fmt = lambda v: f"{v:7.4f}" if v is not None else "    n/a"
		print(
			f"{r['strategy']:<12} {str(r['rank']):>5} | "
			f"{fmt(r['i2t_ov'])} {fmt(r['i2t_hd'])} {fmt(r['i2t_tl'])} | "
			f"{fmt(r['t2i_ov'])} {fmt(r['t2i_hd'])} {fmt(r['t2i_tl'])} | "
			f"{r['wall_min']:6.1f} {r['vram_gib']:6.2f}"
		)

	print("\n=== LaTeX Rows ===")
	for r in rows:
		fmt = lambda v: f"{v:.4f}" if v is not None else "--"
		print(
			f"{r['strategy']} & {r['rank']} & "
			f"{fmt(r['i2t_ov'])} & {fmt(r['i2t_hd'])} & {fmt(r['i2t_tl'])} & "
			f"{fmt(r['t2i_ov'])} & {fmt(r['t2i_hd'])} & {fmt(r['t2i_tl'])} & "
			f"{r['wall_min']:.1f} & {r['vram_gib']:.2f} \\\\"
		)


if __name__ == "__main__":
	main()
