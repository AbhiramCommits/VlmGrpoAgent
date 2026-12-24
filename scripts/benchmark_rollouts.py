#!/usr/bin/env python
"""Measure rollout throughput / peak memory for configurations actually run.

Writes ``results/benchmark.json`` and ``docs/scaling.md``.  Every number in the
scaling doc comes from this script or from the real GRPO/SFT run summaries.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlmgrpo.agent import make_generator, run_episodes  # noqa: E402
from vlmgrpo.config import load_config  # noqa: E402
from vlmgrpo.evaluate import load_split  # noqa: E402
from vlmgrpo.registry import detect_device, dtype_name, gpu_name, load_vlm, pick_model_tier, resolve_dtype  # noqa: E402
from vlmgrpo.utils import encode_text, read_json, resolve_checkpoint, write_json  # noqa: E402


def measure(backend: str, batches: list[int], cfg, args, loaded, device: str, tier: str) -> list[dict]:
    model, processor = loaded
    rollout = replace(
        cfg.rollout, max_turns=args.max_turns, max_new_tokens=args.max_new_tokens, do_sample=True,
        temperature=0.9, backend=backend,
    )
    generator = make_generator(model, processor, replace(cfg, rollout=rollout), tier, device)
    if generator.name != backend:
        raise SystemExit(f"asked for {backend} but got {generator.name}")
    pool = load_split(cfg, "test", None)
    rows = []
    for bs in batches:
        run_cfg = replace(cfg, rollout=replace(rollout, batch_size=bs))
        items = (pool * (args.min_rollouts // len(pool) + 1))[: max(bs, args.min_rollouts if bs > 1 else 8)]
        run_episodes(model, processor, items[:bs], run_cfg, generator=generator, tier=tier, device=device)  # warm-up
        t0 = time.perf_counter()
        trajs = run_episodes(model, processor, items, run_cfg, generator=generator, tier=tier, device=device)
        wall = time.perf_counter() - t0
        tokens = sum(len(encode_text(processor.tokenizer, t.raw_text)) for traj in trajs for t in traj.turns)
        row = {
            "backend": backend,
            "batch_size": bs,
            "rollouts": len(trajs),
            "turns_total": sum(t.n_turns for t in trajs),
            "output_tokens": tokens,
            "wall_seconds": round(wall, 2),
            "rollouts_per_min": round(len(trajs) / (wall / 60.0), 2),
            "output_tokens_per_sec": round(tokens / wall, 1),
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.add_argument("--checkpoint", default="base", help="base | sft | grpo")
    parser.add_argument("--backends", default="hf", help="comma-separated: hf,vllm")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="default: rollout.max_new_tokens")
    parser.add_argument("--max-turns", type=int, default=None, help="default: rollout.max_turns")
    parser.add_argument("--min-rollouts", type=int, default=32)
    parser.add_argument("--batches", default="1,8,32")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    args.max_new_tokens = args.max_new_tokens or cfg.rollout.max_new_tokens
    args.max_turns = args.max_turns or cfg.rollout.max_turns
    device = cfg.device if cfg.device != "auto" else detect_device()
    tier = pick_model_tier(device, override=cfg.model_tier)
    dtype = resolve_dtype(device, cfg.dtype)
    loaded = load_vlm(tier, device, cfg.dtype, adapter_path=resolve_checkpoint(cfg.runs_dir, args.checkpoint))
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    rows = []
    for backend in args.backends.split(","):
        rows += measure(backend, batches, cfg, args, loaded, device, tier)

    def run_summary(phase: str):
        path = Path(cfg.runs_dir) / cfg.run_id / f"{phase}_summary.json"
        return read_json(path) if path.exists() else None

    summary = {
        "device": gpu_name() or device,
        "tier": tier,
        "checkpoint": args.checkpoint,
        "dtype": dtype_name(dtype),
        "model_params": sum(p.numel() for p in loaded[0].parameters()),
        "max_new_tokens": args.max_new_tokens,
        "max_turns": args.max_turns,
        "configs": rows,
        "grpo_run": run_summary("grpo"),
        "sft_run": run_summary("sft"),
    }
    write_json(Path(cfg.results_dir) / "benchmark.json", summary)
    write_scaling_doc(summary)
    print(f"[bench] wrote {cfg.results_dir}/benchmark.json and docs/scaling.md")
    return 0


def write_scaling_doc(summary: dict) -> None:
    lines = [
        "# Rollout throughput and training cost",
        "",
        f"Hardware: **{summary['device']}**, model tier **{summary['tier']}** "
        f"({summary['model_params']:,} parameters), dtype **{summary['dtype']}**.",
        "",
        "## Rollout throughput",
        "",
        f"{summary['checkpoint'].upper()} checkpoint on the test split, up to {summary['max_turns']} turns and "
        f"{summary['max_new_tokens']} new tokens per turn, T=0.9. One warm-up batch before each row; engine "
        "start-up is not included.",
        "",
        "| backend | batch size | rollouts | turns | wall (s) | rollouts/min | output tokens/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["configs"]:
        lines.append(
            f"| {row['backend']} | {row['batch_size']} | {row['rollouts']} | {row['turns_total']} | "
            f"{row['wall_seconds']} | {row['rollouts_per_min']} | {row['output_tokens_per_sec']} |"
        )
    grpo = summary.get("grpo_run")
    if grpo:
        lines += [
            "",
            "## GRPO run",
            "",
            "| metric | value |",
            "|---|---:|",
            f"| steps | {grpo.get('steps')} |",
            f"| prompts per step x group size | {grpo.get('prompts_per_step')} x {grpo.get('group_size')} |",
            f"| rollout backend | {grpo.get('rollout_backend')} |",
            f"| rollouts | {grpo.get('rollouts')} |",
            f"| rollouts/min | {grpo.get('rollouts_per_min')} |",
            f"| mean step seconds | {grpo.get('mean_step_seconds')} |",
            f"| peak memory (MB) | {grpo.get('peak_memory_mb')} |",
            f"| wall clock (min) | {round(grpo.get('wall_clock_sec', 0) / 60, 1)} |",
            f"| zero-advantage groups | {grpo.get('skipped_groups')} of {grpo.get('groups')} |",
        ]
    sft = summary.get("sft_run")
    if sft:
        lines += [
            "",
            "## SFT run",
            "",
            f"{sft.get('steps')} optimizer steps over {sft.get('examples')} examples "
            f"(batch {sft.get('batch_size')} x grad-accum {sft.get('grad_accum')}), "
            f"{round(sft.get('wall_clock_sec', 0) / 60, 1)} min wall clock, "
            f"final val loss {sft.get('final_val_loss')}.",
        ]
    lines += [
        "",
        "## Multi-GPU: untested",
        "",
        "`vlmgrpo.train_grpo`, the loop behind every result here, uses one device. The only multi-GPU route is "
        "TRL's single-turn trainer, and it has never been run on more than one GPU:",
        "",
        "```bash",
        "accelerate launch --config_file configs/accel/accelerate_ds.yaml --num_processes 2 \\",
        "  -m vlmgrpo.train_grpo_trl --config configs/small.yaml",
        "```",
        "",
    ]
    Path("docs").mkdir(exist_ok=True)
    Path("docs/scaling.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
