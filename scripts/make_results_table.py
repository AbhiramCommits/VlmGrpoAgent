#!/usr/bin/env python
"""Regenerate results/RESULTS.md from results/results.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlmgrpo.config import load_config  # noqa: E402
from vlmgrpo.utils import read_json  # noqa: E402

CHECKPOINTS = ("BASE", "SFT", "GRPO")
SPLITS = ("test", "test_hard")
MIN_COUNT = 10  # below this a relative change says nothing
BUCKETS = ("PERCEPTION", "PLANNING", "TOOL_SCHEMA", "EXECUTION", "ARITHMETIC", "FORMAT", "BUDGET")


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{100 * float(value):+.1f}%"


def environment_line(results: dict[str, Any]) -> str:
    env = results["environment"]
    cfg = results["config"]
    training = results.get("training", {})
    sft = training.get("sft", {})
    grpo = training.get("grpo", {})
    hours = env.get("total_gpu_hours") or env.get("total_cpu_hours") or env.get("total_wall_clock_hours")
    return (
        f"model tier **{env['model_tier']}** ({env.get('model_params', 0):,} params), "
        f"device **{env.get('gpu') or env['device']}**, dtype **{env['dtype']}**, backend **{env['backend']}**, "
        f"eval seeds **{cfg['eval_seeds']}**, SFT steps **{sft.get('steps', 'n/a')}**, "
        f"GRPO steps **{grpo.get('steps', 'n/a')}**, "
        f"train wall **{(env.get('train_wall_clock_hours') or 0):.2f} h**, "
        f"eval wall **{(env.get('eval_wall_clock_hours') or 0):.2f} h**, "
        f"total **{(hours or 0):.2f} device-hours**."
    )


def cell(r: dict[str, Any] | None) -> str:
    """``rate (numerator/denominator) [95% interval]``."""
    if not r or r["rate"] is None:
        return "n/a (0/0)"
    low, high = r["ci95"]
    return f"{r['rate']:.3f} ({r['num']:g}/{r['den']:g}) [{low:.3f}, {high:.3f}]"


def main_table(results: dict[str, Any]) -> str:
    k = results.get("config", {}).get("eval_k", 4)
    lines = [
        f"| split | checkpoint | pass@1 | pass@{k} | task completion | tool schema valid | mean turns | perception recall |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for label in CHECKPOINTS:
            m = results["metrics"].get(label, {}).get(split)
            if not m:
                continue
            r = m["rates"]
            lines.append(
                f"| {split} | {label} | {cell(r['pass@1'])} | {cell(r['pass@k'])} | "
                f"{cell(r['task_completion_rate'])} | {cell(r.get('tool_call_schema_validity'))} | "
                f"{fmt(m['mean_turns'], 2)} | {cell(r['perception_recall'])} |"
            )
    lines += [
        "",
        f"Each cell is the rate, the raw counts and a 95% bootstrap interval over tasks. pass@1 counts every "
        f"sample; pass@{k} counts an (item, seed) pair as solved when any of its {k} samples is correct. "
        "Perception recall is a mean of per-sample fractions, so its numerator is not a whole number.",
    ]
    return "\n".join(lines)


def greedy_table(results: dict[str, Any]) -> str:
    lines = ["| split | checkpoint | pass@1 | task completion |", "|---|---|---:|---:|"]
    for split in SPLITS:
        for label in CHECKPOINTS:
            m = results["metrics"].get(label, {}).get(split)
            if m:
                g = m["greedy"]
                lines.append(f"| {split} | {label} | {cell(g['pass@1'])} | {cell(g['task_completion_rate'])} |")
    return "\n".join(lines)


def delta_table(results: dict[str, Any]) -> str:
    metrics = ("pass@1", "task_completion_rate", "tool_call_schema_validity", "perception_recall")
    lines = [
        "Absolute differences with 95% paired bootstrap intervals over tasks. `vs BASE` is the full effect of "
        "post-training and `vs SFT` isolates GRPO. A relative change follows only when both counts are at least "
        f"{MIN_COUNT}.",
        "",
        "| split | checkpoint | reference | pass@1 | completion | schema valid | perception recall |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for label, ref in (("SFT", "BASE"), ("GRPO", "BASE"), ("GRPO", "SFT")):
            d = results.get("deltas", {}).get(split, {}).get(label, {}).get(f"vs_{ref}")
            if not d:
                continue
            cells = []
            for metric in metrics:
                pair = d["paired"].get(metric)
                if not pair:
                    cells.append("n/a")
                    continue
                low, high = pair["ci95"]
                text = f"{pair['difference']:+.3f} [{low:+.3f}, {high:+.3f}]"
                counts = [
                    results["metrics"][name][split]["rates"].get(metric, {}).get("num") or 0 for name in (label, ref)
                ]
                if min(counts) >= MIN_COUNT:
                    text += f" ({pct(d['relative'].get(metric))})"
                cells.append(text)
            lines.append(f"| {split} | {label} | {ref} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_family_table(results: dict[str, Any], split: str = "test") -> str:
    families = list(
        dict.fromkeys(
            fam
            for label in CHECKPOINTS
            for fam in results.get("per_family", {}).get(label, {}).get(split, {})
        )
    )
    lines = [
        "| family | checkpoint | pass@1 | task completion | tool schema valid | perception recall |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for fam in families:
        for label in CHECKPOINTS:
            row = results.get("per_family", {}).get(label, {}).get(split, {}).get(fam)
            if not row:
                continue
            r = row["rates"]
            lines.append(
                f"| {fam} | {label} | {cell(r['pass@1'])} | {cell(r['task_completion_rate'])} | "
                f"{cell(r.get('tool_call_schema_validity'))} | {cell(r['perception_recall'])} |"
            )
    return "\n".join(lines)


def failure_table(results: dict[str, Any], split: str = "test") -> str:
    mix = results.get("failure_mix", {}).get(split, {})
    lines = [
        "| checkpoint | " + " | ".join(b.lower() for b in BUCKETS) + " | success | dominant |",
        "|---|" + "---:|" * len(BUCKETS) + "---:|---|",
    ]
    for label in CHECKPOINTS:
        key = label.lower()
        if key not in mix:
            continue
        counts = mix[key]["counts"]
        lines.append(
            f"| {label} | " + " | ".join(str(counts.get(b, 0)) for b in BUCKETS)
            + f" | {mix[key]['success_count']} | {mix[key]['dominant_bucket']} |"
        )
    return "\n".join(lines)


def training_table(results: dict[str, Any]) -> str:
    sft = results.get("training", {}).get("sft", {})
    grpo = results.get("training", {}).get("grpo", {})
    lines = [
        "| stage | steps | wall clock | signal |",
        "|---|---:|---:|---|",
        f"| SFT (LoRA) | {sft.get('steps', 'n/a')} | {fmt(sft.get('wall_clock_sec', 0) / 60, 1)} min | "
        f"final val loss {fmt(sft.get('final_val_loss'), 4)} |",
        f"| GRPO | {grpo.get('steps', 'n/a')} | {fmt(grpo.get('wall_clock_sec', 0) / 60, 1)} min | "
        f"reward {fmt(grpo.get('reward_first_window'), 3)} -> {fmt(grpo.get('reward_last_window'), 3)}, "
        f"completion {fmt(grpo.get('completion_first_window'), 3)} -> {fmt(grpo.get('completion_last_window'), 3)}, "
        f"zero-advantage groups {grpo.get('skipped_groups', 'n/a')} of {grpo.get('groups', 'n/a')} |",
    ]
    if grpo:
        lines.append("")
        lines.append(
            f"GRPO throughput measured during this run: **{fmt(grpo.get('rollouts_per_min'), 1)} rollouts/min**, "
            f"mean step **{fmt(grpo.get('mean_step_seconds'), 1)} s**, peak memory "
            f"**{fmt(grpo.get('peak_memory_mb'), 0)} MB**, KL beta {grpo.get('kl_beta')}, clip eps {grpo.get('clip_eps')}."
        )
    return "\n".join(lines)


def findings(results: dict[str, Any]) -> str:
    names = {
        "pass@1": "pass@1",
        "pass@k": f"pass@{results['config']['eval_k']}",
        "task_completion_rate": "Task completion",
        "tool_call_schema_validity": "Tool-call schema validity",
        "perception_recall": "Perception recall",
        "format_rate": "Answer format",
    }
    lines = []
    for split in SPLITS:
        paired = results["deltas"].get(split, {}).get("GRPO", {}).get("vs_SFT", {}).get("paired", {})
        for metric, name in names.items():
            pair = paired.get(metric)
            if not pair:
                continue
            low, high = pair["ci95"]
            verdict = "rose" if low > 0 else "fell" if high < 0 else "did not change measurably"
            lines.append(
                f"- {split}: {name} {verdict} ({pair['difference']:+.3f}, 95% interval {low:+.3f} to {high:+.3f})."
            )
    return "\n".join(lines)


def limitations(results: dict[str, Any]) -> str:
    cfg = results["config"]
    return (
        f"- Tasks are synthetic: {cfg['eval_items']} items per split from four generated families.\n"
        f"- One training run (seed {cfg['seed']}). The intervals cover sampling and the choice of tasks, not "
        "training variance.\n"
        "- SFT targets come from one gold tool sequence per task.\n"
        "- Perception recall counts facts anywhere in the text, tool arguments or tool output, so a retrieval "
        "call can surface a fact the model did not read from the image."
    )


def figures_section(results: dict[str, Any]) -> str:
    fig_dir = Path("results/figures")
    names = [
        ("reward_curve.png", "GRPO reward curve"),
        ("completion_vs_step.png", "task completion vs GRPO step"),
        ("failure_mix.png", "failure mix across checkpoints"),
        ("per_family_pass1.png", "per-family pass@1"),
        ("reward_components.png", "reward component breakdown"),
        ("summary_metrics.png", "BASE vs SFT vs GRPO summary"),
    ]
    lines = []
    for name, title in names:
        if (fig_dir / name).exists():
            lines.append(f"![{title}](figures/{name})")
    return "\n\n".join(lines)


def build_markdown(results: dict[str, Any], readme_block: bool = False) -> str:
    parts: list[str] = []
    if not readme_block:
        parts += ["# VLM-GRPO results", ""]
        parts += ["All numbers below are generated by `scripts/make_results_table.py` from "
                  "`results/results.json`, which is written only by executed evaluation runs.", ""]
    parts += ["## Environment", "", environment_line(results), ""]
    parts += ["## Headline metrics", "", main_table(results), ""]
    parts += ["## Greedy decoding, one rollout per item", "", greedy_table(results), ""]
    parts += ["## Deltas vs BASE and vs SFT", "", delta_table(results), ""]
    parts += ["## Per-family breakdown (test)", "", per_family_table(results, "test"), ""]
    parts += ["## Failure attribution (test)", "", failure_table(results, "test"), ""]
    parts += ["## Failure attribution (test_hard)", "", failure_table(results, "test_hard"), ""]
    parts += ["## Training and cost", "", training_table(results), ""]
    parts += ["## GRPO against SFT", "", findings(results), ""]
    parts += ["## Limitations", "", limitations(results), ""]
    figs = figures_section(results)
    if figs:
        parts += ["## Figures", "", figs, ""]
    if not readme_block:
        parts += [
            "## Reproducibility",
            "",
            "```bash",
            "pip install -r requirements.txt",
            "make data          # deterministic suite + PNGs",
            "make eval-base     # BASE zero-shot",
            "make sft           # LoRA SFT cold start",
            "make grpo          # GRPO/RLVR",
            "make eval-all      # {BASE,SFT,GRPO} x {test,test_hard} -> results/results.json",
            "make report        # regenerate this file",
            "```",
            "",
            f"Commit: `{results['environment'].get('commit_sha')}`.",
            "",
        ]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate results tables from results.json")
    parser.add_argument("--config", default="configs/tiny.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    results_path = Path(cfg.results_dir) / "results.json"
    if not results_path.exists():
        raise SystemExit(f"{results_path} missing; run `make eval-all` first")
    results = read_json(results_path)
    results_md = Path(cfg.results_dir) / "RESULTS.md"
    results_md.write_text(build_markdown(results), encoding="utf-8")
    print(f"[report] wrote {results_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
