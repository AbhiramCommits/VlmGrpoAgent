#!/usr/bin/env python
"""Check on a GPU that both rollout backends run the policy that is being trained.

1. A training batch built by ``collate_turns`` gives the same next-token log-probs as
   the processor's own batch.
2. vLLM with the adapter follows the adapter, not the base model: the log-probs of its
   greedy replies under the Hugging Face model have to be higher with the adapter on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlmgrpo.agent import VLLMGenerator  # noqa: E402
from vlmgrpo.collate import collate_turns, open_image  # noqa: E402
from vlmgrpo.config import load_config  # noqa: E402
from vlmgrpo.evaluate import load_split  # noqa: E402
from vlmgrpo.grpo import token_logprobs  # noqa: E402
from vlmgrpo.prompts import build_messages, format_prompt  # noqa: E402
from vlmgrpo.registry import load_vlm  # noqa: E402
from vlmgrpo.utils import resolve_checkpoint, write_json  # noqa: E402


@torch.no_grad()
def mean_logprob(model, processor, cfg, records) -> float:
    total, count = 0.0, 0
    for start in range(0, len(records), 4):
        batch = collate_turns(processor, "cuda", cfg.grpo.max_length, records[start : start + 4], 256)
        batch["advantages"] = torch.zeros(batch["input_ids"].shape[0], device="cuda")
        logp = token_logprobs(model, batch)["logp"]
        total, count = total + float(logp.sum()), count + logp.numel()
    return total / count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--checkpoint", default="sft")
    parser.add_argument("--items", type=int, default=16)
    args = parser.parse_args()
    cfg = load_config(args.config)
    adapter = resolve_checkpoint(cfg.runs_dir, args.checkpoint)
    model, processor = load_vlm(cfg.model_tier, "cuda", cfg.dtype, adapter_path=adapter)
    items = load_split(cfg, "val", args.items)
    prompts = [format_prompt(processor, build_messages(i.question)) for i in items]
    paths = [i.image_paths[0] for i in items]
    images = [open_image(p) for p in paths]

    # 1. Same tokens and patches as the processor's own batch, right padded.
    processor.tokenizer.padding_side = "right"
    replies = ["<think>x</think>"] * 4
    own = processor(
        text=[p + r + processor.tokenizer.eos_token for p, r in zip(prompts, replies)],
        images=images[:4], return_tensors="pt", padding=True,
    ).to("cuda")
    records = [
        {"prompt_text": p, "target_text": r, "image_path": f} for p, r, f in zip(prompts, replies, paths)
    ]
    ours = collate_turns(processor, "cuda", cfg.grpo.max_length, records)
    same_inputs = all(torch.equal(own[k], ours[k]) for k in ("input_ids", "pixel_values", "image_grid_thw"))
    with torch.no_grad():
        gap = float((model(**own).logits - model(**{k: v for k, v in ours.items() if k != "labels"}).logits).abs().max())
    processor.tokenizer.padding_side = "left"

    # 2. Greedy replies from vLLM with and without the adapter.
    generator = VLLMGenerator(cfg.model_tier, cfg)
    base = generator.generate(prompts, images, 64, 0.0, 1.0, False)
    generator.sync(model)
    tuned = generator.generate(prompts, images, 64, 0.0, 1.0, False)

    def score(texts: list[str]) -> dict[str, float]:
        recs = [{"prompt_text": p, "target_text": t, "image_path": f} for p, t, f in zip(prompts, texts, paths)]
        with_adapter = mean_logprob(model, processor, cfg, recs)
        with model.disable_adapter():
            without = mean_logprob(model, processor, cfg, recs)
        return {"adapter_on": round(with_adapter, 4), "adapter_off": round(without, 4)}

    result = {
        "collate_matches_processor": same_inputs,
        "max_logit_gap": gap,
        "replies_changed_by_adapter": sum(a != b for a, b in zip(base, tuned)),
        "items": len(items),
        "mean_logprob_of_vllm_base_replies": score(base),
        "mean_logprob_of_vllm_adapter_replies": score(tuned),
    }
    b, t = result["mean_logprob_of_vllm_base_replies"], result["mean_logprob_of_vllm_adapter_replies"]
    result["passed"] = bool(
        same_inputs and gap < 1e-3 and b["adapter_off"] > b["adapter_on"] and t["adapter_on"] > t["adapter_off"]
    )
    write_json(Path(cfg.results_dir) / "backend_check.json", result)
    print(json.dumps(result, indent=2))
    print("base:   ", base[0][:200])
    print("adapter:", tuned[0][:200])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
