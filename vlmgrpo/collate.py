"""Turn (prompt, target, image) records into training batches.

SFT and GRPO share this so both see the tokens the rollout saw.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from PIL import Image

from .utils import encode_text


@lru_cache(maxsize=4096)
def open_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def _fit_prefix(prefix: list[int], room: int, image_token_id: int | None) -> list[int]:
    """Shorten a prompt to ``room`` tokens without touching its image tokens.

    Everything up to the last image token stays, and the oldest text after it goes.
    """
    if len(prefix) <= room:
        return prefix
    head = max((i + 1 for i, tok in enumerate(prefix) if tok == image_token_id), default=0)
    if room <= head:
        raise ValueError(f"max_length leaves {room} prompt tokens but the image needs {head}; raise max_length")
    return prefix[:head] + prefix[len(prefix) - (room - head) :]


def collate_turns(
    processor: Any,
    device: str,
    max_length: int,
    records: list[dict[str, Any]],
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Right-padded batch with labels on the target tokens only.

    Pass ``max_new_tokens`` for sampled targets: a turn that was cut off at the limit
    never emitted an end-of-turn token, so none is added.
    """
    tokenizer = processor.tokenizer
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    image_token_id = getattr(processor, "image_token_id", getattr(tokenizer, "image_token_id", None))
    sequences: list[tuple[list[int], list[int]]] = []
    vision: dict[str, list[torch.Tensor]] = {}
    packed = False
    for rec in records:
        enc = processor(
            text=[rec["prompt_text"]], images=[open_image(rec["image_path"])], return_tensors="pt", padding=False
        )
        target = encode_text(tokenizer, rec["target_text"])
        if eos_id is not None and (max_new_tokens is None or len(target) < max_new_tokens):
            target = target + [eos_id]
        prefix = _fit_prefix(enc["input_ids"][0].tolist(), max_length - len(target), image_token_id)
        sequences.append((prefix, target))
        # Qwen packs the patches of every image into one tensor and describes them in
        # image_grid_thw. The other processors return one row per prompt.
        packed = "image_grid_thw" in enc
        for key in ("pixel_values", "pixel_attention_mask", "image_grid_thw"):
            if enc.get(key) is not None:
                vision.setdefault(key, []).append(enc[key])

    width = max(len(p) + len(t) for p, t in sequences)
    ids, labels, mask = [], [], []
    for prefix, target in sequences:
        pad = width - len(prefix) - len(target)
        ids.append(prefix + target + [pad_id] * pad)
        labels.append([-100] * len(prefix) + target + [-100] * pad)
        mask.append([1] * (len(prefix) + len(target)) + [0] * pad)
    batch: dict[str, Any] = {
        "input_ids": torch.tensor(ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }
    for key, rows in vision.items():
        batch[key] = (torch.cat(rows) if packed else torch.stack([r[0] for r in rows])).to(device)
    return batch
