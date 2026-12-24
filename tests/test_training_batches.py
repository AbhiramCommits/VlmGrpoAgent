"""Batches must hold exactly what the rollout saw."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from vlmgrpo import train_grpo
from vlmgrpo.agent import run_episodes
from vlmgrpo.collate import _fit_prefix, collate_turns
from vlmgrpo.config import load_config
from vlmgrpo.registry import build_stub_vlm
from vlmgrpo.tasks.generate import generate_all


class PackedProcessor:
    """Returns images the way Qwen2-VL does: all patches in one tensor plus a grid."""

    image_token_id = 3

    def __init__(self):
        self.tokenizer = build_stub_vlm()[1].tokenizer

    def __call__(self, text, images, **kwargs):
        n = 4 if images[0].width == 32 else 8
        ids = [3] * (n // 4) + self.tokenizer.encode(text[0])
        return {
            "input_ids": torch.tensor([ids]),
            "pixel_values": torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 6),
            "image_grid_thw": torch.tensor([[1, 2, n // 2]]),
        }


def _record(path: Path, target: str) -> dict:
    return {"prompt_text": "look", "target_text": target, "image_path": str(path)}


def test_packed_images_keep_every_patch(tmp_path):
    Image.new("RGB", (32, 32)).save(tmp_path / "small.png")
    Image.new("RGB", (64, 32)).save(tmp_path / "wide.png")
    records = [_record(tmp_path / "small.png", "a"), _record(tmp_path / "wide.png", "bcd")]
    batch = collate_turns(PackedProcessor(), "cpu", 64, records)
    assert batch["pixel_values"].shape == (12, 6)
    assert batch["image_grid_thw"].tolist() == [[1, 2, 2], [1, 2, 4]]
    assert (batch["labels"] != -100).sum(1).tolist() == [2, 4]  # target plus end token


def test_cut_off_turn_gets_no_end_token(tmp_path):
    Image.new("RGB", (32, 32)).save(tmp_path / "small.png")
    records = [_record(tmp_path / "small.png", "abcd"), _record(tmp_path / "small.png", "ab")]
    batch = collate_turns(PackedProcessor(), "cpu", 64, records, max_new_tokens=4)
    assert (batch["labels"] != -100).sum(1).tolist() == [4, 3]


def test_long_prompt_keeps_image_tokens():
    prefix = [9, 3, 3, 10, 11, 12, 13]
    assert _fit_prefix(prefix, 5, 3) == [9, 3, 3, 12, 13]
    with pytest.raises(ValueError, match="raise max_length"):
        _fit_prefix(prefix, 3, 3)


@pytest.fixture()
def cfg(tmp_path):
    cfg = load_config("configs/ci.yaml")
    cfg.data_dir = str(tmp_path / "data")
    cfg.runs_dir = str(tmp_path / "runs")
    generate_all(
        seed=3,
        counts={"train": 8, "val": 4},
        n_per_family=2,
        image_dir=tmp_path / "data" / "images",
        data_dir=cfg.data_dir,
    )
    return cfg


def _items(cfg, n):
    rows = [json.loads(line) for line in (Path(cfg.data_dir) / "train.jsonl").read_text().splitlines()]
    return [train_grpo.TaskItem.from_dict(r) for r in rows[:n]]


class RecordingGenerator:
    """Plays back fixed replies and keeps the prompts it was given."""

    name = "hf"

    def __init__(self, replies):
        self.replies = replies
        self.prompts = []

    def generate(self, prompts, images, **kwargs):
        self.prompts.append(prompts)
        return [self.replies[len(self.prompts) - 1]] * len(prompts)


def test_training_prompts_match_rollout_prompts(cfg):
    model, processor = build_stub_vlm()
    generator = RecordingGenerator(
        ["no tags at all", '<tool>{"name": "retrieve", "args": {"query": "total"}}</tool>', "<answer>1</answer>"]
    )
    items = _items(cfg, 1)
    trajs = run_episodes(model, processor, items, replace(cfg, rollout=replace(cfg.rollout, max_turns=3)), generator)
    examples = train_grpo.build_turn_examples(trajs, items, torch.tensor([1.0]), processor, cfg)
    assert [e["prompt_text"] for e in examples] == [p[0] for p in generator.prompts]


def test_step_uses_every_prompt_with_its_own_group(cfg, monkeypatch):
    from vlmgrpo.data.build_sft import build_sft_split
    from vlmgrpo.train_sft import train as train_sft

    _, processor = build_stub_vlm()
    for split in ("train", "val"):
        build_sft_split(Path(cfg.data_dir), split, processor, cfg.sft.max_length, 1)
    train_sft(cfg, max_steps=1)

    synced = []
    real = train_grpo.make_generator

    def make(*args):
        generator = real(*args)
        generator.sync = lambda model: synced.append(True)
        return generator

    monkeypatch.setattr(train_grpo, "make_generator", make)
    seen = []

    def advantages(rewards, **kwargs):
        seen.append(len(rewards))
        skipped = len(seen) % 2 == 0
        adv = torch.zeros(len(rewards)) if skipped else torch.tensor([1.0, -1.0])
        return adv, {"mean": 0.0, "std": 0.0 if skipped else 1.0, "min": 0.0, "max": 0.0, "skipped": skipped}

    monkeypatch.setattr(train_grpo, "compute_advantages", advantages)
    cfg.grpo = replace(
        cfg.grpo, group_size=2, prompts_per_step=4, max_turns=1, max_new_tokens=4, val_items=0, skip_zero_variance=True
    )
    summary = train_grpo.train(cfg, max_steps=2)
    assert seen == [2] * 8  # four groups of two in each of two steps
    assert summary["rollouts"] == 16 and summary["groups"] == 8 and summary["skipped_groups"] == 4
    assert len(synced) == 2
    metrics = (Path(cfg.runs_dir) / cfg.run_id / "metrics.jsonl").read_text().splitlines()
    rows = [r for r in map(json.loads, metrics) if r["phase"] == "grpo" and "groups" in r and "task_ids" in r]
    assert all(len(set(r["task_ids"])) == 4 and r["zero_advantage_fraction"] == 0.5 for r in rows)
    assert all(r["examples"] == 4 for r in rows)  # only the two groups with a signal are trained on


def test_frozen_adapter_keeps_the_starting_policy(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model

    from vlmgrpo.utils import save_policy

    config = LoraConfig(r=2, target_modules=["q_proj"], init_lora_weights="gaussian")
    get_peft_model(build_stub_vlm()[0], config).save_pretrained(tmp_path / "sft")
    model = PeftModel.from_pretrained(build_stub_vlm()[0], tmp_path / "sft", is_trainable=True).eval()
    ids = torch.randint(5, 100, (1, 6))
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    policy = [p for p in model.parameters() if p.requires_grad]
    reference = train_grpo.FrozenAdapter(model, tmp_path / "sft")

    def logits(m):
        with torch.no_grad():
            return m(**inputs)["logits"]

    start = logits(model)
    assert torch.equal(logits(reference), start)
    with torch.no_grad():
        for p in policy:
            p.add_(0.5)
    assert not torch.allclose(logits(model), start)
    assert torch.equal(logits(reference), start)
    # using the reference leaves exactly the policy trainable
    assert [id(p) for p in model.parameters() if p.requires_grad] == [id(p) for p in policy]

    save_policy(model, tmp_path / "out")
    assert not (tmp_path / "out" / "reference").exists()
    again = PeftModel.from_pretrained(build_stub_vlm()[0], tmp_path / "out").eval()
    assert torch.allclose(logits(again), logits(model))


def test_sync_keeps_only_the_current_adapter(tmp_path, monkeypatch):
    import sys
    import tempfile
    from types import SimpleNamespace

    from peft import LoraConfig, get_peft_model

    from vlmgrpo.agent import VLLMGenerator

    request = SimpleNamespace(LoRARequest=lambda name, number, path: SimpleNamespace(number=number, path=path))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.lora", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.lora.request", request)
    generator = VLLMGenerator.__new__(VLLMGenerator)
    generator.version, generator.lora = 0, None
    generator.directory = tempfile.TemporaryDirectory(dir=tmp_path)
    model = get_peft_model(build_stub_vlm()[0], LoraConfig(r=2, target_modules=["q_proj"]))
    for _ in range(3):
        generator.sync(model)
    assert [p.name for p in Path(generator.directory.name).iterdir()] == ["3"]
    assert generator.lora.number == 3
    assert (Path(generator.lora.path) / "adapter_config.json").exists()


def test_validation_sample_covers_every_family():
    families = [name for name in "abcd" for _ in range(10)]
    assert {f: train_grpo.spread(families, 16).count(f) for f in "abcd"} == {"a": 4, "b": 4, "c": 4, "d": 4}
    assert train_grpo.spread(families, 0) == []
    assert train_grpo.spread(families[:3], 16) == families[:3]
