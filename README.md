# VlmGrpoAgent

Post-training a small vision-language model to use tools. The model looks at a chart, a document table, an app screenshot or a
3-frame strip, calls a tool (sandboxed Python, retrieval or UI actions) and answers. Code checks every answer, so there is no
learned reward model. I compare the base model, a supervised fine-tune (SFT) and GRPO reinforcement learning on top of it.

Hardware: Qwen2-VL-2B with LoRA on one rented RTX 4090 (24 GB), with vLLM generating the rollouts.

## Results

40 tasks per test set, 4 samples per task for each of 3 seeds, so 480 answers per cell. Intervals are 95% bootstrap intervals
over tasks. A task counts as completed when the answer is right and the required tools were used.

| Test set | Model | Correct answers | Tasks completed | Valid tool calls |
| --- | --- | --- | --- | --- |
| Standard | Base | 12/480 = 0.025 [0.010, 0.042] | 0/480 | 3/8 |
| Standard | SFT | 356/480 = 0.742 [0.615, 0.856] | 356/480 | 720/720 |
| Standard | GRPO | 356/480 = 0.742 [0.615, 0.856] | 356/480 | 720/720 |
| Hard | Base | 3/480 = 0.006 [0.000, 0.015] | 0/480 | 3/7 |
| Hard | SFT | 7/480 = 0.015 [0.004, 0.029] | 0/480 | 689/718 |
| Hard | GRPO | 8/480 = 0.017 [0.004, 0.033] | 0/480 | 681/718 |

**SFT did all the work.** It took the model from never finishing a task to finishing 74% of the standard ones: 100% of charts
and tables, 88% of screenshots and 8% of the 3-frame strips.

**GRPO changed nothing I can measure**: +0.000 [-0.027, +0.029] on the standard set against SFT, after 200 steps. Average reward
went from 1.41 to 1.36. In 658 of its 800 groups all 8 attempts got the same reward, which leaves nothing to compare. SFT had
made the model almost deterministic: in 27 of the 40 standard tasks, all 12 sampled answers were word for word the same.

**The skill does not carry over to new questions.** The hard set changes the formula as well as the look. The model still runs the
one it was trained on: asked for `balance - pending - 25.00`, it leaves out the 25.

### Rollout speed

SFT model, up to 5 turns and 256 new tokens per turn, without engine start-up:

| Batch size | Hugging Face, rollouts/min | vLLM, rollouts/min | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 9.5 | 63.7 | 6.7x |
| 8 | 34.3 | 196.9 | 5.7x |
| 32 | 58.4 | 495.7 | 8.5x |

SFT took 16 minutes and GRPO 31. All tables, including results per task family and failure types, are in
[`results/RESULTS.md`](results/RESULTS.md), and sample runs in [`results/examples/`](results/examples/).

## Validated and not validated

Validated: training and evaluation on the GPU, and that vLLM really uses the trained adapter (`scripts/check_gpu_backends.py`,
result in `results/backend_check.json`).

Not validated: training on more than one GPU, more than one training seed, the 3B model, and real images. All tasks are generated.

## How it works

1. `vlmgrpo/tasks` draws the images and questions from a seed. The numbers needed are only in the image.
2. `vlmgrpo/agent.py` runs the conversation: think, call a tool, read the result, answer.
3. `vlmgrpo/tools.py` runs the tools. Python runs in a subprocess with an import allowlist, no network and a 2-second limit.
4. `vlmgrpo/rewards.py` adds up a correct answer (1.0), the right tools in order (0.3), valid calls (0.2) and format (0.1), minus
   a small length penalty.
5. `vlmgrpo/train_sft.py` trains on worked examples. `vlmgrpo/train_grpo.py` then samples 8 attempts per task and moves toward the
   ones that beat their group's average, with a KL penalty for drifting from SFT.
6. `vlmgrpo/analysis` evaluates the three models and sorts each failure into one type.

## How to run

```bash
pip install -r requirements.txt       # add vllm for the CUDA rollouts
make smoke && make test               # stub model, no downloads

make data  CONFIG=configs/small.yaml
make sft   CONFIG=configs/small.yaml
make grpo  CONFIG=configs/small.yaml
make eval-all CONFIG=configs/small.yaml
make report CONFIG=configs/small.yaml
python scripts/benchmark_rollouts.py --config configs/small.yaml --checkpoint sft --backends hf,vllm
```

| Tier | Model | Needs |
| --- | --- | --- |
| `stub` | random 1.8M-parameter model | nothing, used in CI |
| `tiny` | SmolVLM-256M-Instruct | CPU, Apple or NVIDIA GPU |
| `small` | Qwen2-VL-2B-Instruct | 24 GB NVIDIA GPU to train |
| `base` | Qwen2.5-VL-3B-Instruct | untested |

`vlmgrpo.train_grpo` uses one GPU. The TRL version (`vlmgrpo.train_grpo_trl`, with the configs in `configs/accel/`) is the only
multi-GPU route, and it has never run on more than one; see [`docs/scaling.md`](docs/scaling.md).

## Limitations

- 40 generated tasks per test set, from the same four templates the model trained on.
- One training run per method, so the intervals say nothing about luck in training.
- During this run the validation check used only the first 16 items, which are easy chart and table tasks, so it read 100%
  throughout. It now samples every family; the final evaluation always did.
- The perception score counts a fact as seen wherever it shows up, including in a tool's output.

## What I learned

- **Reinforcement learning needs disagreement.** GRPO compares attempts at the same task. My SFT model gave nearly the same answer
  every time, so most groups had no winner to learn from. Next time I would stop SFT earlier or pick tasks it solves about half
  the time.
- **A high score can be memorization.** 74% looked like the model had learned to read images and reason. The hard set showed it had
  learned four fixed programs and fills in the numbers.
- **A short trial does not test a long run.** My 3-step trial passed. The real run then failed on longer examples, and again at step
  169 when old adapter copies filled the disk.
- **Two copies of a model are often one too many.** GRPO needs the starting model as a reference. Keeping it as a second LoRA adapter
  instead of a second full model is part of what made this fit on 24 GB.

## License

MIT, see [`LICENSE`](LICENSE).
