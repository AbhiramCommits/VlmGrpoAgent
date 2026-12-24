# Rollout throughput and training cost

Hardware: **NVIDIA GeForce RTX 4090**, model tier **small** (2,245,915,136 parameters), dtype **bfloat16**.

## Rollout throughput

SFT checkpoint on the test split, up to 5 turns and 256 new tokens per turn, T=0.9. One warm-up batch before each row; engine start-up is not included.

| backend | batch size | rollouts | turns | wall (s) | rollouts/min | output tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| hf | 1 | 8 | 16 | 50.58 | 9.49 | 16.9 |
| hf | 8 | 32 | 84 | 56.03 | 34.27 | 81.3 |
| hf | 32 | 32 | 84 | 32.91 | 58.35 | 138.5 |
| vllm | 1 | 8 | 16 | 7.53 | 63.73 | 113.8 |
| vllm | 8 | 32 | 84 | 9.75 | 196.87 | 467.2 |
| vllm | 32 | 32 | 84 | 3.87 | 495.73 | 1176.3 |

## GRPO run

| metric | value |
|---|---:|
| steps | 200 |
| prompts per step x group size | 4 x 8 |
| rollout backend | vllm |
| rollouts | 6400 |
| rollouts/min | 207.02 |
| mean step seconds | 8.03 |
| peak memory (MB) | 6260.7 |
| wall clock (min) | 30.9 |
| zero-advantage groups | 658 of 800 |

## SFT run

187 optimizer steps over 2000 examples (batch 2 x grad-accum 16), 16.1 min wall clock, final val loss 0.0001.

## Multi-GPU: untested

`vlmgrpo.train_grpo`, the loop behind every result here, uses one device. The only multi-GPU route is TRL's single-turn trainer, and it has never been run on more than one GPU:

```bash
accelerate launch --config_file configs/accel/accelerate_ds.yaml --num_processes 2 \
  -m vlmgrpo.train_grpo_trl --config configs/small.yaml
```
