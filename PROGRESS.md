# Progress

| Phase | Status |
| --- | --- |
| Fix CI | Done |
| Real GRPO run on the GPU | Done. 187 SFT and 200 GRPO steps on Qwen2-VL-2B; GRPO's reward did not rise |
| Full evaluation with error bars | Done. 40 + 40 tasks, 4 samples, 3 seeds |
| Fix the inflated deltas | Done. Raw counts and intervals, no percentages on small counts |
| Test the vLLM backend for real | Done, `docs/scaling.md` |
| Reconcile the multi-GPU docs | Done. Labelled untested |
| Restructure the README | Done |

Bugs fixed on the way: GRPO loaded the base model twice, ran out of memory on long examples, kept every rollout adapter on disk,
saved nothing until the end, and validated on the easiest tasks only.
