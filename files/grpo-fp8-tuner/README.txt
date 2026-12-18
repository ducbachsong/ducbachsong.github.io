Data for "Learning to write matrix-product kernel settings with masked pretraining and GRPO" (research report,
December 2026).

Five kernels, each trained on its own, on an H100 PCIe (114 SMs, SM clock free, FP8 peak 1,639 TFLOP/s at 1,755 MHz):
attention_output on 2026-12-17, the other four on 2026-12-18 on a second machine of the same kind.

pretraining_steps.csv  stage 1, one line a step: the cross entropy over the hidden knobs, the gradient's norm, the
                       learning rate, and the model's own step time (forward, backward and AdamW, without the timing)
grpo_steps.csv         stage 2, one line a step: GRPO's loss, the mean share of the FP8 peak of the step's 256 sampled
                       settings (a failed setting counted as 0), the gradient's norm, the learning rate, the model's
                       step time
validations.csv        every validation: the mean share of the FP8 peak of the model's own settings, the likeliest value
                       of each knob, at 10 shapes never trained on, each timed with 3 warmup and 10 timed runs
comparisons.txt        the model's setting against the hand-tuned one, each at the hand-tuned setting's own shape:
                       5 rounds, the two taking turns, 3 warmup and 10 timed runs a round; the median of the rounds'
                       means, and the fastest and slowest round

A run was stopped when a validation came out no higher than the best one before it: qkv at step 240, mlp_up at 232,
mlp_down at 234, qkv_input_grad at 225. attention_output ran its full 311 steps. Steps 1 to 11 (1 to 23 for
qkv_input_grad, whose data set held 6,000 settings, not 3,000) are stage 1; the rest are stage 2.
