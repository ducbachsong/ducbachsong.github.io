---
title: "A small transformer that tunes FP8 matrix products on H100: 5% of the settings timed, learning carried across kernels, and a noise floor one timing cannot see"
collection: publications
date: 2026-12-05
version: 1
permalink: /research/learned-fp8-tuner/
excerpt: "Hand-written FP8 matrix-product kernels for Hopper expose 1,464 to 2,136 launch and compile settings each. A three-layer transformer, trained in FP8 on the timings as they arrive, reads each setting as a set of tokens and picks the next ones to time. Over the 8 products of a GPT-style layer's forward and input-gradient passes on an H100 PCIe, it timed 624 of 12,384 settings (5.0%). It never sees the hand-tuned setting at the tuned shape, yet ranks it 2nd to 7th of all settings by the end of each search; the first kernel starts it at 77th, and five of the seven kernels searched later start it at 2nd to 4th. The search's five candidate gains (1.3-3.2%) are no larger than the run-to-run spread of the hand-tuned setting's own time (0.3-4.7%) with the SM clock held still, so a single timing per setting cannot decide them."
read_time: true
tags:
  - cuda
  - gpu
  - hopper
  - h100
  - fp8
  - autotuning
  - performance
---

**Abstract.** A fast matrix-product kernel on Hopper is a template with a dozen knobs: the tile, the pipeline depth, the
cluster, the producer's registers, the accumulation's promotion, the grid and its order. Timing every combination is
slow, so learned cost models time only the settings a model ranks highest [Chen et al., 2018; Zheng et al., 2020]. We
build one for the hand-written FP8 (E4M3) products of a GPT-style layer: a three-layer transformer that reads a setting
as a set of 33 tokens, one for the kernel, one for each knob and one for each of 16 hardware and roofline numbers, and is
trained in FP8 itself, on the timings as they arrive, with a listwise ranking loss against a fixed target, the GPU's FP8
peak. On an H100 PCIe with the SM clock locked, it searched the 8 forward and input-gradient products of one shape, one
after another with one model, and timed **624 of 12,384 settings (5.0%)** in about five and a half minutes. The setting
found earlier by hand tuning is held out of the training at that shape; the model ranks it 2nd to 7th of all settings
at the end of each search. The first kernel searched starts it at 77th (85th to 152nd in three other runs); five of the
seven kernels searched after it start it at 2nd to 4th, the other two at 37th and, with a knob the model had not met,
290th of 2,136. The model's predicted share of the peak for that setting moves from 10% off its timed share after the
first round to 4% off after the last. The search reports five settings 1.3–3.2% faster than the hand-tuned ones, each
differing from it in one or two knobs, but the hand-tuned settings' own times move by 0.3–4.7% between runs at the same
held clock, and two of the five gains fall under 1% against another run's time. One timing per setting is enough to
rank; it is not enough to decide a 1–3% winner. We propose a final step that times the winner against the default by
their ratio, in five fresh processes.

* TOC
{:toc}

## 1. Introduction

The fastest kernels for a matrix product are found, not derived. A Hopper FP8 kernel built on warpgroup MMA and the
Tensor Memory Accelerator has tens of compile-time and launch-time parameters, and the best combination depends on the
product's shape, on the fused work around it, and on the GPU [NVIDIA, 2022; Thakkar et al., 2023]. Library heuristics
pick a good setting without timing anything; autotuners time many settings and keep the fastest. For a hand-written
kernel with a few thousand settings per shape and a few dozen shapes in a model, timing every setting at every shape is
already hours of GPU time, and each new GPU or kernel change repeats it.

Learned cost models cut that cost by timing only what a model predicts to be fast. AutoTVM ranked tensor-program
schedules with gradient-boosted trees retrained on each batch of timings [Chen et al., 2018]; Ansor kept the idea and
widened the search space [Zheng et al., 2020]; TenSet released a large dataset of timed programs and showed that a model
pretrained on it transfers [Zheng et al., 2021]; TLP read a program's schedule primitives as a sentence for a transformer
[Zhai et al., 2023]; and ATFormer used attention over a program's features, pretrained on one GPU and adapted to others
with few new timings [Bai et al., 2023]. A learned model for TPU kernels trained the tile-size choice with a ranking loss,
since what matters for picking is the order, not the time [Kaufman et al., 2021].

Those works tune programs a compiler generates, with large offline datasets behind them. This report asks whether the
same machinery pays for a small set of hand-written kernels, with no offline data at all: the space is smaller (1,464 to
2,136 settings per product here), each kernel is a different template, and the hand-tuned default is already good, so
the model must find the top of a space it has never seen from a few dozen timings, and the search must tell a real gain
of 1–3% from noise. Towards that, we make the following contributions:

- A cost model for the settings of 15 hand-written FP8 product kernels, with one dictionary for all their knobs: a
  setting is a set of tokens with no order and no padding, a knob a kernel lacks is masked, and the kernel is a token of
  its own, so one model serves every kernel. It is trained online, in FP8, on the GPU it tunes (Section 4).
- A search that times 5.0% of the 12,384 settings of 8 products on an H100 PCIe, one product after another, with the
  model carried from each to the next (Section 5.2).
- Evidence that the model learns to rank and to predict: the hand-tuned setting, never trained on at the tuned shape,
  ends ranked 2nd to 7th of all settings in every product, most products searched later start it near the top, and the
  predicted share of the peak converges on the timed one (Sections 5.3 and 5.4, Figures 1, 3 and 4).
- A measurement of the noise floor with the SM clock locked: the hand-tuned settings' times move by up to 4.7% between
  runs, as much as the gains the search reports, and an earlier exhaustive search without a held clock reported a 1.23×
  winner that re-timing showed to be 2.5% slower (Section 5.7, Figure 6). From these, a final test by ratio in fresh
  processes (Section 6).

![The hand-tuned setting's rank, kernel by kernel](/images/learned-fp8-tuner/fig1-rank.svg)

*Figure 1: The model's rank of the hand-tuned setting among all of a kernel's settings (1 is its first pick), after the
first round of training and after the last, for the 8 kernels in the order they were searched. The setting is never in
the training data at this shape. **Takeaway:** the first kernel starts it at 77th and ends at 3rd; every later kernel
starts it in the top 4, except mlp_up, whose ping-pong knob no earlier kernel has, and mlp_down_input_grad; all end
between 2nd and 7th. H100 PCIe, SM clock locked at 900 MHz.*

## 2. Background and related work

### 2.1 The kernels

Each product computes $$C = A B^{\top}$$ with both operands rounded to E4M3, one scale per row
[Micikevicius et al., 2022], and float accumulation, with its fused work: the bias in the forward products, GELU after
mlp_up, GELU's backward after mlp_down's input gradient. A block has one producer warpgroup, which issues TMA copies of
each step's tiles into a ring of shared-memory stages, and one or two consumer warpgroups, which multiply them with
`wgmma` [NVIDIA, 2024]; the producer gives registers back with `setmaxnreg`, as in FlashAttention-3 [Shah et al., 2024].
A step of the sum loads 128 values of $$K$$, one 128-byte row of E4M3 per operand row.

The tunable knobs are listed in Appendix A. They fall into two kinds. **Compiled** knobs change the kernel's code and
need a separate build: the consumer warpgroups (row groups), the tile's columns, the stages, the cluster, the producer's
registers, the `wgmma` groups left in flight, ping-pong and promotion. **Launched** knobs only change how the same code
is launched: the number of blocks and the order in which they walk the output's tiles. Two knobs deserve a word.
*Ping-pong* (mlp_up only) lets two consumer warpgroups take turns on different tiles, so one's epilogue overlaps the
other's products, after CUTLASS's ping-pong schedule [Thakkar et al., 2023]. *Promotion* sets how often the tensor
cores' partial sums are added into a float accumulator in registers: DeepSeek-V3 reports that Hopper's FP8 accumulation
keeps about 14 bits and promotes every 128 values of the sum [DeepSeek-AI, 2024]; 0 here means never (fast
accumulation).

### 2.2 Learned cost models

AutoTVM's model is retrained on every batch of timings and scores candidate schedules for an exploration step, with a
rank loss among its options [Chen et al., 2018]. Ansor samples whole programs from a hierarchical space and ranks them
with a gradient-boosted model on per-statement features [Zheng et al., 2020]. TenSet collects 52 million timed programs
on six platforms and shows that pretraining on them cuts the timings a new search needs [Zheng et al., 2021]. TLP treats
the schedule primitives as tokens of a sentence and scores them with self-attention, finds a LambdaRank loss slightly
better than squared error, and adapts across hardware by multi-task learning [Zhai et al., 2023]. ATFormer extracts
coarse and fine-grained features with two attention blocks and a light MLP head, trains with the listwise loss of Cao et
al. [2007], and pretrains on a Tesla T4 before adapting to other GPUs [Bai et al., 2023]. Kaufman et al. [2021] predict
TPU kernel times with a graph network and train the tile-size task with a pairwise ranking loss, which they find 10.9%
more accurate than squared error. BaCO searches compiler spaces with Bayesian optimization instead of a trained ranker
[Hellsten et al., 2023]. Table 1 sets these side by side.

| work | what is tuned | model | a setting as | loss | carried across | data |
|---|---|---|---|---|---|---|
| AutoTVM | TVM schedule templates | gradient-boosted trees, TreeGRU | loop-program features | pairwise rank or regression | workloads | online |
| Ansor | generated programs | gradient-boosted trees | per-statement features | weighted squared error | | online |
| TenSet | Ansor's programs | gradient-boosted trees, MLP | Ansor's features | squared error | programs, then hardware | 52 M offline |
| TLP | Ansor's programs | self-attention or LSTM | schedule-primitive sequence | LambdaRank or squared error | hardware (multi-task) | TenSet offline |
| ATFormer | Ansor's programs | 2 attention blocks, MLP head | 164 + 10 features | listwise rank, squared error | GPUs (pretrain, adapt) | TenSet offline |
| Kaufman et al. | XLA kernels on TPU | GraphSAGE + transformer | kernel graph | pairwise rank (tiles) | programs | 25 M offline (tiles) |
| BaCO | compiler schedules | Bayesian optimization | parameter vector | (a surrogate) | | online |
| **this work** | hand-written FP8 kernels | 3-layer transformer, in FP8 | 33 tokens: kernel, knobs, numbers | listwise rank + 0.1 × squared error | kernels, on one GPU | online, 624 timings |

*Table 1: Learned tuners, as each paper describes itself. "Online": the model trains only on the timings of the search
it guides.*

### 2.3 Our approach

We keep three ideas from these works: a transformer over tokens (TLP, ATFormer), a ranking loss within a group of
settings that share a kernel and shape (Kaufman et al., ATFormer), and one model carried across tasks (TenSet,
ATFormer). We change two things. What transfers: ATFormer moves a model from one GPU to another; ours moves from one
kernel to the next on one GPU. And the data: ours starts from no timings at all, so everything it knows at the first
kernel comes from that kernel's 16-setting rounds.

## 3. Problem formulation

**Definition 1 (kernel, shape, setting).** A kernel $$k$$ is one of 15 hand-written FP8 products; a shape $$\phi = (M, N,
K)$$ fixes its output rows, columns and sum length. A setting $$\theta$$ assigns a value to each of the kernel's knobs;
$$\Theta_k$$ is the finite set of the kernel's valid settings, $$|\Theta_k|$$ = 1,464 or 2,136 here. The hand-tuned
setting $$\theta_0 \in \Theta_k$$ is the one in the kernel's source file.

**Definition 2 (timing).** Timing a setting returns $$T(k, \phi, \theta)$$, a random variable: the same setting timed in
two processes returns two values. One timing is one untimed launch and 3 × 10 timed launches; the settings of a round
share one process.

**Problem 1.** Given a budget of $$b$$ timings, choose them one round at a time, each round using what the timings so
far have shown, and return a setting $$\hat\theta$$ with

$$
\frac{\mathbb{E}\,[T(k, \phi, \hat\theta)]}{\mathbb{E}\,[T(k, \phi, \theta_0)]} \text{ as small as possible},
\qquad \text{and never above } 1.
\qquad (1)
$$

The second condition matters as much as the first: a tuner that replaces a hand-tuned setting with one that is not truly
faster makes the kernel worse. Problem 1 has two parts that need different evidence. The *search* needs only an order:
which settings to time next. The *decision* needs an estimate of the expectation in (1), for two settings, good enough
to tell a 1% difference. Sections 4 and 5 are about the search; Sections 5.7 and 6 about the decision.

## 4. The method

### 4.1 Overview

Algorithm 1 is the search of one kernel at one shape. The kernels are searched one after another with one model and one
growing set of timings $$\mathcal{D}$$, so the model that starts a kernel has been trained on every kernel before it.

```
Algorithm 1   The search of kernel k at shape φ
input:  the model f and the timings 𝒟, both carried from the kernels before;
        the settings Θ_k; the hand-tuned setting θ₀
 1  if 𝒟 is empty: S ← {θ₀} ∪ 15 settings at random                 ▷ round 0: 16 settings
 2  else:          S ← {θ₀} ∪ f's 7 best of Θ_k ∪ 8 at random
 3  𝒟 ← 𝒟 ∪ TIME(S);  best ← the fastest of k in 𝒟;  stale ← 0
 4  repeat, at most 20 rounds in all:
 5      TRAIN(f, 𝒟, 300 steps)                     ▷ loss (3); the held-out 20% and θ₀ never trained on
 6      U ← the settings of Θ_k not yet timed
 7      S ← f's 12 best of U, at most 2 per compiled kernel ∪ 4 of U at random
 8      𝒟 ← 𝒟 ∪ TIME(S)
 9      if the fastest of k in 𝒟 is 0.1% faster than best: best ← it, stale ← 0
10      else: stale ← stale + 1;  if stale = 3: stop
11  return best if its share of the peak is 1% over θ₀'s, else θ₀
```

Every round times 16 settings. The 4 random ones keep the model from seeing only its own picks, the same balance of
exploitation and exploration AutoTVM strikes with its ε-greedy step [Chen et al., 2018]. The cap of 2 per compiled kernel
spreads the 12 picks over different builds, since a compiled kernel's launch knobs tend to rank together. Line 11 is the
decision; Section 6 replaces it.

### 4.2 A setting as a set of tokens

A setting of a kernel at a shape becomes 33 tokens of width $$D = 128$$ (Figure 2, Appendix B):

- **the kernel**, one of 15 ids;
- **one token per knob** of a shared dictionary: the 14 knobs of Appendix A and the threads per block. Each token is the
  embedding row of its value, and every knob's values have their own rows (81 rows in all, with one row per knob for a
  value never seen), so the row says both the knob and its value. A knob the kernel does not have is masked out of the
  attention;
- **one token per number**, 16 of them (Table 10): the shape ($$\log_2 M$$, $$\log_2 N$$, $$\log_2 K$$), the GPU (SMs,
  peak, bandwidth, L2), the occupancy and the grid (blocks at once, blocks launched), wave quantization (tiles, waves,
  the last wave's fill), the steps of the sum, the shared memory, and the roofline time and its memory share
  [Williams et al., 2009]. Number $$n$$ is standardized by the mean and spread of the timed settings and enters as
  $$x_n\,\mathbf{d}_n$$, its value times a direction the model learns;
- **a summary token**, a learned vector, whose output is read out as the score $$s$$.

There are no positions: a setting is a set, as in the Set Transformer [Lee et al., 2019]. The knob tokens give the model
the setting's identity; the numbers give it what a performance engineer would compute first, such as how many waves
the grid makes on 114 SMs and how full the last one is, so it need not learn arithmetic from a few dozen timings.

![The model](/images/learned-fp8-tuner/fig2-model.svg)

*Figure 2: The model. A setting becomes 33 tokens of width 128; three pre-norm transformer blocks mix them; the summary
token's output becomes the score, the predicted log of the setting's share of the FP8 peak. Every matrix product, and
the attention, runs in FP8 E4M3 with a scale per row.*

### 4.3 The model

Three pre-norm transformer blocks [Vaswani et al., 2017] map the tokens, each with one attention head of 128 and an MLP
of $$4D = 512$$ with GELU. The summary token's output goes through a layer norm, a linear layer with GELU, and a final
linear layer to the score $$s$$. Table 2 counts the weights.

| part | shape | numbers |
|---|---|---|
| value rows (kernel and knobs) | 81 × 128 | 10,368 |
| number directions $$\mathbf{d}_n$$ | 16 × 128 | 2,048 |
| summary token | 128 | 128 |
| each block: attention's query, key, value; its output | 384 × 128; 128 × 128 | 65,536 |
| each block: MLP up; down | 512 × 128; 128 × 512 | 131,072 |
| each block: two layer norms, the biases | | 1,664 |
| readout: layer norm, hidden layer, score | 128 × 128 and vectors | 16,904 |
| **all** | | **624,264** |

*Table 2: The model's weights. The 13 matrices (four per block, and the readout's hidden layer) hold 606,208 of them.*

The model runs, forward and backward, in FP8 on the GPU it tunes: every product's operands are rounded to E4M3 with a
scale per row, the attention's query, key and value too, and the products accumulate in float. The matrices are trained
with Muon [Jordan, 2024], everything else with AdamW [Loshchilov and Hutter, 2019], both with their moments kept in 8
bits. Training on the same GPU between rounds keeps the tuner to one process and one device; the cost is that the model
shares the GPU with the timings, so it trains only between rounds, never while a setting is timed.

### 4.4 The label and the loss

Every setting of every kernel and shape is labelled against the same fixed target, the time the product would take at
the GPU's FP8 peak:

$$
T_{\mathrm{peak}} = \frac{2MNK}{P_{\mathrm{FP8}}}, \qquad y = \ln \frac{T_{\mathrm{peak}}}{T},
\qquad (2)
$$

so $$y$$ is the log of the setting's share of the peak (0 at the peak, larger is faster) and $$100\,e^{s}$$ is the
model's predicted share. The loss over a group of $$n$$ settings of one kernel at one shape is

$$
\mathcal{L} = \sum_{i} p_i \ln \frac{p_i}{q_i} \;+\; \lambda\,\frac{1}{n} \sum_{i} (s_i - y_i)^2,
\qquad p = \mathrm{softmax}(y / \tau), \quad q = \mathrm{softmax}(s / \tau),
\qquad (3)
$$

with $$\tau = 0.05$$ and $$\lambda = 0.1$$. The first term is ListNet's listwise loss written as a KL divergence, 0 at a
perfect ranking [Cao et al., 2007]. Its temperature sets which part of the list it cares about: a setting 5% slower
than the group's best has $$y$$ lower by about 0.05, so at $$\tau = 0.05$$ it carries $$1/e$$ of the best's weight in
$$p$$, and a setting 20% slower carries about 3%. The loss is therefore spent on the top of the list, where the search
picks. Ranking only within a group follows Kaufman et al. [2021]: settings of different kernels or shapes are never
compared by the first term.

The second term does what the first cannot: the first is unchanged if every score of a group shifts by the same amount,
so on its own it leaves the groups' scores on unrelated scales. Tying every score to (2) puts all groups on one scale, so
a model trained on qkv can be read on mlp_down, and $$100\,e^{s}$$ can be checked against the timed share (Section 5.4).
The label's common scale is also why we do not label a setting by its ratio to the hand-tuned one: that ratio is
undefined for a shape no one has tuned by hand.

### 4.5 Training

Each round trains for 300 steps. A step draws 256 settings in up to 4 groups of equal size (a power of 2, as many as
the kernels and shapes timed so far allow): the first group is the kernel being searched, the others are drawn from
every group timed before. Half of each group's settings are drawn from its fastest tenth, so the top of the list, where
the loss's weight is, is always present. The learning rates warm up over the first 5% of a round's steps and decay to 0
on a cosine; the model is not reset between rounds or kernels.

Two kinds of timed settings never enter the training. 20% of each group's settings, picked by a hash of the setting, are
held out for a validation loss, the same settings at every round. And at the shape where the hand-tuned settings were
found, the hand-tuned setting itself: each round prints its rank among all of the kernel's settings, a check on the
model the search does not use. All hyperparameters are in Appendix C.

### 4.6 Timing

A setting's time is the median of 3 timings, each of 10 back-to-back launches, after one untimed launch, in a fresh
process per round; each kernel's settings are timed by a collector program built with all of its compiled kernels. The
SM clock is locked at 900 MHz through NVML. A check before the runs held the lock for 60 seconds under load: 230,577
readings, all at 900 MHz, with no throttle reason active. The search reads the clock while it times, and drops a timing
taken more than 15 MHz off it. The lock is the price of comparable labels: left free, the H100 PCIe's clock moves
between 1,065 and 1,620 MHz under its 350 W limit (Section 5.7). At 900 MHz the tensor cores run at about half their
boost rate while HBM does not slow, so the products are more compute-bound here than at full clock; we return to this in
Section 7.

## 5. Evaluation

### 5.1 Setup

**Hardware and software.** One H100 PCIe (114 SMs, 50 MB of L2, 2,039 GB/s of HBM2e, 350 W), CUDA 12.8. The FP8 peak
$$P_{\mathrm{FP8}}$$ is 1,639 TFLOP/s at the 1,755 MHz boost clock, twice the bfloat16 peak of 819.5; at the held
900 MHz it is about 840 TFLOP/s, so a share of the nominal peak below reads about 1.95 times higher against the held
clock's.

**Products.** The 8 forward and input-gradient products of one layer of a GPT-style model of width 1,536, at 16,384
tokens a step (Table 3). The weight gradients are not searched here.

| product | output $$M \times N$$ | sum $$K$$ | GFLOP | fused | settings |
|---|---|---|---|---|---|
| qkv | 16,384 × 4,608 | 1,536 | 231.9 | bias | 1,464 |
| attention_output | 16,384 × 1,536 | 1,536 | 77.3 | bias | 1,464 |
| mlp_up | 16,384 × 6,144 | 1,536 | 309.2 | bias, GELU | 2,136 |
| mlp_down | 16,384 × 1,536 | 6,144 | 309.2 | bias | 1,464 |
| qkv_input_grad | 16,384 × 1,536 | 4,608 | 231.9 | | 1,464 |
| attention_output_input_grad | 16,384 × 1,536 | 1,536 | 77.3 | | 1,464 |
| mlp_up_input_grad | 16,384 × 1,536 | 6,144 | 309.2 | | 1,464 |
| mlp_down_input_grad | 16,384 × 6,144 | 1,536 | 309.2 | GELU's backward | 1,464 |

*Table 3: The 8 products, in the order they were searched. mlp_up has more settings because only it has the ping-pong
schedule and 256-column tiles.*

**Runs.** All runs are from one day, with the clock held at 900 MHz and seed 0 (Table 4). Run B is the main result. The
others contribute only what does not depend on a broken model: the first kernel's ranks, which come before any NaN, and
the hand-tuned settings' times, which do not depend on the model at all.

| run | products | used here for |
|---|---|---|
| A | all 8; the model's loss became NaN in attention_output's second round (Section 5.9) | qkv's cold start (Figure 3); the defaults' times (Table 7) |
| qkv-1, qkv-2 | qkv and attention_output only | qkv's cold start; the defaults' times |
| B | all 8, after the fix | everything else |

*Table 4: The four runs of 2026-12-04.*

**Metrics.** We measure the search and the model separately, as Kaufman et al. [2021] and TLP [Zhai et al., 2023] do.

- *Rank of the held-out default*, $$R_0$$: the place of $$\theta_0$$ among all of $$\Theta_k$$ sorted by the model's
  score (1 is the model's first pick), after each round. $$\theta_0$$ is the fastest setting known at this shape and is
  never trained on there, so $$R_0$$ asks the model to place an unseen good setting; a model that knew nothing would put
  it at about $$|\Theta_k|/2 = 732$$.
- *Calibration*: $$|\ln(\hat P / P)|$$ for $$\theta_0$$, with $$\hat P = 100\,e^{s}$$ the predicted share of the peak and
  $$P$$ the timed one: how far the predicted speed is from the measured, about the fraction for small values.
- *Validation loss*: loss (3) on the held-out 20% of the timed settings.
- *Search outcome*: the fastest timed setting's time over $$\theta_0$$'s, and its share of the peak.
- *Budget*: settings timed, as a share of $$|\Theta_k|$$, and wall time.

The usual dataset metric of these papers, top-$$k$$ accuracy over a held-out set of programs [Zheng et al., 2021; Zhai et
al., 2023], needs every setting timed. We have that only for qkv under a free clock (Section 5.6).

### 5.2 Main result

Table 5 gives each product's search. Six stopped after the minimum of 4 timed rounds (64 settings); mlp_up took 7 and
mlp_down_input_grad 8, because new bests kept appearing. In all, **624 of 12,384 settings were timed (5.0%)**, in about
5.5 minutes of wall time for the 8 products, the timing, the builds' loading and the model's training together.

| product | timed | $$R_0$$, round by round | hand-tuned, ms | fastest timed, ms | gain | share of the FP8 peak |
|---|---|---|---|---|---|---|
| qkv | 64 of 1,464 | 77, 6, 3 | 0.4176 | (hand-tuned) | | 33.9% |
| attention_output | 64 of 1,464 | 4, 3, 2 | 0.1518 | (hand-tuned) | | 31.1% |
| mlp_up | 112 of 2,136 | 290, 104, 53, 44, 3, 3 | 0.7115 | 0.6976 | 2.0% | 27.0% |
| mlp_down | 64 of 1,464 | 4, 3, 3 | 0.5103 | 0.4947 | 3.2% | 38.1% |
| qkv_input_grad | 64 of 1,464 | 2, 2, 3 | 0.3740 | 0.3684 | 1.5% | 38.4% |
| attention_output_input_grad | 64 of 1,464 | 2, 5, 5 | 0.1484 | 0.1460 | 1.6% | 32.3% |
| mlp_up_input_grad | 64 of 1,464 | 3, 2, 2 | 0.4853 | (hand-tuned) | | 38.9% |
| mlp_down_input_grad | 128 of 1,464 | 37, 9, 2, 4, 5, 6, 7 | 0.9466 | 0.9348 | 1.3% | 20.2% |
| **all** | **624 of 12,384** | | | | | |

*Table 5: The search, run B. Gain: the hand-tuned setting's time over the fastest's, minus 1, both from this run. The
share is the fastest timed setting's, of the nominal FP8 peak (1,639 TFLOP/s); at the held 900 MHz clock the same times
are 39–76% of the peak.*

### 5.3 Does the model learn to rank?

$$\theta_0$$ is the best known setting at this shape: earlier tuning sweeps found it, and no setting has yet been
confirmed faster (Section 5.7). Because it is never trained on here, $$R_0$$ is a direct test of what the model has
learned.

![The cold start, in four runs](/images/learned-fp8-tuner/fig3-cold-start.svg)

*Figure 3: qkv, the first kernel of each run, starts with an untrained model. $$R_0$$ after each round, in the four
runs. **Takeaway:** after 16 random timings the model places the unseen hand-tuned setting 77th to 152nd of 1,464; after
48 timings, 3rd to 7th, in every run.*

**Takeaway 1.** *The model finds the top of the space from 48 timings.* In the first product searched, the model starts
with nothing, and after training on round 0's 16 random settings it ranks $$\theta_0$$ 77th of 1,464. After 48 timings
it ranks it 3rd. The cold start is consistent across runs (Figure 3): in three other runs with the same seed but
different timings, the rank after the first round was 152nd, 97th and 85th, and after the third round 5th, 7th and 4th.
For comparison, 64 settings drawn at random include a given setting with probability $$64/1{,}464 = 4.4\%$$, and include
any of the 5 best with probability $$1 - (1 - 5/1{,}464)^{64} \approx 20\%$$.

**Takeaway 2.** *Learning carries from kernel to kernel.* Every product after the first starts with a model trained on
the products before it, and five of the seven rank $$\theta_0$$ 2nd to 4th after one round on 16 of their own timings
(Figure 1). The exception shows where the carry-over comes from: mlp_up is the only product with the ping-pong knob,
its token's values are new to the model, and $$\theta_0$$ starts at 290th of 2,136; it reaches 3rd after five rounds.
mlp_down_input_grad, which differs from the forward products in its fused GELU backward, starts at 37th and reaches 2nd
after three rounds.

**Takeaway 3.** *Ranks drift a few places once the top is found.* In attention_output_input_grad (2, 5, 5) and
mlp_down_input_grad (2, 4, 5, 6, 7), $$\theta_0$$ falls a few places after reaching the top. Each round adds settings
the model picked as best, and some of those time close to $$\theta_0$$; with the top of the space a few settings within
1–2% of each other (Section 5.6), a drop from 2nd to 7th is a reordering inside the noise, not a loss of knowledge.

**Takeaway 4.** *The model fits what it trains on better than what it has not seen, by a modest margin.* The training
loss ends each round near 0.001; the validation loss on the held-out 20%, 2.33 after qkv's first round (4 settings),
falls to 0.025 over all 125 held-out settings of the 8 products at the end (Appendix D). The gap is the expected one for
a model of 0.6 million weights fitted to 624 points, and the ranks above show it is small enough to rank unseen
settings.

### 5.4 Is the predicted speed right?

![The predicted share against the timed share](/images/learned-fp8-tuner/fig4-calibration.svg)

*Figure 4: For each product, the model's predicted share of the FP8 peak for the held-out hand-tuned setting against its
timed share, after the first round (orange) and after the last (blue). **Takeaway:** the first kernel, qkv, starts 27%
low and ends 3% low; across the 8 products the mean error falls from 10% to 4%, and every product ends within 6.3%.*

Because of the squared-error term, the score is a prediction of the setting's share of the peak, not only an order.
Figure 4 checks it on $$\theta_0$$. After the first round the mean calibration error over the 8 products is 0.105 (about
10%); after the last, 0.044. The largest first-round errors are in the two products that start with the least
knowledge: qkv, with an untrained model (−27%), and mlp_up, with its new knob (−16%). At the end the errors run from −6.3%
(qkv_input_grad) to +6.0% (mlp_down_input_grad): the model underpredicts the three products that reach 37–39% of the
peak by 5–6%, and overpredicts the slowest, mlp_down_input_grad at 20%, by 6%. A prediction within about 5%
is good enough to rank but not to decide between two settings 1–3% apart, which is the decision's job (Section 6).

### 5.5 What the search changed

Each of the five candidates differs from $$\theta_0$$ in one or two knobs (Table 6), all of them knobs a performance
engineer would try next: the tile order, the producer's registers, how often the sum is promoted.

| product | hand-tuned → candidate | gain (this run) | gain (another run's $$\theta_0$$) |
|---|---|---|---|
| mlp_up | producer registers 48 → 24; in flight 1 → 0 | 2.0% | 0.8% |
| mlp_down | block rows 1 → 4; producer registers 24 → 48 | 3.2% | 1.2% |
| qkv_input_grad | promotion every 8 → every 4 steps | 1.5% | 1.8% |
| attention_output_input_grad | promotion never → every 8 steps | 1.6% | 2.2% |
| mlp_down_input_grad | block rows 1 → 64; producer registers 24 → 48 | 1.3% | 0.8% |

*Table 6: The five candidates, run B. The last column takes $$\theta_0$$'s time from run A instead of run B.*

Two of the five change the promotion, which changes the result's bits a little, not only the time: more frequent
promotion is the more accurate one, so qkv_input_grad's candidate would be both faster and more accurate, and
attention_output_input_grad's would add a promotion where there was none. A candidate that changes the bits must pass
the kernels' accuracy test against cuBLAS's FP8 product before it replaces $$\theta_0$$.

### 5.6 The space, and what random search would see

![Every qkv setting, timed once with the clock free](/images/learned-fp8-tuner/fig5-space.svg)

*Figure 5: Every one of qkv's 1,464 settings, timed once with the clock free, fastest first, as a multiple of the
fastest's time. **Takeaway:** the space is steep at the bottom: the median setting takes 1.88× the fastest, the slowest
4.29×, but the top is flat, with 11 settings within 5% of the fastest and 28 within 10%. The hand-tuned setting falls
99th in this pass, though it was faster than the 1st when the two were timed again.*

An earlier search timed every setting of qkv once, without a held clock (Section 5.7). Its numbers are noisy, but the
shape of the space is clear (Figure 5): 4 settings within 2% of the fastest, 11 within 5%, 28 within 10%, 120 within
25%; the median 1.88× the fastest, the slowest 4.29×. Most of the space is far from the top, which is why a few dozen
timings can find it; the top is flat, which is why they cannot then order it.

On these single timings we can simulate a random search of 64 settings, the budget of most products in Table 5. Over
20,000 draws, its best setting has a median time 1.066× the fastest (90th percentile 1.13×). And in 99% of draws its
best setting times faster than the hand-tuned setting's single timing in this pass, 0.3694 ms. The re-timing below shows
how little that means: the fastest setting of this pass was slower than $$\theta_0$$ when the two were timed again. A
random search judged on single timings would therefore "beat" the hand-tuned setting almost every time, and be wrong
about it. We have not run a random search with the clock held, at the same budget, which is the baseline the model needs
(Section 7).

### 5.7 The noise floor

![The search's gains against the run-to-run spread](/images/learned-fp8-tuner/fig6-noise.svg)

*Figure 6: For each product, the spread of the hand-tuned setting's time across separate runs at the same held clock
(bar), and the fastest timed setting's gain over the hand-tuned one, against the same run's time (filled) and another
run's (hollow). **Takeaway:** every gain is within the largest spread, and two of five fall under the 1% margin when the
default's time comes from another run.*

**Run-to-run spread with the clock held.** Every run times $$\theta_0$$ in its round 0, so the four runs give 2 to 4
independent times of each (Table 7). The SM clock was the same in all of them.

| product | the hand-tuned setting's time in each run, ms | spread |
|---|---|---|
| qkv | 0.4166, 0.4296, 0.4280, 0.4176 | 3.1% |
| attention_output | 0.1517, 0.1530, 0.1518 | 0.9% |
| mlp_up | 0.7029, 0.7115 | 1.2% |
| mlp_down | 0.5007, 0.5103 | 1.9% |
| qkv_input_grad | 0.3752, 0.3740 | 0.3% |
| attention_output_input_grad | 0.1492, 0.1484 | 0.5% |
| mlp_up_input_grad | 0.5080, 0.4853 | 4.7% |
| mlp_down_input_grad | 0.9421, 0.9466 | 0.5% |

*Table 7: The same setting, the same binary, the same clock, separate processes. Spread: (largest − smallest) /
smallest.*

**Takeaway 5.** *A held clock is necessary, not sufficient.* With the clock fixed, a setting's time still moves by up
to 4.7% between processes, and the search's five gains over the hand-tuned settings, 1.3% to 3.2%, are no larger.
Against the other run's time of $$\theta_0$$, the gains become 0.8% to 2.2% (Table 6): two of the five fall under the 1%
margin. The data cannot say which, if any, of the five is real.

**Without the held clock.** The earlier search timed all 1,464 settings of qkv, one timing each, with the clock free:
the clock read 1,065 to 1,620 MHz while it ran. Its fastest setting took 0.3030 ms against $$\theta_0$$'s 0.3715 ms (the
median of 3 runs), 1.23× faster on paper; the two differed only in the cluster size (2 against 1). Timed again 10 times
each, the two interleaved, $$\theta_0$$'s median was 0.3770 ms and the "winner's" 0.3864 ms: **2.5% slower**. One timing
per setting under a moving clock turned a slower setting into a 1.23× winner. This is why the search above holds the
clock, and why its labels are the log of a share of a fixed peak.

### 5.8 Cost

The search spends its time in three places: building the collectors (once per kernel, before the search, not counted
here), timing (16 settings a round, each 31 launches of 0.15 to 0.95 ms plus a process start), and training (300 steps
a round of a 0.6-million-weight model on 256 settings). Run B's 8 products, 39 rounds of timing and 31 of training,
took about 5.5 minutes end to end, about 8 seconds a round. We did not log the split between timing and training; at these sizes the process
starts and the 300 training steps, not the kernels' run time (about 13 ms per qkv setting), are the likely bulk. An
exhaustive search of the same 12,384 settings, one timing each, would need about 774 rounds' worth of timing.

### 5.9 Checking for confounders

**Training a cost model in FP8.** Run A's model stopped producing numbers in the second product's second round: every
score, then every weight, became NaN. The cause was the rounding to E4M3, not the loss. Each row is scaled by the power
of 2 that brings its largest value under E4M3's largest, then multiplied by its inverse; once the loss neared 0, some
gradient rows' largest value fell below about $$10^{-36}$$, the scale below $$2^{-127}$$, and its inverse overflowed to
infinity, so the zeros of the row became $$0 \times \infty$$. A floor of $$2^{-126}$$ on the scale removed it, and the
search now stops if the loss is ever not a number, since its picks would be arbitrary. Of the runs before the fix we
keep only the first product's ranks, from before the loss went bad, and the timings, which do not depend on the model.

**What the hand-tuned setting's rank does and does not show.** The hand-tuned settings of the 8 products share most of
their knobs (two consumer warpgroups, 128-column tiles, 4 stages, clusters of 1). A model that has learned from qkv that
this neighbourhood is fast will rank it high in the next product, which is the transfer we want, but it says less about
a product whose best lies elsewhere. mlp_up, where the model had to learn a new knob from its own timings, is the one
case of that kind here.

**Constant inputs.** On one GPU, the four GPU numbers (SMs, peak, bandwidth, L2) are the same for every setting, so they
standardize to 0 and the model learns nothing from them here; they are in the model for a second GPU. The shape numbers
vary only between products, since all 8 are at one shape.

## 6. A final test by ratio

The evidence of Section 5.7 points at the decision, not the search: the search ranks settings well enough, but it
decides the winner from one timing of each, taken in different processes and at different moments. We therefore replace
line 11 of Algorithm 1 with a final step, when the fastest timed setting is not $$\theta_0$$:

1. Run the kernel's collector 5 times, each a new process. Each run times $$\theta_0$$, the candidate, and $$\theta_0$$
   again.
2. From each run take the ratio $$r_j = T_{\mathrm{cand}} / \tfrac{1}{2}(T_{\mathrm{ref}}^{\mathrm{before}} + T_{\mathrm{ref}}^{\mathrm{after}})$$.
3. The candidate wins if the mean of the 5 ratios is at most $$1/(1 + 0.01)$$; otherwise $$\theta_0$$ stays. The log
   prints all 5 ratios, so their spread is visible.

The ratio inside one process cancels whatever makes one process slower than another, as long as it slows both settings
alike; timing the reference on both sides of the candidate cancels a drift within the process; and the 5 processes
average what is left. This follows the advice of Hoefler and Belli [2015] to compare against a baseline measured under
the same conditions and to report the spread with the result. The step costs 15 timings per product (5 runs of 3),
against the 64 to 128 of a search. It is implemented, but we have not yet run it, so the five candidates of Table 6
remain unconfirmed.

What could make one process slower than another with the clock held? We see three candidates, none measured: (i) a new
process places its tensors at new physical addresses, which changes how their traffic spreads over the L2 slices and
memory channels, and would shift a run's times together, consistent with qkv's times falling into two groups, 0.417 and
0.429 ms; (ii) the timed interval begins before the host has prepared the first launch, so host-side delay enters the
time; (iii) 30 launches, about 13 ms of work for qkv, is a short sample. The ratio test is meant to be robust to all
three; a controlled run, the same setting timed 20 times inside one process and in 10 separate processes, would tell
them apart.

## 7. Discussion and limitations

**What is missing: baselines and ablations.** The papers we build on measure each design choice by removing it. We have
not yet done so, because the GPU server became unreachable after these runs. Table 8 lists the experiments this report
needs, each a single change to run B, with the question it answers.

| experiment | the change | the question |
|---|---|---|
| random search | no model: 64 random settings, the clock held | how much the model is worth at this budget |
| gradient-boosted trees | XGBoost on the same 16 numbers and knobs, AutoTVM-style | whether a transformer is needed |
| squared error only | $$\lambda$$ only, no ListNet term | whether ranking helps here, as Kaufman et al. found |
| ranking only | $$\lambda = 0$$ | whether the common target helps across kernels |
| no carry-over | a new model at each kernel | how much of Figure 1 is transfer |
| no numbers | the knob tokens alone | how much the roofline and wave numbers carry |
| bfloat16 model | the same model, trained in bfloat16 | whether FP8 training costs ranking quality |
| exhaustive, clock held | all 1,464 settings of qkv, 3 timings each | the true best, and top-$$k$$ accuracy |

*Table 8: Experiments not yet run.*

**Limitations.** First, all results are from one GPU, one shape and one clock; at 900 MHz the tensor cores run at about
half their boost rate while HBM does not slow, so the products are more compute-bound than at full clock, and the best
settings there may differ. Second, we compare the model with random sampling analytically and on free-clock data, not
with a random or gradient-boosted search run at the same budget, and not with the exhaustive best, which we have only
under a free clock (Table 8). Third, $$\theta_0$$ is a convenient but narrow probe of ranking quality, since the 8
hand-tuned settings resemble each other (Section 5.9); a top-$$k$$ metric over a fully timed space would be stronger.
Fourth, all runs use seed 0, so the spread over seeds is unknown; the four runs of Figure 3 differ in their timings, not
their seeds. Fifth, the final test of Section 6 is designed but not yet run, and the causes of the run-to-run spread are
not measured. Finally, the kernels' speed against cuBLAS's FP8 products is outside the scope of this report.

## 8. Conclusion

We have presented a learned tuner for hand-written FP8 matrix products on Hopper: a three-layer transformer that reads a
setting as a set of tokens, trained online in FP8 on its own GPU with a listwise ranking loss against the FP8 peak,
carried from kernel to kernel. On an H100 PCIe it searched 8 products by timing 5.0% of their 12,384 settings in about
five and a half minutes. It learned to place the hand-tuned setting, which it never saw at that shape, among the top 7
of every product, in five of the seven products after the first it started there after a single round, and its
predicted speed for that setting ended within 6% of the timed one. The weaker result is the decision at the end. With the
SM clock locked, the hand-tuned settings' times still move by up to 4.7% between runs, as much as the 1.3–3.2% gains the
search reports, so a single timing of each setting ranks well but cannot confirm a winner. For anyone building such a
tuner, our recommendation is to spend the timings where they are cheap, one per setting, on the search, and to spend
more, by ratio, in several processes, on the one comparison that changes the kernel file.

## Symbols

| symbol | meaning |
|---|---|
| $$C, A, B$$ | the product's output and its two operands, $$C = A B^{\top}$$ |
| $$M, N, K$$ | the output's rows and columns, and the length of the sum |
| $$k, \phi$$ | a kernel, and a shape $$(M, N, K)$$ |
| $$\theta, \Theta_k, \theta_0$$ | a setting, the kernel's settings, the hand-tuned setting |
| $$\hat\theta$$ | the setting a search returns |
| $$b$$ | the budget: the number of timings |
| $$\mathbb{E}$$ | the expectation, the mean over repeated timings |
| $$\mathcal{D}$$ | the timings so far, every kernel and shape |
| $$f$$ | the model |
| $$D$$ | the width of a token in the model, 128 |
| $$x_n, \mathbf{d}_n$$ | number $$n$$ of a setting, standardized, and the direction the model learns for it |
| $$s$$ | the model's score of a setting: its predicted $$y$$ |
| $$T$$ | a setting's measured time |
| $$T_{\mathrm{peak}}$$ | the product's time at the FP8 peak, (2) |
| $$P_{\mathrm{FP8}}$$ | the GPU's FP8 peak, 1,639 TFLOP/s for the H100 PCIe at 1,755 MHz |
| $$y$$ | a setting's label: the log of its share of the FP8 peak, (2) |
| $$P, \hat P$$ | a setting's timed and predicted share of the FP8 peak, in % |
| $$R_0$$ | the rank of $$\theta_0$$ among all of $$\Theta_k$$ by the model's score |
| $$\mathcal{L}$$ | the loss over a group of settings, (3) |
| $$p, q$$ | the target's and the model's distributions over a group's settings, (3) |
| $$\tau$$ | the temperature of both softmaxes, 0.05 |
| $$\lambda$$ | the weight of the squared error, 0.1 |
| $$i, n$$ | a setting of a group, and the number of settings in it |
| $$r_j$$ | the candidate's ratio to $$\theta_0$$ in run $$j$$ of the final test (Section 6) |
| $$T_{\mathrm{cand}}, T_{\mathrm{ref}}^{\mathrm{before}}, T_{\mathrm{ref}}^{\mathrm{after}}$$ | in the final test: the candidate's time and $$\theta_0$$'s before and after it |
| $$\ln, \log_2$$ | the natural logarithm, and the logarithm base 2 |
| $$\mathrm{softmax}$$ | $$\mathrm{softmax}(z)_i = e^{z_i} / \sum_k e^{z_k}$$: a list of numbers turned into weights that sum to 1 |
| $$\top$$ | the transpose: rows become columns |

*Notation: the symbols of the formulas.*

## References

- Bai, Y., Zhao, W., Yin, S., Wang, Z., and Yu, B. *ATFormer: A Learned Performance Model with Transfer Learning Across
  Devices for Deep Learning Tensor Programs.* In EMNLP, 2023.
  [aclanthology.org](https://aclanthology.org/2023.emnlp-main.250)
- Cao, Z., Qin, T., Liu, T.-Y., Tsai, M.-F., and Li, H. *Learning to Rank: From Pairwise Approach to Listwise
  Approach.* In ICML, 2007.
- Chen, T., Zheng, L., Yan, E., Jiang, Z., Moreau, T., Ceze, L., Guestrin, C., and Krishnamurthy, A. *Learning to
  Optimize Tensor Programs.* In NeurIPS, 2018. [arxiv.org/abs/1805.08166](https://arxiv.org/abs/1805.08166)
- DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv preprint arXiv:2412.19437, 2024.
  [arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)
- Hellsten, E. O., Souza, A., Lenfers, J., Lacouture, R., Hsu, O., Ejjeh, A., Kjolstad, F., Steuwer, M., Olukotun, K.,
  and Nardi, L. *BaCO: A Fast and Portable Bayesian Compiler Optimization Framework.* In ASPLOS, 2023.
- Hoefler, T. and Belli, R. *Scientific Benchmarking of Parallel Computing Systems: Twelve Ways to Tell the Masses when
  Reporting Performance Results.* In SC, 2015.
- Jordan, K. *Muon: An Optimizer for Hidden Layers in Neural Networks.* 2024.
  [kellerjordan.github.io](https://kellerjordan.github.io/posts/muon/)
- Kaufman, S. J., Phothilimthana, P. M., Zhou, Y., Mendis, C., Roy, S., Sabne, A., and Burrows, M. *A Learned
  Performance Model for Tensor Processing Units.* In MLSys, 2021.
- Lee, J., Lee, Y., Kim, J., Kosiorek, A. R., Choi, S., and Teh, Y. W. *Set Transformer: A Framework for Attention-based
  Permutation-Invariant Neural Networks.* In ICML, 2019.
- Loshchilov, I. and Hutter, F. *Decoupled Weight Decay Regularization.* In ICLR, 2019.
- Micikevicius, P., Stosic, D., Burgess, N., Cornea, M., Dubey, P., Grisenthwaite, R., Ha, S., Heinecke, A., Judd, P.,
  Kamalu, J., Mellempudi, N., Oberman, S., Shoeybi, M., Siu, M., and Wu, H. *FP8 Formats for Deep Learning.* arXiv
  preprint arXiv:2209.05433, 2022. [arxiv.org/abs/2209.05433](https://arxiv.org/abs/2209.05433)
- NVIDIA. *NVIDIA H100 Tensor Core GPU Architecture.* Whitepaper, 2022.
  [resources.nvidia.com](https://resources.nvidia.com/en-us-data-center-overview/gtc22-whitepaper-hopper)
- NVIDIA. *Parallel Thread Execution ISA, Release 8.5.* 2024: `wgmma`, `cp.async.bulk.tensor`, `setmaxnreg`.
  [docs.nvidia.com](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. *FlashAttention-3: Fast and Accurate
  Attention with Asynchrony and Low-precision.* arXiv preprint arXiv:2407.08608, 2024.
  [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)
- Thakkar, V., Ramani, P., Cecka, C., et al. *CUTLASS.* NVIDIA, 2023.
  [github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I.
  *Attention Is All You Need.* In NeurIPS, 2017.
- Williams, S., Waterman, A., and Patterson, D. *Roofline: An Insightful Visual Performance Model for Multicore
  Architectures.* Communications of the ACM, 52(4):65–76, 2009.
- Zhai, Y., Zhang, Y., Liu, S., Chu, X., Peng, J., Ji, J., and Zhang, Y. *TLP: A Deep Learning-based Cost Model for
  Tensor Program Tuning.* In ASPLOS, 2023.
- Zheng, L., Jia, C., Sun, M., Wu, Z., Yu, C. H., Haj-Ali, A., Wang, Y., Yang, J., Zhuo, D., Sen, K., Gonzalez, J. E.,
  and Stoica, I. *Ansor: Generating High-Performance Tensor Programs for Deep Learning.* In OSDI, 2020.
- Zheng, L., Liu, R., Shao, J., Chen, T., Gonzalez, J. E., Stoica, I., and Haj-Ali, A. *TenSet: A Large-scale Program
  Performance Dataset for Learned Tensor Compilers.* In NeurIPS Datasets and Benchmarks, 2021.

## Appendix A. The knobs

| knob | when | values | values in the dictionary |
|---|---|---|---|
| row groups | compiled | 1 or 2 consumer warpgroups, 64 rows each | 2 |
| tile columns | compiled | 64 or 128 (mlp_up: also 256) | 3 |
| stages | compiled | 1 to 4 tiles of each operand in flight | 4 |
| cluster | compiled | 1 or 2 blocks (ping-pong: 1) | 2 |
| producer registers | compiled | 24 or 48 with 2 warpgroups, the file's with 1 (`setmaxnreg`) | 3 |
| in flight | compiled | `wgmma` groups left in flight, up to stages − 1, at most 3 | 4 |
| ping-pong | compiled | mlp_up only: two consumer warpgroups on alternate tiles | 2 |
| promotion | compiled | the partial sums added into a float accumulator every 0 (never), 1, 2, 4 or 8 steps | 5 |
| staged rows, padding | compiled | the weight gradients' staged store only (not searched here) | 3, 4 |
| block rows per group | launched | the order of the tiles: 1, 4, 16 or 64 rows of tiles a group of blocks walks | 4 |
| blocks | launched | as many as fit at once, twice that, or one per tile | 3 |
| splits, sum threads | launched | the weight gradients' split sum only (not searched here) | 6, 3 |
| threads | (follows row groups) | 256 or 384 a block | 2 |

*Table 9: The 14 knobs and the threads per block, the model's 15 knob tokens. The compiled settings are the tile shapes
swept by earlier tunes, each with every value of the others; promotion and the staged store vary only around three tile
shapes. 1,464 settings per product (mlp_up 2,136). The dictionary is shared by all 15 kernels, so it holds values no
product here uses.*

## Appendix B. The numbers

Each number is computed from the setting, the shape and the GPU before the setting is timed; the logs are base 2. A
*tile* here is one consumer warpgroup's 64 rows by the tile's columns, times the splits of the sum (1 for every product
searched here).

| # | number | definition |
|---|---|---|
| 1–3 | $$\log_2 M$$, $$\log_2 N$$, $$\log_2 K$$ | the shape |
| 4 | SMs | 114 |
| 5 | $$\log_2$$ peak | the bfloat16 tensor-core peak, TFLOP/s |
| 6 | $$\log_2$$ bandwidth | HBM, GB/s |
| 7 | L2 | MB |
| 8 | $$\log_2$$ blocks at once | the blocks that fit on the GPU at once, from the occupancy |
| 9 | $$\log_2$$ blocks launched | the grid |
| 10 | $$\log_2$$ tiles | $$\lceil M / 64g \rceil \cdot \lceil N / c \rceil$$, with $$g$$ row groups and $$c$$ tile columns |
| 11 | waves | tiles / blocks launched, capped at 64 |
| 12 | last wave's fill | tiles / ($$\lceil$$waves$$\rceil$$ × blocks launched) |
| 13 | $$\log_2$$ steps | $$\lceil K / 128 \rceil$$: steps of the sum a tile walks |
| 14 | shared memory | stages × ($$64g + c$$) × 128 bytes, in KB |
| 15 | $$\log_2$$ roofline time | max(compute, memory): compute at the FP8 rate, memory = both operands in E4M3 read once and the bfloat16 output written (twice for GELU's products), in ms |
| 16 | memory share | 1 − compute time / roofline time: 0 when bound by the tensor cores |

*Table 10: The 16 numbers. Each is standardized by the mean and spread over the timed settings before it enters the
model.*

## Appendix C. Hyperparameters

| what | value |
|---|---|
| tokens; width $$D$$; blocks; heads | 33; 128; 3; 1 of 128 |
| MLP width; activation; norm | 512; GELU; pre-norm layer norm |
| precision | FP8 E4M3 products and attention, a scale per row; float accumulation |
| initialization | normal, spread 0.02; seed 0 |
| loss | (3): $$\tau = 0.05$$, $$\lambda = 0.1$$ |
| steps per round; settings per step | 300; 256, in up to 4 groups |
| a group's draw | half from its fastest tenth |
| learning-rate schedule | warmup over 5% of the round's steps, then cosine to 0, each round |
| Muon (the 13 matrices) | learning rate 0.02, momentum 0.95 (Nesterov), 5 Newton–Schulz steps, no weight decay |
| AdamW (the rest) | learning rate 10⁻³, β = (0.9, 0.95), ε = 10⁻⁸, weight decay 0.01 on the embeddings only |
| gradient clipping | global norm 1.0 |
| validation | 20% of each group's settings, by a hash of the setting |
| round 0 | $$\theta_0$$ and 15 random (first kernel); $$\theta_0$$, 7 best and 8 random (later kernels) |
| a round's picks | 12 best (at most 2 per compiled kernel) and 4 random |
| stop | 3 rounds without a 0.1% faster setting, or 20 rounds |
| decision | 1% faster share of the peak than $$\theta_0$$ (Section 6: a mean ratio over 5 runs) |
| timing | median of 3 × 10 launches after 1 untimed; a fresh process per round |
| clock | 900 MHz, locked by NVML; a timing more than 15 MHz off it dropped |

*Table 11: Everything run B used.*

## Appendix D. Run B, round by round

After each round's training: the training loss over the round's first and last tenth of steps; the validation loss on
this kernel's held-out settings and over every kernel's, with their counts; $$R_0$$; and $$\theta_0$$'s predicted and
timed shares of the FP8 peak.

| product | round | training loss | validation (this kernel) | validation (all) | $$R_0$$ | predicted | timed |
|---|---|---|---|---|---|---|---|
| qkv | 1 | 0.1917 → 0.0000 | 2.3313 (4) | 2.3313 (4) | 77 of 1,464 | 24.8% | 33.9% |
| | 2 | 0.1220 → 0.0030 | 0.0020 (6) | 0.0020 (6) | 6 | 31.9% | 33.9% |
| | 3 | 0.0274 → 0.0013 | 0.0143 (7) | 0.0143 (7) | 3 | 32.9% | 33.9% |
| attention_output | 1 | 0.0388 → 0.0012 | 0.0989 (6) | 0.0523 (15) | 4 of 1,464 | 29.8% | 31.1% |
| | 2 | 0.0269 → 0.0026 | 0.0693 (10) | 0.0675 (19) | 3 | 31.5% | 31.1% |
| | 3 | 0.0452 → 0.0028 | 0.1268 (11) | 0.0656 (20) | 2 | 31.8% | 31.1% |
| mlp_up | 1 | 0.4714 → 0.0065 | 0.0000 (1) | 0.0706 (25) | 290 of 2,136 | 22.4% | 26.5% |
| | 2 | 0.4375 → 0.0182 | 0.0051 (2) | 0.0367 (26) | 104 | 23.6% | 26.5% |
| | 3 | 0.0717 → 0.0133 | 0.0156 (3) | 0.0538 (27) | 53 | 24.4% | 26.5% |
| | 4 | 0.0679 → 0.0038 | 0.0094 (5) | 0.0321 (29) | 44 | 25.3% | 26.5% |
| | 5 | 0.0759 → 0.0033 | 0.0308 (9) | 0.0560 (33) | 3 | 29.2% | 26.5% |
| | 6 | 0.0071 → 0.0012 | 0.0420 (14) | 0.0252 (38) | 3 | 27.8% | 26.5% |
| mlp_down | 1 | 0.0160 → 0.0015 | 0.0970 (6) | 0.0546 (46) | 4 of 1,464 | 34.0% | 37.0% |
| | 2 | 0.0071 → 0.0015 | 0.0997 (8) | 0.0634 (48) | 3 | 34.5% | 37.0% |
| | 3 | 0.0565 → 0.0013 | 0.0329 (12) | 0.0450 (52) | 3 | 35.0% | 37.0% |
| qkv_input_grad | 1 | 0.0269 → 0.0026 | 0.1595 (4) | 0.0562 (60) | 2 of 1,464 | 34.9% | 37.8% |
| | 2 | 0.0059 → 0.0010 | 0.0783 (11) | 0.0460 (67) | 2 | 36.3% | 37.8% |
| | 3 | 0.0073 → 0.0017 | 0.0180 (13) | 0.0271 (69) | 3 | 35.4% | 37.8% |
| attention_output_input_grad | 1 | 0.0096 → 0.0013 | 0.0630 (6) | 0.0448 (77) | 2 of 1,464 | 32.8% | 31.8% |
| | 2 | 0.0062 → 0.0012 | 0.0310 (11) | 0.0257 (82) | 5 | 32.3% | 31.8% |
| | 3 | 0.0035 → 0.0010 | 0.0834 (14) | 0.0325 (85) | 5 | 32.7% | 31.8% |
| mlp_up_input_grad | 1 | 0.0036 → 0.0008 | 0.0013 (5) | 0.0300 (92) | 3 of 1,464 | 36.3% | 38.9% |
| | 2 | 0.0027 → 0.0009 | 0.0257 (8) | 0.0406 (95) | 2 | 36.7% | 38.9% |
| | 3 | 0.0025 → 0.0007 | 0.0298 (12) | 0.0343 (99) | 2 | 37.1% | 38.9% |
| mlp_down_input_grad | 1 | 0.0144 → 0.0010 | 0.0021 (2) | 0.0233 (104) | 37 of 1,464 | 21.0% | 19.9% |
| | 2 | 0.0423 → 0.0013 | 0.0662 (8) | 0.0311 (110) | 9 | 21.3% | 19.9% |
| | 3 | 0.0076 → 0.0013 | 0.0487 (10) | 0.0265 (112) | 2 | 21.2% | 19.9% |
| | 4 | 0.0135 → 0.0017 | 0.0290 (13) | 0.0268 (115) | 4 | 21.4% | 19.9% |
| | 5 | 0.0050 → 0.0010 | 0.0281 (17) | 0.0275 (119) | 5 | 20.8% | 19.9% |
| | 6 | 0.0044 → 0.0012 | 0.0315 (19) | 0.0254 (121) | 6 | 20.8% | 19.9% |
| | 7 | 0.0153 → 0.0012 | 0.0250 (23) | 0.0254 (125) | 7 | 21.1% | 19.9% |

*Table 12: Run B's log. The last timed round of each product has no line: no training follows it. A validation loss on
a single held-out setting has no ranking term: for one setting the first term of (3) is 0.*

## Data

| file | what |
|---|---|
| [search_2026-12-04.txt](/files/learned-fp8-tuner/search_2026-12-04.txt) | the four runs of 2026-12-04 at 900 MHz: each round's losses and the hand-tuned setting's rank, each product's result |
| [qkv_every_setting_2026-11-30.csv](/files/learned-fp8-tuner/qkv_every_setting_2026-11-30.csv) | all 1,464 settings of qkv, one timing each, the clock free (Sections 5.6 and 5.7) |
| [qkv_retimed_2026-11-30.csv](/files/learned-fp8-tuner/qkv_retimed_2026-11-30.csv) | the hand-tuned setting and three of the fastest from that search, timed again 10 times each, interleaved |

## Versions

| version | date | what changed |
|---|---|---|
| 1 | December 5, 2026 | First version. |
