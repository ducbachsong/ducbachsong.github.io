---
title: "A small transformer that writes FP8 kernel settings: masked pretraining and GRPO on five Hopper matrix products reach 82–99% of the hand-tuned speed, with one setting for all of them"
collection: publications
date: 2026-12-19
version: 1
permalink: /research/grpo-fp8-tuner/
excerpt: "Instead of predicting how fast a kernel setting runs, a three-block transformer of 656 thousand parameters, trained in FP8, writes the setting: it reads a setting as a row of 38 tokens and fills in the knobs that are hidden, as a masked language model fills in words. It is pretrained on randomly drawn settings timed once each, then trained with GRPO on four completions of each partial setting, rewarded by their share of the FP8 peak. One model was trained for each of five forward and input-gradient products of a GPT-style layer on an H100 PCIe, 11 to 25 minutes each. At each product's tuned shape, the model's setting runs at 0.82 to 0.99 times the speed of the hand-tuned setting; none is faster. The five models, trained apart, write the same setting for every product; their validation stops rising by step 100 or 200; and the pretraining ran only 11 or 23 of its 1,348 planned steps, never past 12% of its peak learning rate."
read_time: true
tags:
  - cuda
  - gpu
  - hopper
  - h100
  - fp8
  - autotuning
  - reinforcement-learning
  - performance
---

**Abstract.** A hand-written FP8 matrix-product kernel for Hopper has a dozen knobs, and their fastest values move with
the product's shape. Rather than predict a setting's time and search, we train a model to write the setting: a
three-block transformer of 655,924 parameters, itself trained in FP8, reads a setting as a row of 38 tokens and fills in
the knobs that are hidden, one at a time, the surest first, as masked language models fill in words [Devlin et al.,
2019; Nie et al., 2025]. It is trained in two stages: masked pretraining on settings drawn at random and timed once
each, then GRPO, which completes each partial setting four times, times the four on the GPU and makes the faster
completions likelier [Shao et al., 2024; Liu et al., 2025]. We trained one model for each of five forward and
input-gradient products of a GPT-style layer of width 1,536 on an H100 PCIe, in 11 to 25 minutes each, and stopped each
run once its validation, the model's own setting at 10 shapes it never trained on, stopped rising. At each product's own
tuned shape, **the model's setting runs at 0.82 to 0.99 times the speed of the hand-tuned setting** the kernel ships
with; none is faster, and in every product the two settings' timings, five rounds each, do not overlap. Three findings
account for most of the gap. The five models, trained apart, write **the same setting for every product**, which
differs from the hand-tuned ones mostly in the producer warpgroup's registers (96 against 24) and the grid (2,048
blocks against as many as fit at once). Their validation stops rising by step 100 or 200, while the speed of the
settings they sample keeps rising to the end. And **the pretraining never ran**: a data set of 3,000 settings, each used
once, filled 11 of the 1,348 steps that Chinchilla's rule plans [Hoffmann et al., 2022], at most 5.5% of the peak
learning rate, and its loss closed 16–28% of the gap between guessing and the data set's own entropy. On mlp_up, three
quarters of the compiled copies, and two thirds of the data set's rows, cannot be built with an 8-bit GELU output, and the model never learned the ping-pong
schedule the hand-tuned setting uses. We list the experiments that would separate these causes.

* TOC
{:toc}

## 1. Introduction

The fastest settings of a matrix-product kernel are found, not derived. On Hopper, an FP8 product built on warpgroup MMA
and the Tensor Memory Accelerator takes a tile shape, a pipeline depth, a cluster, a split of the registers between the
warpgroup that loads and those that multiply, the number of MMA steps left in flight, how often the tensor cores' sums
move into float registers, and the grid and the order it walks the output in [NVIDIA, 2022; NVIDIA, 2024; Thakkar et
al., 2023]. The best combination moves with the product's shape, and a model trained in FP8 runs each of its products at
a shape of its own.

Learned cost models decide what to time. AutoTVM ranks a template's schedules with a model retrained on each batch of
timings [Chen et al., 2018]; Ansor widens the space it searches [Zheng et al., 2020]; TenSet pretrains such models on 52
million timed programs [Zheng et al., 2021]; TLP and ATFormer read a program with attention [Zhai et al., 2023; Bai et
al., 2023]; and a model of TPU kernels learns the order of tile choices with a ranking loss [Kaufman et al., 2021]. In all
of them the model is a judge: a search proposes settings, and the model says which to time.

Language models suggest a different arrangement, in which the model writes the answer. Masked language models learn to
fill in hidden words from the words around them [Devlin et al., 2019]; masked diffusion models fill a whole sequence in
over several passes, the token they are surest of first [Nie et al., 2025]; and GRPO trains a model on its own samples,
scoring each against the others drawn for the same prompt, with no learned value function [Shao et al., 2024]. A
kernel setting fits that frame: it is a short row of discrete choices, and the GPU scores any completion in a fraction
of a millisecond.

This report applies that arrangement to the knobs of hand-written FP8 product kernels and asks how far it gets in its
first runs. We make the following contributions:

- A knob-filling model: a setting as a row of 38 tokens with a hidden token for every knob and field, the sizes entered
  as numbers so that an unseen shape lands between its neighbors, and one softmax per knob over that knob's values. The
  model is trained in FP8 on the GPU it tunes (Section 4).
- A two-stage training: masked pretraining on settings timed once each, then GRPO on groups of four completions of the
  same partial setting, rewarded by their share of the FP8 peak, with failures rewarded 0 (Section 4).
- Five models trained on an H100 PCIe, one per product, compared at each product's tuned shape with its hand-tuned
  setting: 0.82 to 0.99 times its speed (Section 5.2, Figure 1).
- Three diagnoses: the five models converge on one setting for every product (Section 5.4); their validation saturates
  within 100 to 200 steps while sampling keeps improving (Section 5.3); and the pretraining ran 11 or 23 of 1,348 steps,
  so its learning rate never warmed up (Section 5.5, Figure 4). From them, a list of experiments (Section 6).

![The model's setting against the hand-tuned one](/images/grpo-fp8-tuner/fig1-against-hand-tuned.svg)

*Figure 1: The speed of each model's setting as a fraction of the hand-tuned setting's, at the hand-tuned setting's own
shape (Table 4). The dot is the ratio of the two settings' medians over 5 rounds, the two taking turns, 3 warmup and 10
timed runs a round; the bar spans the ratio from the slowest round to the fastest. **Takeaway:** no model beats the
hand-tuned setting; attention_output comes within 1%, mlp_up is 18% slower. H100 PCIe, SM clock free.*

## 2. Background and related work

### 2.1 The kernels

Each kernel computes one product of a transformer layer's training step, $$C = A B^{\top}$$, on operands rounded to FP8
E4M3 with one float scale each, and writes $$C$$ in bfloat16, with the bias or the GELU the layer fuses into it
[Micikevicius et al., 2022]. A block is one producer warpgroup, which only issues TMA loads into a ring of shared-memory
slots, and one or two consumer warpgroups, which only multiply with `wgmma` and keep their sums in float registers
[NVIDIA, 2024; Thakkar et al., 2023]. A ping-pong schedule gives each of the two consumers tiles of its own, in turns, so
one's epilogue runs under the other's products [Thakkar et al., 2023; Shah et al., 2024]. Each kernel's knobs are compiled (template
parameters, one build per combination) or launched (arguments of the launch):

| knob | when | values in the data set | what it sets |
|---|---|---|---|
| block rows per group | launched | 16, 32, 64, 128, 256 | the order the blocks walk the output tiles: rows of tiles a group of blocks runs down before the next columns |
| blocks | launched | 64 to 4,096, powers of 2 | the blocks launched, each walking several tiles; 0 means as many as fit at once |
| row groups | compiled | 1, 2 | consumer warpgroups a block, 64 rows each |
| columns | compiled | 64, 128 (mlp_up: also 256) | the tile's columns, the MMA's $$N$$ |
| stages | compiled | 1 to 4 | slots of tiles in shared memory, so loads run ahead of the products |
| cluster | compiled | 1, 2 | blocks sharing each right tile through TMA multicast |
| producer registers | compiled | 24, 48, 96, 168 | registers a thread the producer warpgroup keeps (`setmaxnreg`); the consumers take the rest |
| in flight | compiled | 0 to 3 | steps of MMAs left running while the threads go on, at most stages − 1 |
| ping-pong | compiled | mlp_up only: 0, 1 | the two consumers on tiles of their own, in turns |
| promotion | compiled | 0, 1, 2, 4, 8 (mlp_down, qkv_input_grad: also 16, 32) | MMA steps the tensor cores add up before the sum moves into float registers; 0 means never |

*Table 1: The knobs, besides the sizes $$M$$, $$N$$ and $$K$$, which are launched too. Every combination of the compiled
values is built: 2,560 copies of a kernel, 3,584 with seven promotion values, 7,680 for mlp_up. With the 35 launched
combinations, a kernel has 89,600 to 268,800 settings at each shape.*

### 2.2 Learned cost models, masked models and GRPO

The cost models above share a shape: a featurization of the program, a model trained on timings to predict a time or an
order, and a search that proposes candidates and times the model's best [Chen et al., 2018; Zheng et al., 2020; Zhai et
al., 2023; Bai et al., 2023]. Their models are judges; the space is explored by the search, and transfer to a new
workload or device comes from pretraining on many timed programs [Zheng et al., 2021; Bai et al., 2023].

A masked language model is trained to fill in a random share of hidden tokens from the rest [Devlin et al., 2019]. LLaDA
draws that share anew for each sequence, from 0 to 1, so the model learns to fill in from any amount of context, and
generates by filling a fully hidden sequence over several passes, keeping the tokens it is surest of [Nie et al.,
2025]. GRPO trains a language model with reinforcement learning by sampling a group of answers to one prompt and using
each answer's reward less the group's mean as its advantage, with no value network [Shao et al., 2024]; dividing that
advantage by the group's spread, as GRPO first did, biases the update, and Dr. GRPO drops the division [Liu et al.,
2025].

Our model joins the two: it is a masked model of settings, and GRPO turns it from a model of what the data set holds
into a model of what runs fast. It writes the setting itself. There is no search beyond its own samples, and no data
beyond what it times while it trains.

## 3. Problem formulation

**Definition 1 (kernel, shape, setting).** A kernel is one of the hand-written FP8 products; a shape $$(M, N, K)$$
fixes its output's rows and columns and the length of each sum. A setting $$\theta$$ gives each of the kernel's knobs one
value. The hand-tuned setting $$\theta_0$$ is the one in the kernel's source file, tuned at one shape
$$(M_0, N_0, K_0)$$.

**Definition 2 (speed).** A setting's time $$T$$ is measured on the GPU with CUDA events. Its speed is its share of the
GPU's FP8 peak $$P_{\mathrm{FP8}}$$:

$$
s = \frac{2MNK}{T \, P_{\mathrm{FP8}}}, \qquad P_{\mathrm{FP8}} = \text{SMs} \times 8{,}192 \times f_{\max},
\qquad (1)
$$

with 8,192 dense FP8 operations a clock in each SM and $$f_{\max}$$ the top SM clock: 1,639 TFLOP/s on an H100 PCIe
(114 SMs, 1,755 MHz).

**Problem 1.** Train a model $$f$$ that, given a kernel and a shape, writes a setting $$\hat\theta$$ whose speed is as
high as possible. We measure it two ways: at shapes the model never trained on, by $$s(\hat\theta)$$ (Section 4.7);
and at the hand-tuned setting's own shape, by the ratio of the two settings' speeds,

$$
\rho = \frac{\mathbb{E}\,[T(\theta_0)]}{\mathbb{E}\,[T(\hat\theta)]},
\qquad (2)
$$

which is above 1 when the model's setting is faster. The second is the hand-tuned setting's home ground, the shape it
was tuned for, and a shape the model never trained on (Section 5.1), so $$\rho > 1$$ there is the hardest test the
model can be given.

## 4. The method

### 4.1 Overview

A setting is a row of tokens: the kernel, its knobs, and fields measured around a run. Some tokens are hidden. The model
fills the hidden knobs in; it never fills in a field. The kernel and the sizes are never hidden. Which knobs and fields
are hidden is what tells the three uses of the model apart (Figure 2): the pretraining hides a random share of each, so
the model learns to complete a setting from whatever is left; GRPO hides a random share of the knobs and every field,
since its settings have not run; and the validation hides every knob but the sizes, so the model writes the whole
setting.

![A row of tokens, hidden three ways](/images/grpo-fp8-tuner/fig2-rows.svg)

*Figure 2: One qkv setting as the model reads it, hidden three ways. The 25 fields are drawn as four groups: the copy's
compile numbers, the product's operations and bytes, the GPU, and the run's result. **Takeaway:** the same model, with
the same weights, completes a setting (stage 1), proposes completions to be timed (stage 2) and writes a setting from
the shape alone (validation); only what is hidden changes.*

### 4.2 A setting as a row of tokens

A row holds one token for the kernel, one for each knob (12, or 13 for mlp_up), and one for each of 25 fields: 38 tokens
(39). One dictionary of 147 token ids serves every kernel: each value of each knob has an id of its own (stages 3 and
cluster 2 are different tokens), as do the 15 kernels. The fields are what is known about a setting before it runs (the
copy's registers, spills, stack and shared memory from `ptxas`; the product's operations, its fewest bytes and their
ratio, and whether it is bound by compute or memory; the GPU's SMs, L2, top clock, FP8 peak, bandwidth and driver) and
what is known only after (how the run ended, its milliseconds and TFLOP/s, and the GPU's clocks, power, temperature and
the reason it holds its clocks back, read through NVML).

The sizes are not tokens of their own. Each of $$M$$, $$N$$ and $$K$$ has one id whatever its value, and the value
enters as a number:

$$
x = \frac{\log_2(\text{size}) - 12}{2}, \qquad \mathbf{e} = \mathbf{E}_{\text{id}} + x \, \mathbf{w}_{\text{id}},
\qquad (3)
$$

where $$\mathbf{E}$$ is the embedding table and $$\mathbf{w}$$ a learned direction for each id. Every shape trains the
same two rows, so a size never seen lands between the sizes beside it; a token for each size would leave an unseen one
at its random start. A numeric field enters the same way, as $$(\log_2(1 + v) - \mu)/\sigma$$, with $$\mu$$ and
$$\sigma$$ taken over the first pretraining batch.

Each knob (but the sizes), each category and each number has a **hidden token**, whose id says which knob or field it
is and nothing of its value. A hidden knob or field, and a field with no value (a failed run's milliseconds), enters as
it. A number needs one too: a shown number of 0 means its mean, so 0 cannot also mean "unknown".

### 4.3 The model

The tokens pass through 3 pre-norm transformer blocks of width 128: a layer norm, attention with one head of 128, a
residual, a layer norm, an MLP of 512 with GELU, a residual [Vaswani et al., 2017]. The attention is bidirectional and
the tokens carry no positions: a setting is a set, and every token sees every other. After the last block, a final
layer norm and a readout layer (128 to 128, GELU) feed a **category head**, a linear layer with one logit for each of
the 52 knob values in the dictionary. At a hidden knob, the softmax runs over that knob's own values only, so the
model's answer for stages is a distribution over 1, 2, 3 and 4.

| part | tensors | parameters |
|---|---|---:|
| token embedding | the table $$\mathbf{E}$$ and the directions $$\mathbf{w}$$, 147 × 128 each | 37,632 |
| each of 3 blocks | 4 layer-norm vectors, query-key-value 384 × 128, output 128 × 128, MLP 512 × 128 and 128 × 512, biases | 198,272 |
| head | final layer norm, readout 128 × 128, category head 52 × 128, biases | 23,476 |
| **all** | 44 tensors | **655,924** |

*Table 2: The model's parameters.*

The model trains in FP8 itself: every product of its forward and backward passes runs on the tensor cores on E4M3
operands with float scales, attention's query, key and value are rounded to E4M3 too, and AdamW keeps its two moments in
E4M3 with one scale per warp and the master weights in float [Loshchilov and Hutter, 2019; Micikevicius et al., 2022].

**Filling in.** The model fills a row's hidden knobs in one at a time. Each pass runs the model over the row as it
stands and writes the hidden knob whose likeliest value it is surest of; the next pass sees it [Nie et al., 2025]. A knob
that depends on another, as in flight does on stages, is so written after it.

### 4.4 Stage 1: masked pretraining

The data set is a random sample of the kernel's settings: each knob's value drawn on its own, by a Gaussian over its
values' places in its list, centered on the list's middle; the sizes from 10 values each of $$N$$ and $$K$$, evenly
spaced in $$\log_2$$, and $$M$$ = 16,384. Each pretraining step times the data set's next rows, one run each, until 256
have run, and hides part of each row: the row draws two chances $$u_k, u_f$$ from 0 to 1, and each of its knobs is hidden
with chance $$u_k$$, each field with chance $$u_f$$. The loss is the mean cross entropy at the hidden knobs,

$$
\mathcal{L}_1 = -\frac{1}{|H|} \sum_{(i, j) \in H} \log \pi_j(\theta_{ij} \mid \text{row } i),
\qquad (4)
$$

over the set $$H$$ of hidden knobs $$j$$ in the batch's rows $$i$$, where $$\pi_j$$ is the model's softmax over knob
$$j$$'s values. Every timed setting is used for one step only. The number of steps follows Chinchilla's rule of about
20 training tokens per parameter [Hoffmann et al., 2022]:

$$
\text{steps} = \frac{655{,}924 \times 20}{38 \times 256} = 1{,}348,
\qquad (5)
$$

with a learning rate warmed up linearly over 200 steps to $$10^{-3}$$, then half a cosine down to 0.

### 4.5 Stage 2: GRPO

Each GRPO step makes 64 groups of $$G$$ = 4 settings. A group starts from one data-set setting drawn at random; it hides
a random share of the setting's knobs, at least one, and every field. The model fills the hidden knobs in four times,
drawing each value from its softmax rather than taking the likeliest, so the four completions differ. The 256 settings
are timed, one run each, and each one's reward and advantage are

$$
r_i = \begin{cases} s_i & \text{if the setting ran} \\ 0 & \text{if it failed or took over 20 ms} \end{cases}
\qquad A_i = r_i - \frac{1}{G} \sum_{j \in \text{group}} r_j,
\qquad (6)
$$

with $$s$$ the share of the peak (1). The advantage is not divided by the group's spread [Liu et al., 2025]: each setting
is timed once, and in a group whose four settings run alike the division would blow the timing's noise up into full-size
updates. Each choice the model made is trained on the row as it stood when it made it, its cross entropy scaled by its
setting's advantage,

$$
\mathcal{L}_2 = -\frac{1}{|C|} \sum_{c \in C} A_{i(c)} \log \pi_{j(c)}(\theta_c \mid \text{row before } c),
\qquad (7)
$$

over the set $$C$$ of the step's choices. A choice in a setting faster than its group becomes likelier, one in a slower
setting less likely; the knobs the group was given carry no loss. GRPO runs 300 steps, with a learning rate warmed up
over 20 steps to $$10^{-4}$$, then half a cosine down to 0. Both stages use AdamW with $$\beta = (0.9, 0.95)$$,
$$\epsilon = 10^{-8}$$, weight decay 0.01 and the gradient's global norm clipped to 1.

### 4.6 Timing

The training program never runs a tuned kernel itself. It runs the kernel's timing program as a worker, a separate
process that receives a setting through one pipe and answers through another, so that a kernel that crashes the GPU,
which breaks its process's CUDA context for good, costs only the worker. The worker makes the kernel's inputs once, at
the largest shape the data set holds, and runs smaller shapes on views of them. A copy's first launch, which also loads
its code, is not timed. A setting is timed with one run in either training stage. One that does not build, fails to
launch, crashes the GPU or gives no answer within 10 s is data, not an error: the pretraining trains on it with its
status and no time, and GRPO rewards it 0. The SM clock is left free, as it is when the kernels run in training.

### 4.7 Validation and stopping

Before training, 10 validation shapes are drawn for the kernel: $$N$$ and $$K$$ each a multiple of 64 between its list's
smallest and largest value but not on the list, $$M$$ = 16,384. Every 100 steps of either stage, the model writes a
setting for each shape, every knob but the sizes hidden, the likeliest value each time. The 10 settings are timed with 3
warmup and 10 timed runs each, and the validation reports their mean share of the peak. It reports nothing else: a
shape's best setting is unknown without timing all of its settings.

After each validation, the model is saved. A run was stopped once it had at least two validations in stage 2 and the
newest was no higher than the best before it. Each save replaces the one before, so a stopped run keeps the model of its
last validation, not of its best.

## 5. Evaluation

### 5.1 Setup

The GPUs were two H100 PCIe 80 GB of the same kind, each in a machine with 28 CPU threads: 114 SMs, 50 MB of L2, a
top SM clock of 1,755 MHz and so an FP8 peak of 1,639 TFLOP/s, 2,039 GB/s of memory bandwidth, driver 570.195.03,
CUDA 12.8. attention_output was trained on the first, on December 17; the others on the second, on December 18. Each
kernel was built with every combination of its compiled knobs, 28 copies at a time.

The products are those of one layer of a GPT-style model of width 1,536 with an MLP of 6,144, on a batch of 8 sequences
of 2,048 tokens; the shapes in Table 3 are the ones the hand-tuned settings were tuned at.

| product | output $$M \times N$$ | sum $$K$$ | GFLOP | fused | copies built | data set |
|---|---|---|---|---|---|---|
| attention_output | 16,384 × 1,536 | 1,536 | 77.3 | bias | 2,560 of 2,560 | 3,000 |
| qkv | 16,384 × 4,608 | 1,536 | 231.9 | bias | 2,560 of 2,560 | 3,000 |
| mlp_up | 16,384 × 6,144 | 1,536 | 309.2 | bias, GELU, output in E4M3 | 1,888 of 7,680 | 3,000 |
| mlp_down | 16,384 × 1,536 | 6,144 | 309.2 | bias | 3,584 of 3,584 | 3,000 |
| qkv_input_grad | 16,384 × 1,536 | 4,608 | 231.9 | | 3,584 of 3,584 | 6,000 |

*Table 3: The five products at their tuned shapes. A data set's shapes are 10 values each of $$N$$ and $$K$$, between
512 and 20,480 depending on the product, and no tuned shape is among them: for the model, the tuned shape is a shape it
never trained on, as the validation's are. A sixth product, mlp_up_input_grad,
was built and had trained 64 steps when its machine went down; it is not reported.*

Each comparison of $$\hat\theta$$ with $$\theta_0$$ ran in a fresh process after its model's training: 5 rounds, the two
settings taking turns, each 3 warmup and 10 timed runs a round; we report the median of the rounds' means and the
fastest and slowest round.

### 5.2 Main result

| product | stage 1 steps | stage 2 steps | validation, % of the peak | $$\theta_0$$, ms | $$\hat\theta$$, ms | $$\rho$$ |
|---|---|---|---|---|---|---|
| attention_output | 11 | 300 (12–311) | 42.5, **45.0**, 44.8, 44.6 | 0.1051 (0.1049–0.1051) | 0.1060 (0.1060–0.1066) | 0.99 |
| qkv | 11 | 229 (12–240) | **36.4**, 36.4 | 0.2987 (0.2984–0.2995) | 0.3300 (0.3265–0.3309) | 0.91 |
| mlp_up | 11 | 221 (12–232) | **29.1**, 27.0 | 0.5442 (0.5432–0.5473) | 0.6622 (0.6594–0.6651) | 0.82 |
| mlp_down | 11 | 223 (12–234) | **39.6**, 39.6 | 0.3657 (0.3650–0.3674) | 0.3835 (0.3832–0.3838) | 0.95 |
| qkv_input_grad | 23 | 202 (24–225) | **40.7**, 39.7 | 0.2744 (0.2741–0.2755) | 0.2857 (0.2854–0.2858) | 0.96 |

*Table 4: Each run, its validations (at steps 100, 200, 300 and the last), and its model's setting against the
hand-tuned one at the tuned shape: the median time over 5 rounds, the fastest and slowest round in brackets, and their
ratio (2). attention_output ran to the end; the others were stopped by the rule of Section 4.7, and compared with the
model of their last validation (step 200; attention_output's of step 311). The validation shapes differ from product to
product, so the validation column is not comparable across rows. **Takeaway:** $$\rho$$ = 0.82 to 0.99; no model is
faster than the hand-tuned setting at its shape, and no product's two time ranges overlap.*

No model wrote a faster setting than the hand-tuned one at its tuned shape. The closest is attention_output, whose model
wrote the hand-tuned setting but for one knob and is 0.9% slower; the farthest is mlp_up, 18% slower. The gap is not
noise: in every product, the model's fastest round is slower than the hand-tuned setting's slowest.

### 5.3 Training: the sampled settings improve, the model's own pick does not

![Training curves](/images/grpo-fp8-tuner/fig3-training.svg)

*Figure 3: For each product, the mean share of the FP8 peak of each GRPO step's 256 sampled settings (a failed setting
counted as 0), and the validation, the model's own setting at 10 unseen shapes. **Takeaway:** the sampled settings'
speed roughly doubles over stage 2 and is still rising when the run stops; the validation is at its best by step 100
or 200 and then flat or lower.*

Over stage 2, the mean share of the sampled settings roughly doubles: from 10.4% of the peak in attention_output's first
10 GRPO steps to 22.1% in its last 10, from 11.2% to 23.8% in qkv, 12.8% to 26.9% in mlp_down, 12.9% to 25.8% in
qkv_input_grad, and from 3.3% to 12.3% in mlp_up. The validation does not follow. In four of the five products its first value, at step 100,
is the best; the one later rise, attention_output's from 42.5% to 45.0% at step 200, is followed by a slow decline.

The two curves measure different things. The sampled settings keep a random share of the knobs of a data-set setting,
whose values are drawn around the middle of each list, and draw the rest from the model's softmax; as the softmax
sharpens, more of each sample comes from the model's preferred values and the mean rises. The validation takes the
likeliest value of every knob, which can settle long before the softmax is sharp; once it has, GRPO changes how sure
the model is but not what it writes. That reading fits both curves, but we did not log the validation's settings step
by step to confirm it.

### 5.4 What the models write

| knob | $$\hat\theta$$, all five | $$\theta_0$$: attention_output | qkv | mlp_up | mlp_down | qkv_input_grad |
|---|---|---|---|---|---|---|
| block rows per group | 1 | 1 | 1 | 4 | 1 | 4 |
| blocks | 2,048 (attention_output: 0) | 0 | 0 | 0 | 0 | 0 |
| row groups | 2 | 2 | 2 | 2 | 2 | 2 |
| columns | 128 | 128 | 128 | 256 | 128 | 128 |
| stages | 4 | 4 | 4 | 4 | 4 | 4 |
| cluster | 1 | 1 | 1 | 1 | 1 | 1 |
| producer registers | 96 | 24 | 24 | 48 | 24 | 24 |
| in flight | 0 | 0 | 0 | 1 | 0 | 0 |
| ping-pong | 0 (mlp_up) | | | 1 | | |
| promotion | 0 | 0 | 0 | 0 | 0 | 8 |

*Table 5: The models' settings at the tuned shapes, beside the hand-tuned ones. **Takeaway:** the five models, each
trained from its own random start on its own product, write one setting; it differs from the hand-tuned settings of
attention_output, qkv and mlp_down only in the producer's registers and the grid.*

The five models were trained apart, each from its own random start, on its own product and data set, and they write the
same setting, but for the grid of attention_output. The hand-tuned settings of three of the products are also one
setting, and the two agree on seven of nine knobs: two row groups of 128 columns, four stages, no cluster, nothing left
in flight, no promotion, and the tiles walked row by row. They differ in the producer warpgroup's registers, 96 against
24, and the grid, 2,048 blocks against as many as fit at once. On attention_output, where the model also chose the
grid that fits at once, the registers alone cost 0.9%. On qkv and mlp_down, the two together cost 9% and 5%; we did not
time each knob alone. On qkv_input_grad, the hand-tuned setting also promotes every 8 steps and walks four rows of tiles
per group; on mlp_up it is a different kernel schedule (Section 5.6).

Two of the model's values are in no row it ever saw. Its data sets list block rows per group from 16 and blocks from 64;
1 and 0 are in the dictionary only because the kernels not yet tuned keep such values. Pretraining pushes their chances
down, since no target holds them, but GRPO's samples still reach them, and every model came to prefer 1 block row per
group, the value the hand tuning chose for three products. GRPO can thus move the model outside its data set; it did
not move it to as many blocks as fit at once, the grid every hand-tuned setting uses, except in attention_output.

A model that writes the same setting everywhere is the fixed point one would expect from a reward averaged over many
shapes: a setting that is near the best at most shapes earns a steady positive advantage, and the softmax sharpens on
it. The validation, at 27% to 45% of the peak, says the setting is good at the unseen shapes. Whether a model trained
longer, or with a sharper signal, learns to change it with the shape is the first question of Section 6.

### 5.5 Stage 1 never ran

![Stage 1's learning rate](/images/grpo-fp8-tuner/fig4-stage-one-rate.svg)

*Figure 4: Stage 1's learning rate as planned: 1,348 steps by Chinchilla's rule (5), 200 of warmup, then half a cosine.
The data set of 3,000 settings ran out after 11 steps of 256; the 6,000 of qkv_input_grad after 23. **Takeaway:** stage
1 ended at 5.5% or 11.5% of its peak learning rate, before its warmup was a tenth done.*

Stage 1 uses each timed setting for one step, so the data set bounds it: 3,000 settings make 11 steps of 256, and
6,000 make 23. Chinchilla's rule asks for 345,088. The learning rate warms up over 200 steps, so stage 1 ended while it was still at
5.5% of its peak, 11.5% for qkv_input_grad.

| product | loss at step 1 | at the last step | guessing uniformly | the data set's entropy | gap closed |
|---|---|---|---|---|---|
| attention_output | 1.4356 | 1.4008 (11) | 1.4265 | 1.2169 | 16% |
| qkv | 1.4340 | 1.3988 (11) | 1.4265 | 1.2169 | 16% |
| mlp_up | 1.3575 | 1.3298 (11) | 1.3531 | 1.1981 | 17% |
| mlp_down | 1.4346 | 1.3989 (11) | 1.4265 | 1.2541 | 20% |
| qkv_input_grad | 1.4344 | 1.3847 (23) | 1.4265 | 1.2541 | 28% |

*Table 6: Stage 1's loss (4). Guessing uniformly over each knob's values in the dictionary gives the mean of their logs;
the data set's entropy is the mean entropy of the Gaussian each knob's value was drawn from. The gap closed is the share
of the way from the first loss to the entropy. **Takeaway:** each run starts where uniform guessing does and closes 16%
to 28% of the way to the data set's entropy.*

Table 6 gives two references for the loss. A model that knows nothing guesses each knob's values uniformly, and every run
starts there. A model that has learned how the data set draws each knob, but nothing else, reaches the mean entropy of
those draws. Since the data set draws each knob on its own, a shown knob says nothing about a hidden one; only the fields
do, through what a knob does to the copy's registers and shared memory, to the time and to whether the setting ran. The
entropy is therefore not a floor, but it is a point any useful pretraining passes. No run got a third of the way to it.
Stage 2 thus starts from a model that has learned little more than which values the data set leaves out, and all that
the models know about speed comes from GRPO.

### 5.6 mlp_up: a space mostly unbuildable

mlp_up writes its GELU output in E4M3, in the layout the next product reads, and that output path builds only for some
tiles: a tile of 64 columns does not build, 256 columns builds only without promotion, and the ping-pong schedule only
with two consumer warpgroups and no cluster. Of mlp_up's 7,680 copies, 5,792 fail to build, and they fail fast, in about
2.5 s, at a static assertion. Of the 1,888 that build, 64 are 256-column ping-pong copies, the kind the hand-tuned
setting is.

The data set draws each knob on its own, by its chances, so about two thirds of mlp_up's rows are settings that do not
build: the pretraining learns them as failures, and in stage 2 a completion that lands on one is rewarded 0. The sampled settings'
mean share starts at 3.3% of the peak (Figure 3), against 10% to 13% in the other products. The model settles on the
cooperative 128-column tile its other products also choose, which always builds, and does not find the ping-pong
schedule: 3.4% of the buildable copies, under a softmax that the failed 256-column samples push away from that tile. Its
setting is 18% slower than the hand-tuned one.

### 5.7 Cost

| product | build | its CPU | training | to the stop | per stage 2 step |
|---|---|---|---|---|---|
| attention_output | 7 min 43 s | alone | 24 min 40 s | step 311 (end) | about 4.7 s |
| qkv | 7 min 42 s | alone | about 19 min | step 240 | about 4.9 s |
| mlp_up | 19 min 11 s | beside qkv's training, at low priority | about 11.5 min | step 232 | about 3.0 s |
| mlp_down | 11 min 30 s | beside mlp_up's training, at low priority | about 20.5 min | step 234 | about 5.2 s |
| qkv_input_grad | 10 min 53 s | beside mlp_down's training, at low priority | about 19.5 min | step 225 | about 5.2 s |

*Table 7: Wall-clock time. The training includes building the training program and the validations; a stopped run's
time ends at its stop. **Takeaway:** a product takes about half an hour from source to model on one H100 PCIe, build
included, and timing, not the model, is the cost.*

The model's own step, its forward, backward and AdamW, takes about 50 ms in stage 2 (57 ms for mlp_up) and 7 ms in
stage 1. A stage 2 step takes about 5 s, so 99% of the time is spent timing the step's 256 settings: the pipe's round trip,
a copy's first launch, and the runs. mlp_up's steps are shorter because most of its samples do not build and are not
run. A build spends about 5 s a copy over 28 threads; it ran beside the previous product's training at the lowest CPU
priority, which is how the four products of the second machine went from the first build to the last stop in under 1 h 30 min.

### 5.8 Checking for confounders

**The free clock.** The timings were taken with the SM clock free, which moves with power and heat. The comparisons of
Table 4 interleave the two settings over 5 rounds, so a drift of the clock touches both, and no product's two ranges
overlap. The comparison is one per product, in one process; we did not repeat it in fresh processes.

**A busy CPU.** Four of the five trainings ran while the next product's copies were built on all 28 CPU threads, at the
lowest priority. A timing that brackets one launch with CUDA events also counts any delay of the launch on the CPU, so a
busy CPU adds noise to stage 2's rewards; it would not change the comparison, since four of the five comparisons ran on
an idle machine. The one that did not is qkv's, which ran beside a build: its model's slowest round is 1.3% slower than
its fastest, the widest spread of the five, while the hand-tuned setting's is 0.4%.

**Two machines.** attention_output was trained on a different machine of the same kind as the others. Its result is the
closest to the hand-tuned setting, but it is also the only run that reached its full 300 steps of stage 2, and its
product is the smallest; we cannot tell these apart.

**The kept model.** The stopping rule keeps the model of the last validation, which was below the best in mlp_up (27.0%
against 29.1%) and qkv_input_grad (39.7% against 40.7%). The comparisons used the kept models.

**The home ground.** The comparison runs at the hand-tuned setting's own shape, which the model never trained on. At
the other shapes of a product, the hand-tuned setting is not tuned, and the model's may be faster there. We did not time the hand-tuned setting at the
validation shapes.

## 6. Discussion and next experiments

The arrangement works as far as its first runs could show. A model trained for 11 to 25 minutes, with no data but its own
timings, writes settings that run at 27% to 45% of the FP8 peak, on average, at shapes it never trained on, and within
1% to 18% of a hand-tuned setting's speed at that setting's own shape. It does not yet beat the hand tuning anywhere we looked,
and Section 5 points to three reasons that are not yet separated: stage 1 hardly trained the model, GRPO's validation
settled within 100 to 200 steps on a single setting, and mlp_up's space is mostly settings that cannot be built. The
experiments below would separate them.

| experiment | the change | the question |
|---|---|---|
| stage 1 as planned | 345,088 settings, or the 6,000 used for several epochs, or a warmup of 5% of the steps that run | whether a trained stage 1 changes what GRPO converges on |
| the hand-tuned setting off its shape | time $$\theta_0$$ at the 10 validation shapes beside the model's setting | whether the model wins where the hand tuning was not done |
| one knob at a time | the model's setting with producer registers 24, and with blocks 0 | which knob costs the gap at the tuned shapes |
| every setting at one shape | all 89,600 settings of attention_output at its tuned shape, about half an hour | the true best, and where $$\hat\theta$$ and $$\theta_0$$ rank |
| a buildable mlp_up | drop the values that cannot build on the E4M3 output path | whether the model finds the ping-pong schedule when every sample runs |
| keep the best | save the model of the best validation, not the last | the 2.1 and 1.0 points lost in mlp_up and qkv_input_grad |
| a sharper reward | the share relative to the group's or the shape's best, instead of to the FP8 peak | whether the model learns to change its setting with the shape |
| seeds and repeats | three seeds per product; each comparison in five fresh processes | how much of Table 4 is the run, and how much the product |
| one model for all products | the dictionary already holds all 15 kernels | whether products teach each other |

*Table 8: The next experiments, each with the change it makes and the question it answers.*

The convergence on one setting deserves the most attention. It is what a reward on the share of the FP8 peak, averaged
over about 100 shapes, makes likely: a setting that does well everywhere earns a steady advantage and the softmax
sharpens on it, and nothing in the reward asks for a different setting at a different shape. The hand tuning found
almost the same setting at three products, which says the setting is a strong default. Whether the model can go past a
strong default is the question this work was built for, and the runs reported here end before they could answer it.

## 7. Conclusion

We trained a small transformer, in FP8, to write the settings of hand-written FP8 matrix-product kernels on Hopper: a
masked model of a setting's tokens, pretrained to complete settings and then trained with GRPO on its own completions,
timed on the GPU. On five products of a GPT-style layer it learned, in under half an hour each, to write settings that
run at 27% to 45% of the FP8 peak on shapes it never trained on, and at 0.82 to 0.99 times the speed of the hand-tuned
settings at their own shapes. All five models write one setting, close to the hand-tuned one of three of the products,
and their own pick stops improving within 100 to 200 steps. The pretraining, bound by a data set of 3,000 settings used
once each, ran 11 of its 1,348 steps. For anyone building such a tuner, our recommendation is to size the pretraining's
data to its schedule before reading anything into the reinforcement stage, and to compare the model with the hand-tuned
setting away from that setting's own shape, where a single good default has the least claim to be the best.

## Symbols

| symbol | meaning |
|---|---|
| $$C, A, B$$ | the product's output and its two operands, $$C = A B^{\top}$$ |
| $$M, N, K$$ | the output's rows and columns, and the length of each sum |
| $$\theta, \theta_0, \hat\theta$$ | a setting; the hand-tuned setting; the setting the model writes |
| $$\theta_{ij}, \theta_c$$ | knob $$j$$'s value in row $$i$$; the value chosen at choice $$c$$ |
| $$T$$ | a setting's time on the GPU |
| $$\mathbb{E}$$ | the expectation, the mean over repeated timings |
| $$s$$ | a setting's share of the FP8 peak, (1) |
| $$P_{\mathrm{FP8}}$$ | the GPU's FP8 peak, 1,639 TFLOP/s for the H100 PCIe at 1,755 MHz |
| $$f_{\max}$$ | the GPU's top SM clock |
| $$\rho$$ | the hand-tuned setting's time over the model's setting's, (2) |
| $$f$$ | the model |
| $$x$$ | a size, normalized, (3) |
| $$\mathbf{E}, \mathbf{w}$$ | the embedding table, and the learned direction a size or number moves its row along |
| $$\mathbf{e}$$ | a token's row as it enters the model |
| $$v, \mu, \sigma$$ | a numeric field's value, and its mean and spread over the first batch |
| $$\pi_j$$ | the model's softmax over knob $$j$$'s values |
| $$u_k, u_f$$ | a row's chances of hiding each knob and each field |
| $$H$$ | the hidden knobs of a pretraining batch |
| $$\mathcal{L}_1, \mathcal{L}_2$$ | the loss of stage 1, (4), and of stage 2, (7) |
| $$G$$ | settings in a GRPO group, 4 |
| $$r_i, A_i$$ | setting $$i$$'s reward and advantage, (6) |
| $$C$$ | in (7), the step's choices |

*Notation: the symbols of the formulas.*

## References

- Bai, Y., Zhao, W., Yin, S., Wang, Z., and Yu, B. *ATFormer: A Learned Performance Model with Transfer Learning Across
  Devices for Deep Learning Tensor Programs.* In EMNLP, 2023.
  [aclanthology.org](https://aclanthology.org/2023.emnlp-main.250)
- Chen, T., Zheng, L., Yan, E., Jiang, Z., Moreau, T., Ceze, L., Guestrin, C., and Krishnamurthy, A. *Learning to
  Optimize Tensor Programs.* In NeurIPS, 2018. [arxiv.org/abs/1805.08166](https://arxiv.org/abs/1805.08166)
- Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. *BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding.* In NAACL, 2019. [arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805)
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., de Las Casas, D., Hendricks, L. A.,
  Welbl, J., Clark, A., et al. *Training Compute-Optimal Large Language Models.* In NeurIPS, 2022.
  [arxiv.org/abs/2203.15556](https://arxiv.org/abs/2203.15556)
- Kaufman, S. J., Phothilimthana, P. M., Zhou, Y., Mendis, C., Roy, S., Sabne, A., and Burrows, M. *A Learned
  Performance Model for Tensor Processing Units.* In MLSys, 2021.
- Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., and Lin, M. *Understanding R1-Zero-Like Training: A
  Critical Perspective.* arXiv preprint arXiv:2503.20783, 2025. [arxiv.org/abs/2503.20783](https://arxiv.org/abs/2503.20783)
- Loshchilov, I. and Hutter, F. *Decoupled Weight Decay Regularization.* In ICLR, 2019.
- Micikevicius, P., Stosic, D., Burgess, N., Cornea, M., Dubey, P., Grisenthwaite, R., Ha, S., Heinecke, A., Judd, P.,
  Kamalu, J., Mellempudi, N., Oberman, S., Shoeybi, M., Siu, M., and Wu, H. *FP8 Formats for Deep Learning.* arXiv
  preprint arXiv:2209.05433, 2022. [arxiv.org/abs/2209.05433](https://arxiv.org/abs/2209.05433)
- Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., and Li, C. *Large Language
  Diffusion Models.* arXiv preprint arXiv:2502.09992, 2025. [arxiv.org/abs/2502.09992](https://arxiv.org/abs/2502.09992)
- NVIDIA. *NVIDIA H100 Tensor Core GPU Architecture.* Whitepaper, 2022.
  [resources.nvidia.com](https://resources.nvidia.com/en-us-data-center-overview/gtc22-whitepaper-hopper)
- NVIDIA. *Parallel Thread Execution ISA, Release 8.5.* 2024: `wgmma`, `cp.async.bulk.tensor`, `setmaxnreg`.
  [docs.nvidia.com](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. *FlashAttention-3: Fast and Accurate
  Attention with Asynchrony and Low-precision.* arXiv preprint arXiv:2407.08608, 2024.
  [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)
- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., and Guo, D.
  *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv preprint
  arXiv:2402.03300, 2024. [arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)
- Thakkar, V., Ramani, P., Cecka, C., et al. *CUTLASS.* NVIDIA, 2023.
  [github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I.
  *Attention Is All You Need.* In NeurIPS, 2017.
- Zhai, Y., Zhang, Y., Liu, S., Chu, X., Peng, J., Ji, J., and Zhang, Y. *TLP: A Deep Learning-based Cost Model for
  Tensor Program Tuning.* In ASPLOS, 2023.
- Zheng, L., Jia, C., Sun, M., Wu, Z., Yu, C. H., Haj-Ali, A., Wang, Y., Yang, J., Zhuo, D., Sen, K., Gonzalez, J. E.,
  and Stoica, I. *Ansor: Generating High-Performance Tensor Programs for Deep Learning.* In OSDI, 2020.
- Zheng, L., Liu, R., Shao, J., Chen, T., Gonzalez, J. E., Stoica, I., and Haj-Ali, A. *TenSet: A Large-scale Program
  Performance Dataset for Learned Tensor Compilers.* In NeurIPS Datasets and Benchmarks, 2021.

## Data

| file | what |
|---|---|
| [pretraining_steps.csv](/files/grpo-fp8-tuner/pretraining_steps.csv) | stage 1, one line a step: the loss (4), the gradient's norm, the learning rate, the model's step time |
| [grpo_steps.csv](/files/grpo-fp8-tuner/grpo_steps.csv) | stage 2, one line a step: the loss, the sampled settings' mean share of the peak, the gradient's norm, the learning rate, the model's step time (Figure 3) |
| [validations.csv](/files/grpo-fp8-tuner/validations.csv) | every validation's mean share of the peak (Table 4, Figure 3) |
| [comparisons.txt](/files/grpo-fp8-tuner/comparisons.txt) | each model's setting against the hand-tuned one at the tuned shape, with both settings (Tables 4 and 5, Figure 1) |
| [README.txt](/files/grpo-fp8-tuner/README.txt) | what each file holds |

## Versions

| version | date | what changed |
|---|---|---|
| 1 | December 19, 2026 | First version. |
