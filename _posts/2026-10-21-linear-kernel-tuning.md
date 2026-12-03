---
title: "Tuning a matrix multiply on a T4: eighteen runs, what helped, what did not, and the last 10% to cuBLAS"
date: 2026-10-21
modified: 2026-10-21
version: 3
permalink: /posts/linear-kernel-tuning/
excerpt: "The linear layer kernel of my GPT-2 trainer started the day at 1.47 times PyTorch's time for one training step's matrix products, and ended it at 1.06. This note goes through every run in order: the idea behind it, the change, what the timing test and the profiler said, and what I kept. Five changes made it faster, five made no difference, two made it slower. The last run compares the kernel with cuBLAS's own at the level of machine code, and edits that machine code by hand to see where the remaining 10% comes from. Eight figures draw the final kernel step by step, from the whole product down to one thread's multiply-adds. The conclusion: PyTorch's matrix products are NVIDIA's cuBLAS, tuned for years, and the same layer written as four cuBLAS calls takes 0.97 times PyTorch's time, so that is what the trainer will use."
categories:
  - CUDA kernels
tags:
  - cuda
  - matmul
  - gpt-2
  - performance
  - notes
---

**What this is.** A log of one day of making a CUDA matrix multiply faster. The kernel is the linear
layer of my GPT-2 trainer [1]: `y = x Wᵀ + b` forward, and its two gradients `dW = dyᵀ x` and
`dx = dy W` backward. The [note on the two ways to multiply matrices](/posts/matmul-outer-product/) [2]
explains its design: each block of 256 threads makes a 128 × 128 square of the output, each thread an
8 × 8 patch, built up as a sum of outer products from pieces copied into shared memory. This note is
about what happened next: eighteen runs on a Tesla T4, each with a reason, a change, a measurement and a
decision.

**Sources.** Every number in this note was measured on a Colab T4 by the kernel's test file,
`tests/test_linear.cu` in [1], and by NVIDIA's profiler, Nsight Compute (`ncu`) [3]. The T4's register
banks are from Jia et al. [4]; the hand-written assembly results from Lai and Seznec [5], Gray [6],
Zhang et al. [7] and Yan et al. [8]; the assembler is CuAssembler [9].

* TOC
{:toc}

## 1. The starting point

### 1.1 The kernel

| | |
|---|---|
| block | 256 threads, makes 128 × 128 values of the product |
| thread | makes 8 × 8 of them, the 64 sums in registers |
| step | the block copies 8 values of the summed index for its 128 rows and 128 columns into shared memory, then each thread adds 8 outer products |
| forward | one kernel |
| backward | one kernel: its first blocks make squares of `dW`, the rest squares of `dx`; the blocks of the first column of `dW` also sum `db` |

*Table 1. The kernel at the start of the day: Boehm's kernel 5 [10], as in [2].*

Section 5 draws the kernel as it ended the day, level by level, from the whole product down to one
thread's multiply-adds. If words below such as *piece*, *step* or *turned copy* are new, it may help to
read it first.

### 1.2 How it was measured

The test times 20 steps of each layer of GPT-2 small, with 4 × 1024 = 4096 rows, against PyTorch's
`torch::linear` and its backward, which call NVIDIA's cuBLAS library. It averages steps 3 to 20 and
prints both times.

| layer | in_features | out_features | forward work |
|---|---|---|---|
| qkv | 768 | 2304 | 14.5 GFLOP |
| attention output | 768 | 768 | 4.8 GFLOP |
| MLP up | 768 | 3072 | 19.3 GFLOP |
| MLP down | 3072 | 768 | 19.3 GFLOP |
| head | 768 | 50304 | 316.5 GFLOP |

*Table 2. The five matrix products of GPT-2 small. Each layer's backward is twice its forward's work.*

Two things about measuring on this GPU turned out to matter more than I expected:

1. **The T4 changes its own clock.** It starts slow and speeds up under load, then slows down again when
   it gets warm. In one run, the same machine code was timed 33% apart, only because it was timed first
   while the clock was still rising. In another, a loop of 36 nearly identical kernels got steadily
   slower from first to last, by 13%. So a raw time from one run cannot be compared with a raw time from
   another.
2. **So I compare ratios, or use the profiler.** The test runs ours and PyTorch's in the same steps,
   under the same clock, so *our time ÷ PyTorch's* can be compared across runs. For changes smaller
   than about 5%, even that moves too much, and I use `ncu`: it locks the GPU at its base clock, 585 MHz,
   and its times repeat to 0.01 ms. Its times are longer than real ones, because of that low clock, but
   they compare fairly.

### 1.3 Where it started

| layer | forward, ours | forward, PyTorch | ratio | backward, ours | backward, PyTorch | ratio |
|---|---|---|---|---|---|---|
| qkv | 5.19 ms | 3.31 ms | 1.565 | 10.38 ms | 6.47 ms | 1.603 |
| attention output | 1.54 ms | 1.03 ms | 1.493 | 3.10 ms | 2.07 ms | 1.496 |
| MLP up | 6.63 ms | 4.30 ms | 1.543 | 13.61 ms | 8.49 ms | 1.604 |
| MLP down | 6.67 ms | 4.21 ms | 1.586 | 13.42 ms | 8.23 ms | 1.630 |
| head | 122.4 ms | 70.6 ms | 1.733 | 193.7 ms | 181.4 ms | 1.068 |

*Table 3. The first run. Ratio is our time ÷ PyTorch's: 1.565 means ours took 56.5% longer. About 2.8
TFLOPS against PyTorch's 4.4.*

Added up over one training step, 12 blocks of four layers and the head, forward and backward, ours
took **1042 ms** of matrix products against PyTorch's **709 ms**: **1.47 times**.

## 2. The runs

Figure 1 is the short version: the ratio after each change I kept.

![Our time ÷ PyTorch's after each change kept](/images/linear-kernel-tuning/fig1-progress.svg)

*Figure 1. The qkv layer's forward and backward, and the head's forward, after each kept change. The
sections below go through these and the runs that did not make it into the figure.*

### 2.1 Run 1: padding the pieces (kept, small)

**Idea.** The forward copies `x` and `W` into shared memory *turned round*: each thread reads 4 values
along a row of memory and writes them down a column of the piece, one at a time. In one warp, the
threads writing row `k` and row `k + 4` of a piece are 4 × 128 = 512 floats apart. Shared memory has 32
banks, one per 4 bytes, and 512 is a multiple of 32, so both halves of the warp hit the same 16 banks
and take turns.

**Change.** Each row of a piece is 132 floats long instead of 128: 4 unused at its end. Rows `k` and
`k + 4` are then 528 floats apart, 16 banks on, and both halves write together.

**Result.**

| layer | forward ratio, before → after | backward ratio, before → after |
|---|---|---|
| qkv | 1.565 → 1.493 | 1.603 → 1.592 |
| MLP up | 1.543 → 1.465 | 1.604 → 1.546 |
| MLP down | 1.586 → 1.502 | 1.630 → 1.627 |

*Table 4. 2 to 5% on the forward, 0 to 4% on the backward, which has fewer turned copies.*

**Conclusion.** A real conflict, but a small part of the time. Kept.

### 2.2 Run 2: double buffering, first try (no gain, undone)

**Idea.** Each step copies, waits at `__syncthreads()`, multiplies, waits again. While the copy waits for
GPU memory, about 300 cycles, the math units of that block sit idle. With two sets of pieces, each
thread can ask for the next step's values *before* this step's math, and write them into the other set
after it: the wait for GPU memory hides behind the math, and one `__syncthreads()` a step is enough.

**Result.** Within ±4% on every layer, both ways: no clear change. It also took more registers: the
forward from 109 to 128, the backward from 158 to 168.

**Conclusion.** Undone. The next run explains why it did not help: the copy wait was not what limited
the kernel.

### 2.3 Run 3: asking the profiler (the turning point)

Instead of guessing, `ncu` on the qkv forward and backward:

| | forward | backward |
|---|---|---|
| L1 / shared memory busy | **93%** | **81%** |
| GPU memory (DRAM) busy | 12% | 6% |
| shared memory reads that were bank-conflict repeats | **40%** | **40%** |
| shared memory writes that were repeats | 0 | 0 |

*Table 5. Shared memory was nearly full, and 2 of every 5 of its reads were repeats. GPU memory was
mostly idle. The padding of run 1 shows here too: the writes have no conflicts left.*

| a warp, for each instruction, waits … | cycles | share |
|---|---|---|
| for shared memory (`mio_throttle` + `short_scoreboard`) | 3.27 | 30% |
| for GPU memory (`long_scoreboard`) | 1.84 | 17% |
| at `__syncthreads()` (`barrier`) | 1.15 | 10% |

*Table 6. The forward's stalls, of 11.08 cycles per instruction. The biggest wait was shared memory,
which double buffering does not touch.*

**Where the repeats came from.** Each thread owned 8 neighbouring columns. At each step of the sum, the
16 threads of a half-warp read their columns of the right piece at 0, 8, 16, …, 120. Columns 0, 32, 64
and 96 all fall on banks 0 to 3, so a warp's read took 4 rounds where 2 would do.

### 2.4 Run 4: each thread's columns in two halves (kept, the biggest step)

**Change.** A thread's 8 columns become two groups of 4, 64 apart: thread 0 makes columns 0–3 and
64–67, thread 1 4–7 and 68–71, …, thread 15 60–63 and 124–127. A warp's read of its first halves is then
64 neighbouring floats, every bank used exactly twice, the fewest reads possible. The stores of the sums
get the same 64 neighbours.

**Result.**

| | before | after |
|---|---|---|
| shared memory read repeats, forward | 28.3 million | **0** |
| shared memory read repeats, backward | 56.6 million | **0** |
| L1 / shared memory busy, forward | 93% | 83% |
| math units busy, forward | 59% | 77% |
| qkv forward under ncu | 8.31 ms | **6.40 ms** |
| qkv forward ratio | 1.493 | **1.153** |
| qkv backward ratio | 1.592 | **1.462** |

*Table 7. 23% on every forward, 8 to 10% on every backward. The forward's biggest stalls are now its
math units being busy, which is what a matrix multiply should wait on.*

**Conclusion.** Kept. One indexing change, the largest gain of the day, and found only by the profiler.

### 2.5 Runs 5 to 7: the backward's registers (kept, after two tries)

The profiler now pointed at the backward: **158 registers a thread**. A T4 SM has 65,536 registers, so
at 158 only 1 block of 256 threads fits, 8 warps; when they wait, nothing else can run.

| run | change | result |
|---|---|---|
| 5 | `__launch_bounds__(256, 2)`: tell the compiler to fit 2 blocks, at most 128 registers | 128 registers, but **128 bytes spilled** to slow local memory; faster on 3 layers, slower on 2; undone |
| 6 | split the one backward kernel into a `dW` kernel and a `dx` kernel | `dx` 111 registers, 2 blocks an SM; `dW` still 158: the 158 was `dW`'s all along |
| 7 | add `db` inside the outer products, from the values each thread already reads, instead of a second loop that read them again | `dW` **119** registers, 2 blocks an SM |

*Table 8. One kernel gets the register count of its largest path; split, each gets its own. The bias
loop was reading 64 values a step that were already in registers.*

| | after run 6 | after run 7 |
|---|---|---|
| `dW` under ncu, qkv | 8.17 ms | **6.97 ms** |
| qkv backward ratio | 1.336 | **1.205** |
| MLP down backward ratio | 1.392 | **1.226** |

*Table 9. 10 to 12% on most backward layers. Committed: `8ecbae8`.*

### 2.6 Runs 8 and 9: double buffering again, now with room (kept)

With shared memory no longer the limit, the forward's waits were now GPU memory (1.09 cycles an
instruction) and the barrier (0.97): what double buffering hides. Tried again on the new code:

| run | change | registers: forward, dW, dx | blocks an SM | result |
|---|---|---|---|---|
| 8 | double buffering | 128, **133**, **130** | 2, **1**, **1** | forward 1–4% faster; backward slower: it fell back to 1 block |
| 9 | + `__launch_bounds__(256, 2)` on `dW` and `dx` | 128, 128, 127 | 2, 2, 2 | no spill this time: only 2 to 5 registers to save |

*Table 10. Run 5 asked the compiler to save 30 registers and it spilled; run 9 asked for 5 and it did
not.*

| | before | after run 9 |
|---|---|---|
| `dW` wait for GPU memory (cycles an instruction) | 0.71 | **0.02** |
| `dW` under ncu | 6.97 ms | **6.19 ms** |
| `dx` under ncu | 6.21 ms | **5.57 ms** |
| backward ratio: qkv, attention output, MLP up, MLP down | 1.205, 1.247, 1.200, 1.226 | **1.106, 1.077, 1.078, 1.119** |
| head backward ratio | 1.030 | **0.953**: faster than PyTorch |

*Table 11. Committed: `22c98fb`.*

**Conclusion.** The same idea failed in run 2 and worked in run 9: it hides GPU memory waits, which
only matter once shared memory is not the limit, and only pays if it does not cost a block per SM.

### 2.7 Run 10: numbering the forward's blocks in groups (kept)

**Idea.** The head's weight is 50304 × 768: 154 MB, against the T4's 4 MB L2 cache. Blocks were numbered
across first, so the 80 blocks running at once made 1 row × 80 columns of squares: one band of `x`, but
80 different bands of `W`. Each row of squares read all of `W` from GPU memory again: 32 × 154 MB = 4.9
GB per forward.

**Change.** Number the blocks in groups of 8 rows of squares, down a group first. The 80 blocks running
at once then make about 8 rows × 10 columns: 8 bands of `x` and 10 of `W`, shared through L2.

| | before | after |
|---|---|---|
| head forward, ours | 99.2 ms | **84.6 ms** |
| head forward ratio | 1.377 | **1.182** |
| other forward ratios | 1.084 to 1.180 | **1.060 to 1.135** |
| head forward: L2 hit rate, DRAM busy | – | 90%, 11% |

*Table 12. 15% on the head, 2 to 5% on the other forwards. Committed: `2529933`.*

### 2.8 Runs 11 to 13: three changes that did nothing (undone)

| run | idea | measured | why nothing |
|---|---|---|---|
| 11 | `__restrict__` on every pointer, and read the bias once instead of 16 times | ±1%; head forward under ncu 125.89 → 125.13 ms | the compiler already ordered the loads well; the 16 bias reads hit L1 |
| – | load the next shared memory values during this step's multiply-adds | not run: the stall it targets was 0.16 of 8.16 cycles | the 8-step loop is unrolled, so the compiler already moves those reads up |
| 12 | 32-bit index math instead of 64-bit `size_t` | under ncu, head forward 125.89 → 125.96 ms | a few percent of the instructions, and the math units, not the issue slots, were the limit |

*Table 13. All undone, so the code stayed simpler. Run 12 also taught the measuring rule of section
1.2: its timing test said "3% faster forward, 3% slower backward", and `ncu` said "the same".*

### 2.9 Run 14: no edge checks when the sizes fill the squares (measured, undone)

**Idea.** Every read and write asks "is this past the edge of the matrix?", for sizes that leave
part-full squares. All of GPT-2's sizes are multiples of 128 (50304 = 393 × 128), so a second copy of
each kernel, a template, could leave those tests out.

| qkv, under ncu | before | without edge checks |
|---|---|---|
| forward | 6.03 ms, 268.1 M instructions | **5.89 ms, 260.9 M** |
| `dW` | 6.19 ms | 6.34 ms |
| `dx` | 5.57 ms | 5.58 ms |

*Table 14. 2.3% on the forward, nothing on the backward. Undone to keep one copy of each kernel.*

## 3. The last 10%: comparing with cuBLAS itself

### 3.1 Same work, same resources

After run 10, ours was 1.06 to 1.14 times PyTorch on every forward but the head. `ncu` can profile
cuBLAS's own kernel inside the same test, which shows what it runs:

| qkv forward, under ncu | cuBLAS `volta_sgemm_128x64_tn` | ours |
|---|---|---|
| time | **5.36 ms** | **6.03 ms** |
| block | 128 threads, 128 × 64 values | 256 threads, 128 × 128 |
| per thread | 8 × 8 values | 8 × 8 values |
| registers per thread | 122 | 128 |
| warps per SM | 16 | 16 |
| multiply-adds (FFMA) | 7.257 billion | 7.248 billion |
| all instructions | 272.7 million | 268.1 million |
| cycles a warp waits per instruction | **7.06** | **7.84** |
| math units busy | about 91% | about 85% |

*Table 15. The same algorithm, the same amount of work, the same number of warps, and we even run fewer
instructions. cuBLAS's warps wait 10% less between instructions, which is the whole 12%.*

Two more things showed up in cuBLAS's backward: its `dW` splits the sum over the 4096 rows into **5
parts** (its grid is 6 × 36 × **5**), so its few blocks fill the GPU better, an idea still open for us.

### 3.2 Run 15: our kernel in cuBLAS's shape (slower, undone)

Is it the block shape? Our kernel with cuBLAS's shape: 64 rows × 128 columns, 128 threads, 4 blocks an
SM.

| | forward ratio, 128 × 128 → 64 × 128 | backward ratio |
|---|---|---|
| qkv | 1.091 → **1.158** | 1.104 → **1.263** |
| MLP down | 1.135 → **1.252** | 1.114 → **1.251** |

*Table 16. Slower on every layer, and `dW` spilled 64 bytes: the copy now held 3 float4s for the next
step instead of 2. cuBLAS fits the same shape in 122 registers.*

So the shape is not cuBLAS's secret. With the same shape, the compiler makes code that needs more
registers and runs slower. The difference is in the machine code.

### 3.3 Runs 16 to 18: editing the machine code by hand

The published work agrees: hand-written assembly matrix multiplies beat the compiler, and cuBLAS, on
Fermi (about 5% [5]), Maxwell (98% of peak, up to 4.8% over cuBLAS [6]) and Kepler (15% over cuBLAS
[7]); on the T4 itself, a half-precision one in assembly was 1.46 times cuBLAS 10.1 [8]. Gray writes that
NVIDIA hand-assembles its library routines rather than use its own compiler [6]. To see it on our own
kernel, I took the compiled kernel apart, edited it, and put it back together.

**The toolchain.** NVIDIA ships no assembler for its machine code (SASS). CuAssembler [9] turns a
compiled `.cubin` into editable text and back. Two problems on the way: Colab's CUDA 13 writes cubins in
a new format CuAssembler cannot read, so the C++ goes to PTX with CUDA 13 and to machine code with CUDA
12.6's `ptxas`; and CuAssembler did not know two of our instructions' encodings, which it learned from
the cubin itself. A test harness loads any `.cubin` and checks its output against the C++ kernel's to
the last bit.

**What the machine code showed.** 1,336 instructions, 512 of them FFMAs: the 8 × 64 multiply-adds of a
step, unrolled. The T4 keeps registers in 2 banks, even and odd, each serving 2 reads a cycle [4], so an
FFMA whose three sources are all read from one bank takes an extra cycle. A source marked `.reuse` comes
from a small cache instead. Counted that way, **78 of the 512 FFMAs (15%)** read all three from one
bank.

**The edit.** A program reorders the FFMAs within each run of consecutive FFMAs, swaps the two multiplied
operands where it helps (a × b = b × a, bit for bit), and sets the `.reuse` flags for the new order, so
the operand that would clash comes from the cache. It keeps every other instruction, register and
control code where it was, and checks that every FFMA still reads each value from the same instruction
as before, the waits for loads, and the distances between dependent instructions.

**A bug on the way.** The first edit gave wrong numbers. `LDS.U.128 R4` loads R4 to R7, but the
instruction text names only R4, so the program moved FFMAs that read R5 ahead of the wait for that load.
Counting each load as 4 registers fixed it, and 36 test variants, the whole edit and each of its 33 runs
alone, all came out the same to the last bit.

| qkv forward, under ncu | instructions | bank clashes (our count) | time | cycles per instruction |
|---|---|---|---|---|
| ptxas's machine code | 268,139,520 | 78 | **6.02 ms** | 7.82 |
| same order, our `.reuse` flags | 268,139,520 | 60 | 6.20 ms (+3.0%) | 8.08 |
| our order, no `.reuse` at all | 268,139,520 | 206 | 6.25 ms (+3.8%) | 8.10 |
| our order and our `.reuse` flags | 268,139,520 | **10** | 6.26 ms (+4.0%) | 8.18 |

*Table 17. The original, timed first and last: 6.02 ms both times. Every row runs the same instructions
and gives the same results to the last bit.*

**What it shows.**

1. **Machine code alone changes the speed.** The same instructions in a different order, with different
   `.reuse` flags, moved the time by up to 4%. Nothing else differs.
2. **But our order was worse than the compiler's, not better.** The version with 206 counted clashes and
   the one with 10 took the same time, so the clashes we counted are not what costs time: our model of
   the T4's banks, read from one paper, is too simple. `ptxas` schedules for the real hardware, and beating
   it takes knowing that hardware's exact rules, which is what the authors of [4] to [8] measured first.

## 4. Where it ended

| layer | forward ratio, start → end | backward ratio, start → end |
|---|---|---|
| qkv | 1.565 → **1.091** | 1.603 → **1.104** |
| attention output | 1.493 → **1.060** | 1.496 → **1.091** |
| MLP up | 1.543 → **1.100** | 1.604 → **1.086** |
| MLP down | 1.586 → **1.135** | 1.630 → **1.114** |
| head | 1.733 → **1.182** | 1.068 → **0.897** |

*Table 18. The committed kernel, `2529933`. The qkv forward went from 2.8 to 4.05 TFLOPS.*

| one training step's matrix products | ours | PyTorch | ratio |
|---|---|---|---|
| start of the day | 1042 ms | 709 ms | 1.47 |
| end of the day | **753 ms** | 709 ms | **1.06** |

*Table 19. 12 blocks of 4 layers and the head, forward and backward.*

| run | change | effect | kept |
|---|---|---|---|
| 1 | pad the pieces' rows to 132 floats | forward 2–5% faster | yes |
| 2 | double buffering, first try | none, ±4% | no |
| 3 | profile with `ncu` | found the 40% bank-conflict repeats | – |
| 4 | each thread's columns in two halves 64 apart | forward 23%, backward 8–10% | yes |
| 5 | `__launch_bounds__` on the one backward kernel | spilled 128 bytes | no |
| 6 | split the backward into `dW` and `dx` | backward 4–9% | yes |
| 7 | `db` inside the outer products | `dW` 158 → 119 registers, backward 3–12% | yes |
| 8 | double buffering, second try | forward faster, backward slower | with run 9 |
| 9 | + `__launch_bounds__` on `dW` and `dx` | backward 8–14% | yes |
| 10 | forward blocks in groups of 8 rows | head forward 15% | yes |
| 11 | `__restrict__`, bias read once | none | no |
| 12 | 32-bit index math | none | no |
| 14 | no edge checks for full squares | forward 2.3% | no, for simplicity |
| 15 | cuBLAS's block shape | 6–14% slower | no |
| 16–18 | hand-edited machine code | 3–4% slower | no |
| 19 | the same layer made by cuBLAS calls (section 6) | a step 0.97 times PyTorch's | yes, for the trainer |

*Table 20. Every run of the day. Run 13 is the next-values-from-shared-memory idea of Table 13, measured
by reading the profile instead of running it.*

## 5. How the final kernel computes, step by step

This section follows the committed kernel, `2529933` [1], through one layer: the qkv forward, with
x {4096, 768}, W {2304, 768} and y = x · Wᵀ + b {4096, 2304}. Each value of y is a sum of 768 products:

$$
y_{t,j} = \sum_{i=0}^{767} x_{t,i}\, W_{j,i} + b_j
$$

The work is cut into levels, each inside the one before. The figures below go down them one at a time,
and section 5.9 shows that the backward uses the same machinery.

| level | how many | makes | where its values live |
|---|---|---|---|
| the whole product | 576 blocks | all of y, 9.4 million values | GPU memory |
| a block | 256 threads | a square of 128 × 128 values of y | two sets of two pieces in shared memory, 16.5 KB |
| a step | 96 per block | adds 8 values of i to every sum | each thread's next float4 of x and of W, in registers |
| a thread | 8 values of i per step | 8 × 8 = 64 values of y | its 64 sums, in registers from first step to last |
| one value of i | 8 per step | one 8 × 8 outer product | 16 values read from shared memory |

*Table 21. The levels of the forward, for the qkv.*

### 5.1 The product in squares

![The qkv forward cut into squares of 128 × 128](/images/linear-kernel-tuning/fig2-squares.svg)

*Figure 2. y is cut into 32 × 18 squares of 128 × 128 values, one per block. To make its square, a block
needs only a band of 128 rows of x and a band of 128 rows of W.*

A block's square needs (128 + 128) × 768 = 196,608 values of x and W, and does 128 × 128 × 768 =
12.6 million multiply-adds with them: **64 multiply-adds per value read**. One thread per value of y,
reading its row of x and its row of W, would do 1 multiply-add per 2 values read. Reusing each value
read 64 times is the whole idea of the kernel [2]; everything below is how it gets the values to the
threads fast enough.

### 5.2 Which square each block makes

![The first 80 blocks, numbered across first or in groups of 8 rows](/images/linear-kernel-tuning/fig3-block-order.svg)

*Figure 3. The GPU starts blocks in the order of their number, about 80 at a time on a T4. Numbered in
groups of 8 rows of squares, the blocks running together share fewer bands, so more of their reads come
from the 4 MB L2 cache instead of GPU memory.*

The kernel is launched as one line of 576 blocks, and each block works out its square from its number,
`blockIdx.x`:

```c
size_t blocks_per_group = 8 * total_block_columns;                 // 8 rows of squares: 8 × 18 = 144 blocks
size_t group = blockIdx.x / blocks_per_group;                      // which group of 8 rows
size_t block_number_in_group = blockIdx.x % blocks_per_group;
size_t block_row = group * 8 + block_number_in_group % 8;          // down the group first
size_t block_column = block_number_in_group / 8;                   // then across
```

| block | group | number in group | square: row, column | rows t | output columns j |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0, 0 | 0–127 | 0–127 |
| 7 | 0 | 7 | 7, 0 | 896–1023 | 0–127 |
| 8 | 0 | 8 | 0, 1 | 0–127 | 128–255 |
| 75 | 0 | 75 | 3, 9 | 384–511 | 1152–1279 |
| 150 | 1 | 6 | 14, 0 | 1792–1919 | 0–127 |

*Table 22. Block numbers and their squares, for the qkv. In the last group, if fewer than 8 rows are
left, the same arithmetic runs with that number instead of 8.*

### 5.3 One step: copying 8 values of i into shared memory

The sum over 768 values of i is done in **96 steps of 8**. At each step, the block's 256 threads copy
this step's 8 columns of x, for the block's 128 rows, and the same 8 columns of W, for its 128 output
columns, into shared memory: 2 × 1,024 values, one float4 of each per thread.

![The turned copy of one step](/images/linear-kernel-tuning/fig4-turned-copy.svg)

*Figure 4. Each thread reads 4 neighbouring values of i in one row of x, and writes them down one column
of the piece: the piece holds x turned round, with t along its rows.*

```c
// thread n reads row t = n / 2, values i = 4 (n % 2) .. +3 of this step: one float4
float4 values = *(const float4*)(input + (block_first_row + t) * in_features + step_first_i + i);
// and writes them down column t of the piece, one at a time
block_input_piece[i + 0][t] = values.x;
block_input_piece[i + 1][t] = values.y;
block_input_piece[i + 2][t] = values.z;
block_input_piece[i + 3][t] = values.w;
```

Why turn it round: at one i, a thread needs x for its 8 rows t. In x those 8 values are 768 floats apart;
in the piece they sit side by side, so two float4 reads fetch all 8. The copy is done once a step, the
reads 8 times a step, so the turning pays for itself [2].

### 5.4 Where each thread's 64 values sit

![The 256 threads in the block's square](/images/linear-kernel-tuning/fig5-threads.svg)

*Figure 5. The 256 threads stand in 16 rows of 16. Each makes 8 rows × 8 columns of the square, its
columns in two halves of 4 that are 64 apart.*

```c
int thread_first_row    = (threadIdx.x / 16) * 8;    // 0, 8, .. 120
int thread_first_column = (threadIdx.x % 16) * 4;    // 0, 4, .. 60; the second half at + 64
float sums[8][8] = {};                               // its 64 values of y, in registers
```

| thread | rows t of the square | columns j of the square |
|---|---|---|
| 0 | 0–7 | 0–3 and 64–67 |
| 1 | 0–7 | 4–7 and 68–71 |
| 15 | 0–7 | 60–63 and 124–127 |
| 16 | 8–15 | 0–3 and 64–67 |
| 17 | 8–15 | 4–7 and 68–71 |
| 255 | 120–127 | 60–63 and 124–127 |

*Table 23. Some threads and their 64 values. Add the block's first row and column (Table 22) for the
place in y.*

### 5.5 One value of i: an outer product

![Thread 17 at one value of i](/images/linear-kernel-tuning/fig6-outer-product.svg)

*Figure 6. At one i, a thread reads its 8 values of x and its 8 values of W, 4 float4 in all, and adds
every one times every one into its 64 sums.*

This is the loop that does all the arithmetic of the kernel. For each of the step's 8 values of i:

```c
float4 input_first_half   = *(const float4*)&block_input_piece[i][thread_first_row];          // t 0..3
float4 input_second_half  = *(const float4*)&block_input_piece[i][thread_first_row + 4];      // t 4..7
float4 weight_first_half  = *(const float4*)&block_weight_piece[i][thread_first_column];      // j 0..3
float4 weight_second_half = *(const float4*)&block_weight_piece[i][thread_first_column + 64]; // j 64..67
// input_values[8], weight_values[8]: the 16 floats above
for (int t = 0; t < 8; t++)
    for (int j = 0; j < 8; j++)
        sums[t][j] += input_values[t] * weight_values[j];      // 64 multiply-adds
```

Both loops are unrolled by the compiler, and every index is known when compiling, so `sums` stays in 64
registers and the inner part becomes 64 FFMA instructions (fused multiply-add) in a row: the 512 FFMAs
per step that section 3.3 reordered by hand.

### 5.6 Why the columns come in two halves: the banks

![Which shared memory banks a warp's reads hit](/images/linear-kernel-tuning/fig7-banks.svg)

*Figure 7. Shared memory has 32 banks, each serving one 4-byte word per round. With 8 neighbouring
columns per thread, the reads crowd into half the banks and take 4 rounds; with two halves 64 apart,
they spread over all 32 and take 2.*

The rows of x a thread reads have no such problem: the 16 threads of a half-warp share the same 8 rows,
so they read the same addresses, which shared memory sends to all of them in one round.

### 5.7 The steps in time: double buffering

![A block's steps in time, with one set of pieces or two](/images/linear-kernel-tuning/fig8-double-buffer.svg)

*Figure 8. With two sets of pieces, each thread asks for the next step's values right after the sync, and
they arrive while it does this step's math.*

The whole forward loop, without the edge checks:

```c
float4 input4  = load the step-0 float4 of x;          // into registers
float4 weight4 = load the step-0 float4 of W;
for (size_t step = 0; step < 96; step++) {
    int set = step % 2;
    store input4, turned, into block_input_pieces[set];    // Figure 4
    store weight4, turned, into block_weight_pieces[set];
    __syncthreads();                    // this set is complete, and no one still reads the other set
    if (step + 1 < 96) {
        input4  = load the next step's float4 of x;    // asked for now, used at the next store
        weight4 = load the next step's float4 of W;
    }
    for (int i = 0; i < 8; i++)
        one outer product from block_input_pieces[set][i] and block_weight_pieces[set][i];   // Figure 6
}
```

One `__syncthreads()` per step is enough. Before it, every thread has written this step's set; after it,
every thread has finished the last step's math, the only reader of the other set, which the next step
writes.

### 5.8 The end: the bias, and writing y

After 96 steps, each of a thread's 64 sums holds its whole sum over 768 values of i. The thread adds the
bias and writes its 64 values of y as 16 float4: for each of its 8 rows, its first half of 4 columns and
its second half. A thread whose rows or columns fall past the edge of y, in a part-full square when a size
is not a multiple of 128, writes nothing there.

| one thread, over the whole qkv forward | count |
|---|---|
| float4 read from GPU memory | 96 steps × 2 = 192 (768 floats) |
| float4 read from shared memory | 96 steps × 8 values of i × 4 = 3,072 |
| multiply-adds | 96 × 8 × 64 = 49,152 = 64 values × 768 |
| float4 written to y | 16 |
| `__syncthreads()` | 96 |

*Table 24. What one of the 147,456 threads (576 blocks × 256) does from start to end.*

### 5.9 The backward: the same machinery

The two products of the backward have the same shape, a left matrix times a right matrix, and are made by
the same steps: copy 8 values of the summed index k into two pieces, add 8 outer products, repeat. Only
the names and which pieces are turned change.

![The forward and the backward's two products as left · right](/images/linear-kernel-tuning/fig9-backward.svg)

*Figure 9. The three products. A piece is copied turned round when its matrix keeps k last, so that a
thread's 8 values at one k sit side by side, as in Figure 4.*

| product | rows r | columns c | summed k | left piece | right piece | blocks | steps |
|---|---|---|---|---|---|---|---|
| y = x · Wᵀ | t, 4096 | j, 2304 | i, 768 | x, turned | W, turned | 576 | 96 |
| dW += dyᵀ · x | j, 2304 | i, 768 | t, 4096 | dy, as it is | x, as it is | 108 | 512 |
| dx = dy · W | t, 4096 | i, 768 | j, 2304 | dy, turned | W, as it is | 192 | 288 |

*Table 25. The three products, for the qkv. The copy "as it is" is the simpler one: thread n reads 4
neighbouring columns c at k = n / 32, and stores them as one float4.*

Two more details of the backward:

1. **Two kernels, not one.** `linear_weight_grad_kernel` makes dW and `linear_input_grad_kernel` makes
   dx, launched one after the other. Each then gets the registers its own product needs, at most 128, and
   2 blocks fit an SM (runs 6 and 9).
2. **db rides along with dW.** db[j] is the sum over all rows t of dy[t][j]: the dW product with a right
   matrix of all 1s. The blocks of dW's first column of squares already read every dy[t][j] into their
   left pieces, so each of their threads also adds its 8 left values at every k into `bias_sums[8]`, and
   the 16 threads of the first column of threads add them onto `bias_grad` at the end. No extra reads, and
   the same order of adding every run (run 7).

## 6. Conclusion: for matrix products, use cuBLAS

### 6.1 Why ours does not reach PyTorch

PyTorch has no matrix multiply of its own. `torch::linear` and its backward call cuBLAS, NVIDIA's library,
which is also what `ncu` showed running inside the test (Table 15). So every "PyTorch" column in this note
is really cuBLAS, and *our time ÷ PyTorch's* measures our kernel against NVIDIA's.

That is a hard thing to beat. cuBLAS has been tuned by NVIDIA's engineers for every GPU generation since
2007, with access to the hardware's exact rules: section 3.3 showed that knowing those rules is what the
last 10% takes. It holds many kernels for each GPU and picks one for each size: a 128 × 64 square for the
qkv forward, and a split sum in 5 parts for `dW` (section 3.1). Gray writes that NVIDIA tunes its machine
code by hand [6]. Our kernel is one design, tuned in one day. Going from 1.47 to 1.06 times cuBLAS's time took
eighteen runs; the papers that closed the last gap [5–8] first measured the hardware's rules with test
kernels of their own, then wrote machine code by hand. That is not a short-term job.

### 6.2 Run 19: the same layer made by cuBLAS

To see what using the library gives, I wrote `llmc/kernels/linear_cublas.cuh` [1]: the same
`linear_forward` and `linear_backward`, called the same way, with each step one cuBLAS call [11]:

| step | cuBLAS call | what it does |
|---|---|---|
| forward, `y = x Wᵀ + b` | `cublasLtMatmul`, the bias as its "epilogue" | the product, and the bias added as each value is stored |
| `dx = dy W` | `cublasSgemm`, beta = 0 | the product, written over `dx` |
| `dW += dyᵀ x` | `cublasSgemm`, beta = 1 | the product, added onto `dW` |
| `db += dyᵀ 1` | `cublasSgemv` with a vector of 1s, beta = 1 | each column of `dy` added up, onto `db` |

*Table 26. Four library calls in place of three kernels, 664 lines with their comments. cuBLAS reads matrices by columns and
we store them by rows, so each call asks for the product the other way round: (A · B)ᵀ = Bᵀ · Aᵀ.*

Its test, `tests/test_linear_cublas.cu`, is the kernel's test with the same cases. Every check passed: the
products came out the same as PyTorch's to the last bit, so the same cuBLAS kernels ran. Only the bias was
added in another order (about 1e-6 apart). One bug on the way: cuBLASLt takes each setting as a pointer and a
size, and the alignment settings are 4 bytes; passed as 8, it stops with "an unsupported value or parameter".

| layer | hand kernel, forward | cuBLAS version, forward | hand kernel, backward | cuBLAS version, backward |
|---|---|---|---|---|
| qkv | 1.091 | **0.988** | 1.104 | **0.971** |
| attention output | 1.060 | **0.941** | 1.091 | **0.909** |
| MLP up | 1.100 | **0.994** | 1.086 | **0.973** |
| MLP down | 1.135 | 1.063 | 1.114 | **0.957** |
| head | 1.182 | **0.944** | 0.897 | 0.973 |
| one training step | 1.06 (753 ms against 709) | | **0.97** (731 ms against 751) | |

*Table 27. Our time ÷ PyTorch's, from two runs on a Colab T4; each ratio from one run, so the two compare,
the raw times do not (PyTorch's own step took 709 ms in one run and 751 in the other: the clock of section
1.2).*

Two things in Table 27 need a word:

1. **The cuBLAS version is a little under 1.** It runs the same kernels as PyTorch, but adds `dW` and `db`
   straight onto the gradients (beta = 1). PyTorch's autograd makes each gradient in a new tensor and then
   adds it onto `.grad`: one more pass over memory, and `db` by a sum kernel of its own. The MLP down
   forward (1.063) is the one case above 1: there cuBLASLt picked a slower kernel for that size than
   PyTorch's call did.
2. **The hand kernel's head backward, 0.897, is under 1 too.** That is ours against PyTorch's whole backward,
   its extra passes included; it says that on this one size the hand kernels and the extra passes together
   come out ahead, not that they beat cuBLAS's products.

### 6.3 The decision

For a model that has to train fast, the matrix products should come from cuBLAS:

| | hand kernel, `linear.cuh` | cuBLAS, `linear_cublas.cuh` |
|---|---|---|
| a training step's matrix products | 1.06 times PyTorch's | **0.97** |
| code | 3 kernels, 664 lines with comments | 4 library calls |
| sizes | multiples of 4, tensors on 16 bytes | **any** |
| other GPUs | tuned for a T4 | cuBLAS picks for each GPU |
| what it teaches | everything in this note | how to call a library |

*Table 28. What each version gives.*

The trainer will use `linear_cublas.cuh`. `linear.cuh` stays, as the version this note and [2] explain, and
as a check: two different codes agreeing with PyTorch to 1e-5 is a strong test of both. The day was not
wasted on it either: padding, bank conflicts, registers per block, double buffering and L2-friendly block
order are the same tools for the kernels cuBLAS does not have: LayerNorm, attention, GELU.

## 7. What to remember

1. **Measure the same way each time.** A T4 changes its clock under load and heat. Compare our time ÷
   PyTorch's from the same run, and for small changes use `ncu`, which locks the clock.
2. **Ask the profiler before guessing.** The biggest gain of the day, 23% on the forward, came from one
   number in `ncu`, 40% of shared memory reads repeated, and a fix of one line of index math. Double
   buffering, the obvious guess, did nothing until that was fixed.
3. **Registers decide how many warps an SM runs.** At 158 registers, 1 block an SM; at 128, 2. Splitting a
   kernel, removing a duplicated loop and `__launch_bounds__` with a small target all gave back blocks;
   `__launch_bounds__` with a big target only spilled.
4. **The same idea can fail and then work.** Double buffering hides GPU memory waits; it only paid once
   shared memory was not the limit, and only once it did not cost a block per SM.
5. **The last 10% is in the machine code.** With the same algorithm, work, registers and warps as cuBLAS,
   ours waits 7.84 cycles per instruction and cuBLAS's 7.06. Rearranging the machine code by hand moved the
   time by 4% with identical instructions, but the wrong way: beating the compiler needs the hardware's
   exact rules, which NVIDIA has and a simple model from one paper does not.
6. **"PyTorch's speed" for a matrix product is cuBLAS's speed.** PyTorch calls the library, so matching it
   means matching NVIDIA's years of tuning. To build a model that trains fast, call cuBLAS for the matrix
   products, as PyTorch does, and spend the hand-written CUDA on the kernels no library has.

## 8. What is left

1. **Use `linear_cublas.cuh` in the trainer**, for all 49 linear layers of GPT-2 small.
2. **Half precision on the tensor cores.** The T4 does about 65 TFLOPS in FP16 on its tensor cores,
   against 8 in FP32 [8]: that, through cuBLAS, is where large factors are left.

If I come back to the hand kernel, as a study:

3. **Split the sum of `dW`**, as cuBLAS does in 5 parts: `dW` is only 108 blocks for the qkv, 1.35 rounds
   of the GPU, so its second round runs mostly empty.
4. **Measure the T4's register banks and reuse cache** with small test kernels, as Jia et al. did [4],
   then reorder the machine code with the real rules.

## Symbols

| symbol | meaning | qkv forward, GPT-2 small |
|---|---|---|
| $$x, x_{t,i}$$ | the layer's input; $$x_{t,i}$$ is row $$t$$, column $$i$$ | `{4096, 768}` |
| $$W, W_{j,i}$$ | the weight; $$W_{j,i}$$ is output $$j$$'s row, column $$i$$ | `{2304, 768}` |
| $$b, b_j$$ | the bias: one number per output column | `{2304}` |
| $$y, y_{t,j}$$ | the output, $$x W^\top + b$$; $$y_{t,j}$$ is row $$t$$, column $$j$$ | `{4096, 2304}` |
| $$t$$ | a row: one token of the batch | 0 .. 4095 |
| $$i$$ | an input column: the sum runs over it | 0 .. 767 |
| $$j$$ | an output column | 0 .. 2303 |
| $$\top$$ | transposed: a matrix turned round, its rows made its columns | — |

*Table 29. The symbols of Section 5's formula.*

## References

1. D. B. Song. *gpt2-small*, branch `c-cuda-trainer`: GPT-2 small pre-training in C and CUDA.
   `llmc/kernels/linear.cuh` and `tests/test_linear.cu`, commits `8ecbae8`, `22c98fb`, `2529933`;
   `llmc/kernels/linear_cublas.cuh` and `tests/test_linear_cublas.cu`, commit `8073418`, for section 6.
   [github.com/ducbachsong/gpt2-small](https://github.com/ducbachsong/gpt2-small/tree/c-cuda-trainer)
2. D. B. Song. *Two ways to multiply matrices: inner products, outer products, and why a GPU kernel uses
   the second.* 2026. [/posts/matmul-outer-product/](/posts/matmul-outer-product/)
3. NVIDIA. *Nsight Compute: Kernel Profiling Guide.*
   [docs.nvidia.com/nsight-compute/ProfilingGuide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
4. Z. Jia, M. Maggioni, J. Smith, D. P. Scarpazza. *Dissecting the NVidia Turing T4 GPU via
   Microbenchmarking.* 2019. [arxiv.org/abs/1903.07486](https://arxiv.org/abs/1903.07486)
5. J. Lai, A. Seznec. *Performance Upper Bound Analysis and Optimization of SGEMM on Fermi and Kepler
   GPUs.* CGO 2013. [hal-00789958](https://hal-univ-tlse3.archives-ouvertes.fr/INRIA/hal-00789958)
6. S. Gray. *maxas: Assembler for NVIDIA Maxwell architecture*, SGEMM wiki page.
   [github.com/NervanaSystems/maxas/wiki/SGEMM](https://github.com/NervanaSystems/maxas/wiki/SGEMM)
7. X. Zhang, G. Tan, S. Xue, J. Li, K. Zhou, M. Chen. *Understanding the GPU Microarchitecture to
   Achieve Bare-Metal Performance Tuning.* PPoPP 2017. DOI 10.1145/3018743.3018755
8. D. Yan, W. Wang, X. Chu. *Demystifying Tensor Cores to Optimize Half-Precision Matrix Multiply.*
   IPDPS 2020. [home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf](https://home.cse.ust.hk/~weiwa/papers/yan-ipdps20.pdf)
9. cloudcores. *CuAssembler: an unofficial CUDA assembler.*
   [github.com/cloudcores/CuAssembler](https://github.com/cloudcores/CuAssembler)
10. S. Boehm. *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog.* 2022.
    [siboehm.com/articles/22/CUDA-MMM](https://siboehm.com/articles/22/CUDA-MMM)
11. NVIDIA. *cuBLAS: the CUDA Basic Linear Algebra Subroutine library*, including cuBLASLt.
    [docs.nvidia.com/cuda/cublas](https://docs.nvidia.com/cuda/cublas/index.html)
