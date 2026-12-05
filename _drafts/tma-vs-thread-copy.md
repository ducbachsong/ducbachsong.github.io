---
title: "TMA against every thread: two ways to copy a tile into shared memory"
date: 2026-11-13 10:00
permalink: /posts/tma/
excerpt: "Every step of a matrix product starts with a copy: a tile of each matrix, from GPU memory into shared memory. Before Hopper, every thread copied its own share: 256 threads, two 16-byte loads each through registers, the address math and the edge checks in each thread, one step ahead at most. An H100 has a copy engine on every SM, the Tensor Memory Accelerator: one thread hands it the corner of a box, and the whole tile arrives by itself, with 0s past the edges, in a bank-safe layout, while a barrier counts the bytes. This note puts the two side by side on the same 8 KB tile, then shows what TMA frees: in my H100 kernels one thread of a producer warpgroup asks for every tile with 40 registers, the consumers keep the rest, and 3 sets of tiles in flight take GPT-2's head from 297 to 475 TFLOPS."
categories:
  - Tensor cores
tags:
  - cuda
  - gpu
  - hopper
  - tma
  - notes
---

**What this is.** A matrix product on the tensor cores reads its inputs from shared memory, so every step
starts with a copy: a tile of each matrix, from GPU memory into shared memory. There are two ways to make it.
**Every thread copies its own share**, which is how my `mma_matmul_bf16.cuh` does it [1]. Or **one thread
asks the Tensor Memory Accelerator**, TMA, a unit on each H100 SM that copies the whole tile alone, which is
how my `wgmma_matmul_bf16.cuh` and every 8-bit product of the trainer do it [2].

Which one moves bytes faster? Neither: both read the same GPU memory, and a well-written thread copy can
come close to its top speed. The difference is what the copy **costs the threads**, and what they can do
instead. This note counts it.

**Sources.** The tensor map's fields are from NVIDIA's driver API [3] and the CUDA programming guide's
section on TMA [4]; the barrier instructions from the PTX manual [5]; the swizzle's pattern is in
`cuda_common.h` [2] and CUTLASS [6]. Banks are from the [GPU memory note](/posts/gpu-memory/) [7]. The kernel
follows Pranjal Shankhdhar's H100 worklog [8].

* TOC
{:toc}

## 1. The job

Take the tile `mma_matmul_bf16` copies for left each step: 128 rows × 32 values of $$k$$, bfloat16,

$$
128 \times 32 \times 2 = 8{,}192 \text{ bytes}
$$

from a matrix in GPU memory into shared memory. One of my TMA boxes is the same size: 64 rows × 64 values,
8,192 bytes. Both ways must do the same four things for it:

1. **find** each byte: its row, its column, its address in GPU memory;
2. **check the edges**: a tile at the matrix's last rows or columns hangs over, and must get 0s there;
3. **move** the bytes from GPU memory into shared memory;
4. **lay them out** so the readers do not hit the same bank, and tell them when the tile is in.

The question is who does each.

## 2. Way 1: every thread copies its share

### 2.1 Who copies which bytes

8,192 bytes is 512 loads of 16 bytes, so each of the block's 256 threads does 2. A tile row is 32 values,
64 bytes: 4 loads. In `mma_matmul_bf16_load_tile`:

```
piece = threadIdx.x + load_index * 256      // 0 .. 511
line  = piece / 4                            // 4 loads cover one row's 64 bytes
k     = (piece % 4) * 8                      // 8 bfloat16 a load
```

| thread | load 0 | load 1 |
|---|---|---|
| 0 | row 0, values 0-7 | row 64, values 0-7 |
| 1 | row 0, values 8-15 | row 64, values 8-15 |
| 3 | row 0, values 24-31 | row 64, values 24-31 |
| 4 | row 1, values 0-7 | row 65, values 0-7 |
| 255 | row 63, values 24-31 | row 127, values 24-31 |

*Table 1. The share of each thread. 4 neighbouring threads read one row's 64 bytes side by side, so a warp
reads 8 whole rows, 512 bytes, in one go: the reads are coalesced.*

### 2.2 What each thread runs

For each of its 2 loads, every thread:

1. works out its row and column from `threadIdx.x`, and the address
   `matrix + row * sum_length + column` (one multiply, adds);
2. checks `row < rows && column < sum_length`, else takes 0s;
3. loads 16 bytes from GPU memory into **4 registers**;
4. at the next step's start, works out the address again in the tile (rows of 40 values, the spare of
   part 1 [1]) and stores the 4 registers into shared memory.

Then the block waits at `__syncthreads()`: no warp may read the tile until all 256 threads have stored their
share.

### 2.3 What it costs

| per step, both tiles (left and right, 16 KB) | |
|---|---|
| loads from GPU memory | 1,024 (4 per thread) |
| stores into shared memory | 1,024 (4 per thread) |
| address math and edge checks | in every thread, for every load and store |
| registers holding the bytes in flight | 16 per thread |
| how far ahead the copy can run | 1 step: one more step would need 16 more registers |
| bank conflicts | avoided by a spare 16 bytes per row: 25% more shared memory |
| who waits | all 256 threads, at `__syncthreads()`, every step |

*Table 2. The bill of the thread copy. None of it is the product: these are issue slots and registers the
tensor cores' feeding needed [9].*

### 2.4 A middle way: `cp.async`

An A100 added `cp.async` (sm_80): each thread still asks for its own 16 bytes and works out the addresses,
but the bytes go **straight from GPU memory into shared memory**, not through registers, and the thread does
not wait for them. That frees the 16 registers and lets a kernel keep 3 or 4 steps in flight. It does not
free the issue slots: 1,024 copy instructions a step are still the threads'. My kernels went from plain loads
straight to TMA, without it.

## 3. Way 2: one thread asks TMA

### 3.1 One instruction

With TMA, **one** thread of the block runs one instruction per box:

```
cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
    [tile_in_shared], [tensor_map, {column, row}], [barrier];
```

(`wgmma_matmul_bf16_copy_tile` in my code). It says: from the matrix described by `tensor_map`, copy the box
whose corner is at (`column`, `row`) into `tile`, and count its bytes at `barrier`. The thread goes on at
once; the copy runs on its own. The four jobs of Section 1:

| job | done by |
|---|---|
| find each byte | TMA, from the tensor map and the corner |
| check the edges | TMA: past the matrix it writes 0s |
| move the bytes | TMA: GPU memory to shared memory, no registers |
| lay them out, say when it is in | TMA writes the box swizzled (Section 6), and counts its bytes at the barrier (Section 4) |

*Table 3. The same four jobs, none of them in the threads.*

### 3.2 The tensor map: the matrix described once

TMA cannot be told "this pointer"; it must know the matrix's shape to find a box and its edges. The
description, a **tensor map** of 128 bytes, is made on the CPU before the launch by the driver function
`cuTensorMapEncodeTiled`, and passed to the kernel as a `const __grid_constant__ CUtensorMap` argument.
My `wgmma_matmul_bf16_tensor_map` [2] fills it:

| field | what it says | my value |
|---|---|---|
| data type | the size of one value | bfloat16, 2 bytes |
| rank | dimensions | 2 |
| address | the matrix's first value | must sit on 16 bytes |
| sizes | the matrix's shape, **fastest dimension first** | {columns, rows} |
| row stride | bytes from one row to the next | columns × 2, a multiple of 16 |
| box | the tile's shape, fastest first | {64 values, box rows} |
| element strides | take every value, or every 2nd, ... | {1, 1} |
| swizzle | how rows are laid out in shared memory | 128-byte (Section 6) |
| L2 promotion | how much to bring into L2 at a time | 256 bytes |
| out-of-bounds fill | what goes past the edges | 0s |

*Table 4. A tensor map's fields. "Fastest first": column is the dimension whose neighbours sit next to each
other in memory, so it comes first, as in CUDA's own `dim3`.*

**Why the 16-byte rules.** TMA moves data in 16-byte cells: every start, every row's start and every box row
must be a whole number of them. So the matrix's address is on 16 bytes and its row length a multiple of 8
bfloat16s. GPT-2's widths, 768, 2304, 3072 and 50,304, all are.

### 3.3 Example: a key tile of qkv

Flash attention [10] reads query, key and value tiles straight out of the qkv linear's output. Take its real
shape: 4 sequences of 1024 tokens, so qkv is $$\{4096 \text{ rows}, 2304 \text{ columns}\}$$ (768 of query,
then key, then value).

| field | value |
|---|---|
| sizes | {2304, 4096} |
| row stride | $$2304 \times 2 = 4{,}608$$ bytes |
| box | {64, 64}: one head's 64 columns of 64 tokens, $$64 \times 64 \times 2 = 8{,}192$$ bytes |

*Table 5. qkv's tensor map. One map serves query, key and value: only the corner changes.*

The key tile of head 2, sequence 1, tokens 192 to 255 (key tile 3):

$$
\begin{aligned}
\text{column} &= 768 + 64 \times 2 = 896 && \text{past the 768 query columns, then 2 heads of 64} \\
\text{row} &= 1024 \times 1 + 64 \times 3 = 1{,}216 && \text{sequence 1's first token, then 3 tiles of 64}
\end{aligned}
$$

TMA then reads 64 rows of 128 bytes. The first starts at byte
$$(1{,}216 \times 2{,}304 + 896) \times 2 = 5{,}605{,}120$$ of qkv (a multiple of 16, as it must be), and each
next row 4,608 bytes further. No thread did any of that arithmetic: the corner (896, 1216) is all it gave.

## 4. Knowing that the tile is in

### 4.1 A barrier that counts bytes

The copy runs on its own, so the threads need a way to wait for it, and a thread copy's `__syncthreads()`
cannot see it: TMA is not a thread. TMA reports to an **mbarrier**, a 64-bit counter in shared memory. A phase
of it completes when two counts reach 0:

| count | set to | goes down when |
|---|---|---|
| arrivals | 1 (at `mbarrier.init`) | the asking thread arrives |
| bytes | what the thread says is coming (`mbarrier.arrive.expect_tx`) | TMA writes them into shared memory |

*Table 6. A "full" barrier's two counts. The phase ends when the asking thread has arrived **and** every byte
has landed; then both reset, and the phase number flips between 0 and 1.*

The readers wait with `mbarrier.try_wait.parity` for the phase they expect, and nothing else: they do not
wait for each other.

### 4.2 Reusing a set: the "empty" barrier

TMA will write the next tiles over a set, so it must not start before every reader is done with it. A
second barrier per set counts that: each consumer warpgroup's first thread arrives at the set's **empty**
barrier when its products on the set are done, and the asking thread waits for it before asking again. So
the two sides only ever wait for the one set they need, never for the whole block.

### 4.3 One fence

After `mbarrier.init`, the initializing thread runs `fence.proxy.async.shared::cta`. TMA reaches shared
memory by another path, the "async proxy"; the fence makes the barriers the threads just set up visible to
that path before the first copy reports to them.

## 5. What it frees: producer and consumers

### 5.1 The kernel's shape

Because one thread can feed the whole block, my H100 kernels split the block in two [2]:

| warpgroup | threads | does | registers a thread |
|---|---|---|---|
| producer | 128 | thread 0 asks TMA for every step's tiles, set after set; the other 127 do nothing | 40 (`setmaxnreg.dec`) |
| consumers, 1 or 2 | 128 each | wait for a set, run WGMMAs on it, free it, store the output | 232 (`setmaxnreg.inc`) |

*Table 7. The block of `wgmma_matmul_bf16`. An SM's 65,536 registers over 384 threads are 168 each; the
producer gives back what it does not need, so each consumer can hold 128 sums of a $$64 \times 256$$ square:
$$40 \times 128 + 232 \times 256 = 168 \times 384$$.*

For GPT-2's head at its fastest setting (2 consumers, 256 columns), one step's tiles are two left boxes of
$$64 \times 64$$ and a right tile of $$256 \times 64$$: 49,152 bytes. By thread copy that is 3,072 loads and
3,072 stores. By TMA it is 3 instructions and an `expect_tx`, from one thread.

### 5.2 Measured: sets in flight

With no registers holding the bytes, the copy can run as many steps ahead as shared memory holds. The head's
tune sweeps it, on one H100 NVL, GPT-2's head at 16,384 rows × 50,304 columns × 768:

| square (warpgroups × columns) | 1 set | 2 sets | 3 sets | 4 sets |
|---|---|---|---|---|
| 1 × 128 | 262.8 | 285.8 | **357.3** | 318.3 |
| 1 × 256 | 206.4 | 256.4 | 387.5 | **444.6** |
| 2 × 128 | 217.8 | 258.2 | 365.5 | **436.5** |
| 2 × 256 | 297.4 | 429.6 | **474.8** | (no room) |

*Table 8. TFLOPS (`cuda/tests/bf16/prod/tune_head_bf16.cu`, 2026-11-14). 1 set is a copy that cannot overlap at all; at 2 × 256, 3 sets
make the same kernel 1.6 times as fast. Deeper is not always better: 1 × 128 is best at 3. At 2 × 256 a fourth
set no longer fits in shared memory.*

The same tune sweeps the producer's registers, 24 to 56: 432.9 to 436.3 TFLOPS, no difference. Asking TMA
needs almost nothing from its thread.

### 5.3 What is not measured here

None of my kernels copies the same way twice, so I have no number for "the same WGMMA kernel, TMA against
thread copies". The closest pair differs in two ways at once: on an H100 PCIe, an early WGMMA + TMA version of
mlp up (16,384 rows) ran at 217 TFLOPS against `mma_matmul_bf16`'s 153 [2]. That gap is both changes together:
TMA, and WGMMA reading its operands from shared memory itself [9, 11].

## 6. The layout: a swizzle in place of the spare

### 6.1 The bank problem

Shared memory is 32 **banks** of 4 bytes side by side: byte $$b$$ is in bank $$\lfloor b / 4 \rfloor \bmod
32$$. One **level** across all 32 banks is $$32 \times 4 = 128$$ bytes. In one clock each bank gives one word;
two words from the same bank at different levels take two clocks [7].

TMA's tiles have rows of 64 bfloat16s: **128 bytes, exactly one level**. Cut each row into 8 **cells** of 16
bytes: cell $$c$$ of every row sits in banks $$4c \ldots 4c + 3$$. The tensor cores read a tile in **core
matrices** of 8 rows × 16 bytes, the same cell 8 rows down [11]. Plainly stored, all 8 rows' cell $$c$$ are in
the same 4 banks: an **8-way bank conflict**.

The thread copy fixed its own version of this with a spare 16 bytes per row [1]. TMA writes boxes in fixed
layouts, and has a better way.

### 6.2 The rule

TMA's 128-byte swizzle stores **cell $$c$$ of row $$r$$ at slot $$c \oplus (r \bmod 8)$$** of that row, where
$$\oplus$$ is XOR, bit by bit on the 3-bit numbers:

| row | slot 0 | slot 1 | slot 2 | slot 3 | slot 4 | slot 5 | slot 6 | slot 7 |
|---|---|---|---|---|---|---|---|---|
| 0 | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 |
| 1 | c1 | c0 | c3 | c2 | c5 | c4 | c7 | c6 |
| 2 | c2 | c3 | c0 | c1 | c6 | c7 | c4 | c5 |
| 3 | c3 | c2 | c1 | c0 | c7 | c6 | c5 | c4 |
| 4 | c4 | c5 | c6 | c7 | c0 | c1 | c2 | c3 |
| 5 | c5 | c4 | c7 | c6 | c1 | c0 | c3 | c2 |
| 6 | c6 | c7 | c4 | c5 | c2 | c3 | c0 | c1 |
| 7 | c7 | c6 | c5 | c4 | c3 | c2 | c1 | c0 |

*Table 9. One **atom**: 8 rows × 128 bytes = 1,024 bytes, the whole pattern. Row 8 starts it again. Each
entry is which cell sits in that slot.*

**Example.** Row 5, cell 3: $$3 \oplus 5 = 011_2 \oplus 101_2 = 110_2 = 6$$. Cell 3 of row 5 sits in slot 6,
at byte $$5 \times 128 + 6 \times 16 = 736$$ of the atom, banks 24 to 27.

### 6.3 Why it works

**Nothing is lost in a row.** Fix the row, so $$s = r \bmod 8$$ is fixed. XOR with a fixed $$s$$ undoes
itself, $$(c \oplus s) \oplus s = c$$, so two different cells never land in one slot: a row is only shuffled,
still 128 bytes, still one level.

**No bank conflict down a column.** Fix the cell $$c$$ and read it from rows 0 to 7. Its slots are
$$c \oplus 0, \ldots, c \oplus 7$$, and by the same step, $$c \oplus r_1 = c \oplus r_2$$ only if
$$r_1 = r_2$$. So the 8 rows put cell $$c$$ in **8 different slots**: all 32 banks, once each, one clock
instead of 8. And no byte of shared memory is spent on it.

### 6.4 The swizzle as address bits

Write a byte's offset in the tile as $$o = 128\, r + 16\, c + b$$, with $$b = 0 \ldots 15$$ inside its cell:
$$b$$ is bits 0 to 3, $$c$$ bits 4 to 6, and $$r \bmod 8$$ bits 7 to 9. The swizzle changes only bits 4 to 6:

$$
\text{swizzled}(o) = o \oplus \big( \lfloor o / 128 \rfloor \bmod 8 \big) \cdot 16
\qquad \text{bits 4..6 XOR bits 7..9}
$$

**Check:** row 5, cell 3, byte 0: $$o = 688$$; $$\lfloor 688 / 128 \rfloor \bmod 8 = 5$$;
$$688 \oplus 80 = 736$$, Section 6.2's byte. The hardware takes bits 7 to 9 from the shared memory address
itself, so **a tile must start on 1,024 bytes**; started 128 bytes late, its row 0 would be swizzled as row 1.

| rule | why | in my kernels |
|---|---|---|
| a box row is exactly 128 bytes | the pattern's row is one level of banks | 64 bfloat16s, or 128 E4M3s |
| a tile starts on 1,024 bytes | the XOR reads address bits 7 to 9 | the tiles start on `HARDWARE_TMA_SWIZZLE_BYTES_PER_ATOM` |
| up to 256 rows a box | TMA's limit | 64 rows for left, up to 256 for right |
| the reader uses the same swizzle | the tile is stored shuffled | the WGMMA descriptor's swizzle field [11] |

*Table 10. The swizzle's rules. A 64-byte swizzle exists for 64-byte rows (cell $$c$$ at
$$c \oplus (\lfloor r/2 \rfloor \bmod 4)$$).*

## 7. Side by side

| | every thread copies (`mma_matmul_bf16`) | TMA (`wgmma_matmul_bf16`) |
|---|---|---|
| who issues the copy | all 256 threads | one thread |
| instructions for 16 KB | 1,024 loads + 1,024 stores + address math | 2 copies + 1 `expect_tx` |
| registers for the bytes | 16 per thread | none |
| edges of the matrix | an `if` per load | 0s from the tensor map |
| bank conflicts | a spare 16 bytes a row, 25% more shared memory | the swizzle, no spare |
| steps in flight | 1 | as many sets as fit: 3 or 4 |
| who waits, and for what | every thread, for every other, at `__syncthreads()` | each reader, for its own set's bytes |
| the asking thread's registers | (all threads copy) | 40, the rest to the consumers |
| what it needs | any GPU | sm_90: an H100 |

*Table 11. The two ways on one page.*

## 8. When every thread copying is still right

TMA copies **rectangular boxes** of a matrix it was told about before the launch. Thread copies are still
the right tool when the bytes are not a box: a gather of scattered rows (an embedding lookup by token id), a
few bytes, a layout TMA cannot write, or a GPU before Hopper. And a single small copy pays TMA's setup, the
tensor map and the barrier, for little.

## 9. What to remember

1. **The bytes move at the same speed.** Both ways read the same GPU memory; TMA saves the threads' time,
   not the memory's.
2. **Every thread copying** costs 8 instructions and 16 registers a thread a step, address math and edge
   checks in each, a spare per row for the banks, and a `__syncthreads()` for all: one step ahead at most.
3. **TMA**: one thread names a box's corner; the tensor map gives the rest; the bytes go straight to shared
   memory, swizzled, with 0s past the edges.
4. **An mbarrier counts arrivals and bytes**: "full" says a set is in, "empty" says its readers are done, and
   each side waits only for the set it needs.
5. **What it buys is depth.** Free of registers and issue slots, the copy runs 3 or 4 sets ahead: GPT-2's
   head from 297 to 475 TFLOPS on one H100 NVL, with a producer that needs only 40 registers.

## References

1. D. B. Song. *mma.sync, part 1: what it is, every piece of it, and how a matrix gets from GPU memory into its
   registers.* 2026. [/posts/mma-sync/](/posts/mma-sync/)
2. D. B. Song. *nanochat*: LLM training in C and CUDA, every kernel by hand.
   [github.com/ducbachsong/nanochat](https://github.com/ducbachsong/nanochat): `cuda/kernels/cuda_common.h`,
   `cuda/kernels/bf16/wgmma_matmul_bf16.cuh`, `mma_matmul_bf16.cuh`; the timings in
   `cuda/tests/results/H100/2026-11-14/` (`head_bf16_*.txt`, `wgmma_matmul_bf16_*.txt`).
3. NVIDIA. *CUDA Driver API*, Tensor Map Object Management: `cuTensorMapEncodeTiled`.
   [docs.nvidia.com/cuda/cuda-driver-api](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html)
4. NVIDIA. *CUDA C++ Programming Guide*, "Asynchronous Data Copies using the Tensor Memory Accelerator
   (TMA)". [docs.nvidia.com/cuda/cuda-c-programming-guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
5. NVIDIA. *Parallel Thread Execution ISA*: `cp.async.bulk.tensor`, `mbarrier`.
   [docs.nvidia.com/cuda/parallel-thread-execution](https://docs.nvidia.com/cuda/parallel-thread-execution/)
6. NVIDIA. *CUTLASS / CuTe*: `Swizzle<3,4,3>`, the 128-byte swizzle as bits 4..6 XOR 7..9.
   [github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)
7. D. B. Song. *Where a CUDA kernel's numbers live: registers, local, shared, L1, L2 and GPU memory.* 2026.
   [/posts/gpu-memory/](/posts/gpu-memory/)
8. P. Shankhdhar. *Outperforming cuBLAS on H100: a Worklog.* 2024.
   [cudaforfun.substack.com](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)
9. D. B. Song. *mma.sync, part 2: why the tensor cores beat the CUDA cores at a matrix product.* 2026.
   [/posts/mma-vs-fma/](/posts/mma-vs-fma/)
10. D. B. Song. *Flash attention, broken down and rebuilt.* 2026. [/posts/flash-attention/](/posts/flash-attention/)
11. D. B. Song. *WGMMA, broken down.* 2026. [/posts/wgmma/](/posts/wgmma/)
