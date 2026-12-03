---
title: "The WGMMA descriptor, bit by bit: 64 bits that tell the tensor cores where a tile is and how its rows sit"
date: 2026-11-13 12:00
permalink: /posts/wgmma-descriptor/
excerpt: "A WGMMA reads its matrices straight from shared memory, so each one is handed over as a single 64-bit number: the matrix descriptor. It has four fields, the start address, a leading offset, a stride offset and the swizzle, each a run of bits. This note works out why each field has the size and the unit it has, how the fields are packed with shifts and ORs and read back with shifts and masks, and the formula the tensor core uses to turn a descriptor into the address of every 8 x 16-byte core matrix. Then it builds all four descriptors my kernels use (bfloat16 rows of k, bfloat16 turned round, E4M3 in the 128-byte swizzle, E4M3 in the 64-byte swizzle), follows one byte of each to the bank it lands in, and lists what a wrong field does: never a crash, always wrong numbers."
categories:
  - Tensor cores
tags:
  - cuda
  - gpu
  - hopper
  - tensor-cores
  - notes
---

**What this is.** The [WGMMA note](/posts/wgmma/) [1] said that a WGMMA reads A and B from shared memory
"told where by a descriptor", and built one. This note is about that one number: every field, why it is
there, how it is packed, and how the tensor core uses it to find each byte. Then all four descriptors my
kernels build [2], one byte at a time.

A descriptor is easy to get wrong in a way that is hard to see. A wrong field never stops the kernel; the
tensor core reads the wrong bytes and the sums are wrong. So it is worth knowing exactly what each bit
does.

**Sources.** The fields and the layouts are in NVIDIA's PTX manual, "Matrix Descriptor Format" and "Shared
Memory Matrix Layout" in the warpgroup MMA section [3]. The swizzle is the TMA note's [4]; the field numbers
are my `cuda_common.h`'s [2].

* TOC
{:toc}

## 1. What the tensor core needs to know

### 1.1 One operand

One `m64n64k16` WGMMA in bfloat16 reads A $$\{64 \text{ rows}, 16\ k\}$$ and B $$\{64 \text{ columns}, 16\ k\}$$.
Each is 64 lines of 16 values, 32 bytes a line: 2,048 bytes. The tensor core reads it in **core
matrices** of 8 lines × 16 bytes (8 bfloat16s, or 16 E4M3s):

$$
\frac{64 \text{ lines}}{8} \times \frac{32 \text{ bytes}}{16} = 8 \times 2 = 16 \text{ core matrices}
$$

Name them $$(i, j)$$: $$i = 0 \ldots 7$$ down the lines (lines $$8i$$ to $$8i + 7$$), $$j = 0, 1$$ along
$$k$$ (bytes $$16 j$$ to $$16 j + 15$$ of each line).

### 1.2 Four questions

To find every core matrix, the tensor core must be told:

| question | field |
|---|---|
| where does core matrix $$(0, 0)$$ start? | start address |
| how far is $$(i + 1, j)$$ from $$(i, j)$$: the next 8 lines? | stride offset |
| how far is $$(i, j + 1)$$ from $$(i, j)$$: the next 16 bytes of $$k$$? | leading offset |
| inside a core matrix, where is each line, and are its 16 bytes moved? | swizzle |

*Table 1. The four fields, each one answer. The shape (64 lines, 16 values) is not in the descriptor:
the instruction's name gives it.*

## 2. The 64 bits

### 2.1 The fields

| bits | field | unit | width |
|---|---|---|---|
| 0-13 | start address | 16-byte cells | 14 bits |
| 14-15 | (0) | | |
| 16-29 | leading offset | 16-byte cells | 14 bits |
| 30-31 | (0) | | |
| 32-45 | stride offset | 16-byte cells | 14 bits |
| 46-48 | (0) | | |
| 49-51 | base offset | rows of the swizzle pattern | 3 bits |
| 52-61 | (0) | | |
| 62-63 | swizzle | 0 none, 1 128-byte, 2 64-byte, 3 32-byte | 2 bits |

*Table 2. The descriptor (`HARDWARE_WGMMA_DESCRIPTOR_*` in my code). My kernels never set the base offset;
Section 2.4 says why.*

### 2.2 Why 16-byte cells

Every core matrix row is 16 bytes, and TMA writes in 16-byte cells [4]: nothing a WGMMA reads can start
anywhere but on a multiple of 16. So the lowest 4 bits of every address and offset are always 0, and storing
them would waste 4 bits of each field. The fields count cells instead: **byte value / 16**.

### 2.3 Why 14 bits

The address must reach every cell of shared memory. An H100 SM has 228 KB:

$$
\frac{228 \times 1{,}024}{16} = 14{,}592 \text{ cells}
$$

A field of $$n$$ bits holds $$2^n$$ values. $$2^{13} = 8{,}192$$ is too few, $$2^{14} = 16{,}384$$ is
enough: 14 bits. That is `bits_for_values(14592)` in my `cuda_common.h`, which halves the count, rounded
up, until one value is left, and counts the halvings. 14 bits of cells reach
$$2^{14} \times 16 = 262{,}144$$ bytes, 256 KB, so a byte address needs its bits 0 to 17, and the field
holds bits 4 to 17:

$$
\text{start address field} = \big(\text{address} \mathbin{\&} \texttt{0x3FFFF}\big) \gg 4
$$

`0x3FFFF` is 18 ones, $$2^{18} - 1$$: keep bits 0 to 17. $$\gg 4$$ is divide by 16. The offsets can be as
far as any address, so they are 14 bits too.

### 2.4 The base offset

The swizzle reads the **row of its pattern** from the address bits themselves: for the 128-byte swizzle,
bits 7 to 9 [4]. A tile that starts on a multiple of the pattern's size (1,024 bytes for 128-byte) has its
row 0 at pattern row 0, and all is well. A tile that started 3 rows into a pattern would need the tensor
core to be told "add 3": that is the base offset. My tiles are all `alignas(1024)`, so it is always 0.

### 2.5 Packing: shift, then OR

To put value $$v$$ into a field that starts at bit $$s$$, move it up $$s$$ places: $$v \ll s$$, which is
$$v \times 2^s$$. Its bits now sit at $$s$$ and above, and below $$s$$ it is all 0. Then OR it into the
descriptor:

$$
d = a \;\vert\; (\ell \ll 16) \;\vert\; (\sigma \ll 32) \;\vert\; (w \ll 62)
$$

for address $$a$$, leading offset $$\ell$$, stride offset $$\sigma$$, swizzle $$w$$. As long as each value fits
its width ($$a, \ell, \sigma < 2^{14}$$, $$w < 4$$), the four runs of bits never overlap, so the ORs never meet
a 1 already there, and OR gives the same number as +.

**Reading a field back** undoes it: shift down, then keep its width:

$$
\text{field} = (d \gg s) \mathbin{\&} (2^{\text{width}} - 1)
$$

### 2.6 Decoding one

Take `0x4000004000010200`, the WGMMA note's descriptor [1]:

| field | $$(d \gg s) \mathbin{\&} \text{mask}$$ | value | meaning |
|---|---|---|---|
| start address | $$d \mathbin{\&} \texttt{0x3FFF}$$ | `0x200` = 512 | byte $$512 \times 16 = 8{,}192$$ |
| leading offset | $$(d \gg 16) \mathbin{\&} \texttt{0x3FFF}$$ | 1 | 16 bytes (not used here: Section 3.2) |
| stride offset | $$(d \gg 32) \mathbin{\&} \texttt{0x3FFF}$$ | `0x40` = 64 | 1,024 bytes to the next 8 lines |
| base offset | $$(d \gg 49) \mathbin{\&} 7$$ | 0 | the tile starts on a pattern |
| swizzle | $$d \gg 62$$ | 1 | 128-byte |

*Table 3. One descriptor read back. In hex each field is easy to see: `4` at the top is $$01_2$$ in bits 62-63;
`40` at bits 32 and up; `1` at bit 16; `200` at the bottom.*

## 3. From a descriptor to every address

### 3.1 With no swizzle: both offsets used

Start with the plain case, swizzle 0, to see what the offsets mean. Here each core matrix is **128
contiguous bytes**: its 8 lines of 16 bytes one after another. The descriptor places them:

$$
\text{core matrix } (i, j) \text{ starts at } \; a + i \cdot \sigma + j \cdot \ell
\qquad \text{line } q \text{ of it at } + 16\, q
$$

with $$a$$, $$\sigma$$, $$\ell$$ in bytes (field × 16). For example, core matrices stored two along $$k$$
then down, $$\ell = 128$$ and $$\sigma = 256$$: core matrix $$(3, 1)$$ is at $$a + 768 + 128$$.

This layout has no bank conflicts either (a core matrix is 128 contiguous bytes, all 32 banks once). My
kernels do not use it because of how the tile gets there: a TMA box is copied row by row, and rows here
would be only 16 bytes, one copy per 8 values. With a swizzle, a box row is the whole 128 bytes.

### 3.2 With the 128-byte swizzle: K-major

A K-major tile in the 128-byte swizzle has lines of 128 bytes, 64 bfloat16s of $$k$$ each, as TMA wrote it.
The 8 lines of a core matrix are now 128 bytes apart, and the next 16 bytes of $$k$$ are simply the next
cell of the same line. So:

$$
\text{line } q \text{ of core matrix } (i, j): \quad
\text{plain} = a + i \cdot \sigma + 128\, q + 16\, j,
\qquad
\text{byte read} = \text{plain} \oplus \Big(\big\lfloor \tfrac{\text{plain}}{128} \big\rfloor \bmod 8\Big) \cdot 16
$$

The step along $$k$$ is fixed at 16 bytes by the pattern, not by $$\ell$$: that is why the leading offset is
**not used** in this mode (my kernels write 1, a harmless value). The stride offset is the jump to the next
8 lines: one atom, $$8 \times 128 = 1{,}024$$ bytes, 64 cells.

### 3.3 The 64-byte swizzle

The same, with lines of 64 bytes (4 cells): the pattern is 8 lines × 64 bytes = 512 bytes, and the XOR uses
2 bits. In address bits: bits 4-5 XOR bits 7-8.

$$
\text{plain} = a + i \cdot \sigma + 64\, q + 16\, j,
\qquad
\text{byte read} = \text{plain} \oplus \Big(\big\lfloor \tfrac{\text{plain}}{128} \big\rfloor \bmod 4\Big) \cdot 16
$$

For line $$q$$ at offset $$64q$$, $$\lfloor 64q / 128 \rfloor = \lfloor q/2 \rfloor$$: cell $$c$$ of line $$q$$ sits
in slot $$c \oplus (\lfloor q/2 \rfloor \bmod 4)$$, as `cuda_common.h` says. The stride offset is
$$8 \times 64 = 512$$ bytes, 32 cells.

### 3.4 The modes side by side

| swizzle field | line length | pattern | step along $$k$$ | stride offset (to 8 lines on) | leading offset |
|---|---|---|---|---|---|
| 0, none | 16 bytes | none | $$\ell$$ | $$\sigma$$ | used |
| 3, 32-byte | 32 bytes | 8 × 32 = 256 bytes | 16 bytes, in the pattern | $$8 \times 32 = 256$$ | not used* |
| 2, 64-byte | 64 bytes | 512 bytes | 16 bytes, in the pattern | 512 | not used* |
| 1, 128-byte | 128 bytes | 1,024 bytes | 16 bytes, in the pattern | 1,024 | not used* |

*Table 4. The four modes for a K-major tile. \*Needed only when one WGMMA's $$k$$ is wider than a line. For
bfloat16 and E4M3 it is 32 bytes, which fits in every swizzled line, so none of my kernels needs it.*

## 4. The four descriptors my kernels build

### 4.1 bfloat16, K-major, 128-byte: the matrix product and $$Q K^\top$$

`wgmma_matmul_bf16_descriptor` [2], used for both tiles of the matrix product and for $$Q$$ and $$K$$ in flash
attention. A tile $$\{64 \text{ lines}, 64\ k\}$$, 8 KB, at shared byte 8,192:

| field | value |
|---|---|
| start address | $$8{,}192 / 16 = 512$$ |
| leading offset | 1 |
| stride offset | $$1{,}024 / 16 = 64$$ |
| swizzle | 1 |
| descriptor | `0x4000004000010200` |

*Table 5. Descriptor 1. A step's 4 WGMMAs add 32 bytes each to the start: 512, 514, 516, 518.*

**Following one byte.** The third WGMMA (values $$k = 32$$ to 47, start $$8{,}192 + 64$$), core matrix
$$(3, 1)$$, line 5: that is tile line $$3 \times 8 + 5 = 29$$, values 40 to 47.

$$
\begin{aligned}
\text{plain} &= 8{,}256 + 3 \times 1{,}024 + 128 \times 5 + 16 \times 1 = 11{,}984 \\
\lfloor 11{,}984 / 128 \rfloor \bmod 8 &= 93 \bmod 8 = 5 \\
\text{byte read} &= 11{,}984 \oplus 80 = 11{,}904
\end{aligned}
$$

$$11{,}984 - 8{,}192 = 3{,}792 = 29 \times 128 + 80$$: line 29, cell 5 (values 40 to 47), plain. Read at
$$11{,}904 - 8{,}192 = 3{,}712 = 29 \times 128 + 0$$: slot 0. TMA put it there:
$$5 \oplus (29 \bmod 8) = 5 \oplus 5 = 0$$. The two sides agree.

### 4.2 bfloat16, MN-major, 128-byte: a turned tile, and $$P V$$

The same function and the same number; what changes is the WGMMA's **transpose bit** for that side [1].
Then the tile's 128-byte rows are 64 lines at one $$k$$, and the roles of the two directions swap:

| | K-major (4.1) | MN-major |
|---|---|---|
| a 128-byte row | 64 values of $$k$$, one line | 64 lines, one $$k$$ |
| a core matrix | 8 lines × 8 values of $$k$$ | 8 values of $$k$$ × 8 lines |
| inside the pattern | the next 8 values of $$k$$ | the next 8 lines |
| stride offset: one atom on | the next 8 lines | the next 8 values of $$k$$ |
| leading offset | not used | the next 64 lines: not used, a row holds all 64 |
| next WGMMA's 16 values of $$k$$ | +32 bytes | +16 rows = +2,048 bytes |

*Table 6. Descriptor 2: the same 64 bits as descriptor 1, read the other way round because of the
transpose bit. In flash attention's $$P V$$, $$V$$'s tile is read so; the 4 WGMMAs start at 512, 640, 768,
896 cells.*

### 4.3 E4M3, K-major, 128-byte: the 8-bit matrix product

`wgmma_matmul_8bit_descriptor` [2]. An E4M3 is 1 byte, so a 128-byte line is 128 values of $$k$$, and one
WGMMA `m64n64k32` takes 32 of them: still 32 bytes. Every field is descriptor 1's:

| field | value |
|---|---|
| start address, leading, stride, swizzle | as Table 5 |
| WGMMAs per 128-byte line | $$128 / 32 = 4$$, each +32 bytes |

*Table 7. Descriptor 3. A descriptor counts bytes, not values: the same bits serve bfloat16 and E4M3. Only
the instruction's type says how to read the bytes. FP8 WGMMA has no transpose bit, so an E4M3 tile is
always K-major.*

### 4.4 E4M3, K-major, 64-byte: 8-bit flash attention

`attention_8bit_descriptor` [2]. A head row of 64 values is 64 bytes in E4M3, so TMA writes the
$$\{64 \text{ tokens}, 64\}$$ tile in the **64-byte** swizzle (a 128-byte box row would need 128 values). At
shared byte 4,096:

| field | value | shifted |
|---|---|---|
| start address | $$4{,}096 / 16 = 256$$ | `0x0000000000000100` |
| leading offset | 1 | `0x0000000000010000` |
| stride offset | $$8 \times 64 / 16 = 32$$ | `0x0000002000000000` |
| swizzle | 2 | `0x8000000000000000` |
| descriptor | | **`0x8000002000010100`** |

*Table 8. Descriptor 4. Two WGMMAs per 64-byte row, the second at +32 bytes (address 258).*

**No bank conflict, checked.** A core matrix is cell $$c$$ of lines $$q = 0 \ldots 7$$. With 64-byte lines,
two lines share one 128-byte level of the banks: line $$q$$ is in half $$q \bmod 2$$ of level
$$\lfloor q/2 \rfloor$$, at slot $$c \oplus \lfloor q/2 \rfloor$$:

| line $$q$$ | half | slot ($$c = 0$$) | banks |
|---|---|---|---|
| 0 | 0 | 0 | 0-3 |
| 1 | 1 | 0 | 16-19 |
| 2 | 0 | 1 | 4-7 |
| 3 | 1 | 1 | 20-23 |
| 4 | 0 | 2 | 8-11 |
| 5 | 1 | 2 | 24-27 |
| 6 | 0 | 3 | 12-15 |
| 7 | 1 | 3 | 28-31 |

*Table 9. Cell 0 down a 64-byte atom: the 4 even lines take the 4 slots of the low half, the 4 odd lines of
the high half, all 32 banks once. Any other $$c$$ gives the slots in another order.*

### 4.5 All four

| | descriptor | swizzle | stride offset | step along $$k$$ per WGMMA | transpose |
|---|---|---|---|---|---|
| 1. bf16 K-major | `0x4000004000010200` (at 8,192) | 128-byte | 64 cells | +2 cells | 0 |
| 2. bf16 MN-major | the same | 128-byte | 64 cells | +128 cells | 1 |
| 3. E4M3 K-major | the same | 128-byte | 64 cells | +2 cells | none |
| 4. E4M3 64-byte | `0x8000002000010100` (at 4,096) | 64-byte | 32 cells | +2 cells | none |

*Table 10. The descriptors in my kernels. Three of the four are one function.*

## 5. Cheaper: add to the descriptor

The start address is the lowest field. So moving the tile start by 32 bytes is adding 2 to the whole
64-bit descriptor:

$$
d(a + 32) = d(a) + 2
\qquad \text{as long as the address field does not pass } 2^{14} - 1
$$

because adding 2 to the low 14 bits changes nothing above them unless they carry out, and a tile in shared
memory never reaches the top of the 256 KB the field can count. My kernels build each descriptor from the
pointer, a handful of integer instructions per WGMMA; building it once per tile and adding 2 (or 128 for a
turned tile) is the same number with less work.

## 6. When a field is wrong

| mistake | what the tensor core does | what you see |
|---|---|---|
| address not divided by 16 | reads 16 times further on | garbage, or the wrong tile |
| stride offset 128 B (a row) instead of 1,024 (8 rows) | core matrix $$i$$ comes from line $$i$$, not $$8i$$ | sums mixing the wrong lines |
| swizzle 0 on a tile TMA swizzled | reads the cells where they would be unswizzled | every line but those with $$r \bmod 8 = 0$$ shuffled along $$k$$ |
| swizzle 1 on a 64-byte tile | reads 128-byte lines and the 128-byte pattern | lines and cells both from the wrong places |
| tile not on 1,024 bytes, base offset 0 | XOR uses the wrong pattern row | every line shuffled wrongly |
| transpose bit not matching the tile | reads $$k$$ as lines and lines as $$k$$ | the product of a turned matrix |

*Table 11. Wrong fields. None of them faults: the addresses all stay in shared memory. A test against a
reference product is the only way to catch them.*

## 7. What to remember

1. **A descriptor answers four questions**: where the tile starts, how far to the next 8 lines (stride
   offset), how far to the next 16 bytes of $$k$$ (leading offset), and which swizzle.
2. **Everything counts 16-byte cells**, so 14 bits reach all 228 KB of shared memory:
   $$(\text{address} \mathbin{\&} \texttt{0x3FFFF}) \gg 4$$.
3. **Pack with shift and OR, unpack with shift and mask.** `0x4000004000010200`: swizzle 1, stride 64,
   leading 1, start 512.
4. **In a swizzled mode the step along $$k$$ is inside the pattern**, so the leading offset is not used and the
   stride offset is one pattern: 1,024 bytes for 128-byte lines, 512 for 64-byte.
5. **The tensor core swizzles the plain address with the same XOR TMA used**, so the kernel speaks only in
   plain addresses, and a tile must start on its pattern.
6. **A descriptor counts bytes, not values**: bfloat16 and E4M3 share it; the transpose bit, not the
   descriptor, says a tile is turned.

## Symbols

| symbol | meaning |
|---|---|
| $$d$$ | the descriptor: one 64-bit number |
| $$a$$ | where the tile starts in shared memory, in bytes (the field holds it ÷ 16) |
| $$\ell$$ | the leading offset: from one core matrix to the next along $$k$$ |
| $$\sigma$$ | the stride offset: from one core matrix to the next 8 lines down |
| $$w$$ | the swizzle mode, 0 to 3 |
| $$v, s$$ | a value put into a field, and the bit that field starts at (Section 2) |
| $$n$$ | a field's width in bits: it holds $$2^n$$ values (Section 2) |
| $$i, j$$ | a core matrix's place in the tile: $$i$$ down the lines, $$j$$ along $$k$$ |
| $$q$$ | a line of a core matrix, 0 to 7 |
| $$c$$ | a 16-byte cell of a line |
| $$r$$ | a line of the tile (Table 11) |
| $$k$$ | the summed index of the product |
| $$Q, K, P, V$$ | flash attention's queries, keys, weights and values |
| $$\top$$ | transposed: a matrix turned round, its rows made its columns |
| $$\oplus$$ | XOR, bit by bit: each bit of the result is 1 where the two numbers' bits differ |
| $$\bmod$$ | the remainder after a division: 13 mod 8 = 5 |
| $$\ll$$ | shifted up by that many bits: the same as multiplying by 2 that many times |
| $$\gg$$ | shifted down by that many bits: the same as dividing by 2 that many times, dropping the remainder |
| $$\&$$ | AND, bit by bit: each bit of the result is 1 where both numbers' bits are 1 |
| $$\vert$$ | OR, bit by bit: each bit of the result is 1 where either number's bit is 1 |
| $$\lfloor, \rfloor$$ | rounded down to a whole number: ⌊7 / 4⌋ = 1 |

*Table 12. The symbols of the formulas.*

## References

1. D. B. Song. *WGMMA, broken down.* 2026. [/posts/wgmma/](/posts/wgmma/)
2. D. B. Song. *gpt2-small*, branch `c-cuda-trainer`: `llmc/kernels/cuda_common.h`,
   `llmc/kernels/bf16/wgmma_matmul_bf16.cuh`, `llmc/kernels/8bit/wgmma_matmul_8bit.cuh`,
   `llmc/kernels/8bit/attention_flash_8bit.cuh`.
   [github.com/ducbachsong/gpt2-small](https://github.com/ducbachsong/gpt2-small/tree/c-cuda-trainer)
3. NVIDIA. *Parallel Thread Execution ISA*, "Asynchronous Warpgroup Level Matrix Multiply-Accumulate
   Instructions": "Matrix Descriptor Format" and "Shared Memory Matrix Layout".
   [docs.nvidia.com/cuda/parallel-thread-execution](https://docs.nvidia.com/cuda/parallel-thread-execution/)
4. D. B. Song. *TMA against every thread: two ways to copy a tile into shared memory.* 2026. [/posts/tma/](/posts/tma/)
