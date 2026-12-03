---
title: "Flash attention, broken down and rebuilt: the softmax a tile at a time, one number per row, and a backward without the weights"
date: 2026-11-13
permalink: /posts/flash-attention/
excerpt: "The attention note kept the weights A, 201 MB per layer, so the backward could read them. Flash attention never writes them. This note derives the three facts that make that possible: the softmax of a row can be worked out a tile of keys at a time, by moving the old sums onto each new max with one factor exp(m_old − m_new); one number per row, logsumexp = m + ln S, is enough to make every weight again as exp(s − logsumexp); and the softmax backward's only row sum is row_dot = dy · y, which needs no weight at all. Then it cuts the four backward products into tiles of 64 and shows which sums each block owns, why one kernel takes dk and dv and another dq with no atomics, and why the causal mask skips 120 of the 256 tiles. The 3-token example of the attention note goes through every step, with tiles of 2."
categories:
  - Backward passes
tags:
  - attention
  - flash-attention
  - softmax
  - backpropagation
  - gpt-2
  - notes
---

**What this is.** The [attention backward note](/posts/attention-backward/) [1] ended with a cost. The
backward needs the weights $$A$$, so the forward keeps them: $$T \times T$$ numbers per head, 201 MB per
layer in float for 4 sequences of 1024 tokens. FlashAttention [2, 3] never writes $$A$$ at all, not even
for a moment. It keeps **one number per row** instead, 197 KB per layer, and gives the same output and the
same gradients, up to rounding. Nothing is approximated.

That sounds impossible at first: the softmax needs the whole row's max and sum before it can make a single
weight, and the backward needs every weight. This note shows why it is possible, in three facts, each
derived by hand:

| fact | what it says | where |
|---|---|---|
| **R1. the online softmax** | a row's softmax and mix can be worked out a tile of keys at a time: when the max grows, multiply what you have by $$\exp(m_\text{old} - m_\text{new})$$ | Section 3 |
| **R2. logsumexp** | one number per row, $$\text{lse}_t = m_t + \ln S_t$$, makes every weight again: $$a_{tj} = \exp(s_{tj} - \text{lse}_t)$$ | Section 4 |
| **R3. row_dot from the output** | the softmax backward's row sum is $$\text{row\_dot}_t = dy_t \cdot y_t$$: no weight needed | Section 5 |

*Table 1. The three facts. R1 is the forward; R2 and R3 are what let the backward run without $$A$$.*

Then it **rebuilds** the kernels from them: the forward in tiles (Section 6), the backward in tiles
(Section 7), and what it costs (Section 8). The 3-token head of the attention note goes through every
step, with tiles of 2 tokens so that one row needs two tiles.

**Sources.** The attention math is the attention note's [1]; its steps F1 to F6, B1 to B9 and C1, C2 are
used here by name. The online softmax is from Milakov and Gimelshein [4] and was first used for attention
by Rabe and Staats [5]; the tiling, logsumexp and the backward are FlashAttention's [2], and the order of the
loops FlashAttention-2's [3]. The kernel is my GPT-2 trainer's `attention_flash_bf16.cuh` [6].

* TOC
{:toc}

## 1. What we start from

### 1.1 The steps, from the attention note

For one head of one sequence, token $$t$$ looks at the tokens $$j \le t$$ [1]:

$$
\begin{aligned}
&\text{F2:} \qquad s_{tj} = \frac{q_t \cdot k_j}{\sqrt{d}} && \text{the score of token } j \text{ for token } t \\
&\text{F4:} \qquad m_t = \max_{j \le t} s_{tj}, \quad e_{tj} = \exp(s_{tj} - m_t), \quad S_t = \sum_{j \le t} e_{tj}, \quad a_{tj} = \frac{e_{tj}}{S_t} && \text{softmax over the row} \\
&\text{F5:} \qquad y_t = \sum_{j \le t} a_{tj}\, v_j && \text{the mix}
\end{aligned}
$$

and the backward, rebuilt in the attention note's C1 and C2:

$$
\begin{aligned}
&\text{B2:} \qquad da_{tj} = dy_t \cdot v_j &
&\text{B3:} \qquad dv_j = \sum_{t \ge j} a_{tj}\, dy_t \\
&\text{C1:} \qquad ds_{tj} = a_{tj}\,\big(da_{tj} - \text{row\_dot}_t\big), \quad \text{row\_dot}_t = \sum_{k \le t} a_{tk}\, da_{tk} & & \\
&\text{B7:} \qquad dq_t = \frac{1}{\sqrt{d}} \sum_{j \le t} ds_{tj}\, k_j &
&\text{B8:} \qquad dk_j = \frac{1}{\sqrt{d}} \sum_{t \ge j} ds_{tj}\, q_t
\end{aligned}
$$

### 1.2 The names

New names only; the rest are the attention note's Table 2 [1].

| symbol | meaning | in GPT-2 small |
|---|---|---|
| $$B_t$$ | tile size: tokens per tile, for queries and for keys | 64 (`FLASH_TILE`) |
| $$n$$ | tiles per sequence: $$T / B_t$$ | $$1024 / 64 = 16$$ |
| $$Q_i, K_j, V_j, dY_i$$ | tile $$i$$ or $$j$$ of $$Q$$, $$K$$, $$V$$, $$dY$$: $$B_t$$ rows of $$d$$ | `{64, 64}` each |
| $$S_{ij}, A_{ij}, dS_{ij}$$ | the $$\{B_t, B_t\}$$ piece of $$S$$, $$A$$ or $$dS$$ at query tile $$i$$, key tile $$j$$ | `{64, 64}`, only in registers |
| $$m^{(r)}_t, S^{(r)}_t, o^{(r)}_t$$ | row $$t$$'s running max, running sum and running (not yet divided) output after $$r$$ key tiles | one, one, $$d$$ per row |
| $$c$$ | the correction factor $$\exp(m_\text{old} - m_\text{new})$$ | one per row per tile |
| $$\text{lse}_t$$ | logsumexp of row $$t$$: $$m_t + \ln S_t$$ | one float per row |
| $$o$$ | the running output, not yet divided: $$o^{(r)}$$ without its indices, $$o_t$$ row $$t$$'s | $$d$$ per row |
| $$r$$ | key tiles seen so far (Section 3.2) | 1 .. 16 |
| $$J, J_r$$ | the set of keys row $$t$$ has seen after $$r$$ tiles (Section 3.2); $$J_\text{new}$$ the tile that comes in, and in Section 7, $$J$$ is a key tile | — |
| $$\tilde m, m'$$ | a new tile's own max, and the max with it, $$\max(m, \tilde m)$$; $$m_\text{old}$$ and $$m_\text{new}$$ in the correction factor are $$m$$ and $$m'$$ (Section 3.3) | one per row per tile |
| $$P, P_{ij}$$ | a tile of weights not yet divided by the sum, $$\exp(S_{ij} - m')$$ (Section 6) | `{64, 64}`, in registers |
| $$i$$ | a query tile, $$0 \ldots n - 1$$: $$t \in i$$ are its tokens | — |
| $$T, t, j, k$$ | from the attention note [1]: tokens per sequence; the token that looks, a row; a token it looks at, $$j \le t$$, a column; $$k$$ another such column, as in $$a_{tk}$$ | 1024 |
| $$d$$ | head size: columns per head [1] | 64 |
| $$da$$ | short for $$\partial L / \partial a$$, for any value $$a$$ [1]; so $$dy$$, $$dS_{ij}$$ | — |
| $$L$$ | the loss: one number, how wrong the model is [1] | 1 |
| $$q, k, v, y$$ | one token's query, key, value and the head's output, rows of $$d$$ [1]. In $$a_{tk}$$ and $$s_{tk}$$, $$k$$ is a column instead | $$d$$ each |
| $$Q, K, V, Y, A$$ | one head's $$q$$, $$k$$, $$v$$, $$y$$ rows stacked as matrices, and its weights as a $$T \times T$$ matrix [1] | `{1024, 64}`, $$A$$ `{1024, 1024}` |
| $$s, a, e$$ | one pair's score, weight, and $$\exp(s - m)$$ (F2, F4) [1] | one per pair $$j \le t$$ |
| $$m, S, m_t, S_t$$ | a row's max and its sum of $$e$$ (F4), or in Sections 3 and 6 the running ones. With two tile indices, $$S_{ij}$$, and in $$dS$$, $$S$$ is the scores instead | one per row |
| $$x$$ | any number, in the rule $$\exp(x + y) = \exp(x)\, \exp(y)$$ (Section 3.3), where $$y$$ is any number too, not the output | — |
| $$\exp$$ | the exponential function: e, 2.718..., raised to the power of the input | — |
| $$\ln$$ | the natural logarithm: the inverse of exp | — |
| $$\max$$ | the largest of the values listed, or of all the values the index under it runs over | — |
| $$\partial$$ | partial derivative: how much one number changes when one of its inputs changes and all the others are held still | — |
| $$\top$$ | transposed: a matrix turned round, its rows made its columns | — |
| $$\infty$$ | infinity: larger than every number | — |
| $$\odot$$ | the elementwise product: two tensors of the same shape multiplied value by value | — |
| $$\mathrel{+}=$$ | add onto: the left side becomes itself plus the right side | — |

*Table 2. The new names, then those the attention note [1] defines. A capital $$S$$ with two tile indices, $$S_{ij}$$, is a tile of scores; with one
token index, $$S_t$$, it is still a row's sum of $$e$$.*

### 1.3 The running example, now in tiles

The attention note's head of 3 tokens, $$d = 4$$, $$\sqrt{d} = 2$$:

| token | $$q$$ | $$k$$ | $$v$$ | scores $$s_{tj}$$, $$j \le t$$ |
|---|---|---|---|---|
| 0 | 2 0 0 0 | 1 0 0 0 | 1 0 0 0 | 1 |
| 1 | 0 2 0 0 | 0 1 0 0 | 0 1 0 0 | 0, 1 |
| 2 | 2 2 0 0 | 1 1 0 0 | 0 0 1 0 | 1, 1, 2 |

*Table 3. The example [1], with its scores.*

Now cut it into tiles of $$B_t = 2$$ tokens: tile 0 is tokens 0 and 1, tile 1 is token 2 (a short tile; in
GPT-2 every tile is full, since $$1024 = 16 \times 64$$). The answers to check against, from the attention
note:

| | token 0 | token 1 | token 2 |
|---|---|---|---|
| $$a_{tj}$$ | 1 | 0.2689414, 0.7310586 | 0.2119416, 0.2119416, 0.5761169 |
| $$y_t$$ | 1 0 0 0 | 0.2689414 0.7310586 0 0 | 0.2119416 0.2119416 0.5761169 0 |
| $$m_t$$, $$S_t$$ | 1, 1 | 1, 1.3678794 | 2, 1.7357589 |

*Table 4. The forward's answers [1]. Every tiled number below must come back to these.*

For the backward, $$dy_t = [1, 0, 0, 0]$$ for every token, as in the attention note.

## 2. Why not keep $$A$$

### 2.1 Memory

$$A$$ has one number per pair of tokens: $$T \times T$$ per head. The rest of attention's tensors have
$$d$$ per token:

| tensor | per head | 4 sequences x 12 heads, one layer | 12 layers |
|---|---|---|---|
| $$A$$ in float | $$1024 \times 1024 = 1{,}048{,}576$$ values | 201 MB | 2.4 GB |
| $$A$$ in bfloat16 | the same | 101 MB | 1.2 GB |
| $$q$$, $$k$$, $$v$$ (qkv, bfloat16) | $$3 \times 1024 \times 64 = 196{,}608$$ | 19 MB | 226 MB |
| $$\text{lse}$$, float | $$1024$$ | 197 KB | 2.4 MB |

*Table 5. What attention keeps for the backward. $$A$$ is $$T / (3d) = 5.3$$ times all of qkv, and grows
with $$T^2$$: at $$T = 4096$$ it would be 16 times bigger, qkv only 4. lse is $$T$$ times smaller than
$$A$$.*

### 2.2 Bytes moved

The attention note's steps write $$S$$ to memory, read it in the softmax, write $$A$$, read it in F5, and read
it again twice in the backward (B3 and C1). Each of those passes moves every pair's number once. Flash
attention's products read their inputs in tiles and keep $$S_{ij}$$, $$A_{ij}$$ and $$dS_{ij}$$ in
registers, so no $$T \times T$$ tensor ever goes to memory. What it reads instead is the $$K$$ and $$V$$
tiles, again for each query tile: a $$K_j$$ row and a $$V_j$$ row (256 bytes in bfloat16) serve the 64 queries
of the tile, 4 bytes per pair. That is Section 8's count.

## 3. R1: the softmax a tile at a time

### 3.1 The problem

F4 needs $$m_t$$, the max over the whole row, before it can make even one $$e_{tj}$$; then it needs
$$S_t$$, the sum over the whole row, before it can make even one $$a_{tj}$$. A block that holds only
one tile of keys at a time sees neither. The way out is to work with the max **of what has been seen so
far**, and fix everything up when a bigger one comes.

### 3.2 What to keep while walking

Say the keys come in tiles, and after $$r$$ of them row $$t$$ has seen the set $$J_r$$ of keys. Keep three
things, defined on what has been seen:

$$
\begin{aligned}
m^{(r)} &= \max_{j \in J_r} s_{tj} && \text{the max so far} \\
S^{(r)} &= \sum_{j \in J_r} \exp\big(s_{tj} - m^{(r)}\big) && \text{the sum so far, on today's max} \\
o^{(r)} &= \sum_{j \in J_r} \exp\big(s_{tj} - m^{(r)}\big)\, v_j && \text{the mix so far, not yet divided: } d \text{ numbers}
\end{aligned}
$$

(the row index $$t$$ is dropped from $$m$$, $$S$$, $$o$$ in this section: everything is one row). When the
last tile is in, $$J$$ is every key $$j \le t$$, so $$m^{(\text{last})} = m_t$$ and
$$S^{(\text{last})} = S_t$$, F4's, and:

$$
\begin{aligned}
\frac{o^{(\text{last})}}{S^{(\text{last})}} &= \frac{1}{S_t} \sum_{j \le t} \exp(s_{tj} - m_t)\, v_j
  && \text{the definitions, at the end} \\
  &= \sum_{j \le t} \frac{e_{tj}}{S_t}\, v_j
  && e_{tj} = \exp(s_{tj} - m_t) \text{ (F4); } 1/S_t \text{ is the same for every term, so it goes inside the sum} \\
  &= \sum_{j \le t} a_{tj}\, v_j = y_t
  && a_{tj} = e_{tj} / S_t \text{ (F4), then F5}
\end{aligned}
$$

So if the three can be kept up to date tile by tile, **one division at the end gives $$y_t$$**. Nothing
about the order or size of the tiles enters.

### 3.3 Adding one tile: the correction factor

A new tile of keys $$J_\text{new}$$ comes in. Its own max is $$\tilde m = \max_{j \in J_\text{new}} s_{tj}$$,
and the new max over everything seen is

$$
m' = \max\big(m, \tilde m\big)
\qquad \text{the max of a union is the max of the two maxes}
$$

The new sum, by its definition, is over both the old keys and the new ones, on the new max:

$$
S' = \sum_{j \in J_\text{old}} \exp(s_{tj} - m') + \sum_{j \in J_\text{new}} \exp(s_{tj} - m')
\qquad \text{a sum over a union of two sets that do not overlap: the two parts added}
$$

The second part is new work: the new tile's scores, each on $$m'$$. The first part was already worked out,
but on the old max $$m$$, not $$m'$$. It can be moved onto $$m'$$ without seeing the old scores again. Write
the exponent as the old exponent plus a shift:

$$
s_{tj} - m' = (s_{tj} - m) + (m - m')
\qquad \text{add } m \text{ and take it away again}
$$

and use the rule for exp of a sum, $$\exp(x + y) = \exp(x)\, \exp(y)$$:

$$
\begin{aligned}
\sum_{j \in J_\text{old}} \exp(s_{tj} - m') &= \sum_{j \in J_\text{old}} \exp(s_{tj} - m)\, \exp(m - m')
  && \exp(x + y) = \exp x \cdot \exp y \\
  &= \exp(m - m') \sum_{j \in J_\text{old}} \exp(s_{tj} - m)
  && \exp(m - m') \text{ has no } j \text{: the same factor in every term, taken out} \\
  &= \exp(m - m')\, S
  && \text{the old sum, by its definition}
\end{aligned}
$$

Call the factor $$c = \exp(m - m')$$. The same three lines with $$v_j$$ in every term give the old mix moved
onto $$m'$$: $$c\, o$$. So adding a tile is:

$$
\boxed{\;
\begin{aligned}
m' &= \max(m, \tilde m), \qquad c = \exp(m - m') \\
S' &= c\, S + \sum_{j \in J_\text{new}} \exp(s_{tj} - m') \\
o' &= c\, o + \sum_{j \in J_\text{new}} \exp(s_{tj} - m')\, v_j
\end{aligned}
\;}
$$

**What $$c$$ is.** $$m' \ge m$$, so $$m - m' \le 0$$ and $$0 < c \le 1$$: the old sums only ever shrink, so
nothing can overflow. If the new tile has no bigger score, $$m' = m$$ and $$c = \exp(0) = 1$$: nothing
changes, the new terms are just added. Before the first tile, nothing has been seen: $$m = -\infty$$,
$$S = 0$$, $$o = 0$$, and $$c = \exp(-\infty) = 0$$ makes the first tile start from nothing, whatever is
in $$S$$ and $$o$$.

**Why it is exact.** Every line above is an equality: no term is dropped and nothing is rounded but the
float arithmetic itself. A row cut into 16 tiles gives the same $$y_t$$ as the row in one piece.

### 3.4 The example: token 2's row in two tiles

Token 2's scores are $$s_{20} = 1$$, $$s_{21} = 1$$ (key tile 0) and $$s_{22} = 2$$ (key tile 1).

**Key tile 0** (keys 0, 1). Start: $$m = -\infty$$, $$S = 0$$, $$o = 0$$.

| quantity | working | value |
|---|---|---|
| $$\tilde m$$ | $$\max(1, 1)$$ | 1 |
| $$m'$$ | $$\max(-\infty, 1)$$ | 1 |
| $$c$$ | $$\exp(-\infty - 1)$$ | 0 |
| new terms | $$\exp(1 - 1),\ \exp(1 - 1)$$ | 1, 1 |
| $$S'$$ | $$0 \times 0 + 1 + 1$$ | 2 |
| $$o'$$ | $$0 + 1 \cdot v_0 + 1 \cdot v_1$$ | 1 1 0 0 |

*Table 6. After key tile 0. If the row stopped here, $$o / S = [0.5, 0.5, 0, 0]$$: the softmax of two equal
scores. But it does not stop here.*

**Key tile 1** (key 2). Start: $$m = 1$$, $$S = 2$$, $$o = [1, 1, 0, 0]$$.

| quantity | working | value |
|---|---|---|
| $$\tilde m$$ | $$s_{22}$$ | 2 |
| $$m'$$ | $$\max(1, 2)$$ | 2: **the max grew** |
| $$c$$ | $$\exp(1 - 2)$$ | 0.3678794 |
| new term | $$\exp(2 - 2)$$ | 1 |
| $$S'$$ | $$0.3678794 \times 2 + 1$$ | 1.7357589 |
| $$o'$$ | $$0.3678794 \times [1, 1, 0, 0] + 1 \cdot v_2$$ | 0.3678794 0.3678794 1 0 |

*Table 7. After key tile 1. $$S' = 1.7357589$$ is F4's $$S_2$$ (Table 4).*

**The end.** $$y_2 = o / S = [0.3678794, 0.3678794, 1, 0] / 1.7357589 = [0.2119416, 0.2119416, 0.5761169, 0]$$:
Table 4's $$y_2$$.

**What $$c$$ did.** After tile 0, keys 0 and 1 held $$e = 1$$ each, on max 1. On the true max 2 they should
be $$\exp(1 - 2) = 0.3678794$$ each: F4's $$e_{20}$$ and $$e_{21}$$ in the attention note's Table 4. One
multiply by $$c$$ fixed both, and their share of $$o$$ with them, without looking at $$s_{20}$$ or
$$s_{21}$$ again.

**Tokens 0 and 1** are in query tile 0, so they need only key tile 0 (Section 6.2). Token 1: $$m = 1$$, new
terms $$\exp(0 - 1) = 0.3678794$$ and $$\exp(1 - 1) = 1$$, $$S = 1.3678794$$, $$o = [0.3678794, 1, 0, 0]$$,
$$y_1 = o / S = [0.2689414, 0.7310586, 0, 0]$$. Token 0: key 1 is after it, masked to $$-\infty$$, so its
term is $$\exp(-\infty) = 0$$: $$m = 1$$, $$S = 1$$, $$y_0 = v_0$$. Both are Table 4's.

## 4. R2: one number per row makes every weight again

### 4.1 From two numbers to one

At the end of the walk, each row has $$m_t$$ and $$S_t$$, and every weight is

$$
a_{tj} = \frac{e_{tj}}{S_t} = \frac{\exp(s_{tj} - m_t)}{S_t}
\qquad \text{F4}
$$

So keeping $$m_t$$ and $$S_t$$, two floats per row, is already enough for the backward to make any
$$a_{tj}$$ again from $$s_{tj}$$, which it can work out from $$q_t$$ and $$k_j$$. They fold into one number.
Write $$S_t$$ as an exp, $$S_t = \exp(\ln S_t)$$ (exp and ln undo each other), and use
$$\exp(x) / \exp(y) = \exp(x - y)$$:

$$
\begin{aligned}
a_{tj} &= \frac{\exp(s_{tj} - m_t)}{\exp(\ln S_t)}
  && S_t = \exp(\ln S_t) \\
  &= \exp\big(s_{tj} - m_t - \ln S_t\big)
  && \exp x / \exp y = \exp(x - y) \\
  &= \exp\big(s_{tj} - \text{lse}_t\big), \qquad \text{lse}_t = m_t + \ln S_t
  && \text{the two numbers that do not depend on } j \text{, put together}
\end{aligned}
$$

$$
\boxed{\;a_{tj} = \exp(s_{tj} - \text{lse}_t), \qquad \text{lse}_t = m_t + \ln S_t\;}
$$

### 4.2 Why it is called logsumexp

$$\text{lse}_t$$ is the log of the sum of the exps of the row's scores, with no max taken away:

$$
\begin{aligned}
\ln \sum_{j \le t} \exp(s_{tj}) &= \ln \sum_{j \le t} \exp(m_t)\, \exp(s_{tj} - m_t)
  && s = m + (s - m), \text{ then } \exp(x + y) = \exp x \cdot \exp y \\
  &= \ln \Big( \exp(m_t) \sum_{j \le t} e_{tj} \Big)
  && \exp(m_t) \text{ has no } j \text{: taken out of the sum} \\
  &= \ln \exp(m_t) + \ln S_t = m_t + \ln S_t
  && \ln(xy) = \ln x + \ln y
\end{aligned}
$$

The left side is the textbook formula, but it would overflow in float for scores above about 88;
$$m_t + \ln S_t$$ is the same number, worked out safely, since $$1 \le S_t \le T$$.

**It cannot overflow when used either.** $$\text{lse}_t \ge m_t \ge s_{tj}$$ ($$\ln S_t \ge 0$$, because the
max's own term makes $$S_t \ge 1$$), so $$s_{tj} - \text{lse}_t \le 0$$ and every weight made again is at
most 1, as a weight must be.

### 4.3 The example

| row | $$m_t$$ | $$\ln S_t$$ | $$\text{lse}_t$$ | weights made again, $$\exp(s_{tj} - \text{lse}_t)$$ |
|---|---|---|---|---|
| 0 | 1 | $$\ln 1 = 0$$ | 1 | $$\exp(1 - 1) = 1$$ |
| 1 | 1 | $$\ln 1.3678794 = 0.3132617$$ | 1.3132617 | $$\exp(-1.3132617) = 0.2689414$$, $$\exp(-0.3132617) = 0.7310586$$ |
| 2 | 2 | $$\ln 1.7357589 = 0.5514447$$ | 2.5514447 | $$\exp(-1.5514447) = 0.2119416$$ (twice), $$\exp(-0.5514447) = 0.5761169$$ |

*Table 8. R2 in the example: three floats instead of the six weights, and every weight comes back, Table
4's.*

**The price.** The backward must work out $$s_{tj} = q_t \cdot k_j / \sqrt{d}$$ again: F2 is done twice
(Section 8). That is the trade of the whole method: **multiply-adds are cheap, memory is not.**

## 5. R3: row_dot without the weights

### 5.1 The problem

C1 needs, for each row, $$\text{row\_dot}_t = \sum_{k \le t} a_{tk}\, da_{tk}$$: a sum over the whole row
of weights and their gradients. With $$A$$ gone, working that out the plain way would need a whole walk over
the keys, making each $$a_{tk}$$ again with R2 and each $$da_{tk} = dy_t \cdot v_k$$ with B2, just for one
number per row, before C1 could start.

### 5.2 The derivation

Put B2 into the sum and swap the two sums:

$$
\begin{aligned}
\text{row\_dot}_t &= \sum_{k \le t} a_{tk}\, da_{tk}
  && \text{C1's definition} \\
  &= \sum_{k \le t} a_{tk} \sum_{c=1}^{d} dy_t[c]\, v_k[c]
  && \text{B2: } da_{tk} = dy_t \cdot v_k \text{, the dot written as a sum} \\
  &= \sum_{c=1}^{d} \sum_{k \le t} a_{tk}\, dy_t[c]\, v_k[c]
  && a_{tk} \text{ moved inside; a finite sum of products can be added in any order} \\
  &= \sum_{c=1}^{d} dy_t[c] \sum_{k \le t} a_{tk}\, v_k[c]
  && dy_t[c] \text{ has no } k \text{: taken out of the inner sum} \\
  &= \sum_{c=1}^{d} dy_t[c]\, y_t[c]
  && \text{F5, column } c\text{: } y_t[c] = \textstyle\sum_k a_{tk}\, v_k[c]
\end{aligned}
$$

$$
\boxed{\;\text{row\_dot}_t = dy_t \cdot y_t\;}
$$

**What it means.** The inner sum over $$k$$ is exactly the forward's mix: F5 has already added up the
weights times the values, and $$y_t$$ is the result. So $$\text{row\_dot}$$ is $$d = 64$$ multiply-adds per
row, from two rows already in memory ($$y$$ is kept anyway, since the output linear needs it as its input),
instead of $$t + 1$$ weights, up to 1024, made again.

**A tiny case first.** Row 1 has two weights. The plain way, with the attention note's B2 numbers
($$da_{10} = 1$$, $$da_{11} = 0$$):
$$a_{10}\, da_{10} + a_{11}\, da_{11} = 0.2689414 \times 1 + 0.7310586 \times 0 = 0.2689414$$.
The new way: $$dy_1 \cdot y_1 = [1, 0, 0, 0] \cdot [0.2689414, 0.7310586, 0, 0] = 0.2689414$$. The same.

### 5.3 The example

| row | $$dy_t \cdot y_t$$ | attention note, B4's $$\sum_j da_{tj}\, a_{tj}$$ |
|---|---|---|
| 0 | $$1 \times 1 = 1$$ | 1 |
| 1 | $$1 \times 0.2689414 = 0.2689414$$ | 0.2689414 |
| 2 | $$1 \times 0.2119416 = 0.2119416$$ | 0.2119416 |

*Table 9. R3 in the example: the attention note's Table 11, from the output alone.*

### 5.4 Now C1 needs nothing but tiles

Put R2 and R3 into C1. For any query $$t$$ and key $$j$$:

$$
ds_{tj} = \underbrace{\exp\big(s_{tj} - \text{lse}_t\big)}_{a_{tj} \text{ (R2)}}\ \Big(\underbrace{dy_t \cdot v_j}_{da_{tj} \text{ (B2)}} - \underbrace{dy_t \cdot y_t}_{\text{row\_dot}_t \text{ (R3)}}\Big),
\qquad s_{tj} = \frac{q_t \cdot k_j}{\sqrt{d}}
$$

Every factor is either one number per row ($$\text{lse}_t$$, $$\text{row\_dot}_t$$, worked out before) or
made from one query-side row ($$q_t$$, $$dy_t$$) and one key-side row ($$k_j$$, $$v_j$$). So **a block that
holds one tile of queries and one tile of keys can make that tile of $$dS$$ by itself**, with no other
tile. That is what the backward in tiles is built on.

## 6. Rebuilding the forward

### 6.1 One block per query tile

Each block takes one query tile $$Q_i$$ of one head, keeps it in shared memory, and walks the key tiles
$$j = 0, 1, \ldots, i$$. For each, with every product done on the tensor cores:

| step | what | shape | from |
|---|---|---|---|
| 1 | bring $$K_j$$ and $$V_j$$ into shared memory | $$\{64, 64\}$$ each | qkv, by TMA |
| 2 | $$S_{ij} = Q_i K_j^\top / \sqrt{d}$$ | $$\{64, 64\}$$, in registers | F2 |
| 3 | on the diagonal tile ($$j = i$$), $$s_{tk} = -\infty$$ for $$k > t$$ | | F3 |
| 4 | each row's $$\tilde m$$, $$m'$$, $$c$$; $$S$$ and $$o$$ times $$c$$ | one per row | R1 |
| 5 | $$P_{ij} = \exp(S_{ij} - m')$$, its rows added into $$S$$ | $$\{64, 64\}$$, in registers | R1 |
| 6 | $$o \mathrel{+}= P_{ij} V_j$$ | $$\{64, 64\}$$, in registers | R1, F5 |

and at the end, $$y_t = o_t / S_t$$ and $$\text{lse}_t = m_t + \ln S_t$$ are written: $$y$$ straight into the
head's columns of the output (F6), $$\text{lse}$$ as one float per row.

Step 6 is the only place where the not-divided weights $$P_{ij}$$ meet $$V$$: the same product as F5, on a
tile, with $$e$$ in place of $$a$$. It uses $$P_{ij}$$ where step 5 left it, in registers, rounded to
bfloat16 as the next product's left input; it is never stored.

### 6.2 The causal mask, a tile at a time

Query tile $$i$$ holds tokens $$64i$$ to $$64i + 63$$; key tile $$j$$ holds $$64j$$ to $$64j + 63$$. Three
cases:

| key tile | every key against every query of the tile | so |
|---|---|---|
| $$j < i$$ | last key $$64j + 63 < 64i \le$$ first query: every key is before every query | the whole tile is seen: no mask |
| $$j = i$$ | the same tokens on both sides | the staircase, inside the tile: F3 |
| $$j > i$$ | first key $$64j \ge 64i + 64 >$$ last query: every key is after every query | every weight is 0: **the tile is skipped**, not even loaded |

*Table 10. Only the diagonal tile needs a mask. The tiles after it would add $$\exp(-\infty) = 0$$ to $$S$$
and $$0 \cdot v$$ to $$o$$, so leaving them out changes nothing.*

Row $$i$$ of tiles visits $$i + 1$$ tiles, so a head visits $$1 + 2 + \cdots + n = n(n+1)/2$$ of the $$n^2$$:
for GPT-2's $$n = 16$$, **136 of 256**, 53%. The attention note's products work out all 256 and multiply the
masked half by 0.

![Which tiles each kernel visits](/images/flash-attention/fig1-tiles.svg)
*Figure 1. One head's scores in tiles. The forward (left, and Section 7's `query_grad`) gives each block a
row of tiles and walks right up to the diagonal; Section 7's `key_grad` gives each block a column and walks
down from it. The tiles after the diagonal are never loaded.*

**The longest rows first.** Block $$i$$ walks $$i + 1$$ tiles, so the last query tile has 16 times the work
of the first. The kernel starts the blocks in reverse, $$i = n - 1$$ first, so the long ones are not left
for the end with the GPU half empty.

### 6.3 The example, in tiles of 2

| block | key tiles walked | rows | after the walk |
|---|---|---|---|
| query tile 0 (tokens 0, 1) | 0 (diagonal: key 1 masked for token 0) | 0, 1 | $$y_0$$, $$y_1$$; $$\text{lse} = 1,\ 1.3132617$$ |
| query tile 1 (token 2) | 0 (whole), then 1 (diagonal) | 2 | $$y_2$$; $$\text{lse} = 2.5514447$$ (Tables 6, 7) |

*Table 11. The forward in tiles of 2. Query tile 0 never loads key tile 1: token 2's key is after both its
tokens.*

## 7. Rebuilding the backward

### 7.1 Every product, cut into tiles

Each of the backward's products sums over either the keys or the queries. Cut that sum into tiles: a sum
over all $$t$$ is the sum over the tiles of the sum inside each tile (a finite sum can be grouped any way).
For B3, with $$t$$ running over query tile $$i$$ written $$t \in i$$:

$$
dv_j = \sum_{t \ge j} a_{tj}\, dy_t = \sum_{i} \sum_{t \in i} a_{tj}\, dy_t
\qquad \text{the sum over the queries, grouped by query tile}
$$

For all the keys $$j$$ of key tile $$J$$ at once, the inner sum is one tile product: rows of
$$A_{iJ}^\top$$ times $$dY_i$$, exactly as the full $$dV = A^\top dY$$ was in the attention note's C2. The
same for all four:

$$
\boxed{\;
\begin{aligned}
P_{ij} &= \exp\big(Q_i K_j^\top / \sqrt{d} - \text{lse}_i\big) && \text{R2: } A_{ij} \text{ again; } \text{lse}_i \text{ taken away from each row} \\
dP_{ij} &= dY_i\, V_j^\top && \text{B2 on a tile} \\
dS_{ij} &= P_{ij} \odot \big(dP_{ij} - \text{row\_dot}_i\big) && \text{C1 on a tile, with R3's row\_dot} \\
dV_j &= \sum_{i \ge j} P_{ij}^\top\, dY_i && \text{B3: a sum over query tiles} \\
dK_j &= \tfrac{1}{\sqrt{d}} \sum_{i \ge j} dS_{ij}^\top\, Q_i && \text{B8: a sum over query tiles} \\
dQ_i &= \tfrac{1}{\sqrt{d}} \sum_{j \le i} dS_{ij}\, K_j && \text{B7: a sum over key tiles}
\end{aligned}
\;}
$$

The limits $$i \ge j$$ and $$j \le i$$ are Table 10 again: the tiles after the diagonal are 0 and are
skipped, the diagonal one is masked inside.

### 7.2 Who owns which sum

A block keeps a running sum in registers and writes it once at the end. That works when **every term of
the sum is made by the same block**. Look at the three sums:

| gradient | sums over | so the block that owns it holds | and walks |
|---|---|---|---|
| $$dV_j$$, $$dK_j$$ | query tiles $$i \ge j$$ | key tile $$j$$: $$K_j$$, $$V_j$$ | $$Q_i$$, $$dY_i$$ for $$i = j \ldots n - 1$$ |
| $$dQ_i$$ | key tiles $$j \le i$$ | query tile $$i$$: $$Q_i$$, $$dY_i$$ | $$K_j$$, $$V_j$$ for $$j = 0 \ldots i$$ |

*Table 12. The sums run in two directions. No single walk can own both: a block that walks the query tiles
makes one term of $$dQ_i$$ for each $$i$$, and each $$dQ_i$$ also gets terms from every other key tile's
block.*

There are two ways out:

1. **One walk, atomics.** FlashAttention-2 [3] walks by key tile, owns $$dK_j$$ and $$dV_j$$, and adds each
   $$dS_{ij} K_j$$ into $$dQ_i$$ in memory with atomic adds, in float. The order of the adds then depends
   on which block gets there first, so the last bits of $$dQ$$ change from run to run, and $$dQ$$ needs a
   float scratch copy.
2. **Two walks, no atomics.** Mine: `key_grad` walks by key tile and owns $$dK_j$$, $$dV_j$$; then
   `query_grad` walks by query tile and owns $$dQ_i$$. Each sum is added in one fixed order and written
   once, in bfloat16, straight into qkv_grad's place. The price: `query_grad` must make $$P_{ij}$$,
   $$dP_{ij}$$ and $$dS_{ij}$$ again, 3 more tile products per tile pair.

### 7.3 The two backward kernels

Before either, `row_dot` is worked out by R3: one warp per row, each of 32 lanes taking 2 of the 64
columns, added with shuffles.

**`key_grad`** (one block per key tile $$j$$; $$K_j$$, $$V_j$$ kept in shared memory). For each query tile
$$i = j, \ldots, n - 1$$: bring $$Q_i$$, $$dY_i$$, and those 64 rows' $$\text{lse}$$ and $$\text{row\_dot}$$;
then

| step | product | from |
|---|---|---|
| 1 | $$P_{ij}^\top = \exp(K_j Q_i^\top / \sqrt{d} - \text{lse}_i)$$ | R2, turned round |
| 2 | $$dP_{ij}^\top = V_j\, dY_i^\top$$ | B2, turned round |
| 3 | $$dS_{ij}^\top = P_{ij}^\top \odot (dP_{ij}^\top - \text{row\_dot}_i)$$ | C1, in place of $$dP^\top$$ |
| 4 | $$dV_j \mathrel{+}= P_{ij}^\top\, dY_i$$ | B3 |
| 5 | $$dK_j \mathrel{+}= dS_{ij}^\top\, Q_i$$ | B8 |

and at the end $$dK_j / \sqrt{d}$$ and $$dV_j$$ go into the key and value parts of qkv_grad.

**Why turned round.** Steps 4 and 5 need $$P^\top$$ and $$dS^\top$$ as their left factor, and the tensor
cores take the left factor from registers in a fixed layout: rows are the block's own tokens. So steps 1
and 2 make the tiles already turned round, with the key tile on the left: $$(Q_i K_j^\top)^\top = K_j
Q_i^\top$$ (a product turned round is the two factors turned round, in the other order). Then row $$k$$
of the result is key $$k$$, and the $$\text{lse}$$ and $$\text{row\_dot}$$ taken away in steps 1 and 3 run
along the columns, one per query.

**`query_grad`** (one block per query tile $$i$$; $$Q_i$$, $$dY_i$$, and its rows' $$\text{lse}$$ and
$$\text{row\_dot}$$ kept). For each key tile $$j = 0, \ldots, i$$: bring $$K_j$$, $$V_j$$; then

| step | product | from |
|---|---|---|
| 1 | $$P_{ij} = \exp(Q_i K_j^\top / \sqrt{d} - \text{lse}_i)$$ | R2 |
| 2 | $$dP_{ij} = dY_i\, V_j^\top$$ | B2 |
| 3 | $$dS_{ij} = P_{ij} \odot (dP_{ij} - \text{row\_dot}_i)$$ | C1 |
| 4 | $$dQ_i \mathrel{+}= dS_{ij}\, K_j$$ | B7 |

and at the end $$dQ_i / \sqrt{d}$$ goes into the query part of qkv_grad.

The $$1/\sqrt{d}$$ of B7 and B8 is the same for every term, so it is taken out of the sum and applied once
at the end, 64 multiplies per row instead of one per term.

### 7.4 The example, in tiles of 2

**`key_grad`, key tile 0** (keys 0, 1). It walks query tiles 0 and 1. With the attention note's weights:

| query tile | its term of $$dv_0$$: $$\sum_{t \in i} a_{t0}\, dy_t$$ | $$dv_0$$ so far |
|---|---|---|
| 0 (tokens 0, 1) | $$1 \cdot dy_0 + 0.2689414\, dy_1$$ | 1.2689414 0 0 0 |
| 1 (token 2) | $$0.2119416\, dy_2$$ | 1.4808830 0 0 0 |

*Table 13. $$dv_0$$ in two tiles: the attention note's Table 10, 1.4808830, added in two pieces.*

**`key_grad`, key tile 1** (key 2) walks query tile 1 only: $$dv_2 = 0.5761169\, dy_2 = [0.5761169, 0, 0, 0]$$.
Query tile 0 is skipped: tokens 0 and 1 cannot see token 2.

**`query_grad`, query tile 1** (token 2). It walks key tiles 0 and 1, with the attention note's
$$ds_{2j} = 0.1670223,\ -0.0449192,\ -0.1221031$$:

| key tile | its term of $$dq_2$$: $$\tfrac{1}{2} \sum_{j \in J} ds_{2j}\, k_j$$ | $$dq_2$$ so far |
|---|---|---|
| 0 (keys 0, 1) | $$\tfrac{1}{2}\,(0.1670223\, k_0 - 0.0449192\, k_1)$$ | 0.0835112 −0.0224596 0 0 |
| 1 (key 2) | $$\tfrac{1}{2}\,(-0.1221031\, k_2)$$ | 0.0224596 −0.0835112 0 0 |

*Table 14. $$dq_2$$ in two tiles: the attention note's Table 15. The second tile's term is
$$[-0.0610516, -0.0610516, 0, 0]$$.*

In both, each $$ds_{2j}$$ is made from $$\text{lse}_2 = 2.5514447$$ and $$\text{row\_dot}_2 = 0.2119416$$
only. For $$j = 0$$: $$a_{20} = \exp(1 - 2.5514447) = 0.2119416$$, $$da_{20} = dy_2 \cdot v_0 = 1$$, so
$$ds_{20} = 0.2119416 \times (1 - 0.2119416) = 0.1670223$$: the attention note's B6, without its $$A$$.

## 8. What it costs, and what it saves

### 8.1 Multiply-adds

Each tile product is $$64 \times 64 \times 64 = 262{,}144$$ multiply-adds. Per tile pair visited:

| kernel | products per tile pair | which |
|---|---|---|
| forward | 2 | $$Q K^\top$$, $$P V$$ |
| `key_grad` | 4 | $$K Q^\top$$, $$V dY^\top$$, $$P^\top dY$$, $$dS^\top Q$$ |
| `query_grad` | 3 | $$Q K^\top$$, $$dY V^\top$$, $$dS K$$ |
| **all** | **9** | 3 of them made again: the score twice, $$dP$$ once |

*Table 15. The work per tile pair.*

| | products | of size | multiply-adds per head |
|---|---|---|---|
| the attention note's steps | 6 (2 forward, 4 backward) | $$1024 \times 1024 \times 64$$, all 256 tiles | 402,653,184 |
| flash attention | 9 per tile pair | 136 tile pairs | $$9 \times 136 \times 262{,}144 = 320{,}864{,}256$$ |

*Table 16. Flash attention makes 3 products again and still does 20% fewer multiply-adds, because it skips
the 120 tiles after the diagonal, which the steps multiply by 0.*

### 8.2 Bytes

For each pair of tokens, the steps of the attention note move the pair's number through memory six times:
$$S$$ written and read, $$A$$ written and read in F5, and read again in B3 and C1 (with $$dA$$ and $$dS$$
written and read in between, more still). In bfloat16 that is at least 12 bytes per pair, over all
$$T^2$$ pairs.

Flash attention moves no per-pair number. What it reloads is tiles: each visited tile pair brings one key
tile and one value tile (forward, `query_grad`) or one query tile and one $$dY$$ tile (`key_grad`), 16 KB,
shared by $$64 \times 64$$ pairs: 4 bytes per pair, three times, over only 53% of the pairs. Per head that
is $$136 \times 16$$ KB $$= 2.2$$ MB a kernel, and a head's whole $$K$$ and $$V$$ are only 256 KB, so
most of those reloads are served by the 50 MB L2 cache rather than by memory.

### 8.3 Time

Timed on an H100 PCIe (2026-11-07), 4 sequences of 1024 tokens, 12 heads of 64, bfloat16, average of steps
3 to 20. This was the kernel's first version, with the `mma.sync` tensor-core instruction; the WGMMA and
TMA version described above is not timed yet.

| ms | forward | backward | both |
|---|---:|---:|---:|
| flash attention | 0.126 | 0.313 | 0.439 |
| the steps (keep $$A$$) | 0.324 | 0.435 | 0.759 |
| PyTorch's flash attention | 0.113 | 0.227 | 0.339 |

*Table 17. The steps take 1.73 times as long as flash attention, and keep 201 MB a layer more. PyTorch's
is still 0.77 times mine: the WGMMA version is the next step toward it.*

## 9. What to remember

1. **The softmax can be done a tile at a time.** Keep a running max, sum and not-yet-divided output; when
   the max grows, multiply the sum and output by $$c = \exp(m_\text{old} - m_\text{new})$$, from
   $$\exp(x + y) = \exp x \exp y$$. Divide once at the end. Exact, not an approximation.
2. **One number per row makes every weight again.** $$a_{tj} = \exp(s_{tj} - \text{lse}_t)$$ with
   $$\text{lse}_t = m_t + \ln S_t$$: 197 KB a layer instead of 201 MB.
3. **row_dot is $$dy \cdot y$$.** The softmax backward's row sum, by swapping two sums: F5 already did the
   work.
4. **With those, any tile of $$dS$$ needs only its two tiles.** $$dK$$, $$dV$$ sum over query tiles, $$dQ$$
   over key tiles: two walks, each owning its sums, no atomics; three products are made again.
5. **The mask skips tiles.** Only the diagonal tile is masked inside; the 120 of 256 after it are never
   loaded, which pays for the products made again.

## References

1. D. B. Song. *Attention backward, broken down and rebuilt: nine chain-rule steps, a softmax over a whole
   row and four matrix products.* 2026. [/posts/attention-backward/](/posts/attention-backward/)
2. T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact
   Attention with IO-Awareness.* 2022. Algorithm 1 (forward) and Appendix B (backward).
   [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
3. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* 2023.
   Section 3.1: logsumexp in place of $$m$$ and $$S$$, and one block per query tile.
   [arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)
4. M. Milakov, N. Gimelshein. *Online normalizer calculation for softmax.* 2018.
   [arxiv.org/abs/1805.02867](https://arxiv.org/abs/1805.02867)
5. M. N. Rabe, C. Staats. *Self-attention Does Not Need O(n²) Memory.* 2021.
   [arxiv.org/abs/2112.05682](https://arxiv.org/abs/2112.05682)
6. D. B. Song. *gpt2-small*, branch `c-cuda-trainer`: `llmc/kernels/bf16/attention_flash_bf16.cuh`.
   [github.com/ducbachsong/gpt2-small](https://github.com/ducbachsong/gpt2-small/tree/c-cuda-trainer)
