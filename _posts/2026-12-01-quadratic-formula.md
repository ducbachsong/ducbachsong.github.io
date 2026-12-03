---
title: "The quadratic formula: where it comes from, and the cap on the step size"
date: 2026-12-01 01:00
permalink: /posts/quadratic-formula/
excerpt: "The roots of ax² + bx + c = 0 are (−b ± √(b² − 4ac)) / 2a. This note derives it by completing the square, reads off what the discriminant and Vieta's formulas say, and then uses it for one job: a 2×2 Hessian's eigenvalues are the roots of λ² − tr(H) λ + det(H) = 0, so the formula gives the steepest and flattest curvatures, the cap on gradient descent's learning rate, 4 / (tr H + √Δ), the best learning rate, 2 / tr H, and how fast it goes, √Δ / tr H per step."
categories:
  - Math
tags:
  - quadratic-formula
  - hessian
  - eigenvalues
  - notes
---

**What this is.** A note on the **quadratic formula**, taken only as far as one question needs: how the two
curvatures that set gradient descent's learning rate, the steepest and the flattest, come out of a 2×2 Hessian.
It works out where the formula comes from and what its parts say, then applies each part to the Hessian. Nothing
here is my measurement on a real model: numbers are quoted from the sources below or worked out by hand and in a
few lines of Python, and marked so.

**Sources, and how much to trust each.**

| kind | what it is | how far to trust it |
|---|---|---|
| history | Katz [1] | a textbook's account of old sources |
| the Hessian and gradient descent on a quadratic | Nocedal & Wright [2] | the textbook facts |
| arithmetic | Tables 3 to 5; Figures 1 and 2 | worked out here, by hand or in Python; check them |

*Table 1. The kinds of source.*

* TOC
{:toc}

## 1. The formula

### 1.1 The equation and its two roots

A **quadratic equation** asks for the numbers $$x$$ that make a second-degree polynomial zero:

$$
a x^2 + b x + c = 0, \qquad a \ne 0
$$

Its solutions, the **roots**, are

$$
x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}
$$

with $$+$$ giving one root and $$-$$ the other. The number under the root has its own name, the
**discriminant**, $$\Delta = b^2 - 4ac$$, because its sign alone decides how many real roots there are
(Section 3).

### 1.2 The names

| symbol | meaning | in the examples |
|---|---|---|
| $$x$$ | the unknown | — |
| $$a,\ b,\ c$$ | the coefficients of $$x^2$$, of $$x$$, and the constant; $$a \ne 0$$ | $$x^2 - 5x + 6$$: 1, −5, 6 |
| $$\Delta = b^2 - 4ac$$ | the discriminant: positive, two real roots; zero, one (counted twice); negative, none | $$x^2 - 5x + 6$$: 1 |
| $$x_1,\ x_2$$ | the two roots | $$x^2 - 5x + 6$$: 3 and 2 |
| $$H$$ | a Hessian: the second derivatives of a loss, $$H_{ij} = \partial^2 L / \partial \theta_i \partial \theta_j$$; symmetric | $$\begin{pmatrix} 6 & 2 \\ 2 & 2 \end{pmatrix}$$, from $$L = 3x^2 + 2xy + y^2$$ |
| $$p,\ s,\ r$$ | the entries of a 2×2 Hessian, $$\begin{pmatrix} p & s \\ s & r \end{pmatrix}$$ | 6, 2, 2 |
| $$\operatorname{tr},\ \det$$ | the trace, the sum of a square matrix's diagonal, and the determinant: for $$H$$, $$\operatorname{tr} H = p + r$$ and $$\det H = pr - s^2$$ | 8 and 8 |
| $$\lambda_1,\ \lambda_2$$ | the eigenvalues of $$H$$: the curvatures along its two special directions, $$\lambda_1 \ge \lambda_2$$; also written $$h_{\max},\ h_{\min}$$ | 6.83 and 1.17 |
| $$\kappa = \lambda_1 / \lambda_2$$ | the condition number: how many times steeper the steepest direction is than the flattest | 5.83 |
| $$\eta$$ | the learning rate: gradient descent steps by $$-\eta$$ times the gradient | — |
| $$L, \theta$$ | a loss and its weights; $$\theta_i$$ and $$\theta_j$$ are two of the weights, in $$H$$'s definition | $$L = 3x^2 + 2xy + y^2$$ |
| $$y$$ | in Section 4, a loss's second weight, with $$x$$ the first; in Section 4.2, $$x$$ is instead the distance along one eigenvector | — |
| $$\lambda, u, I$$ | an eigenvalue of $$H$$ not yet known, a direction $$H$$ only stretches ($$H u = \lambda u$$), and the identity matrix: 1 on the diagonal, 0 elsewhere (Section 4.1) | — |
| $$h$$ | an eigenvalue as a curvature, in the parabola $$\tfrac{1}{2} h x^2$$ (Section 4.2) | — |
| $$i, j$$ | $$i$$ is the imaginary unit, $$\sqrt{-1}$$, in the complex roots of Section 3.1; in $$H_{ij}$$, $$i$$ and $$j$$ are indices | — |
| $$\partial$$ | partial derivative: how much one number changes when one of its inputs changes and all the others are held still | — |

*Table 2. The symbols. The first four are the formula's; the rest are the Hessian's, for Section 4.*

### 1.3 By hand

For $$x^2 - 5x + 6 = 0$$: $$a = 1$$, $$b = -5$$, $$c = 6$$, so $$\Delta = 25 - 24 = 1$$ and

$$
x = \frac{5 \pm \sqrt{1}}{2} = \frac{5 \pm 1}{2} \quad\Rightarrow\quad x_1 = 3, \quad x_2 = 2
$$

Check: $$9 - 15 + 6 = 0$$ and $$4 - 10 + 6 = 0$$. And indeed $$x^2 - 5x + 6 = (x - 3)(x - 2)$$: knowing the
roots is the same as knowing how the polynomial factors.

## 2. Where it comes from: completing the square

### 2.1 As a drawing

Katz [1] traces the method to Babylonian tablets and to al-Khwarizmi's book on algebra (around 825 CE), which
solves "a square and ten roots equal thirty-nine", $$x^2 + 10x = 39$$, with a drawing like Figure 2.

![Completing the square, drawn](/images/quadratic/fig2-square.svg)
*Figure 2. Split the $$10x$$ into two strips of $$x$$ by 5 and lay them along two sides of the square $$x^2$$.
The shape is a square of side $$x + 5$$ with a 5 by 5 corner missing; adding 25 to both sides completes it. The
negative root, −13, is not in the drawing: a length cannot be negative.*

### 2.2 As algebra

The same steps for any $$a$$, $$b$$, $$c$$:

1. **Divide by $$a$$**, so that $$x^2$$ stands alone: $$x^2 + \frac{b}{a} x + \frac{c}{a} = 0$$.
2. **Halve the middle coefficient and add its square to both sides**, which turns the left side into a square,
   since $$\left(x + \frac{b}{2a}\right)^2 = x^2 + \frac{b}{a} x + \frac{b^2}{4a^2}$$:

   $$
   \left(x + \frac{b}{2a}\right)^2 = \frac{b^2}{4a^2} - \frac{c}{a} = \frac{b^2 - 4ac}{4a^2}
   $$

3. **Take the square root**, both signs: $$x + \frac{b}{2a} = \pm \frac{\sqrt{b^2 - 4ac}}{2a}$$.
4. **Subtract $$\frac{b}{2a}$$**, and that is the formula.

Step 2 already holds most of what the formula says: the parabola is the square of the distance from
$$-b/2a$$, shifted down by $$\Delta / 4a^2$$.

## 3. What it says

### 3.1 The discriminant counts the crossings

Multiplying step 2 back by $$a$$ gives the **vertex form** of the polynomial:

$$
a x^2 + b x + c = a\left(x + \frac{b}{2a}\right)^2 - \frac{\Delta}{4a}
$$

So the parabola turns at $$x = -b/2a$$, halfway between the roots, where its value is $$-\Delta/4a$$. With
$$a > 0$$ the lowest point is below zero exactly when $$\Delta > 0$$, and then the curve crosses zero twice, at
$$-b/2a \pm \sqrt{\Delta}/2a$$: the larger $$\Delta$$, the farther apart the roots.

![Three parabolas and their discriminants](/images/quadratic/fig1-parabolas.svg)
*Figure 1. The same parabola moved up by $$c$$. Its lowest point is at $$x = 2$$ for all three; only its height,
$$-\Delta / 4a$$, changes, and with it the number of real roots.*

| $$\Delta$$ | real roots | the parabola |
|---|---|---|
| $$> 0$$ | two, $$\sqrt{\Delta}/a$$ apart | crosses zero twice |
| $$= 0$$ | one, $$-b/2a$$, counted twice | touches zero at its vertex |
| $$< 0$$ | none: two complex roots, $$\frac{-b}{2a} \pm i\,\frac{\sqrt{-\Delta}}{2a}$$ | stays on one side of zero |

*Table 3. The three cases.*

### 3.2 Vieta's formulas: the sum and the product

Expanding $$a(x - x_1)(x - x_2) = a x^2 - a(x_1 + x_2) x + a x_1 x_2$$ and comparing coefficients:

$$
x_1 + x_2 = -\frac{b}{a}, \qquad x_1\, x_2 = \frac{c}{a}
$$

For $$x^2 - 5x + 6$$: $$3 + 2 = 5$$ and $$3 \cdot 2 = 6$$. Section 4 uses the sum to find the best learning rate
without taking a square root.

## 4. The Hessian's eigenvalues, and the step size

### 4.1 The eigenvalues of a 2×2 Hessian are roots of a quadratic

An eigenvalue $$\lambda$$ of $$H$$ is a curvature along a direction $$u$$ that $$H$$ only stretches,
$$H u = \lambda u$$, so $$(H - \lambda I)\, u = 0$$ with $$u \ne 0$$. That needs $$\det(H - \lambda I) = 0$$ [2],
and for a symmetric $$\begin{pmatrix} p & s \\ s & r \end{pmatrix}$$ the determinant is a quadratic in
$$\lambda$$, with $$a = 1$$, $$b = -\operatorname{tr} H$$, $$c = \det H$$:

$$
(p - \lambda)(r - \lambda) - s^2 = \lambda^2 - \underbrace{(p + r)}_{\operatorname{tr} H}\,\lambda + \underbrace{(p r - s^2)}_{\det H} = 0
\qquad\Rightarrow\qquad
\lambda = \frac{\operatorname{tr} H \pm \sqrt{\Delta}}{2}
$$

Each part of Section 3 becomes a fact about the Hessian:

- **The discriminant is never negative**: $$\Delta = (p + r)^2 - 4(pr - s^2) = (p - r)^2 + 4s^2 \ge 0$$. The
  eigenvalues of a symmetric 2×2 matrix are always real, so there are always two real curvatures.
- **$$\Delta$$ measures how uneven the curvature is**: the two roots are $$\sqrt{\Delta}$$ apart. $$\Delta = 0$$
  only when $$p = r$$ and $$s = 0$$, a round bowl, equally curved in every direction.
- **Vieta gives the sum and product**: $$\lambda_1 + \lambda_2 = \operatorname{tr} H$$ and
  $$\lambda_1 \lambda_2 = \det H$$.

For the example, $$H = \begin{pmatrix} 6 & 2 \\ 2 & 2 \end{pmatrix}$$ from $$L = 3x^2 + 2xy + y^2$$:

1. $$\operatorname{tr} H = 8$$, $$\det H = 12 - 4 = 8$$, so the quadratic is $$\lambda^2 - 8\lambda + 8 = 0$$.
2. $$\Delta = 64 - 32 = 32$$, the same as $$(6 - 2)^2 + 4 \cdot 2^2 = 16 + 16$$.
3. $$\lambda = (8 \pm \sqrt{32}) / 2 = 4 \pm 2\sqrt{2}$$: $$\lambda_1 = 6.83$$, the steepest curvature, and
   $$\lambda_2 = 1.17$$, the flattest.
4. Check by Vieta: $$6.83 + 1.17 = 8$$ and $$6.83 \times 1.17 = 8$$.

### 4.2 What the two roots decide for gradient descent

Near a minimum, along each eigenvector of $$H$$, the loss is a one-variable parabola $$\tfrac{1}{2} h x^2$$, with
$$h$$ that eigenvalue [2]. Its gradient is $$h x$$, so gradient descent multiplies $$x$$ by $$1 - \eta h$$ each step,
and that direction shrinks only if $$\lvert 1 - \eta h \rvert < 1$$, that is $$\eta < 2/h$$. One learning rate
serves both directions, so the larger root sets the limit, and the formula gives it directly from the Hessian's
entries:

$$
\eta < \frac{2}{\lambda_1} = \frac{4}{\operatorname{tr} H + \sqrt{\Delta}}
$$

The other two quantities that matter come out just as directly:

- **The best learning rate.** The single $$\eta$$ that shrinks both directions equally fast is
  $$2 / (\lambda_1 + \lambda_2)$$ [2], and by Vieta the sum is the trace: $$\eta_\text{best} = 2 / \operatorname{tr} H$$,
  no square root needed.
- **How fast it goes.** At that $$\eta$$, each step multiplies the error by
  $$(\lambda_1 - \lambda_2)/(\lambda_1 + \lambda_2) = (\kappa - 1)/(\kappa + 1)$$ [2]. The difference of the roots is
  $$\sqrt{\Delta}$$ and their sum is the trace, so the factor is $$\sqrt{\Delta} / \operatorname{tr} H$$. The
  discriminant, which decided how far apart the roots are, also decides the speed.

| $$H$$ | $$\operatorname{tr} H$$ | $$\Delta$$ | $$\lambda_1,\ \lambda_2$$ | $$\kappa$$ | cap $$\tfrac{4}{\operatorname{tr} H + \sqrt{\Delta}}$$ | best $$\eta = \tfrac{2}{\operatorname{tr} H}$$ | factor per step $$\tfrac{\sqrt{\Delta}}{\operatorname{tr} H}$$ | steps to shrink the error $$10^6$$ times |
|---|---|---|---|---|---|---|---|---|
| $$\begin{pmatrix} 4 & 0 \\ 0 & 4 \end{pmatrix}$$, a round bowl | 8 | 0 | 4, 4 | 1 | 0.5 | 0.25 | 0 | 1 |
| $$\begin{pmatrix} 6 & 2 \\ 2 & 2 \end{pmatrix}$$, the example | 8 | 32 | 6.83, 1.17 | 5.83 | 0.293 | 0.25 | 0.707 | 40 |
| $$\begin{pmatrix} 802 & -400 \\ -400 & 200 \end{pmatrix}$$, Rosenbrock's function at its minimum | 1002 | 1,002,404 | 1001.6, 0.40 | 2,508 | 0.0020 | 0.0020 | 0.9992 | 17,325 |

*Table 4. Three 2×2 Hessians through the quadratic formula (my arithmetic). Rosenbrock's function [2] is
$$(1 - x)^2 + 100\,(y - x^2)^2$$, a long curved valley.*

What to read off it:

- **The same trace, a different $$\Delta$$.** The round bowl and the example have the same best learning rate,
  0.25, because their curvatures add to the same 8. But the round bowl's $$\Delta = 0$$ puts both roots at 4, and
  one step lands on the minimum; the example's $$\Delta = 32$$ splits them, and it needs 40 steps.
- **The cap comes from the larger root alone.** The example's cap, 0.293, is set by 6.83; the flat direction alone
  would allow $$2 / 1.17 = 1.71$$.
- **When $$\sqrt{\Delta}$$ is nearly the whole trace, gradient descent crawls.** At Rosenbrock's minimum
  $$\sqrt{\Delta} = 1001.2$$ against a trace of 1002: the factor is 0.9992, and the error falls a million times only
  after 17,325 steps.

## 5. Summary

1. **The formula**: $$x = \big(-b \pm \sqrt{b^2 - 4ac}\big) / 2a$$, from completing the square.
2. **The discriminant** $$\Delta = b^2 - 4ac$$ says how many real roots, and how far apart: $$\sqrt{\Delta}/a$$.
3. **Vieta**: the roots add to $$-b/a$$ and multiply to $$c/a$$.
4. **A 2×2 Hessian's eigenvalues** are the roots of $$\lambda^2 - \operatorname{tr}(H)\,\lambda + \det H = 0$$,
   always real since $$\Delta = (p - r)^2 + 4s^2$$: for $$\begin{pmatrix} 6 & 2 \\ 2 & 2 \end{pmatrix}$$, 6.83 and
   1.17.
5. **The step size, from the formula's parts**: the cap $$2/\lambda_1 = 4 / (\operatorname{tr} H + \sqrt{\Delta})$$,
   the best learning rate $$2 / \operatorname{tr} H$$ by Vieta, and the factor per step
   $$\sqrt{\Delta} / \operatorname{tr} H$$: 0.293, 0.25 and 0.707 for the example.

## References

1. V. J. Katz. *A History of Mathematics: An Introduction*, 3rd edition. Addison-Wesley, 2009. (Babylonian
   quadratic problems; al-Khwarizmi's completing the square.)
2. J. Nocedal, S. J. Wright. *Numerical Optimization*, 2nd edition. Springer, 2006. (Rosenbrock's function,
   the Hessian, eigenvalues of symmetric matrices, gradient descent on a quadratic.)
