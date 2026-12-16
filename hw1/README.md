# HW1: Perceptron and Backpropagation by Hand

NCKU EE Machine Learning (115-1, Fall 2026), Homework 1. **Score: 100 / 100.**

- Problem sheet: [`HW1.pdf`](HW1.pdf)
- Handwritten solution as submitted: [`N26150728_江佩霖_HW1.pdf`](N26150728_江佩霖_HW1.pdf)

The solutions are summarized below. The PDF has every derivation.

## Problem A (20%): single-layer perceptron

Input x = [0.5, -1.2, 0.3], weights w = [0.8, 0.4, -0.6], no bias, step activation (y = 1 if v >= 0, otherwise 0), target d = 1, learning rate 0.1.

**(a)** v = 0.5 x 0.8 + (-1.2) x 0.4 + 0.3 x (-0.6) = **-0.26**, so y = f(-0.26) = **0**.

**(b)** The output is wrong (d - y = 1), so each weight changes by 0.1 x 1 x x_i:

| Weight | Old  | Change | New       |
| ------ | ---- | ------ | --------- |
| w1     | 0.8  | +0.05  | **0.85**  |
| w2     | 0.4  | -0.12  | **0.28**  |
| w3     | -0.6 | +0.03  | **-0.57** |

## Problem B (80%): backpropagation through a 3-hidden-layer network

Input x = [0.3, 0.4, 0.1], target [0, 1], learning rate 0.3, loss E = 1/2 (y_pred - y_real)^2, activation phi(v) = 1 / (1 + exp(-10v)). The values of phi and phi' come from the table on the problem sheet.

**(a) Forward pass**

| Node     | v      | Output |
| -------- | ------ | ------ |
| y11      | 0.14   | 0.8    |
| y12      | 0.16   | 0.83   |
| y13      | 0.1    | 0.73   |
| y21      | 0.815  | 1      |
| y22      | -0.35  | 0.02   |
| y31      | 0.4    | 0.98   |
| y32      | 0.1    | 0.73   |
| y33      | -1.297 | 0      |
| y34      | 0.363  | 0.98   |
| y_pred1  |        | 0.634  |
| y_pred2  |        | 0.023  |

**(b) Updated w3.** For a layer-3 weight from node j of layer 2 to node k of layer 3:

dE/dw = [sum over outputs of (y_pred - y_real) x w4] x phi'(v3k) x y2j, and w+ = w - 0.3 x dE/dw.

| Weight | Gradient   | Updated       |
| ------ | ---------- | ------------- |
| w31    | 0.171981   | **0.0484057** |
| w32    | 0          | **-0.9**      |
| w33    | 0          | **0.9**       |
| w34    | 0.0006444  | **-0.10019332** |

w32 and w33 do not change: they feed node y33, where phi'(-1.297) = 0.

**(c) Updated w2.** w21, w25 and w28 skip layer 2 and go straight into a layer-3 node, so their gradient has the same form as in (b). The other w2 weights go into a layer-2 node. Their gradient sums the error over every layer-3 node that the layer-2 node feeds, then multiplies by phi'(v2) and the layer-1 output. Weights into y21 (w22, w24) do not change, because phi'(0.815) = 0 in the table. w25 does not change either, because it feeds y33.

| Weight | Gradient      | Updated            |
| ------ | ------------- | ------------------ |
| w21    | 0.025776      | **0.4922672**      |
| w22    | 0             | **0.5**            |
| w23    | -0.00051552   | **-0.499845344**   |
| w24    | 0             | **0.5**            |
| w25    | 0             | **-0.5**           |
| w26    | -0.000534852  | **0.5001604556**   |
| w27    | -0.000470412  | **-0.4998588764**  |
| w28    | 0.0235206     | **0.49294382**     |
