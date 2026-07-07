# Backpropagation Through Time (BPTT)

## Definition

Backpropagation Through Time (BPTT) is the training algorithm used for Recurrent Neural Networks (RNNs).

Unlike a standard feedforward network, an RNN reuses the same parameters (`Wx`, `Wh`, `b`) at every time step. During the forward pass, the RNN is conceptually "unrolled" into a chain of identical cells connected through time.

Instead of propagating gradients through network *layers*, BPTT propagates gradients backward through every *time step* of the sequence. Because the weights are shared across time steps, the gradient for each weight is the **sum** of the gradient contributions from every time step it was used in.

## Computational Graph

**Forward pass**

```
H0
 │
 ▼
X1 → [RNN cell] → H1
                    │
                    ▼
X2 → [RNN cell] → H2
                    │
                    ▼
X3 → [RNN cell] → H3 → Dense → Sigmoid → Loss
```

**Backward pass** (gradient flow, right to left)

```
Loss → Dense Layer → H3 → H2 → H1
```

---

## Step 1 — Dense (Output) Layer Backward

The output layer computes:

$$z = W_o H_3 + b_o$$
$$\hat{y} = \sigma(z)$$

Using Binary Cross-Entropy loss, the gradient at the output pre-activation simplifies nicely:

$$\delta = \frac{\partial L}{\partial z} = \hat{y} - y$$

From this, the output layer gradients are:

$$\frac{\partial L}{\partial W_o} = \delta \, H_3^T$$

$$\frac{\partial L}{\partial b_o} = \delta$$

$$\frac{\partial L}{\partial H_3} = W_o^T \delta$$

`∂L/∂H3` is the entry point into BPTT — everything from here on propagates backward through the recurrent time steps.

---

## Step 2 — tanh Backward

At each time step:

$$H_t = \tanh(a_t)$$

The derivative of `tanh` is:

$$\frac{\partial H_t}{\partial a_t} = 1 - H_t^2$$

Applying the chain rule:

$$\frac{\partial L}{\partial a_t} = \frac{\partial L}{\partial H_t} \odot (1 - H_t^2)$$

where `⊙` denotes element-wise multiplication.

---

## Step 3 — Linear (Recurrent) Layer Backward

The recurrent pre-activation is:

$$a_t = W_x X_t + W_h H_{t-1} + b$$

The gradients at this time step are:

$$\frac{\partial L}{\partial W_x^{(t)}} = \frac{\partial L}{\partial a_t} X_t^T$$

$$\frac{\partial L}{\partial W_h^{(t)}} = \frac{\partial L}{\partial a_t} H_{t-1}^T$$

$$\frac{\partial L}{\partial b^{(t)}} = \frac{\partial L}{\partial a_t}$$

And the gradient carried backward to the previous time step:

$$\frac{\partial L}{\partial H_{t-1}} = W_h^T \frac{\partial L}{\partial a_t}$$

This becomes the incoming `∂L/∂Ht` for the next iteration of the backward loop.

---

## Step 4 — Gradient Accumulation

Since the same parameters are reused at every time step:

$$W_x^{(1)} = W_x^{(2)} = \cdots = W_x$$

their total gradients are the **sum** across all time steps:

$$\frac{\partial L}{\partial W_x} = \sum_t \frac{\partial L}{\partial W_x^{(t)}}$$

$$\frac{\partial L}{\partial W_h} = \sum_t \frac{\partial L}{\partial W_h^{(t)}}$$

$$\frac{\partial L}{\partial b} = \sum_t \frac{\partial L}{\partial b^{(t)}}$$

Only after every time step has been processed are the parameters actually updated.

---

## Parameter Update

For learning rate `η`:

$$W \leftarrow W - \eta \frac{\partial L}{\partial W}$$

The same update rule applies to `Wx`, `Wh`, `Wo`, `b`, and `bo`.

This completes one training iteration of the RNN.