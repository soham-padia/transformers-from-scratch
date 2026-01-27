# Mini Language Models — M2: Vanilla RNN Language Model

This stage introduces the **first model with learned sequential memory**:
a **Vanilla Recurrent Neural Network (RNN)** trained as a character-level
language model.

The goal is not performance, but to *feel* the consequences of
**compression-based memory**.

---

## Motivation

Previous stages revealed clear limitations:

- **Bigram (M1):** No memory beyond one token
- **N-gram (M1.5):** Fixed context, hard cutoff, diminishing returns

RNNs address this by replacing explicit context storage with a **hidden state**
that is updated sequentially:

$$
h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1})
$$

This introduces:
- Unbounded (theoretical) context
- Learned memory compression
- New failure modes: forgetting, drift, vanishing gradients

---

## Model Overview

### Architecture

At each timestep:

1. Embed the current character
2. Update hidden state via recurrence
3. Project hidden state to vocabulary logits

Formally:

$$
\begin{aligned}
x_t &= \text{Embedding}(x_t) \\
h_t &= \tanh(W_{xh} x_t + W_{hh} h_{t-1}) \\
\text{logits}_t &= W_{hy} h_t
\end{aligned}
$$

### Key Properties

- **Hidden size:** 256
- **Embedding size:** 128
- **No gates** (no LSTM/GRU)
- **No attention**
- **No layer stacking**

Everything is implemented manually using basic `nn.Linear` modules.

---

## Training Setup (Shared with M0)

- Same dataset, batching, and loss as previous models
- Random `B × T` chunks (truncated BPTT)
- Cross-entropy loss over all `(B*T)` positions
- Optimizer: AdamW
- Device: Apple Silicon (MPS)

This ensures direct comparability with Bigram and N-gram results.

---

## Training Results

### Loss Curves

| Step | Train Loss | Val Loss |
| ---: | ---------: | -------: |
|    0 | 8.25 | 8.25 |
|  200 | 2.05 | 2.08 |
|  600 | 1.90 | 1.92 |
| 1000 | 1.87 | 1.90 |
| 2000 | **1.80** | **1.83** |

- Initial loss ≈ `ln(3575)` → random baseline
- RNN significantly outperforms fixed n-grams
- Validation closely tracks training → capacity-limited, not overfitting

---

## Generation Behavior

Prompt:
```

Anarchism is

```

Sample output:
```

Anarchism is a ninnels), the perferead properailt of the occuprists and science is can be into the orience of the

```

### Observations

- Maintains short- and medium-range coherence
- Function words and spacing often correct
- Invents plausible-but-fake words
- Topic gradually drifts
- Errors accumulate over time

This behavior is **qualitatively different** from n-grams and reflects
stateful generation.

---

## Key Experiments & Insights

### 1) Hidden State as Memory
- Early prompt tokens influence later outputs
- Changing the first character changes generation far downstream

### 2) Compression Overwrites History
- Repetitive tokens can erase earlier semantic context
- Long prompts often “wash out” the initial topic

### 3) Truncated BPTT
- Although RNNs can represent long history, training gradients only flow
  through `T` timesteps
- Increasing `T` makes optimization harder and gradients unstable

### 4) Failure Modes (Observed, Not Theoretical)
- Vanishing gradients (tanh saturation)
- Exploding gradients for longer sequences
- State drift during generation

These are not bugs — they are the **core lesson of RNNs**.

---

## Conceptual Takeaways

1. RNNs replace explicit context with **compressed memory**
2. Compression enables generalization but destroys detail
3. Memory overwriting is unavoidable without gating
4. Training long-range dependencies is difficult
5. Sequential models *feel* stateful, but fragile

These limitations directly motivate attention-based models.

---

## What Comes Next

### M3 — Transformer (From Scratch)

- Replace compression with retrieval
- Explicit access to all past tokens
- Causal self-attention
- Compare stability, scaling, and generation behavior

---

## Why M2 Matters

The RNN milestone is where **memory becomes real** — and where its limits
become painfully obvious.

Understanding *why* RNNs forget is essential before appreciating
*why* attention works.

---

*This README documents understanding, not just results.*

