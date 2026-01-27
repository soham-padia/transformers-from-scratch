# Mini Language Models — M1.5: Neural N-gram Language Model

This stage extends the Bigram Language Model (M1) to a **fixed-window neural n-gram model (M1.5)**, bridging the gap between **no memory** and **compressed memory (RNNs)**.

The goal is not state-of-the-art performance, but to **make the limits of fixed-context modeling concrete** through implementation, training curves, and generation behavior.

---

## Motivation

The Bigram LM models:

$$
p(x_{t+1} \mid x_t)
$$

which has **zero memory** beyond one token.

The natural next step is an **n-gram model**:

$$
p(x_{t+1} \mid x_{t-n+1}, \dots, x_t)
$$

This answers:

* What do we gain by conditioning on *more* history?
* Why does fixed context still fail?
* Why do neural sequence models exist at all?

---

## Model Overview (M1.5)

### Model Class

A **neural n-gram language model** with:

* Context size: `n = 8`
* Character-level modeling
* Learned embeddings
* Fixed-window conditioning
* No recurrence, no attention

### Architecture

For each position `t`:

1. Take the previous `n` tokens
2. Embed each token into ℝ⁶⁴
3. Concatenate embeddings → ℝ⁵¹²
4. Linearly project to vocabulary logits

Formally:

$$
\text{logits}*t = W \cdot [e(x*{t-n+1}); \dots; e(x_t)]
$$

where:

* `e(·)` is a learned embedding
* `W ∈ ℝ^{(n·C) × V}`

---

## Dataset & Infrastructure (Shared with M1)

* **Corpus:** Cleaned Wikipedia text
* **Size:** ~209M characters
* **Level:** Character-level
* **Vocabulary:** 3575 unique Unicode characters

All infrastructure is reused unchanged from M0/M1:

* Same `stoi / itos`
* Same batching (`B × T` random chunks)
* Same train/val split by position (90% / 10%)
* Same optimizer (`AdamW`)
* Same loss (cross-entropy over `(B*T)` predictions)
* Same device handling (Apple Silicon MPS)

This ensures **fair architectural comparison**.

---

## Handling Context Boundaries

Because the model requires `n` previous tokens:

* Input is left-padded during context construction
* **Loss is computed only for positions `t ≥ n−1`**
* Early padded positions are ignored in training

This avoids introducing artificial BOS tokens while keeping the setup minimal and explicit.

---

## Training Results

### Loss Curves

| Step | Train Loss | Val Loss |
| ---: | ---------: | -------: |
|    0 |       8.35 |     8.35 |
|  200 |       2.39 |     2.42 |
|  600 |       2.32 |     2.33 |
| 1000 |       2.30 |     2.33 |
| 2000 |   **2.30** | **2.33** |

* Initial loss ≈ `ln(3575) ≈ 8.18` → random baseline
* Rapid early learning
* Clear plateau
* Train ≈ validation → no overfitting, capacity-limited model

### Comparison to Bigram

| Model  | Val Loss |
| ------ | -------- |
| Bigram | ~2.58    |
| 8-gram | ~2.33    |

**Improvement is real but bounded**, illustrating diminishing returns from increasing fixed context.

---

## Generation Behavior

Prompt:

```
Anarchism is 
```

Sample output:

```
Anarchism is ouncaul dearecent and antian lopor istictian ta thel ascontis of llowas anese mongrias des ffom the
```

### Observations

* Locally plausible substrings (“the”, “and”, “tion”, spacing patterns)
* Improved short-range coherence vs bigram
* No global structure or semantic consistency
* Meaning degrades after ~8 characters
* Earlier prompt tokens beyond the last `n` characters have **no effect**

This behavior is **expected** and confirms the model is truly fixed-context.

---

## Key Lessons from M1.5

1. **Fixed context helps, but saturates quickly**
2. Conditioning on 8 tokens is still insufficient for language
3. Parameter growth scales poorly with larger `n`
4. Embeddings allow feature sharing, but not long-range memory
5. Fixed-window models cannot recover global structure

This makes the limitation *felt*, not just theoretical.

---

## Conceptual Takeaway

M1.5 demonstrates:

> Fixed-window conditioning improves local statistics
> but cannot support long-horizon reasoning or structure.

This directly motivates the next step:

* **RNNs:** compress unbounded history into a learned state
* **Transformers:** explicitly access all past tokens

---

## What Comes Next

### M2 — Vanilla RNN

* Introduce a hidden state `h_t`
* Observe compression, forgetting, and vanishing gradients
* Compare behavior against fixed n-grams

### M3 — Transformer (from scratch)

* Replace compression with retrieval
* Learn dynamic relevance via attention
* Compare scaling behavior

---

## Why This Matters for Future Work

This project ultimately aims to explore **intent-aware language models**, where generation is conditioned on a persistent latent plan:

$$
p(x_t \mid x_{<t}, z_{\text{intent}})
$$

Understanding *why* n-gram models fail is a prerequisite for designing better inductive biases around planning and control.

---

## Reproducibility

* Device: Apple Silicon (MPS)
* Framework: PyTorch
* No high-level model abstractions
* Deterministic train/validation split
* Model checkpoint saved as `ngram_lm.pth`

---

*This README documents understanding, not just results.*

