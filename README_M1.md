
# Mini Language Models — M1: Bigram Language Model

This repository is part of a **from-scratch learning project** to understand how language models work by building progressively more powerful models:

**Bigram → N-gram → RNN → Transformer → (Intent-aware models)**

This stage implements and analyzes a **Bigram Language Model (M1)** on a large character-level corpus.

---

## Project Philosophy

- No high-level model abstractions (no `nn.Transformer`, no HuggingFace)
- Shared, model-agnostic data + training pipeline
- Each model swap isolates **what architectural change buys you**
- Emphasis on **understanding failure modes**, not just performance

---

## Dataset

- **Source:** Cleaned Wikipedia text  
- **Size:** ~209 million characters  
- **Modeling level:** Character-level  
- **Vocabulary size:** `3575` unique Unicode characters  

Train/validation split is **by position** (90% / 10%), not random, to avoid leakage.

---

## M0: Shared Infrastructure (Completed)

All models in this project share the same:

- Character vocabulary (`stoi`, `itos`)
- Random batch sampling (`B × T` chunks)
- Next-character supervision (`x[:,1:] == y[:,:-1]`)
- Training loop (cross-entropy over `(B*T)` predictions)
- Device handling (Apple Silicon MPS)

This guarantees fair comparisons between models.

---

## M1: Bigram Language Model

### Model Definition

The Bigram LM models:

\[
p(x_{t+1} \mid x_t)
\]

Implementation:

- A single learnable table `W ∈ ℝ^{V×V}`
- Implemented as `nn.Embedding(vocab_size, vocab_size)`
- Each row `W[i]` represents logits over the next character given current character `i`

Forward pass:

```

idx:    (B, T)
logits: (B, T, V)  where logits[b,t] = W[idx[b,t]]

```

No recurrence, no attention, no memory.

---

## Training Results

### Loss Curves

Training and validation losses track each other closely, confirming:
- Correct train/val split
- No data leakage
- Proper batching and evaluation

| Step | Train Loss | Val Loss |
|-----:|-----------:|---------:|
| 0    | 8.5662     | 8.5646   |
| 200  | 5.0478     | 5.0479   |
| 600  | 2.7579     | 2.7653   |
| 1000 | 2.6195     | 2.6219   |
| 2000 | **2.5727** | **2.5790** |

Initial loss ≈ `ln(3575) ≈ 8.18` corresponds to random guessing.  
The model converges quickly and then **plateaus**, as expected for a bigram model.

---

## Generation Examples

Prompt:
```

O Romeo, Romeo! wherefore art thou Romeo?

```

Sample output:
```

O Romeo, Romeo! wherefore art thou Romeo? tellac ns m", Wo prd tins berthis Mas pt kicort Mors 27 nd talf githespiclorlua l a– atheedestterith: Cher. atinindeszerim spanan my ag.Stemise,6739, d t som abusouadanlome c fishes iciatelencail s a

```

Reloaded model (same weights, different sampling):
```

O Romeo, Romeo! wherefore art thou Romeo? alsod s or HergibeneganearirilshuneὈ怪đ¶ɕ介:/sentos 2. s iry ingine y Sway itsud magesinde'sasheyis t te penolalitenens dig bily. tinghe t per Bate han, vocty buty 's 1sowialan Artr touero𒂗█限大ぶ垂ḟР𒋙٤面錦Ǧ

```

### Interpretation

- Local character transitions are plausible
- Global structure quickly degrades
- Output depends almost entirely on the **last character** of the prompt
- Rare Unicode characters appear due to large vocab + stochastic sampling

This behavior is **expected** and demonstrates the core limitation of bigram models.

---

## Key Takeaways from M1

1. **Bigram models learn fast but saturate early**
2. They capture **local statistics only**
3. Training longer cannot fix missing context
4. Loss plateaus because the model class is fundamentally limited
5. This cleanly motivates:
   - N-gram models (longer fixed context)
   - RNNs (compressed memory)
   - Transformers (explicit access to all past tokens)

---

## What Comes Next

### M1.5 — N-gram Analysis
- Empirical n-gram counts (n = 1…5)
- Cross-entropy vs n on validation set
- Backoff and smoothing
- Compare empirical bigrams vs learned bigram weights

### M2 — Vanilla RNN
- Introduce a learned hidden state
- Observe vanishing gradients and compression limits

### M3 — Transformer (from scratch)
- Causal self-attention
- Explicit access to all past tokens
- Compare with n-gram and RNN behavior

---

## Why This Matters

This project is a foundation for exploring **intent-aware language models**, where generation is conditioned not only on past tokens but on a persistent latent plan:

\[
p(x_t \mid x_{<t}, z_{\text{intent}})
\]

Understanding why bigram and n-gram models fail is a necessary step toward designing better inductive biases.

---

## Reproducibility

- Device: Apple Silicon (MPS)
- Framework: PyTorch
- No external model libraries
- Deterministic train/val split

---

*This README documents understanding, not just results.*
