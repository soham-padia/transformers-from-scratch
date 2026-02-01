# README_M3 — Transformer Language Models (From Scratch)

This stage replaces **hidden-state compression (RNNs)** with **explicit memory retrieval (attention)**.

The goal of M3 is *not* to build a large or strong model, but to **experience why attention works**, how causality is enforced, and how architectural choices (heads, depth) change behavior — all while keeping the **same dataset, batching, loss, and training loop** as previous models.

---

## Conceptual Shift: From Compression to Retrieval

### RNN (M2)
- Past information is **compressed** into a single hidden state
- State is overwritten at every timestep
- Long-range information is fragile
- Drift and forgetting are inevitable

### Transformer (M3)
- Past information is **stored explicitly** (keys/values per timestep)
- Nothing is overwritten
- Each token *retrieves* relevant past information on demand
- Forgetting happens by *ignoring*, not deletion

This model change alone removes the fundamental bottleneck observed in RNNs.

---

## M3 — Single-Head, Single-Block Transformer

### Architecture
- Token embedding + positional embedding
- **1 Transformer block**
  - Single-head causal self-attention
  - Feedforward MLP (4× expansion)
  - Pre-norm + residual connections
- Final LayerNorm
- Linear projection to vocabulary

### Attention details
- Queries, keys, values computed manually
- Scaled dot-product attention
- **Causal mask** prevents access to future tokens
- Explicit verification that future-token changes do not affect earlier outputs

### Results (≈ 2000 steps)
- Initial loss ≈ `ln(vocab_size)` (~7.8)
- Final validation loss ≈ **~1.92**
- Outperforms neural n-grams
- Slightly underperforms vanilla RNN (expected at this capacity)

### Generation behavior
- Produces Wikipedia-like texture
- Maintains local coherence longer than n-grams
- Still drifts over long spans
- Retrieval is visible, but limited by:
  - single attention head
  - single retrieval/refinement step

### Key lesson
> Attention works — but **one head, one layer is shallow retrieval**.

---

## M3.1 — Multi-Head + Multi-Layer Transformer

M3.1 explores *why* Transformers scale: not just attention, but **multiple attention lenses and repeated retrieval**.

### Architecture
- Token + positional embeddings
- **Multi-head causal self-attention**
  - Heads = 4
  - Embedding dim split evenly across heads
  - Independent relevance tests per head
- Output projection after head concatenation
- **Stacked Transformer blocks** (e.g. 4 layers)
- Same MLP, normalization, and training loop

### What multi-head changes
- Single-head: one notion of “relevance”
- Multi-head: multiple relevance criteria in parallel
  - local syntax
  - longer-range anchors
  - punctuation / formatting patterns
- Heads do *not* specialize explicitly, but specialization emerges

### What depth changes
- Each block performs:
  1. retrieve from memory
  2. refine representation
- Stacking blocks = repeated read–refine cycles
- Enables higher-order structure to emerge

### Results (≈ 2000 steps)
- Validation loss improves beyond M3
- Generation shows:
  - longer topic persistence
  - fewer abrupt collapses
  - more stable sentence structure
- Still imperfect, but clearly stronger than:
  - single-head Transformer
  - n-grams
  - shallow models

### Important note on ablations
To study architectural effects cleanly:
- Compare **heads=1 vs heads=4** with same `C` and layers
- Then vary depth
- Then vary embedding size

Otherwise gains are confounded by parameter count.

---

## Causality Verification

All Transformer variants were tested to ensure **no future-token leakage**:

- Changing the last token does *not* affect earlier outputs
- Verified at:
  - attention layer
  - block output
  - full LM logits

This confirms correctness of the causal mask.

