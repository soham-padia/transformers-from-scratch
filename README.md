# Mini Language Models — From Scratch

This repository documents a step-by-step reconstruction of language models,
built entirely from first principles:

**Bigram → N-gram → RNN → Transformer → (next) Intent-aware models**

The goal is **deep understanding**, not benchmarks, scale, or production readiness.

Every architectural change is implemented manually and evaluated under a
shared training pipeline to isolate *what each design decision actually buys you* —
especially its **failure modes**.

---

## Project Philosophy

- Character-level modeling (no tokenizers)
- No high-level model abstractions (`nn.Transformer`, HuggingFace, etc.)
- Same dataset, batching, loss, and optimizer for all models
- Emphasis on *behavioral differences*, not just loss curves
- Learning by **building, breaking, and observing drift**

This project is intended as preparation for research into
**intent-aware language models**, where generation is shaped by an explicit,
persistent latent plan rather than implicit token momentum.

---

## Repository Structure

- **M0 — Data & Training Pipeline**  
  Shared infrastructure: dataset loading, batching, loss, evaluation  
  👉 [`README_M0.md`](README_M0.md)

- **M1 — Bigram Language Model**  
  No memory, pure local statistics  
  👉 [`README_M1.md`](README_M1.md)

- **M1.5 — Neural N-gram Language Model**  
  Fixed-window conditioning with embeddings  
  👉 [`README_M1_5.md`](README_M1_5.md)

- **M2 — Vanilla RNN Language Model**  
  Compressed sequential memory via recurrence  
  👉 [`README_M2.md`](README_M2.md)

- **M3 — Transformer (from scratch)**  
  Explicit memory retrieval via causal self-attention  
  👉 [`README_M3.md`](README_M3.md)

---

## Dataset

- **Source:** Cleaned Wikipedia text
- **Scale:** ~209M characters
- **Modeling level:** Character-level
- **Vocabulary:** 3575 unique Unicode characters
- **Split:** 90% train / 10% validation by position (no leakage)

---

## Environment

- Framework: PyTorch
- Device: Apple Silicon (MPS)
- Training: single-device, no distributed tricks
- Reproducible train/val splits

---

## Architectural Progression & Results

All models are trained under the *same pipeline*.  
Only the **model architecture** changes.

### Comparison Summary

| Model              | Memory Mechanism        | Val Loss (≈) | Notes |
|--------------------|-------------------------|--------------|------|
| Bigram             | None                    | ~2.58        | Local statistics only |
| Neural n-gram (8)  | Fixed window            | ~2.33        | Hard cutoff |
| RNN                | Compressed hidden state | ~1.83        | Drift, forgetting |
| Transformer (M3)   | Explicit retrieval      | ~1.92        | Shallow retrieval |
| Transformer (M3.1) | Multi-head + depth      | ↓ further    | Scales better |

---

## Core Takeaways So Far

1. **Attention replaces state compression with explicit memory**  
   Past information is preserved and selectively retrieved, not overwritten.

2. **Causality is enforced structurally, not temporally**  
   Transformers require explicit masking to prevent future leakage.

3. **Multi-head attention enables parallel notions of relevance**  
   Different heads attend to different structural aspects of the past.

4. **Depth enables repeated retrieval and refinement**  
   Stacked blocks allow iterative reasoning over memory.

5. **Transformers drift less than RNNs — but still drift**  
   Retrieval helps, but planning remains implicit and unstable.

These observations are not theoretical — they are directly visible in
training dynamics and generated text.

---

## Why This Matters

Modern language models exhibit:
- coherence
- topic persistence
- apparent planning

Yet these behaviors emerge from architectures that **recompute relevance at every step**
and lack any persistent goal representation.

By reconstructing the stack from scratch, this project clarifies:

> Which architectural changes actually enable which behaviors —  
> and which problems they *do not* solve.

---

## Looking Ahead: Beyond Token-Driven Retrieval

Even in multi-head, multi-layer Transformers:

- Retrieval is recomputed every timestep
- No persistent goal or plan exists
- Long-horizon consistency remains fragile

This motivates the next research direction:

\[
p(x_t \mid x_{<t}) \;\rightarrow\; p(x_t \mid x_{<t}, z_{\text{intent}})
\]

Where `z_intent` is a **persistent, causal retrieval bias** —
not a compressed hidden state.

---

## Next Stage

**M4 (planned): Intent-Aware Transformers**

- Intent tokens or low-dimensional latent plans
- Query shaping instead of state replacement
- Capacity constraints to *force* intent usage
- Evaluation via long-horizon consistency and drift reduction

M3 establishes the necessary baseline to explore this responsibly.

---

*This repository documents understanding, not just results.*
