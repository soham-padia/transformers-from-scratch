# Mini Language Models — From Scratch

This repository documents a step-by-step reconstruction of language models,
built entirely from first principles:

**Bigram → N-gram → RNN → Transformer → Intent-aware models**

The goal is **deep understanding**, not benchmarks or scale.

Every architectural change is implemented manually and evaluated under a
shared training pipeline to isolate *what each design decision actually buys you*.

---

## Project Philosophy

- Character-level modeling (no tokenizers)
- No high-level model abstractions (`nn.Transformer`, HuggingFace, etc.)
- Same dataset, batching, loss, and optimizer for all models
- Emphasis on **failure modes**, not just success cases
- Learning by **building, breaking, and observing behavior**

This project is intended as preparation for research into
**intent-aware language models**, where generation is shaped by an explicit,
persistent latent plan.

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

- **M3 — Transformer (from scratch)** *(planned)*  
  Causal self-attention, explicit access to all past tokens  
  👉 `README_M3.md`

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
- Training: single-GPU equivalent, no distributed tricks
- Reproducible train/val splits

---

## Why This Matters

Modern language models exhibit planning, coherence, and apparent intent —
yet these properties emerge from surprisingly simple primitives.

By reconstructing the entire stack from scratch, this project aims to answer:

> Which architectural changes actually enable which behaviors?

This understanding is a prerequisite for designing **intent-conditioned models**:

$$
p(x_t \mid x_{<t}, z_{\text{intent}})
$$

---

*This repository documents understanding, not just results.*
