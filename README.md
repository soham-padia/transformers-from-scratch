# Mini Language Models — From Scratch

This repository documents a step-by-step reconstruction of language models,
built entirely from first principles:

Bigram → N-gram → RNN → Transformer → Intent-aware models.

The goal is **deep understanding**, not benchmarks.

---

## Structure

- **M0 — Data & Training Pipeline**  
  Character-level dataset, batching, loss, training loop  
  👉 [`README_M0.md`](README_M0.md)

- **M1 — Bigram Language Model**  
  First probabilistic LM, no memory  
  👉 [`README_M1.md`](README_M1.md)

- **M2 — Vanilla RNN** *(in progress)*  
  Sequential memory via recurrence  
  👉 [`README_M2.md`](README_M2.md)

- **M3 — Transformer (from scratch)** *(planned)*  
  Causal self-attention, explicit context access  
  👉 [`README_M3.md`](README_M3.md)

---

## Motivation

Modern LLMs work surprisingly well, but their behavior is often poorly understood.
This project rebuilds the entire stack from the ground up to answer:

> What architectural change actually adds what capability?

Ultimately, this leads toward research on **intent-conditioned generation**:
\[
p(x_t \mid x_{<t}, z_{\text{intent}})
\]

---

## Environment

- Framework: PyTorch
- Device: Apple Silicon (MPS)
- No high-level model libraries
