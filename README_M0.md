# README_M0 — Character-Level LM Infrastructure (Shared Pipeline)

M0 builds the **shared, model-agnostic plumbing** for training next-character language models.
All later milestones (M1 Bigram, M2 RNN, M3 Transformer) plug into this same pipeline without changing
data loading, batching, loss computation, or optimization logic.

---

## What M0 Provides (`m0.py`)

### 1) Device selection (Apple Silicon friendly)

- Uses **MPS** if available, otherwise CPU:

```python
device = "mps" if torch.backends.mps.is_available() else "cpu"
````

All batches produced by `get_batch()` live directly on `device`.

---

### 2) Dataset loading

* Reads `DATA/data.txt` into a Python string `data`
* Keeps the full corpus as a string to avoid holding an enormous encoded tensor in memory

---

### 3) Character vocabulary (character-level tokenization)

* `charset = sorted(set(data))`
* `stoi`: maps `char -> int`
* `itos`: list for `int -> char`
* `vocab_size = len(charset)`

**Invariant:**

```python
vocab_size == len(stoi) == len(itos)
```

---

### 4) Encode / Decode helpers

* `encode(s: str) -> List[int]`
* `decode(ids: List[int] | Tensor) -> str`

Decode supports both Python lists and 1D torch tensors.

---

### 5) Train / validation split (by position)

Splits the *string* `data` by index:

* `train_text = data[:90%]`
* `val_text   = data[90%:]`

This avoids encoding the full dataset and prevents split leakage.

---

## Batching (`get_batch`)

### Purpose

Generate supervised examples for **next-character prediction**.

### Parameters

* `B`: batch size (default: 64)
* `T`: block size / context length (default: 128)

### Batch construction

For each batch element:

1. Choose a random start index `start`
2. Take a substring `chunk` of length `T+1`
3. Encode only that substring (efficient)
4. Build:

   * `x = ids[:-1]`  (length T)
   * `y = ids[1:]`   (length T)

### Outputs

* `x.shape == (B, T)`
* `y.shape == (B, T)`
* Both on `device` (MPS/CPU)

**Key invariant:**

```python
x[:, 1:] == y[:, :-1]
```

This encodes “next-token prediction” at every position.

---

## Training Loop Contract (`train_loop`)

M0 defines a model-agnostic training loop that assumes:

### Model interface

* Input: `x` of shape `(B, T)` with dtype `torch.long`
* Output: `logits` of shape `(B, T, V)` where `V = vocab_size`

### Loss computation

Flattens time and batch dimensions:

* `(B, T, V) -> (B*T, V)`
* `(B, T) -> (B*T,)`

Then computes:

```python
loss = F.cross_entropy(logits_flat, y_flat)
```

### Optimization step

1. `optimizer.zero_grad(set_to_none=True)`
2. `loss.backward()`
3. `optimizer.step()`

---

## Running M0

M0 is primarily a module to be imported by later milestones.

If you run it directly:

```bash
python m0.py
```

it prints:

* total characters
* number of unique characters
* a 200-character snippet of the dataset

All training and modeling occurs in later scripts (e.g. `m1_bigram.py`).

---

## Why M0 matters

M0 enforces a clean separation:

* **Data / batching / loss / optimization** stay fixed
* **Only the model changes**

This makes it possible to attribute improvements in results purely to architectural changes:
Bigram → N-gram → RNN → Transformer.
