import torch
B = 64
T = 128
eval_interval = 200
eval_iters = 20
steps = 2001
lr = 1e-2
# device = "mps" if available else "cpu"
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")
# load DATA/data.txt into a string
with open('DATA/data.txt', 'r', encoding='utf-8') as f:
    data = f.read()



charset = sorted(set(data))
# a dict stoi and list itos
stoi = {ch: i for i, ch in enumerate(charset)}
# make itos a list for faster decoding
itos = [ch for ch in charset]

# function to encode a string to a list of integers
# make sure decode can handle list of integers and 1d tensor
def encode(s):
    return [stoi[c] for c in s]
# function to decode a list of integers to a string
def decode(l):
    if isinstance(l, torch.Tensor):
        l = l.tolist()
    return ''.join([itos[i] for i in l])


# test
# s=data[10000:11000]
# print(s)
# print(encode(s))
# print(decode(encode(s))==s)

# print(f"Vocabulary size: {len(charset)}")
vocab_size = len(charset)

# # count of non ascii characters
# non_ascii = sum(1 for c in data if ord(c) > 127)
# print(f"Non-ascii characters: {non_ascii} ({non_ascii/len(data)*100:.2f}%)")

#  create get_batch function
# Target behavior
# x, y = get_batch("train") returns:
# x.shape == (B, T)
# y.shape == (B, T)
# and shift property holds: x[:, 1:] == y[:, :-1] everywhere


# How to split train/val without encoding
# Instead of splitting a tensor, split by character index:
# n = int(0.9 * len(data))
# train_text = data[:n]
# val_text = data[n:]
# Then get_batch(split) uses the appropriate string.

# Sampling logic (conceptual)
# For each batch element:
# pick random start index i such that i + T is valid
# take substring length T+1
# encode substring to ids
# set:
# x = ids[:-1] (length T)
# y = ids[1:] (length T)
# Stack across B.

# What get_batch should conceptually do instead
# Think at the character level, not the corpus level.
# Correct mental model:
# Keep data as a string
# Pick random start indices i
# Extract only T+1 characters
# Encode only those characters
# Stack into batch
# So per batch:
# You encode ~B × (T+1) characters
# Instead of 209,000,000 characters
# That’s the whole point.
n = int(0.9 * len(data))
train_text = data[:n]
val_text   = data[n:]

def get_batch(split):
    # choose split text (assumes you created these once at startup)
    # n = int(0.9 * len(data))
    # train_text, val_text = data[:n], data[n:]
    text = train_text if split == "train" else val_text

    x = torch.empty((B, T), dtype=torch.long, device=device)
    y = torch.empty((B, T), dtype=torch.long, device=device)

    max_start = len(text) - (T + 1)
    for b in range(B):
        start = torch.randint(0, max_start, (1,)).item()
        chunk = text[start : start + T + 1]          # string of length T+1
        ids = encode(chunk)                          # list[int] length T+1
        x[b] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
        y[b] = torch.tensor(ids[1:],  dtype=torch.long, device=device)

    return x, y

x, y = get_batch("train")
# print(f"x.shape: {x.shape}")
# print(f"y.shape: {y.shape}")
# # check shift property
# print(f"x[:, 1:] == y[:, :-1]: {(x[:, 1:] == y[:, :-1]).float().mean().item()*100:.2f}%")

# Write a loop that assumes a model returns logits:
# input x:(B,T), output logits:(B,T,V)
# Then compute cross-entropy vs y:
# flatten to (B*T, V) and (B*T,)
# loss = F.cross_entropy(...)
# Then:
# loss.backward()
# optimizer.step()
# optimizer.zero_grad(set_to_none=True)

import torch
import torch.nn.functional as F

def train_loop(model, optimizer):
    model.train()

    for step in range(steps):
        # 1) sample a batch
        x, y = get_batch("train")              # x,y: (B,T) on device

        # 2) forward: logits over vocab for every position
        logits = model(x)                      # (B,T,V)

        # 3) compute cross-entropy loss (flatten time + batch)
        B_, T_, V_ = logits.shape
        logits_flat = logits.reshape(B_ * T_, V_)   # (B*T, V)
        y_flat = y.reshape(B_ * T_)                 # (B*T,)
        loss = F.cross_entropy(logits_flat, y_flat)

        # 4) backward + update
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # 5) optional logging
        if step % eval_interval == 0:
            print(f"step {step:5d} | loss {loss.item():.4f}")



if __name__ == "__main__":
    print(f"Data has {len(data)} characters.")
    print(f"Unique characters: {len(set(data))}")
    # print first 200 characters
    print(data[:200])