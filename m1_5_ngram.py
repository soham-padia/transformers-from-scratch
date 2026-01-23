# n gram model
# context size = n
n = 16
# embedding dimension
C = 128
# handle not enough history by ignoring the first n-1 positions in loss computation

# create NGramLanguageModel class
import torch
import torch.nn.functional as F
from m0 import stoi, itos,vocab_size,get_batch,device,encode,decode,steps,eval_interval,lr,eval_iters

class NGramLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # token_embedding_table
        self.token_embedding_table = torch.nn.Embedding(vocab_size, C)
        # lm_head : Linear(C*n, vocab_size
        self.lm_head = torch.nn.Linear(C * n, vocab_size)

    def forward(self, idx):
        # context_windows = pad(idx, left=n-1).unfold(...) → (B, T, n)
        B, T = idx.shape
        padded_idx = F.pad(idx, (n - 1, 0), value=0)  # pad left with n-1 zeros
        context_windows = padded_idx.unfold(1, n, 1)  # (B, T, n)
        # token_embeddings = embed(context_windows) → (B, T, n, C)
        token_embeddings = self.token_embedding_table(context_windows)  # (B, T, n, C)
        # x = reshape token_embeddings → (B, T, n*C)
        x = token_embeddings.reshape(B, T, n * C)  # (B, T, n*C)
        # logits = lm_head(x) → (B, T, V)
        logits = self.lm_head(x)  # (B, T, V)
        return logits
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        # idx is (B,T) array of indices in the current context
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(idx)  # (B,T,V)
            logits = logits[:, -1, :]  # (B,V) - focus only on last time step

            logits = logits / max(temperature,1e-8)  # temperature of 1.0

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)  # (B,V)
            next_token = torch.multinomial(probs, num_samples=1)  # (B,1)
            idx = torch.cat((idx, next_token), dim=1)  # append to

        if was_training:
            self.train()
        return idx

# 1) Fix the “padding token = real char” issue (without changing vocab)
# Right now you pad with value=0, but 0 is a real character id. That’s fine as long as you ignore early positions in the loss (your plan).
# So in training, compute loss only on positions t >= n-1:
# use logits[:, n-1:, :]
# use y[:, n-1:]
# This is the single most important next step.

# helpers
def estimate_loss(model, eval_iters=20):
    was_training = model.training
    model.eval()

    output = {}
    for split in ["train", "val"]:
        losses = []
        for k in range(eval_iters):
            x, y = get_batch(split)
            logits = model(x)
            B_, T_, V_ = logits.shape
            logits_flat = logits[:, n-1:, :].reshape(B_ * (T_ - (n - 1)), V_)
            y_flat = y[:, n-1:].reshape(B_ * (T_ - (n - 1)))
            loss = F.cross_entropy(logits_flat, y_flat)
            losses.append(loss.item())
        output[split] = torch.tensor(losses).mean()
    if was_training:
        model.train()
    return output


# 2) Add 2 tiny sanity checks (print once, then remove)
# (a) Alignment check
# Pick a batch, and verify:
# context_windows[0, t, -1] == idx[0, t] for a few t
# This confirms your windows end at the current token.
# (b) Shape asserts (temporarily)
# Assert the shapes you expect. This catches silent mistakes early.

def main():
    assert vocab_size == len(stoi) == len(itos)
    model = NGramLanguageModel(vocab_size).to(device)
    ckpt_path = "ngram_lm.pth"  
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    x, y = get_batch("train")
    B, T = x.shape
    padded_idx = F.pad(x, (n - 1, 0), value=0)  # pad left with n-1 zeros
    context_windows = padded_idx.unfold(1, n, 1)  # (B, T, n)
    # Sanity check (a)
    for t in range(T):
        assert context_windows[0, t, -1].item() == x[0, t].item(), "Alignment check failed"
    # Sanity check (b)
    assert context_windows.shape == (B, T, n), f"Expected shape (B, T, n), got {context_windows.shape}"
    token_embeddings = model.token_embedding_table(context_windows)  # (B, T, n, C)
    assert token_embeddings.shape == (B, T, n, C), f"Expected shape (B, T, n, C), got {token_embeddings.shape}"
    x_reshaped = token_embeddings.reshape(B, T, n * C)  # (B, T, n*C)
    assert x_reshaped.shape == (B, T, n * C), f"Expected shape (B, T, n*C), got {x_reshaped.shape}"
    logits = model.lm_head(x_reshaped)  # (B, T, V)
    assert logits.shape == (B, T, vocab_size), f"Expected shape (B, T, V), got {logits.shape}"
    print("All sanity checks passed.")
    logits = model(x)
    print(f"logits.shape: {logits.shape}")

    model.train()
    for step in range(steps):
        if step % eval_interval == 0:
            losses = estimate_loss(model, eval_iters)
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

        xb, yb = get_batch("train")
        logits = model(xb)
        B_, T_, V_ = logits.shape
        logits_flat = logits[:, n-1:, :].reshape(B_ * (T_ - (n - 1)), V_)
        yb_flat = yb[:, n-1:].reshape(B_ * (T_ - (n - 1)))
        loss = F.cross_entropy(logits_flat, yb_flat)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.save(model.state_dict(), ckpt_path)
    print(f"Model saved to {ckpt_path}")

    prompt = "Anarchism is "
    context = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)  # (1, len(prompt))
    generated_idx = model.generate(context, max_new_tokens=100, temperature=1.0, top_k=10)
    generated_text = decode(generated_idx[0].tolist())
    print("\n--- sample ---")
    print(generated_text)
    print("--------------") 

if __name__ == "__main__":
    main()