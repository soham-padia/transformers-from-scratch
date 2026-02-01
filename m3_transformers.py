import torch
import torch.nn.functional as F
from m0 import stoi, itos, vocab_size, get_batch, device, encode, decode, steps, eval_interval, lr, eval_iters
import math

class SingleHeadCausalSelfAttention(torch.nn.Module):
    def __init__(self, embedding_dim, max_T=1024):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.Wq = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wk = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wv = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        # allowed positions take 0, non allowed take -inf
        self.register_buffer("tril", torch.tril(torch.ones(max_T, max_T)))  # (1, 1, T, T)

    def forward(self, x):
        B, T, C = x.shape
        assert C == self.embedding_dim, "Embedding dimension mismatch"
        assert T <= self.tril.shape[0], "Sequence length exceeds maximum"

        q = self.Wq(x)  # (B, T, C)
        k = self.Wk(x)  # (B, T, C)
        v = self.Wv(x)  # (B, T, C)

        att_scores = (q @ k.transpose(-2, -1)) / (math.sqrt(C))  # (B, T, T)

        mask = self.tril[:T, :T]  # (T, T)
        att_scores = att_scores.masked_fill(mask == 0, float('-inf'))
        att_weights = F.softmax(att_scores, dim=-1)  # (B, T, T)
        y = att_weights @ v  # (B, T, C)
        return y
    
def test_attention_layer():
    B, T, C = 4, 8, 16
    attn = SingleHeadCausalSelfAttention(embedding_dim=C, max_T=1024)
    x = torch.randn(B, T, C)

    y1 = attn(x)

    x2 = x.clone()
    x2[0, -1, :] += 1.0  # change only last token of first batch element

    y2 = attn(x2)

    # Check that outputs at earlier positions are the same
    assert torch.allclose(y1[0, :-1, :], y2[0, :-1, :], atol=1e-5, rtol=1e-5)
    print("Test passed: Outputs at earlier positions are unchanged.")


# create a minimal transformer block with the attention layer
class TransformerBlock(torch.nn.Module):
    def __init__(self, embedding_dim, max_T=1024):
        super().__init__()
        self.attn = SingleHeadCausalSelfAttention(embedding_dim, max_T)
        self.ln1 = torch.nn.LayerNorm(embedding_dim)
        self.ffwd = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, 4 * embedding_dim),
            torch.nn.GELU(),
            torch.nn.Linear(4 * embedding_dim, embedding_dim),
        )
        self.ln2 = torch.nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class TransformerLM(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim, max_T=1024):
        super().__init__()
        self.token_embedding_table = torch.nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding_table = torch.nn.Embedding(max_T, embedding_dim)
        self.transformer_block = TransformerBlock(embedding_dim, max_T)
        self.ln_f = torch.nn.LayerNorm(embedding_dim)
        self.head = torch.nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        token_embeddings = self.token_embedding_table(idx)  # (B,T,C)
        position_indices = torch.arange(T, device=idx.device)  # (T,)
        position_embeddings = self.position_embedding_table(position_indices)  # (T,C)
        x = token_embeddings + position_embeddings  # (B,T,C)
        x = self.transformer_block(x)  # (B,T,C)
        x = self.ln_f(x)  # (B,T,C)
        logits = self.head(x)  # (B,T,V)
        return logits
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        idx: (B, T) starting token indices
        returns: (B, T + max_new_tokens)
        """
        was_training = self.training
        self.eval()

        for _ in range(max_new_tokens):
            # crop context to fit positional embeddings
            if idx.size(1) > self.position_embedding_table.num_embeddings:
                idx_cond = idx[:, -self.position_embedding_table.num_embeddings:]
            else:
                idx_cond = idx

            logits = self(idx_cond)               # (B, Tcond, V)
            logits = logits[:, -1, :]             # (B, V) take last time step
            logits = logits / max(temperature, 1e-8)

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                # set all logits below the kth largest to -inf
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)     # (B, V)
            next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)

            idx = torch.cat([idx, next_id], dim=1)  # append

        if was_training:
            self.train()
        return idx

    
# train 1 block, 1 head transformer on the dataset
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
            logits_flat = logits.reshape(B_ * T_, V_)
            y_flat = y.reshape(B_ * T_)
            loss = F.cross_entropy(logits_flat, y_flat)
            losses.append(loss.item())
        output[split] = torch.tensor(losses).mean()
    
    if was_training:
        model.train()
    return output


if __name__ == "__main__":
    embedding_dim = 64
    max_T = 1024
    model = TransformerLM(vocab_size, embedding_dim, max_T).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for step in range(steps):
        x, y = get_batch("train")              # x,y: (B,T) on device

        logits = model(x)                      # (B,T,V)

        B_, T_, V_ = logits.shape
        logits_flat = logits.reshape(B_ * T_, V_)   # (B*T, V)
        y_flat = y.reshape(B_ * T_)                 # (B*T,)
        loss = F.cross_entropy(logits_flat, y_flat)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % eval_interval == 0:
            losses = estimate_loss(model, eval_iters)
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")
            prompt = "Anarchism is "
            context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
            out = model.generate(context, max_new_tokens=300, temperature=1.0, top_k=50)
            print(decode(out[0]))

    prompt = "Anarchism is "
    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    generated_idx = model.generate(context, max_new_tokens=100, temperature=0.8, top_k=50)
    generated_text = decode(generated_idx[0].tolist())
    print(generated_text)

    
