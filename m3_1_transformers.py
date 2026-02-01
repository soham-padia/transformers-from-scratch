import torch
import torch.nn.functional as F
from m0 import stoi, itos, vocab_size, get_batch, device, encode, decode, steps, eval_interval, lr, eval_iters
import math

class MultiHeadCausalSelfAttention(torch.nn.Module):
    def __init__(self, embedding_dim, num_heads, max_T=1024):
        super().__init__()
        assert embedding_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.Wq = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wk = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wv = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wo = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)

        self.register_buffer("tril", torch.tril(torch.ones(max_T, max_T)))  # (1, 1, T, T)

    def forward(self, x):
        B, T, C = x.shape
        assert C == self.embedding_dim, "Embedding dimension mismatch"
        assert T <= self.tril.shape[0], "Sequence length exceeds maximum"

        q = self.Wq(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = self.Wk(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        v = self.Wv(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)

        att_scores = (q @ k.transpose(-2, -1)) / (math.sqrt(self.head_dim))  # (B, nh, T, T)

        mask = self.tril[:T, :T]  # (T, T)
        att_scores = att_scores.masked_fill(mask == 0, float('-inf'))
        att_weights = F.softmax(att_scores, dim=-1)  # (B, nh, T, T)
        y = att_weights @ v  # (B, nh, T, hd)

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B,T,C)
        y = self.Wo(y)  # (B,T,C)
        return y
    
class TransformerBlock(torch.nn.Module):
    def __init__(self, embedding_dim, num_heads, max_T=1024):
        super().__init__()
        self.attn = MultiHeadCausalSelfAttention(embedding_dim, num_heads, max_T)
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
    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, max_T=1024):
        super().__init__()
        self.token_embedding_table = torch.nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding_table = torch.nn.Embedding(max_T, embedding_dim)
        self.blocks = torch.nn.Sequential(
            *[TransformerBlock(embedding_dim, num_heads, max_T) for _ in range(num_layers)]
        )
        self.ln_f = torch.nn.LayerNorm(embedding_dim)
        self.head = torch.nn.Linear(embedding_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        token_embeddings = self.token_embedding_table(idx)  # (B,T,C)
        position_embeddings = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = token_embeddings + position_embeddings  # (B,T,C)
        x = self.blocks(x)  # (B,T,C)
        x = self.ln_f(x)  # (B,T,C)
        logits = self.head(x)  # (B,T,V)
        return logits
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        was_training = self.training
        self.eval()
        B, T = idx.shape

        for _ in range(max_new_tokens):
            if idx.size(1) > self.position_embedding_table.num_embeddings:
                idx_cond = idx[:, -self.position_embedding_table.num_embeddings:]
            else:
                idx_cond = idx

            logits = self(idx_cond)
            logits = logits[:, -1, :]

            logits = logits / max(temperature,1e-8)

            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)  # (B,V)
            next_token = torch.multinomial(probs, num_samples=1)  # (B,1)
            idx = torch.cat((idx, next_token), dim=1)  # append to

            T += 1

        if was_training:
            self.train()
        return idx
    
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
    assert vocab_size == len(stoi) == len(itos)
    ckpt_path = "transformer_lm.pth"

    embedding_dim = 128
    num_heads = 4
    num_layers = 4
    model = TransformerLM(vocab_size, embedding_dim, num_heads, num_layers).to(device)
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

         # optional logging
        if step % eval_interval == 0:
            losses = estimate_loss(model, eval_iters)
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")
            prompt = "Anarchism is "
            context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
            out = model.generate(context, max_new_tokens=300, temperature=1.0, top_k=50)
            print(decode(out[0]))
            print("context length:", context.size(1), "generated length:", out.size(1))


    prompt = "Anarchism is "
    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    generated_idx = model.generate(context, max_new_tokens=100, temperature=0.8, top_k=50)
    generated_text = decode(generated_idx[0].tolist())
    print(generated_text)