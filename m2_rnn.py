import torch
import torch.nn.functional as F
from m0 import stoi, itos,vocab_size,get_batch,device,encode,decode,steps,eval_interval,lr,eval_iters

embedding_dim = 128
hidden_dim = 256

# input idx: (B,T) ints
# embedding x: (B,T,C)
# hidden state h: (B,H)
# logits per step: (B,V)
# output logits sequence: (B,T,V)

class VanillaRNN(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        self.token_embedding_table = torch.nn.Embedding(vocab_size, embedding_dim)

        self.W_xh = torch.nn.Linear(embedding_dim, hidden_dim, bias=True)
        self.W_hh = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_hy = torch.nn.Linear(hidden_dim, vocab_size, bias=True)

    def forward(self, idx):
        B,T = idx.shape
        x = self.token_embedding_table(idx)  # (B,T,C)
        h = torch.zeros(B, self.hidden_dim, device=idx.device)  # initial hidden state
        logits_seq = []
        for t in range(T):
            x_t = x[:, t, :]  # (B,C)
            h = torch.tanh(self.W_xh(x_t) + self.W_hh(h))  # (B,H)
            logits_t = self.W_hy(h)  # (B,V)
            logits_seq.append(logits_t.unsqueeze(1))  # (B,1,V)
        logits = torch.cat(logits_seq, dim=1)  # (B,T,V
        return logits
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        # idx is (B,T) array of indices in the current context
        was_training = self.training
        self.eval()
        B, T = idx.shape
        h = torch.zeros(B, self.hidden_dim, device=idx.device)  # initial hidden state

        # Process the existing context to update hidden state
        x = self.token_embedding_table(idx)  # (B,T,C)
        for t in range(T):
            x_t = x[:, t, :]  # (B,C)
            h = torch.tanh(self.W_xh(x_t) + self.W_hh(h))  # (B,H)

        for _ in range(max_new_tokens):
            logits_t = self.W_hy(h)  # (B,V)

            logits_t = logits_t / max(temperature,1e-8)  # temperature of 1.0

            if top_k is not None:
                v, _ = torch.topk(logits_t, top_k)
                logits_t[logits_t < v[:, [-1]]] = -float('Inf')

            probs = F.softmax(logits_t, dim=-1)  # (B,V)
            next_token = torch.multinomial(probs, num_samples=1)  # (B,1)
            idx = torch.cat((idx, next_token), dim=1)  # append to

            x_next = self.token_embedding_table(next_token.squeeze(1))  # (B,C)
            h = torch.tanh(self.W_xh(x_next) + self.W_hh(h))  # update hidden state

        if was_training:
            self.train()
        return idx
    


# print parameter count
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
print("RNN parameter count:", count_parameters(VanillaRNN(vocab_size, embedding_dim, hidden_dim)))

def estimate_loss(model, eval_iters=20):
    was_training = model.training
    model.eval()

    output = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters, device=device)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
            losses[k] = loss.item()
        output[split] = losses.mean()

    if was_training:
        model.train()
    return output

# check shapes
def main():
    model = VanillaRNN(vocab_size, embedding_dim, hidden_dim).to(device)
    xb, yb = get_batch('train')
    logits = model(xb)
    assert logits.shape[:2] == xb.shape
    assert logits.shape[2] == vocab_size
    print("logits shape:", logits.shape)  # should be (4, 8, vocab_size)    
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters, device=device)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
            losses[k] = loss.item()
        print(f"{split} loss: {losses.mean():.4f}")    # should be (4, 8, vocab_size)
    print("test passed.")

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        if step % eval_interval == 0:
            losses = estimate_loss(model, eval_iters)
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

        xb, yb = get_batch("train")
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    torch.save(model.state_dict(), "rnn_lm.pth")
    print("Model saved to rnn_lm.pth")

    prompt = "Anarchism is "
    context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    generated_idx = model.generate(context, max_new_tokens=100, temperature=0.8, top_k=10)
    generated_text = decode(generated_idx[0].tolist())
    print("\n--- sample ---")
    print(generated_text)
    print("--------------")

if __name__ == "__main__":
    main()

    


