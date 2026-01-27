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
if __name__ == "__main__":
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
        optimizer.step()
    


