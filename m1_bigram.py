# define a model class
# object that holds learnable parameters and defines forward computation
import torch
import torch.nn.functional as F
from m0 import stoi, itos,vocab_size,get_batch,device,encode,decode,steps,eval_interval,lr,eval_iters

class BigramLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = torch.nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):
        # idx is (B,T), logits is (B,T,V)
        logits = self.token_embedding_table(idx)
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
            logits_flat = logits.reshape(B_ * T_, V_)
            y_flat = y.reshape(B_ * T_)
            loss = F.cross_entropy(logits_flat, y_flat)
            losses.append(loss.item())
        output[split] = torch.tensor(losses).mean()
    
    if was_training:
        model.train()
    return output

def main():
    assert vocab_size == len(stoi) == len(itos)
    ckpt_path = "bigram_lm.pth"
    
    model = BigramLanguageModel(vocab_size)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    x,y = get_batch("train")
    logits = model(x)
    print(f"logits.shape: {logits.shape}")
    print(f"x shape: {x.shape}")
    print(f"params.device: {next(model.parameters()).device}")
    print(f"logits.shape: {logits.shape} (should be B,T,V)")

    model.train()
    for step in range(steps+1):
        if step % eval_interval == 0:
            losses = estimate_loss(model, eval_iters)
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

        xb, yb = get_batch("train")
        logits = model(xb)
        B_, T_, V_ = logits.shape
        loss = F.cross_entropy(logits.view(B_ * T_, V_), yb.view(B_ * T_))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), ckpt_path)
    print(f"Model saved to {ckpt_path}")

    prompt = "Anarchism is "
    input_ids = torch.tensor(encode(prompt), dtype=torch.long, device=device).unsqueeze(0)  # (1, len(prompt))
    output_ids = model.generate(input_ids, max_new_tokens=100, temperature=0.8, top_k=10)[0]

    print("\n--- sample ---")
    print(decode(output_ids))
    print("--------------")

    model2 = BigramLanguageModel(vocab_size).to(device)
    model2.load_state_dict(torch.load(ckpt_path, map_location=device))
    model2.eval()
    print("Model loaded from checkpoint:")
    output_ids2 = model2.generate(input_ids, max_new_tokens=100, temperature=0.8, top_k=10)[0]
    print("\n--- sample from loaded model ---")
    print(decode(output_ids2))
    print("--------------")


if __name__ == "__main__":
    main()

