import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

logits = [2.3, -1.1, 0.7, 4.2]
target = 3

# probabilities of each class using softmax
exp_logits = torch.exp(torch.tensor(logits))
probs = exp_logits / torch.sum(exp_logits)
print(f"probs: {probs.numpy()}")

# loss
loss_self= -torch.log(probs[target])
print(f"self-computed loss: {loss_self.item():.4f}")
loss = F.cross_entropy(torch.tensor([logits]), torch.tensor([target]))
print(f"loss: {loss.item():.4f}")