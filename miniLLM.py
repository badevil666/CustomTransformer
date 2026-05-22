import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import time
import psutil
import os

# =========================
# CONFIG
# =========================
batch_size = 32
block_size = 128
max_iters = 20000
eval_interval = 300
learning_rate = 3e-4
n_embd = 256
n_head = 4
n_layer = 4

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)
#torch.set_num_threads(8)  # or number of cores you want
# =========================
# LOAD DATA
# =========================
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s): return [stoi[c] for c in s]
def decode(l): return "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i+block_size] for i in ix])
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# =========================
# MODEL
# =========================
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2,-1) * (C ** -0.5)
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)

        v = self.value(x)
        return wei @ v

class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embd // n_head) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = MultiHead()
        self.ff = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B,T = idx.shape

        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=device))
        x = tok + pos

        x = self.blocks(x)
        x = self.ln(x)
        logits = self.head(x)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss

    def generate(self, idx, max_new_tokens=200):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# =========================
# LOAD CHECKPOINT (optional)
# =========================
start_iter = 0

model = GPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

if os.path.exists("checkpoint.pth"):
    print("Loading checkpoint...")
    checkpoint = torch.load("checkpoint.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_iter = checkpoint['iter']
    print(f"Resuming from step {start_iter}")

# =========================
# TRAIN
# =========================
process = psutil.Process(os.getpid())
start_time = time.time()

pbar = tqdm(range(start_iter, max_iters), desc="Training", ncols=120)

for iter in pbar:
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    elapsed = time.time() - start_time
    iters_done = iter + 1
    eta = (elapsed / (iters_done - start_iter + 1)) * (max_iters - iter - 1)

    cpu = psutil.cpu_percent(interval=None)
    mem = process.memory_info().rss / (1024 ** 2)

    if iter % 20 == 0:
        pbar.set_postfix_str(
            f"loss={loss.item():.4f} | CPU={cpu:.1f}% | RAM={mem:.0f}MB | ETA={int(eta / 60)}m"
        )

    if iter % 1000 == 0 and iter != 0:
        torch.save({
            'iter': iter,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }, "checkpoint.pth")

        pbar.write(f"Checkpoint saved at step {iter}")

# =========================
# FINAL SAVE
# =========================
torch.save(model.state_dict(), "model_final.pth")
print("Training complete. Model saved.")
# =========================
# INTERACTIVE MODE
# =========================
model.eval()

while True:
    user_input = input("\nYou: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    # encode input
    context = torch.tensor([encode(user_input)], dtype=torch.long, device=device)

    # generate response
    output = model.generate(context, max_new_tokens=100)

    # decode only new part
    response = decode(output[0].tolist())

    print("Model:", response)