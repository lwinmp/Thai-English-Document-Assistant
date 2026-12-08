import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK, BATCH, DIM, HEADS, LAYERS, STEPS = 128, 32, 192, 6, 4, 3000
#BLOCK, BATCH, DIM, HEADS, LAYERS, STEPS = 128, 32, 192, 6, 4, 500
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(42)

text = open("data.txt", encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text])
split = int(0.9 * len(data))
train, val = data[:split], data[split:]
assert len(val) > BLOCK + 1, "data.txt is too small"


def batch(d):
    ix = torch.randint(len(d) - BLOCK - 1, (BATCH,)).tolist()
    x = torch.stack([d[i:i + BLOCK] for i in ix])
    y = torch.stack([d[i + 1:i + BLOCK + 1] for i in ix])
    return x.to(device), y.to(device)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.mlp = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, HEADS, C // HEADS).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / (C // HEADS) ** 0.5
        mask = torch.ones(T, T, device=x.device).tril() == 0  # no looking ahead
        att = att.masked_fill(mask, float("-inf")).softmax(dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(len(chars), DIM)
        self.pos = nn.Embedding(BLOCK, DIM)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.ln, self.head = nn.LayerNorm(DIM), nn.Linear(DIM, len(chars))

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.head(self.ln(self.blocks(h)))


def loss_on(d):
    x, y = batch(d)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


model = GPT().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
print(device, sum(p.numel() for p in model.parameters()), "parameters")

for step in range(STEPS + 1):
    loss = loss_on(train)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 250 == 0:
        model.eval()
        with torch.no_grad():
            v = sum(loss_on(val).item() for _ in range(20)) / 20
        model.train()
        print(f"step {step}  train {loss.item():.3f}  val {v:.3f}")

torch.save({"model": model.state_dict(), "chars": chars}, "gpt.pt")

model.eval()
out = data[:1].unsqueeze(0).to(device)
with torch.no_grad():
    for _ in range(500):
        probs = model(out[:, -BLOCK:])[:, -1].softmax(dim=-1)
        out = torch.cat([out, torch.multinomial(probs, 1)], dim=1)
print("".join(chars[i] for i in out[0].tolist()))