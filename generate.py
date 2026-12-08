"""Load gpt.pt and continue your prompts. Usage: python generate.py"""
import torch
import torch.nn as nn

BLOCK, DIM, HEADS, LAYERS = 128, 192, 6, 4  # must match train_gpt.py
ckpt = torch.load("gpt.pt", map_location="cpu")
chars = ckpt["chars"]
stoi = {c: i for i, c in enumerate(chars)}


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
        mask = torch.ones(T, T).tril() == 0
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
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        return self.head(self.ln(self.blocks(h)))


model = GPT()
model.load_state_dict(ckpt["model"])
model.eval()

while True:
    prompt = input("\nPrompt (empty to quit): ")
    if not prompt:
        break
    ids = [stoi[c] for c in prompt if c in stoi]  # skip unseen characters
    if not ids:
        print("None of those characters were in the training data.")
        continue
    out = torch.tensor([ids])
    with torch.no_grad():
        for _ in range(300):
            logits = model(out[:, -BLOCK:])[:, -1] / 0.8  # lower = safer, higher = more random
            out = torch.cat([out, torch.multinomial(logits.softmax(dim=-1), 1)], dim=1)
    print("".join(chars[i] for i in out[0].tolist()))