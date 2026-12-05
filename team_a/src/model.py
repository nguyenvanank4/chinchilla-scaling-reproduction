"""GPT decoder-only nhỏ: RMSNorm, RoPE, attention nhân quả, MLP 4*d (GELU), không bias,
embedding đầu vào và đầu ra dùng chung (tied). Số tham số khớp 12*L*d^2 + V*d (cộng thêm (2L+1)*d của norm)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import VOCAB, CTX


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def build_rope(head_dim, ctx, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    f = torch.outer(torch.arange(ctx).float(), inv)          # (ctx, head_dim/2)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):                                  # x: (B, H, T, hd)
    hd = x.shape[-1]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        assert d % h == 0
        self.h, self.hd = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.h, self.hd).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.proj = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.attn = RMSNorm(d), Attention(d, h)
        self.n2, self.mlp = RMSNorm(d), MLP(d)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, d, n_layers, n_heads, vocab=VOCAB, ctx=CTX):
        super().__init__()
        self.ctx = ctx
        self.wte = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight                 # tied embedding
        cos, sin = build_rope(d // n_heads, ctx)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():                   # khởi tạo nhỏ cho nhánh residual
            if n.endswith("attn.proj.weight") or n.endswith("mlp.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())      # tham số dùng chung chỉ đếm một lần

    def forward(self, idx):
        x = self.wte(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        return self.lm_head(self.norm_f(x))                    # logits (B, T, V)

    @torch.no_grad()
    def generate(self, idx, max_new=100, temperature=0.8, top_k=40):
        """Sinh tiếp từ idx (B, T). Dùng cho demo so sánh các mô hình."""
        self.eval()
        for _ in range(max_new):
            logits = self(idx[:, -self.ctx:])[:, -1, :].float() / max(temperature, 1e-6)
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
