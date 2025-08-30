

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
from einops import rearrange

# Import only scaled_dot_product_attention from utils
from utils import scaled_dot_product_attention

# Define the other classes locally
class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.d_in = in_features
        self.d_out = out_features
        std = np.sqrt(2 / (self.d_in + self.d_out))
        tensor = torch.empty(self.d_in, self.d_out, device=device, dtype=dtype)
        nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-3*std, b=3*std)
        self.W = nn.Parameter(tensor, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bsd,do->bso", x, self.W)

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.vocab_size = num_embeddings
        self.d_model = embedding_dim
        std = np.sqrt(2 / (self.vocab_size + self.d_model))
        tensor = torch.empty(self.vocab_size, self.d_model, device=device, dtype=dtype)
        nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-3*std, b=3*std)
        self.embedding_matrix = nn.Parameter(tensor, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding_matrix[x]

class RMSNORM(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.model_dim = d_model
        self.epsilon = eps
        self.gain = nn.Parameter(torch.ones(self.model_dim, device=device, dtype=dtype), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms_x = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.epsilon)
        result = x / rms_x * self.gain
        return result.to(in_dtype)

class SWIGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int = None, device=None, dtype=None):
        super().__init__()
        self.model_dim = d_model
        self.dff = d_ff
        if self.dff is None:
            raw_dff = 8 * d_model / 3
            self.dff = int(round(raw_dff / 64) * 64)

        std = np.sqrt(2 / (self.model_dim + self.dff))

        W1_tensor = torch.empty(self.dff, self.model_dim, device=device, dtype=dtype)
        W2_tensor = torch.empty(self.model_dim, self.dff, device=device, dtype=dtype)
        W3_tensor = torch.empty(self.dff, self.model_dim, device=device, dtype=dtype)

        nn.init.trunc_normal_(W1_tensor, mean=0.0, std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(W2_tensor, mean=0.0, std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(W3_tensor, mean=0.0, std=std, a=-3*std, b=3*std)

        self.W1 = nn.Parameter(W1_tensor, requires_grad=True)
        self.W2 = nn.Parameter(W2_tensor, requires_grad=True)
        self.W3 = nn.Parameter(W3_tensor, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        product1 = torch.einsum("fd,bsd->bsf", self.W1, x)
        product2 = torch.einsum("fd,bsd->bsf", self.W3, x)
        silu_product = product1 * torch.sigmoid(product1)
        product3 = silu_product * product2
        return torch.einsum("md,bsd->bsm", self.W2, product3)

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        self.head_dim = d_k
        self.max_seq_len = max_seq_len

        position = torch.arange(self.max_seq_len, dtype=torch.float32).unsqueeze(1)
        dim = torch.arange(self.head_dim, dtype=torch.float32).unsqueeze(0)
        exponent = 2 * (dim // 2) / self.head_dim
        angles = position / (self.theta ** exponent)

        cos = angles.cos()
        sin = angles.sin()

        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        device = x.device
        cos = self.cos_cached[:self.max_seq_len].to(device)
        sin = self.sin_cached[:self.max_seq_len].to(device)
        token_positions = token_positions.to(device)

        cos_values = cos[token_positions]
        sin_values = sin[token_positions]

        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        cos1 = cos_values[..., ::2]
        sin1 = sin_values[..., ::2]

        rotated = torch.empty_like(x)
        rotated[..., ::2] = x1 * cos1 - x2 * sin1
        rotated[..., 1::2] = x1 * sin1 + x2 * cos1

        return rotated

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float = None, max_seq_len: int = None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.theta = theta
        self.max_seq_len = max_seq_len

        if theta is not None and max_seq_len is not None:
            self.rope = RotaryPositionalEmbedding(theta, self.head_dim, max_seq_len, device=device)
        else:
            self.rope = None

        self.linear_q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.linear_k = Linear(d_model, d_model, device=device, dtype=dtype)
        self.linear_v = Linear(d_model, d_model, device=device, dtype=dtype)
        self.linear_out = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        if self.rope is not None:
            if token_positions is None:
                seq_len = q.shape[-2]
                token_positions = torch.arange(seq_len, device=x.device)
                token_positions = token_positions.view(*([1] * (q.ndim - 2)), seq_len)
                token_positions = token_positions.expand(*q.shape[:-1])
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        mask = torch.tril(torch.ones(q.shape[2], k.shape[2], dtype=torch.bool, device=q.device))
        attention_output = scaled_dot_product_attention(q, k, v, mask)
        attention_output = rearrange(attention_output, "b h s d -> b s (h d)")

        return self.linear_out(attention_output)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dff: int, theta: float = None, max_seq_len: int = None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.theta = theta
        self.max_seq_len = max_seq_len

        self.rmsnorm1 = RMSNORM(self.d_model, device=device, dtype=dtype)
        self.attention = MultiHeadSelfAttention(self.d_model, self.num_heads, self.theta, self.max_seq_len, device=device, dtype=dtype)
        self.swiglu = SWIGLU(self.d_model, self.dff, device=device, dtype=dtype)
        self.rmsnorm2 = RMSNORM(self.d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
        residual = x
        x = self.rmsnorm1(x)
        x = self.attention(x, token_positions)
        x = x + residual

        residual = x
        x = self.rmsnorm2(x)
        x = self.swiglu(x)
        x = x + residual
        return x

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, max_seq_len: int,
                 num_layers: int, theta: float = None, eps: float = 1e-5, d_ff: int = None, device=None, dtype=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.num_layers = num_layers
        self.eps = eps
        self.d_ff = d_ff
        self.theta = theta
        self.device = device
        self.dtype = dtype

        self.embedding = Embedding(self.vocab_size, self.d_model, device=self.device, dtype=self.dtype)
        self.blocks = nn.ModuleList([
            TransformerBlock(self.d_model, self.num_heads, self.d_ff, self.theta, self.max_seq_len, device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ])
        self.norm = RMSNORM(self.d_model, device=self.device, dtype=self.dtype)
        self.linear = Linear(self.d_model, self.vocab_size, device=self.device, dtype=self.dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(x)
        for block in self.blocks:
            x = block(x, token_positions)
        x = self.linear(self.norm(x))
        return x
