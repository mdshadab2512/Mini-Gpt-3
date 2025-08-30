import torch
import numpy as np
import math
import os
from typing import Iterable, Union, BinaryIO, IO, Optional, Callable
from torch import einsum

class AdamOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr: float, weight_decay: float, betas: tuple[float, float], eps: float):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = dict(lr=lr, beta1=betas[0], beta2=betas[1], eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            lamda = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["t"] = 1
                m, v, t = state["m"], state["v"], state["t"]
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad ** 2
                alpha_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                p.data -= alpha_t * m / (torch.sqrt(v) + eps)
                p.data *= (1 - lr * lamda)
                t += 1
                state["m"], state["v"], state["t"] = m, v, t
        return loss

    def set_lr(self, new_lr: float):
        for group in self.param_groups:
            group["lr"] = new_lr

def SOFTMAX(x: torch.Tensor, dim: int) -> torch.Tensor:
    x_max = x.max(dim=dim, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=dim, keepdim=True)

def Crossentropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    max_logits = logits.max(dim=-1, keepdim=True).values
    logits_stable = logits - max_logits
    picked = logits_stable.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    logsumexp = torch.log(torch.exp(logits_stable).sum(dim=-1))
    loss = logsumexp - picked
    return loss.mean()

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    scaled_Q = Q / np.sqrt(Q.shape[-1])
    product1 = einsum("...id,...jd->...ij", scaled_Q, K)
    if mask is not None:
        product1 = product1.masked_fill(mask == 0, -1e9)
    attention_scores = SOFTMAX(product1, -1)
    return einsum("...ij,...jd->...id", attention_scores, V)


def cosine_lr_sched(t: int, alpha_max: float, alpha_min: float, T_w: int, T_c: int) -> float:
    if t < T_w:
        return (t / T_w) * alpha_max
    elif t <= T_c:
        cosine_decay = 0.5 * (1 + math.cos(math.pi * (t - T_w) / (T_c - T_w)))
        return alpha_min + cosine_decay * (alpha_max - alpha_min)
    else:
        return alpha_min

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    epsilon = 1e-6
    params = [p for p in parameters if p.grad is not None]
    total_norm = torch.sqrt(sum(p.grad.data.norm(2).pow(2) for p in params))
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + epsilon)
        for p in params:
            p.grad.data.mul_(scale)

def save_checkpoint(model: torch.nn.Module,
                   optimizer: torch.optim.Optimizer,
                   iteration: int,
                   out: Union[str, os.PathLike, BinaryIO, IO[bytes]]) -> None:
    checkpoint = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, out)

def load_checkpoint(src: Union[str, os.PathLike, BinaryIO, IO[bytes]],
                   model: torch.nn.Module,
                   optimizer: torch.optim.Optimizer) -> int:
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    return checkpoint['iteration']
