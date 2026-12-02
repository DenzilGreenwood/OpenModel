"""Identical-size ungoverned baseline SLM for measuring OpenModel governance overhead."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from openmodel.config import ModelConfig
from openmodel.governance.attention import apply_rope, build_rope_cache

if TYPE_CHECKING:
    from openmodel.model.slm import OpenModelSLM


class _BaselineRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class _BaselineSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _BaselineExpertBranch(nn.Module):
    def __init__(self, d_model: int, expert_d_ff: int) -> None:
        super().__init__()
        self.ffn = _BaselineSwiGLU(d_model, expert_d_ff)
        self.res_scale = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x) * self.res_scale.to(x.dtype)


class _BaselineAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        cos, sin = build_rope_cache(max_seq_len, self.head_dim, theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_cur, _ = x.shape
        q = self.q_proj(x).view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, t_cur, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, self.rope_cos, self.rope_sin, past_len=0)

        pos = torch.arange(t_cur, device=x.device)
        causal_ok = (pos.unsqueeze(0) <= pos.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = F.softmax(scores.float().masked_fill(~causal_ok, -1e9), dim=-1).to(x.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, t_cur, self.d_model)
        return self.o_proj(ctx)


class _BaselineBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = _BaselineRMSNorm(config.d_model)
        self.attn = _BaselineAttention(
            config.d_model, config.n_heads, config.max_seq_len, rope_theta=config.rope_theta
        )
        self.norm2 = _BaselineRMSNorm(config.d_model)
        self.shared_ffn = _BaselineSwiGLU(config.d_model, config.d_ff)
        self.experts = nn.ModuleDict(
            {dom: _BaselineExpertBranch(config.d_model, config.expert_d_ff) for dom in config.domains[1:]}
        )

    def forward(self, x: torch.Tensor, active_experts: tuple[str, ...] = ()) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h2 = self.norm2(x)
        ffn_out = self.shared_ffn(h2)
        for dom in active_experts:
            ffn_out = ffn_out + self.experts[dom](h2)
        return x + ffn_out


class UngovernedBaselineSLM(nn.Module):
    """Plain PyTorch SLM with exact parameter parity to OpenModelSLM and zero governance."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing: bool = False
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([_BaselineBlock(config) for _ in range(config.n_layers)])
        self.final_norm = _BaselineRMSNorm(config.d_model)
        self._init_weights()

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

    def _init_weights(self) -> None:
        res_scale = 1.0 / math.sqrt(2.0 * max(1, self.config.n_layers))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = 0.02 * res_scale if ("o_proj" in name or "w_down" in name) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, input_ids: torch.Tensor, active_experts: tuple[str, ...] = ()
    ) -> torch.Tensor:
        x = self.tok_embeddings(input_ids)
        use_ckpt = self.gradient_checkpointing and self.training
        for block in self.blocks:
            if use_ckpt:
                x = grad_checkpoint(
                    lambda h, b=block: b(h, active_experts=active_experts),
                    x,
                    use_reentrant=False,
                )
            else:
                x = block(x, active_experts=active_experts)
        x = self.final_norm(x)
        return F.linear(x, self.tok_embeddings.weight)


@torch.no_grad()
def copy_governed_weights_to_baseline(
    gov_model: OpenModelSLM, base_model: UngovernedBaselineSLM
) -> None:
    """Copy exact parameter weights from OpenModelSLM into UngovernedBaselineSLM for step-0 parity."""
    base_model.tok_embeddings.weight.copy_(gov_model.tok_embeddings.emb.weight)
    base_model.final_norm.weight.copy_(gov_model.final_norm.weight)

    for g_blk, b_blk in zip(gov_model.blocks, base_model.blocks):
        b_blk.norm1.weight.copy_(g_blk.norm1.weight)
        b_blk.norm2.weight.copy_(g_blk.norm2.weight)

        b_blk.attn.q_proj.weight.copy_(g_blk.attn.q_proj.proj.weight)
        b_blk.attn.k_proj.weight.copy_(g_blk.attn.k_proj.proj.weight)
        b_blk.attn.v_proj.weight.copy_(g_blk.attn.v_proj.proj.weight)
        b_blk.attn.o_proj.weight.copy_(g_blk.attn.o_proj.proj.weight)

        b_blk.shared_ffn.w_gate.weight.copy_(g_blk.shared_ffn.w_gate.proj.weight)
        b_blk.shared_ffn.w_up.weight.copy_(g_blk.shared_ffn.w_up.proj.weight)
        b_blk.shared_ffn.w_down.weight.copy_(g_blk.shared_ffn.w_down.proj.weight)

        for dom, g_exp in g_blk.domain_moe.experts.items():
            b_exp = b_blk.experts[dom]
            b_exp.res_scale.copy_(g_exp.res_scale)
            b_exp.ffn.w_gate.weight.copy_(g_exp.ffn.w_gate.proj.weight)
            b_exp.ffn.w_up.weight.copy_(g_exp.ffn.w_up.proj.weight)
            b_exp.ffn.w_down.weight.copy_(g_exp.ffn.w_down.proj.weight)
