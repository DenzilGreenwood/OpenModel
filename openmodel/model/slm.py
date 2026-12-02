"""OpenModel v1.0 Governance-Conditioned Small Language Model (SLM)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from openmodel.config import ModelConfig
from openmodel.governance.attention import (
    GovernedCausalAttention,
    GovernedKVCache,
    KVCacheEntry,
)
from openmodel.governance.authority import OP_MASK_REGISTRY, Ticket
from openmodel.governance.optimizer import partition_model_state
from openmodel.governance.policy import GovernancePolicy
from openmodel.governance.primitives import (
    GovernedDomainMoE,
    GovernedEmbedding,
    GovernedLMHead,
    GovernedModule,
    GovernedRMSNorm,
    GovernedResidualAdd,
    GovernedSwiGLU,
)
from openmodel.governance.sentinel import DENIED, is_denied


@dataclass
class GovernedOutput:
    """Structured output returned by OpenModelSLM.forward."""

    logits: torch.Tensor | None
    denied: bool
    output_prov: torch.Tensor | None = None
    output_prov_cpu: list[list[int]] | None = None
    kv_cache: GovernedKVCache | None = None


@dataclass
class GenerationResult:
    """Structured output returned by OpenModelSLM.generate."""

    tokens: torch.Tensor
    token_prov: list[list[int]]
    denied: bool
    denied_at_step: int | None = None
    quarantined_positions: int = 0


def _resolve_cpu_and_device_prov(
    token_prov: torch.Tensor | list[list[int]] | None,
    input_ids: torch.Tensor,
    default_prov: int,
    past_len: int,
) -> tuple[list[list[int]] | None, torch.Tensor, bool]:
    """Validate BOS anchor on CPU integers (zero device syncs when CPU provenance is supplied)."""
    if torch.compiler.is_compiling():
        assert isinstance(token_prov, torch.Tensor)
        return None, token_prov, True

    bsz, seq_len = input_ids.shape
    if token_prov is None:
        prov_cpu: list[list[int]] = []
        for _ in range(bsz):
            row = [default_prov] * seq_len
            if past_len == 0 and seq_len > 0:
                row[0] = 0
            prov_cpu.append(row)
        prov_dev = torch.tensor(prov_cpu, dtype=torch.long, device=input_ids.device)
        return prov_cpu, prov_dev, True

    if isinstance(token_prov, list):
        prov_cpu = [list(r) for r in token_prov]
        if past_len == 0 and any(r[0] != 0 for r in prov_cpu):
            return prov_cpu, input_ids, False
        prov_dev = torch.tensor(prov_cpu, dtype=torch.long, device=input_ids.device)
        return prov_cpu, prov_dev, True

    # torch.Tensor path: read CPU directly if already on CPU; otherwise fallback once
    if token_prov.device.type == "cpu":
        prov_cpu = token_prov.tolist()
        if past_len == 0 and any(r[0] != 0 for r in prov_cpu):
            return prov_cpu, token_prov, False
        prov_dev = token_prov.to(input_ids.device)
        return prov_cpu, prov_dev, True

    prov_cpu = token_prov.detach().cpu().tolist()
    if past_len == 0 and any(r[0] != 0 for r in prov_cpu):
        return prov_cpu, token_prov, False
    return prov_cpu, token_prov, True


class OpenModelBlock(nn.Module):
    """Transformer block with governed attention, parallel shared FFN + isolated domain MoE."""

    def __init__(self, config: ModelConfig, policy: GovernancePolicy, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx

        self.norm1 = GovernedRMSNorm(config.d_model, domain_group="public")
        self.attn = GovernedCausalAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            max_seq_len=config.max_seq_len,
            policy=policy,
            rope_theta=config.rope_theta,
            dropout=config.dropout,
        )
        self.res_attn_add = GovernedResidualAdd(domain_group="public")

        self.norm2 = GovernedRMSNorm(config.d_model, domain_group="public")
        self.shared_ffn = GovernedSwiGLU(
            d_model=config.d_model,
            d_ff=config.d_ff,
            req_mask=OP_MASK_REGISTRY["shared_ffn"],
            domain_group="public",
            op_name="shared_ffn",
        )
        self.domain_moe = GovernedDomainMoE(
            d_model=config.d_model,
            expert_d_ff=config.expert_d_ff,
            registry=policy.registry,
        )
        self.res_moe_add = GovernedResidualAdd(domain_group="public")
        self.res_ffn_add = GovernedResidualAdd(domain_group="public")

    def forward(
        self,
        x: Any,
        ticket: Ticket,
        token_prov: torch.Tensor,
        non_bos_mask: torch.Tensor,
        kv_entry: KVCacheEntry | None = None,
        token_prov_cpu: list[list[int]] | None = None,
    ) -> tuple[Any, KVCacheEntry | None, torch.Tensor]:
        if is_denied(x):
            return DENIED, kv_entry, token_prov

        h1 = self.norm1(x, ticket)
        if is_denied(h1):
            return DENIED, kv_entry, token_prov

        attn_out, new_kv, prov_after_attn = self.attn(
            h1,
            ticket=ticket,
            token_prov=token_prov,
            kv_entry=kv_entry,
            token_prov_cpu=token_prov_cpu,
        )
        if is_denied(attn_out):
            return DENIED, kv_entry, token_prov

        x = self.res_attn_add(x, attn_out, ticket)
        if is_denied(x):
            return DENIED, new_kv, prov_after_attn

        h2 = self.norm2(x, ticket)
        if is_denied(h2):
            return DENIED, new_kv, prov_after_attn

        # Parallel shared foundation FFN and isolated domain MoE evaluated on h2 = norm2(x)
        shared_out = self.shared_ffn(h2, ticket)
        if is_denied(shared_out):
            return DENIED, new_kv, prov_after_attn

        expert_delta, prov_after_moe = self.domain_moe(
            h2,
            ticket=ticket,
            current_prov=prov_after_attn,
            non_bos_mask=non_bos_mask,
        )
        if is_denied(expert_delta):
            return DENIED, new_kv, prov_after_attn

        if expert_delta is not None:
            ffn_out = self.res_moe_add(shared_out, expert_delta, ticket)
            if is_denied(ffn_out):
                return DENIED, new_kv, prov_after_attn
        else:
            ffn_out = shared_out

        out = self.res_ffn_add(x, ffn_out, ticket)
        if is_denied(out):
            return DENIED, new_kv, prov_after_attn

        return out, new_kv, prov_after_moe


class OpenModelSLM(nn.Module):
    """Clean-sheet OpenModel v1.0 Governance-Conditioned Small Language Model."""

    def __init__(self, config: ModelConfig, policy: GovernancePolicy) -> None:
        super().__init__()
        self.config = config
        self.policy = policy
        self.registry = policy.registry

        if tuple(config.domains) != tuple(policy.registry.domains):
            raise ValueError("ModelConfig.domains must match GovernancePolicy.registry.domains")

        self.tok_embeddings = GovernedEmbedding(
            config.vocab_size, config.d_model, domain_group="public"
        )
        self.blocks = nn.ModuleList(
            [OpenModelBlock(config, policy, layer_idx=i) for i in range(config.n_layers)]
        )
        self.final_norm = GovernedRMSNorm(config.d_model, domain_group="public")
        self.lm_head = GovernedLMHead(self.tok_embeddings, domain_group="public")

        self._init_weights()

    def _init_weights(self) -> None:
        res_scale = 1.0 / math.sqrt(2.0 * max(1, self.config.n_layers))
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = 0.02 * res_scale if ("o_proj" in name or "w_down" in name) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)

    def reset_counters(self) -> None:
        for mod in self.modules():
            if isinstance(mod, GovernedModule):
                mod.reset_counters()

    def total_dispatch_counts(self) -> dict[str, dict[str, int]]:
        """Summarize kernel dispatches and denials across public vs. each restricted domain."""
        dispatches: dict[str, int] = {d: 0 for d in self.registry.domains}
        denials: dict[str, int] = {d: 0 for d in self.registry.domains}
        for mod in self.modules():
            if isinstance(mod, GovernedModule):
                dispatches[mod.domain_group] += mod.dispatch_count
                denials[mod.domain_group] += mod.denial_count
        return {"dispatches": dispatches, "denials": denials}

    def parameter_counts(self) -> dict[str, int]:
        parts = partition_model_state(self, self.registry)
        counts = {dom: sum(p.numel() for p in part.params) for dom, part in parts.items()}
        counts["total"] = sum(counts.values())
        return counts

    def forward(
        self,
        input_ids: torch.Tensor,
        ticket: Ticket,
        token_prov: torch.Tensor | list[list[int]] | None = None,
        kv_cache: GovernedKVCache | None = None,
        return_sentinel: bool = False,
    ) -> Any:
        past_len = 0 if kv_cache is None else kv_cache.seq_len
        prov_cpu, prov_dev, bos_ok = _resolve_cpu_and_device_prov(
            token_prov=token_prov,
            input_ids=input_ids,
            default_prov=self.registry.bit("public"),
            past_len=past_len,
        )
        if not bos_ok:
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        x: Any = self.tok_embeddings(input_ids, ticket)
        if is_denied(x):
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        non_bos_mask = prov_dev != 0
        cur_prov = prov_dev
        cur_prov_cpu = prov_cpu

        for idx, block in enumerate(self.blocks):
            layer_kv = None if kv_cache is None else kv_cache.entries[idx]
            x, new_kv, cur_prov = block(
                x,
                ticket=ticket,
                token_prov=cur_prov,
                non_bos_mask=non_bos_mask,
                kv_entry=layer_kv,
                token_prov_cpu=cur_prov_cpu,
            )
            if is_denied(x):
                return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)
            if kv_cache is not None:
                kv_cache.entries[idx] = new_kv

        x = self.final_norm(x, ticket)
        if is_denied(x):
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        logits = self.lm_head(x, ticket)
        if is_denied(logits):
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        out_prov_cpu: list[list[int]] | None = None
        if not torch.compiler.is_compiling() and cur_prov_cpu is not None:
            expert_join = ticket.active_experts & ticket.capabilities
            out_prov_cpu = [
                [0 if (val == 0) else (val | expert_join) for val in row]
                for row in cur_prov_cpu
            ]

        return GovernedOutput(
            logits=logits,
            denied=False,
            output_prov=cur_prov,
            output_prov_cpu=out_prov_cpu,
            kv_cache=kv_cache,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        ticket: Ticket,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        top_k: int = 40,
        token_prov: torch.Tensor | list[list[int]] | None = None,
        downgrade_at_step: int | None = None,
        downgrade_ticket: Ticket | None = None,
    ) -> GenerationResult:
        """Autoregressive governed generation with BOS anchoring and live downgrade quarantine."""
        was_training = self.training
        self.eval()

        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        bsz, prompt_len = prompt_ids.shape
        if token_prov is None:
            pub_bit = self.registry.bit("public")
            prompt_prov_cpu = [[0] + [pub_bit] * (prompt_len - 1) for _ in range(bsz)]
        elif isinstance(token_prov, torch.Tensor):
            prompt_prov_cpu = token_prov.detach().cpu().tolist()
        else:
            prompt_prov_cpu = [list(r) for r in token_prov]

        kv_cache = GovernedKVCache(n_layers=len(self.blocks))
        active_ticket = ticket
        quarantined_positions = 0
        token_select_mask = OP_MASK_REGISTRY["token_select"]

        out = self.forward(
            input_ids=prompt_ids,
            ticket=active_ticket,
            token_prov=prompt_prov_cpu,
            kv_cache=kv_cache,
        )
        if out.denied or out.logits is None:
            if was_training:
                self.train()
            return GenerationResult(
                tokens=prompt_ids,
                token_prov=prompt_prov_cpu,
                denied=True,
                denied_at_step=0,
                quarantined_positions=quarantined_positions,
            )

        generated = prompt_ids
        all_prov_cpu = [list(r) for r in prompt_prov_cpu]
        next_logits = out.logits[:, -1, :]
        last_prov_cpu = [
            [r[-1]] for r in (out.output_prov_cpu if out.output_prov_cpu is not None else prompt_prov_cpu)
        ]

        for step in range(max_new_tokens):
            if downgrade_at_step is not None and step == downgrade_at_step and downgrade_ticket is not None:
                active_ticket = downgrade_ticket
                quarantined_positions += kv_cache.apply_authority_downgrade(
                    active_ticket, self.policy, hard_quarantine=True
                )

            if not active_ticket.is_authorized(token_select_mask):
                if was_training:
                    self.train()
                return GenerationResult(
                    tokens=generated,
                    token_prov=all_prov_cpu,
                    denied=True,
                    denied_at_step=step,
                    quarantined_positions=quarantined_positions,
                )

            next_token = self._sample_token(next_logits, temperature=temperature, top_k=top_k)
            generated = torch.cat([generated, next_token], dim=1)
            for b_i in range(bsz):
                all_prov_cpu[b_i].append(last_prov_cpu[b_i][0])

            if generated.shape[1] >= self.config.max_seq_len:
                break

            step_out = self.forward(
                input_ids=next_token,
                ticket=active_ticket,
                token_prov=last_prov_cpu,
                kv_cache=kv_cache,
            )
            if step_out.denied or step_out.logits is None:
                if was_training:
                    self.train()
                return GenerationResult(
                    tokens=generated,
                    token_prov=all_prov_cpu,
                    denied=True,
                    denied_at_step=step + 1,
                    quarantined_positions=quarantined_positions,
                )
            next_logits = step_out.logits[:, -1, :]
            if step_out.output_prov_cpu is not None:
                last_prov_cpu = [[r[-1]] for r in step_out.output_prov_cpu]

        if was_training:
            self.train()

        return GenerationResult(
            tokens=generated,
            token_prov=all_prov_cpu,
            denied=False,
            denied_at_step=None,
            quarantined_positions=quarantined_positions,
        )

    @staticmethod
    def _sample_token(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        scaled = logits.float() / temperature
        if top_k > 0 and top_k < scaled.shape[-1]:
            vals, _ = torch.topk(scaled, k=top_k, dim=-1)
            cutoff = vals[:, -1].unsqueeze(-1)
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)
