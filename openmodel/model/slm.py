"""OpenModel v1.0 Governance-Conditioned Small Language Model (SLM)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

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
    redacted_restricted_positions: int = 0
    post_downgrade_tokens: torch.Tensor | None = None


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


class _DeniedDuringCheckpoint(Exception):
    """Internal control-flow signal when a checkpointed block returns DENIED."""


class OpenModelSLM(nn.Module):
    """Clean-sheet OpenModel v1.0 Governance-Conditioned Small Language Model."""

    def __init__(self, config: ModelConfig, policy: GovernancePolicy) -> None:
        super().__init__()
        self.config = config
        self.policy = policy
        self.registry = policy.registry
        self.gradient_checkpointing: bool = False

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

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = bool(enabled)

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

        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and kv_cache is None
            and not torch.compiler.is_compiling()
        )
        allowed_src_cpu = (
            0 if torch.compiler.is_compiling() else self.policy.allowed_source_mask(ticket.capabilities)
        )
        expert_join_cpu = (
            0 if torch.compiler.is_compiling() else (ticket.active_experts & ticket.capabilities)
        )
        orig_non_bos_cpu = (
            None
            if (torch.compiler.is_compiling() or cur_prov_cpu is None)
            else [[(val != 0) or (past_len > 0) for val in row] for row in cur_prov_cpu]
        )

        for idx, block in enumerate(self.blocks):
            if use_ckpt:
                def _ckpt_fn(h: torch.Tensor, c_p: torch.Tensor, blk: OpenModelBlock = block) -> tuple[torch.Tensor, torch.Tensor]:
                    out_h, _, out_p = blk(
                        h,
                        ticket=ticket,
                        token_prov=c_p,
                        non_bos_mask=non_bos_mask,
                        kv_entry=None,
                        token_prov_cpu=None,
                    )
                    if is_denied(out_h):
                        raise _DeniedDuringCheckpoint()
                    return out_h, out_p

                try:
                    x, cur_prov = grad_checkpoint(_ckpt_fn, x, cur_prov, use_reentrant=False)
                except _DeniedDuringCheckpoint:
                    return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)
            else:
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

                if not torch.compiler.is_compiling() and cur_prov_cpu is not None and orig_non_bos_cpu is not None:
                    inv_allowed_cpu = ~allowed_src_cpu
                    next_cpu: list[list[int]] = []
                    for b_i, row in enumerate(cur_prov_cpu):
                        prior_or = 0
                        if layer_kv is not None:
                            kp_row = layer_kv.k_prov_cpu[b_i]
                            vp_row = layer_kv.v_prov_cpu[b_i]
                            q_row = layer_kv.quarantined_cpu[b_i]
                            for j_idx in range(len(kp_row)):
                                if (
                                    not q_row[j_idx]
                                    and (kp_row[j_idx] & inv_allowed_cpu) == 0
                                    and (vp_row[j_idx] & inv_allowed_cpu) == 0
                                ):
                                    prior_or |= kp_row[j_idx] | vp_row[j_idx]
                        running_or = 0
                        new_row: list[int] = []
                        for t_idx, val in enumerate(row):
                            if (val & inv_allowed_cpu) == 0:
                                running_or |= val
                            attn_p = (val | prior_or | running_or) if orig_non_bos_cpu[b_i][t_idx] else 0
                            moe_p = (attn_p | expert_join_cpu) if orig_non_bos_cpu[b_i][t_idx] else 0
                            new_row.append(moe_p)
                        next_cpu.append(new_row)
                    cur_prov_cpu = next_cpu

        x = self.final_norm(x, ticket)
        if is_denied(x):
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        logits = self.lm_head(x, ticket)
        if is_denied(logits):
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        out_prov_cpu: list[list[int]] | None = None
        if not torch.compiler.is_compiling() and cur_prov_cpu is not None:
            out_prov_cpu = [list(row) for row in cur_prov_cpu]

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
        generator: torch.Generator | None = None,
        downgrade_generator: torch.Generator | None = None,
        compact_on_downgrade: bool = False,
    ) -> GenerationResult:
        """Autoregressive governed generation with BOS anchoring and live downgrade quarantine."""
        was_training = self.training
        self.eval()

        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        bsz, prompt_len = prompt_ids.shape
        pub_bit = self.registry.bit("public")
        if token_prov is None:
            prompt_prov_cpu = [[0] + [pub_bit] * (prompt_len - 1) for _ in range(bsz)]
        elif isinstance(token_prov, torch.Tensor):
            prompt_prov_cpu = token_prov.detach().cpu().tolist()
        else:
            prompt_prov_cpu = [list(r) for r in token_prov]

        kv_cache = GovernedKVCache(n_layers=len(self.blocks))
        active_ticket = ticket
        active_rng = generator
        quarantined_positions = 0
        redacted_restricted_positions = 0
        downgraded = False
        post_dg_chunks: list[torch.Tensor] = []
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
        src_last = out.output_prov_cpu if out.output_prov_cpu is not None else prompt_prov_cpu
        gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
        last_prov_cpu = [[(r[-1] or pub_bit) | gen_exp_bits] for r in src_last]

        for step in range(max_new_tokens):
            if downgrade_at_step is not None and step == downgrade_at_step and downgrade_ticket is not None:
                active_ticket = downgrade_ticket
                downgraded = True
                if downgrade_generator is not None:
                    active_rng = downgrade_generator

                quarantined_positions += kv_cache.apply_authority_downgrade(
                    active_ticket,
                    self.policy,
                    hard_quarantine=True,
                    compact_quarantined=compact_on_downgrade,
                )

                # Scrub pending prior-authority logits, hidden states, and tainted KV/RoPE state
                # by re-prefilling strictly untainted positions under the downgraded ticket.
                if bsz == 1:
                    allowed_src = self.policy.allowed_source_mask(active_ticket.capabilities)
                    inv_allowed = ~allowed_src
                    keep_idx = [
                        idx for idx, pv in enumerate(all_prov_cpu[0])
                        if idx == 0 or ((pv & inv_allowed) == 0)
                    ]
                    if not keep_idx:
                        keep_idx = [0]
                    redacted_restricted_positions += generated.shape[1] - len(keep_idx)
                    keep_t = torch.tensor(keep_idx, dtype=torch.long, device=generated.device)
                    clean_ids = generated.index_select(1, keep_t)
                    clean_prov_cpu = [[all_prov_cpu[0][i] for i in keep_idx]]

                    clean_kv = GovernedKVCache(n_layers=len(self.blocks))
                    re_out = self.forward(
                        input_ids=clean_ids,
                        ticket=active_ticket,
                        token_prov=clean_prov_cpu,
                        kv_cache=clean_kv,
                    )
                    if re_out.denied or re_out.logits is None:
                        if was_training:
                            self.train()
                        return GenerationResult(
                            tokens=clean_ids if compact_on_downgrade else generated,
                            token_prov=clean_prov_cpu if compact_on_downgrade else all_prov_cpu,
                            denied=True,
                            denied_at_step=step,
                            quarantined_positions=quarantined_positions,
                            redacted_restricted_positions=redacted_restricted_positions,
                        )
                    kv_cache = clean_kv
                    next_logits = re_out.logits[:, -1, :]
                    gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
                    re_last = re_out.output_prov_cpu if re_out.output_prov_cpu is not None else clean_prov_cpu
                    last_prov_cpu = [[(r[-1] or pub_bit) | gen_exp_bits] for r in re_last]
                    if compact_on_downgrade:
                        generated = clean_ids
                        all_prov_cpu = clean_prov_cpu

            if not active_ticket.is_authorized(token_select_mask):
                if was_training:
                    self.train()
                return GenerationResult(
                    tokens=generated,
                    token_prov=all_prov_cpu,
                    denied=True,
                    denied_at_step=step,
                    quarantined_positions=quarantined_positions,
                    redacted_restricted_positions=redacted_restricted_positions,
                    post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                )

            next_token = self._sample_token(next_logits, temperature=temperature, top_k=top_k, generator=active_rng)
            generated = torch.cat([generated, next_token], dim=1)
            if downgraded:
                post_dg_chunks.append(next_token)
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
                    redacted_restricted_positions=redacted_restricted_positions,
                    post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                )
            next_logits = step_out.logits[:, -1, :]
            if step_out.output_prov_cpu is not None:
                gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
                last_prov_cpu = [[(r[-1] or pub_bit) | gen_exp_bits] for r in step_out.output_prov_cpu]

        if was_training:
            self.train()

        return GenerationResult(
            tokens=generated,
            token_prov=all_prov_cpu,
            denied=False,
            denied_at_step=None,
            quarantined_positions=quarantined_positions,
            redacted_restricted_positions=redacted_restricted_positions,
            post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
        )

    @staticmethod
    def _sample_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        scaled = logits.float() / temperature
        if top_k > 0 and top_k < scaled.shape[-1]:
            vals, _ = torch.topk(scaled, k=top_k, dim=-1)
            cutoff = vals[:, -1].unsqueeze(-1)
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        if generator is not None and generator.device != probs.device:
            s_val = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
            dev_gen = torch.Generator(device=probs.device).manual_seed(s_val)
            return torch.multinomial(probs, num_samples=1, generator=dev_gen)
        return torch.multinomial(probs, num_samples=1, generator=generator)
