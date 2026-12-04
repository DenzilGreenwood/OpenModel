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
from openmodel.governance.authority import (
    BOS_PROVENANCE,
    OP_MASK_REGISTRY,
    Ticket,
    TicketAuthority,
)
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
    TensorTicket,
)
from openmodel.governance.sentinel import DENIED, is_denied


@dataclass
class GovernedOutput:
    """Structured output returned by OpenModelSLM.forward."""

    logits: torch.Tensor | None
    denied: bool
    output_prov: torch.Tensor | None = None
    kv_cache: GovernedKVCache | None = None

    @property
    def output_prov_cpu(self) -> list[list[int]] | None:
        if self.output_prov is None:
            return None
        return self.output_prov.detach().cpu().tolist()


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


def _resolve_and_validate_prov(
    token_prov: torch.Tensor | list[list[int]] | None,
    input_ids: torch.Tensor,
    default_prov: int,
    past_len: int,
    valid_bits_mask: int,
    export_mode: bool,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Validate BOS anchor and full-sequence provenance labels across all positions.

    In eager mode, validates CPU inputs prior to device transfer so training incurs zero GPU->CPU syncs.
    In export/TensorTicket mode, inserts `openmodel::bos_prov_guard` directly into the traced FX graph.
    """
    bsz, seq_len = input_ids.shape
    if export_mode:
        if token_prov is None:
            prov_t = torch.full(
                (bsz, seq_len), default_prov, dtype=torch.long, device=input_ids.device
            )
            if past_len == 0 and seq_len > 0:
                prov_t[:, 0] = BOS_PROVENANCE
        elif isinstance(token_prov, torch.Tensor):
            prov_t = token_prov.to(device=input_ids.device, dtype=torch.long)
        else:
            prov_t = torch.tensor(token_prov, dtype=torch.long, device=input_ids.device)
        guarded_ids, guarded_prov = torch.ops.openmodel.bos_prov_guard(
            input_ids, prov_t, int(past_len), int(valid_bits_mask)
        )
        return guarded_ids, guarded_prov, True

    if token_prov is None:
        prov_dev = torch.full(
            (bsz, seq_len), default_prov, dtype=torch.long, device=input_ids.device
        )
        if past_len == 0 and seq_len > 0:
            prov_dev[:, 0] = BOS_PROVENANCE
        return input_ids, prov_dev, True

    if isinstance(token_prov, list):
        if len(token_prov) != bsz or any(not isinstance(r, list) or len(r) != seq_len for r in token_prov):
            return input_ids, input_ids, False
        try:
            t_check = torch.tensor(token_prov, dtype=torch.long)
        except (TypeError, ValueError):
            return input_ids, input_ids, False
    elif isinstance(token_prov, torch.Tensor):
        if (
            token_prov.dim() != 2
            or tuple(token_prov.shape) != (bsz, seq_len)
            or token_prov.is_floating_point()
            or token_prov.is_complex()
        ):
            return input_ids, input_ids, False
        t_check = token_prov.to(dtype=torch.long) if token_prov.dtype != torch.long else token_prov
    else:
        return input_ids, input_ids, False

    if past_len == 0:
        bos_ok = True if seq_len == 0 else bool((t_check[:, 0] == BOS_PROVENANCE).all().item())
        rest_ok = (
            True
            if seq_len <= 1
            else bool(
                ((t_check[:, 1:] != 0) & ((t_check[:, 1:] & ~valid_bits_mask) == 0)).all().item()
            )
        )
        prov_ok = bos_ok and rest_ok
    else:
        prov_ok = bool(((t_check != 0) & ((t_check & ~valid_bits_mask) == 0)).all().item())

    if not prov_ok:
        return input_ids, input_ids, False

    prov_dev = (
        t_check
        if t_check.device == input_ids.device
        else t_check.to(device=input_ids.device, non_blocking=True)
    )
    return input_ids, prov_dev, True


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
        ticket: Ticket | TensorTicket,
        token_prov: torch.Tensor,
        non_bos_mask: torch.Tensor,
        kv_entry: KVCacheEntry | None = None,
        token_prov_cpu: list[list[int]] | None = None,
    ) -> tuple[Any, KVCacheEntry | None, torch.Tensor]:
        del token_prov_cpu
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

    def __init__(
        self,
        config: ModelConfig,
        policy: GovernancePolicy,
        *,
        authority: TicketAuthority | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.policy = policy
        self.registry = policy.registry
        self.authority: TicketAuthority | None = None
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
        if authority is not None:
            self.set_authority(authority)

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

    def set_authority(self, authority: TicketAuthority | None) -> None:
        """Bind or clear cryptographic TicketAuthority across all governed submodules."""
        self.authority = authority
        for mod in self.modules():
            if isinstance(mod, GovernedModule):
                mod.set_authority(authority)

    def update_policy(self, policy: GovernancePolicy) -> None:
        """Update GovernancePolicy across model and attention blocks (domains must match)."""
        if tuple(self.config.domains) != tuple(policy.registry.domains):
            raise ValueError("Updated policy domains must match ModelConfig.domains")
        self.policy = policy
        self.registry = policy.registry
        for block in self.blocks:
            block.attn.policy = policy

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
        ticket: Ticket | TensorTicket,
        token_prov: torch.Tensor | list[list[int]] | None = None,
        kv_cache: GovernedKVCache | None = None,
        return_sentinel: bool = False,
    ) -> Any:
        past_len = 0 if kv_cache is None else kv_cache.seq_len
        export_mode = isinstance(ticket, TensorTicket) or torch.compiler.is_compiling()

        guarded_ids, prov_dev, prov_ok = _resolve_and_validate_prov(
            token_prov=token_prov,
            input_ids=input_ids,
            default_prov=self.registry.bit("public"),
            past_len=past_len,
            valid_bits_mask=self.registry.all_bits_mask,
            export_mode=export_mode,
        )
        if not prov_ok:
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        x: Any = self.tok_embeddings(guarded_ids, ticket)
        if is_denied(x):
            return DENIED if return_sentinel else GovernedOutput(logits=None, denied=True)

        bsz, seq_len = guarded_ids.shape
        seq_positions = past_len + torch.arange(seq_len, device=guarded_ids.device)
        non_bos_mask = (seq_positions > 0).unsqueeze(0).expand(bsz, seq_len)
        cur_prov = prov_dev

        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and kv_cache is None
            and not export_mode
        )

        for idx, block in enumerate(self.blocks):
            if use_ckpt:
                def _ckpt_fn(
                    h: torch.Tensor, c_p: torch.Tensor, blk: OpenModelBlock = block
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    out_h, _, out_p = blk(
                        h,
                        ticket=ticket,
                        token_prov=c_p,
                        non_bos_mask=non_bos_mask,
                        kv_entry=None,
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

        return GovernedOutput(
            logits=logits,
            denied=False,
            output_prov=cur_prov,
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
        """Autoregressive governed generation with BOS anchoring and full-batch downgrade scrubbing."""
        was_training = self.training
        self.eval()

        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        bsz, prompt_len = prompt_ids.shape
        pub_bit = self.registry.bit("public")
        _, prompt_prov_dev, prov_ok = _resolve_and_validate_prov(
            token_prov=token_prov,
            input_ids=prompt_ids,
            default_prov=pub_bit,
            past_len=0,
            valid_bits_mask=self.registry.all_bits_mask,
            export_mode=False,
        )
        if not prov_ok:
            if was_training:
                self.train()
            bad_cpu = (
                token_prov
                if isinstance(token_prov, list)
                else (
                    token_prov.detach().cpu().tolist()
                    if isinstance(token_prov, torch.Tensor)
                    else [[0] * prompt_len for _ in range(bsz)]
                )
            )
            return GenerationResult(
                tokens=prompt_ids,
                token_prov=bad_cpu,
                denied=True,
                denied_at_step=0,
            )

        kv_cache = GovernedKVCache(n_layers=len(self.blocks))
        per_row_kv_caches: list[GovernedKVCache] | None = None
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
            token_prov=prompt_prov_dev,
            kv_cache=kv_cache,
        )
        if out.denied or out.logits is None or out.output_prov is None:
            if was_training:
                self.train()
            return GenerationResult(
                tokens=prompt_ids,
                token_prov=prompt_prov_dev.detach().cpu().tolist(),
                denied=True,
                denied_at_step=0,
                quarantined_positions=quarantined_positions,
            )

        generated = prompt_ids
        all_prov = prompt_prov_dev
        next_logits = out.logits[:, -1, :]
        gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
        last_out_p = out.output_prov[:, -1:]
        last_prov = torch.where(
            last_out_p != 0, last_out_p, torch.full_like(last_out_p, pub_bit)
        ) | gen_exp_bits

        for step in range(max_new_tokens):
            if downgrade_at_step is not None and step == downgrade_at_step and downgrade_ticket is not None:
                active_ticket = downgrade_ticket
                downgraded = True
                if downgrade_generator is not None:
                    active_rng = downgrade_generator

                if per_row_kv_caches is not None:
                    for row_kv in per_row_kv_caches:
                        quarantined_positions += row_kv.apply_authority_downgrade(
                            active_ticket,
                            self.policy,
                            hard_quarantine=True,
                            compact_quarantined=False,
                        )
                else:
                    quarantined_positions += kv_cache.apply_authority_downgrade(
                        active_ticket,
                        self.policy,
                        hard_quarantine=True,
                        compact_quarantined=False,
                    )

                # Scrub pending prior-authority logits, hidden states, and tainted KV/RoPE state
                # across ALL batch elements (bsz >= 1) by re-prefilling strictly untainted positions.
                allowed_src = self.policy.allowed_source_mask(active_ticket.capabilities)
                inv_allowed = ~allowed_src
                pos_zero = (torch.arange(all_prov.shape[1], device=all_prov.device) == 0).unsqueeze(0)
                keep_mask = pos_zero | ((all_prov & inv_allowed) == 0)  # [B, L]
                keep_counts = keep_mask.sum(dim=1)
                redacted_restricted_positions += int((all_prov.shape[1] - keep_counts).sum().item())
                uniform_clean = bool((keep_counts == keep_counts[0]).all().item())

                if uniform_clean:
                    keep_len = int(keep_counts[0].item())
                    if bsz == 1:
                        idx_t = torch.nonzero(keep_mask[0], as_tuple=False).squeeze(-1)
                        clean_ids = generated.index_select(1, idx_t)
                        clean_prov = all_prov.index_select(1, idx_t)
                    else:
                        row_idx = torch.stack(
                            [torch.nonzero(keep_mask[b], as_tuple=False).squeeze(-1) for b in range(bsz)],
                            dim=0,
                        )
                        clean_ids = torch.gather(generated, 1, row_idx)
                        clean_prov = torch.gather(all_prov, 1, row_idx)

                    clean_kv = GovernedKVCache(n_layers=len(self.blocks))
                    re_out = self.forward(
                        input_ids=clean_ids,
                        ticket=active_ticket,
                        token_prov=clean_prov,
                        kv_cache=clean_kv,
                    )
                    if re_out.denied or re_out.logits is None or re_out.output_prov is None:
                        if was_training:
                            self.train()
                        ret_ids = clean_ids if compact_on_downgrade else generated
                        ret_prov = clean_prov if compact_on_downgrade else all_prov
                        return GenerationResult(
                            tokens=ret_ids,
                            token_prov=ret_prov.detach().cpu().tolist(),
                            denied=True,
                            denied_at_step=step,
                            quarantined_positions=quarantined_positions,
                            redacted_restricted_positions=redacted_restricted_positions,
                            post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                        )
                    kv_cache = clean_kv
                    per_row_kv_caches = None
                    next_logits = re_out.logits[:, -1, :]
                    gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
                    re_last = re_out.output_prov[:, -1:]
                    last_prov = torch.where(
                        re_last != 0, re_last, torch.full_like(re_last, pub_bit)
                    ) | gen_exp_bits
                    if compact_on_downgrade:
                        generated = clean_ids
                        all_prov = clean_prov
                else:
                    if compact_on_downgrade:
                        if was_training:
                            self.train()
                        raise ValueError(
                            "compact_on_downgrade=True requires uniform untainted lengths across batch rows "
                            "when bsz > 1; pass compact_on_downgrade=False for ragged batched downgrades"
                        )
                    row_kvs: list[GovernedKVCache] = []
                    row_logits: list[torch.Tensor] = []
                    row_last_provs: list[torch.Tensor] = []
                    for b_i in range(bsz):
                        idx_b = torch.nonzero(keep_mask[b_i], as_tuple=False).squeeze(-1)
                        clean_ids_b = generated[b_i : b_i + 1].index_select(1, idx_b)
                        clean_prov_b = all_prov[b_i : b_i + 1].index_select(1, idx_b)
                        kv_b = GovernedKVCache(n_layers=len(self.blocks))
                        re_out_b = self.forward(
                            input_ids=clean_ids_b,
                            ticket=active_ticket,
                            token_prov=clean_prov_b,
                            kv_cache=kv_b,
                        )
                        if re_out_b.denied or re_out_b.logits is None or re_out_b.output_prov is None:
                            if was_training:
                                self.train()
                            return GenerationResult(
                                tokens=generated,
                                token_prov=all_prov.detach().cpu().tolist(),
                                denied=True,
                                denied_at_step=step,
                                quarantined_positions=quarantined_positions,
                                redacted_restricted_positions=redacted_restricted_positions,
                                post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                            )
                        row_kvs.append(kv_b)
                        row_logits.append(re_out_b.logits[:, -1, :])
                        row_last_provs.append(re_out_b.output_prov[:, -1:])

                    per_row_kv_caches = row_kvs
                    next_logits = torch.cat(row_logits, dim=0)
                    gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
                    re_last_all = torch.cat(row_last_provs, dim=0)
                    last_prov = torch.where(
                        re_last_all != 0, re_last_all, torch.full_like(re_last_all, pub_bit)
                    ) | gen_exp_bits

            if not active_ticket.is_authorized(token_select_mask, authority=self.authority):
                if was_training:
                    self.train()
                return GenerationResult(
                    tokens=generated,
                    token_prov=all_prov.detach().cpu().tolist(),
                    denied=True,
                    denied_at_step=step,
                    quarantined_positions=quarantined_positions,
                    redacted_restricted_positions=redacted_restricted_positions,
                    post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                )

            next_token = self._sample_token(
                next_logits, temperature=temperature, top_k=top_k, generator=active_rng
            )
            generated = torch.cat([generated, next_token], dim=1)
            if downgraded:
                post_dg_chunks.append(next_token)
            all_prov = torch.cat([all_prov, last_prov], dim=1)

            if generated.shape[1] >= self.config.max_seq_len:
                break

            if per_row_kv_caches is not None:
                step_row_logits: list[torch.Tensor] = []
                step_row_provs: list[torch.Tensor] = []
                for b_i in range(bsz):
                    so_b = self.forward(
                        input_ids=next_token[b_i : b_i + 1],
                        ticket=active_ticket,
                        token_prov=last_prov[b_i : b_i + 1],
                        kv_cache=per_row_kv_caches[b_i],
                    )
                    if so_b.denied or so_b.logits is None or so_b.output_prov is None:
                        if was_training:
                            self.train()
                        return GenerationResult(
                            tokens=generated,
                            token_prov=all_prov.detach().cpu().tolist(),
                            denied=True,
                            denied_at_step=step + 1,
                            quarantined_positions=quarantined_positions,
                            redacted_restricted_positions=redacted_restricted_positions,
                            post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                        )
                    step_row_logits.append(so_b.logits[:, -1, :])
                    step_row_provs.append(so_b.output_prov[:, -1:])
                next_logits = torch.cat(step_row_logits, dim=0)
                gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
                so_last = torch.cat(step_row_provs, dim=0)
                last_prov = torch.where(
                    so_last != 0, so_last, torch.full_like(so_last, pub_bit)
                ) | gen_exp_bits
            else:
                step_out = self.forward(
                    input_ids=next_token,
                    ticket=active_ticket,
                    token_prov=last_prov,
                    kv_cache=kv_cache,
                )
                if step_out.denied or step_out.logits is None or step_out.output_prov is None:
                    if was_training:
                        self.train()
                    return GenerationResult(
                        tokens=generated,
                        token_prov=all_prov.detach().cpu().tolist(),
                        denied=True,
                        denied_at_step=step + 1,
                        quarantined_positions=quarantined_positions,
                        redacted_restricted_positions=redacted_restricted_positions,
                        post_downgrade_tokens=torch.cat(post_dg_chunks, dim=1) if post_dg_chunks else None,
                    )
                next_logits = step_out.logits[:, -1, :]
                gen_exp_bits = active_ticket.active_experts & active_ticket.capabilities
                so_last = step_out.output_prov[:, -1:]
                last_prov = torch.where(
                    so_last != 0, so_last, torch.full_like(so_last, pub_bit)
                ) | gen_exp_bits

        if was_training:
            self.train()

        return GenerationResult(
            tokens=generated,
            token_prov=all_prov.detach().cpu().tolist(),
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
