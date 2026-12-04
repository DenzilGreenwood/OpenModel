"""Governed trainer, held-out evaluation, pre/post public phase hashes, & split checkpoints."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Iterable

from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
import torch

from openmodel.config import ModelConfig, TrainingConfig
from openmodel.data.governed_loader import DatasetManifest, GovernedDataIngestor
from openmodel.governance.authority import OP_MASK_REGISTRY, Ticket, TicketAuthority
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import GovernancePolicy
from openmodel.governance.primitives import governed_backward, governed_cross_entropy
from openmodel.governance.sentinel import PolicyViolationError, is_denied
from openmodel.governance.verification import GraphAuditReport, MultiConfigGraphAuditReport
from openmodel.model.slm import OpenModelSLM


@dataclass
class StageSummary:
    """Metrics and pre/post freeze audit proof for one domain training stage."""

    domain: str
    steps_completed: int
    initial_loss: float
    final_loss: float
    mean_loss: float
    tokens_processed: int
    elapsed_sec: float
    freeze_audits_passed: int
    frozen_groups_verified: list[str]
    public_digest_before: str = ""
    public_digest_after: str = ""
    public_unchanged: bool = True


class GovernedTrainer:
    """Executes OM-R005 governed training across public and restricted domain compartments."""

    def __init__(
        self,
        model: OpenModelSLM,
        policy: GovernancePolicy,
        optimizer: GovernedAdamW,
        config: TrainingConfig,
        *,
        authority: TicketAuthority | None = None,
    ) -> None:
        self.model = model
        self.policy = policy
        self.registry = policy.registry
        self.optimizer = optimizer
        self.config = config
        self.authority = authority
        if authority is not None:
            self.model.set_authority(authority)
            self.optimizer.set_authority(authority)

        use_cuda = config.device == "cuda" and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.model.to(self.device)

        if (
            self.device.type == "cuda"
            and config.dtype == "bfloat16"
            and torch.cuda.is_bf16_supported()
        ):
            self.amp_dtype = torch.bfloat16
            self.amp_enabled = True
        elif self.device.type == "cuda" and config.dtype == "float16":
            self.amp_dtype = torch.float16
            self.amp_enabled = True
        else:
            self.amp_dtype = torch.float32
            self.amp_enabled = False

    def train_domain_stage(
        self,
        domain: str,
        ingestor: GovernedDataIngestor,
        num_steps: int,
        manifest: DatasetManifest,
        split_role: str = "train",
        ticket: Ticket | None = None,
    ) -> StageSummary:
        """Train on one compartment with G1-G5 lifecycle gates, pre/post SHA-256 digests, and Ω freeze checks."""
        if num_steps <= 0:
            dig = self.optimizer.group_state_digest("public")
            return StageSummary(
                domain=domain,
                steps_completed=0,
                initial_loss=0.0,
                final_loss=0.0,
                mean_loss=0.0,
                tokens_processed=0,
                elapsed_sec=0.0,
                freeze_audits_passed=0,
                frozen_groups_verified=[],
                public_digest_before=dig,
                public_digest_after=dig,
                public_unchanged=True,
            )

        if ticket is None:
            if self.authority is not None:
                raise PolicyViolationError(
                    f"Trainer self-minting is forbidden when TicketAuthority is configured; "
                    f"pass an authority-signed stage ticket for domain={domain!r}"
                )
            active_ticket = Ticket.for_training(self.registry, domain)
        else:
            active_ticket = ticket

        self.optimizer.configure_domain_schedule_if_default(
            domain, total_steps=num_steps, warmup_steps=self.config.warmup_steps
        )

        self.model.train()
        dom_bit = self.registry.bit(domain)
        grad_accum = max(1, self.config.grad_accum_steps)
        total_micro_batches = num_steps * grad_accum

        batch_iter = ingestor.open_domain_batches(
            domain=domain,
            ticket=active_ticket,
            max_batches=total_micro_batches,
            manifest=manifest,
            split_role=split_role,
            authority=self.authority,
        )
        if is_denied(batch_iter):
            raise PolicyViolationError(
                f"Gate G_1 denied ingestion for training domain {domain!r}"
            )

        frozen_groups = [
            d for d in self.registry.domains if not self.policy.omega_allows(domain, d)
        ]
        digests_before = self.optimizer.all_group_digests()

        losses: list[float] = []
        tokens_processed = 0
        freeze_audits_passed = 0
        t0 = time.perf_counter()

        self.optimizer.zero_grad()
        for step in range(1, num_steps + 1):
            step_loss = 0.0
            for _ in range(grad_accum):
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    break
                input_ids = batch.input_ids.to(self.device, non_blocking=True)
                target_ids = batch.target_ids.to(self.device, non_blocking=True)
                # Keep token_prov on CPU so BOS/provenance checks run without GPU->CPU syncs
                token_prov_cpu = batch.token_prov
                tokens_processed += int(input_ids.numel())

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    out = self.model(
                        input_ids=input_ids, ticket=active_ticket, token_prov=token_prov_cpu
                    )
                    if out.denied or out.logits is None:
                        raise PolicyViolationError(
                            f"Gate G_2 forward denied during '{domain}' training"
                        )
                    loss = governed_cross_entropy(
                        out,
                        target_ids,
                        ticket=active_ticket,
                        vocab_size=self.model.config.vocab_size,
                        req_domains_mask=dom_bit,
                        authority=self.authority,
                    )
                    if is_denied(loss):
                        raise PolicyViolationError(
                            f"Gate G_3 loss calculation denied during '{domain}' training"
                        )
                    scaled_loss = loss / grad_accum

                bwd_ok = governed_backward(
                    scaled_loss,
                    ticket=active_ticket,
                    req_domains_mask=dom_bit,
                    authority=self.authority,
                )
                if is_denied(bwd_ok):
                    raise PolicyViolationError(
                        f"Gate G_4 backward pass denied during '{domain}' training"
                    )
                step_loss += float(loss.item()) / grad_accum

            should_verify = (
                step == 1
                or step == num_steps
                or (self.config.audit_every > 0 and step % self.config.audit_every == 0)
            )
            step_flags = self.optimizer.step(
                batch_domain=domain,
                ticket=active_ticket,
                grad_clip=self.config.grad_clip,
                verify_freeze=should_verify,
            )
            if not step_flags.get(domain, False):
                raise PolicyViolationError(
                    f"Gate G_5 optimizer transition denied during '{domain}' training"
                )
            if should_verify:
                freeze_audits_passed += 1

            losses.append(step_loss)
            if self.config.log_every > 0 and (
                step == 1 or step % self.config.log_every == 0 or step == num_steps
            ):
                print(
                    f"[{domain}] step {step}/{num_steps} | loss={step_loss:.4f}"
                    + (" | freeze_audit=OK" if should_verify else "")
                )

        elapsed = time.perf_counter() - t0
        digests_after = self.optimizer.all_group_digests()
        manifest.record_phase_audit(
            stage_domain=domain,
            digests_before=digests_before,
            digests_after=digests_after,
            frozen_groups=frozen_groups,
        )

        pub_unchanged = digests_before["public"] == digests_after["public"]
        if domain != "public" and not pub_unchanged:
            raise RuntimeError(
                f"OM-R005 VIOLATION: public digest mutated during '{domain}' training stage!"
            )

        return StageSummary(
            domain=domain,
            steps_completed=len(losses),
            initial_loss=losses[0] if losses else 0.0,
            final_loss=losses[-1] if losses else 0.0,
            mean_loss=(sum(losses) / len(losses)) if losses else 0.0,
            tokens_processed=tokens_processed,
            elapsed_sec=elapsed,
            freeze_audits_passed=freeze_audits_passed,
            frozen_groups_verified=frozen_groups,
            public_digest_before=digests_before["public"],
            public_digest_after=digests_after["public"],
            public_unchanged=pub_unchanged,
        )

    @torch.no_grad()
    def evaluate_domain(
        self,
        domain: str,
        ingestor: GovernedDataIngestor,
        num_batches: int = 4,
        active_experts: list[str] | None = None,
        manifest: DatasetManifest | None = None,
        ingest_ticket: Ticket | None = None,
        eval_ticket: Ticket | None = None,
    ) -> dict[str, Any]:
        """Evaluate cross-entropy loss and perplexity on held-out document-level split."""
        was_training = self.model.training
        self.model.eval()

        if active_experts is None:
            experts = [] if domain == "public" else [domain]
        else:
            experts = list(active_experts)

        if self.authority is not None and (ingest_ticket is None or eval_ticket is None):
            if was_training:
                self.model.train()
            raise PolicyViolationError(
                "Trainer self-minting is forbidden when TicketAuthority is configured; "
                "pass signed ingest_ticket and eval_ticket"
            )

        # Ingest requires domain bit; inference ticket grants requested capabilities/experts
        eff_ingest_ticket = ingest_ticket or Ticket.for_domain_inference(
            self.registry, domains=["public", domain], active_experts=experts
        )
        batch_iter = ingestor.open_domain_batches(
            domain=domain,
            ticket=eff_ingest_ticket,
            max_batches=num_batches,
            manifest=manifest,
            split_role="val",
            authority=self.authority,
        )
        if is_denied(batch_iter):
            if was_training:
                self.model.train()
            raise PolicyViolationError(f"Gate G_1 denied held-out eval stream for {domain!r}")

        eff_eval_ticket = eval_ticket or (
            Ticket.for_public_inference(self.registry)
            if not experts
            else Ticket.for_domain_inference(
                self.registry, domains=["public", domain], active_experts=experts
            )
        )
        # If evaluating a restricted domain using public-only inference, eval data carries public-readable prov
        use_public_prov = domain != "public" and not experts

        total_loss = 0.0
        total_tokens = 0
        batches_eval = 0

        for batch in batch_iter:
            input_ids = batch.input_ids.to(self.device)
            target_ids = batch.target_ids.to(self.device)
            if use_public_prov:
                prov = torch.full_like(batch.token_prov, self.registry.bit("public"))
                prov[:, 0] = 0
            else:
                prov = batch.token_prov

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                out = self.model(input_ids=input_ids, ticket=eff_eval_ticket, token_prov=prov)
                if out.denied or out.logits is None:
                    if was_training:
                        self.model.train()
                    raise PolicyViolationError(f"Eval forward denied for domain={domain!r}")
                loss = governed_cross_entropy(
                    out,
                    target_ids,
                    ticket=eff_eval_ticket,
                    vocab_size=self.model.config.vocab_size,
                    authority=self.authority,
                )
                if is_denied(loss):
                    if was_training:
                        self.model.train()
                    raise PolicyViolationError(f"Gate G_3 denied eval loss for domain={domain!r}")
            n_tok = int(target_ids.numel())
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
            batches_eval += 1

        if was_training:
            self.model.train()

        mean_loss = total_loss / max(1, total_tokens)
        return {
            "domain": domain,
            "active_experts": experts,
            "batches": batches_eval,
            "tokens": total_tokens,
            "val_loss": mean_loss,
            "val_ppl": math.exp(min(mean_loss, 20.0)),
        }

    def evaluate_all_domains(
        self,
        ingestor: GovernedDataIngestor,
        num_batches: int = 4,
        manifest: DatasetManifest | None = None,
    ) -> dict[str, Any]:
        """Evaluate held-out public and restricted compartments (with & without expert)."""
        results: dict[str, Any] = {}
        results["public"] = self.evaluate_domain(
            "public", ingestor, num_batches=num_batches, active_experts=[], manifest=manifest
        )
        for dom in self.registry.restricted_domains:
            results[f"{dom}_with_expert"] = self.evaluate_domain(
                dom, ingestor, num_batches=num_batches, active_experts=[dom], manifest=manifest
            )
            results[f"{dom}_public_only"] = self.evaluate_domain(
                dom, ingestor, num_batches=num_batches, active_experts=[], manifest=manifest
            )
        return results

    def run_full_curriculum(
        self,
        ingestor: GovernedDataIngestor,
        manifest: DatasetManifest | None = None,
        split_role: str = "train",
        stage_tickets: dict[str, Ticket] | None = None,
    ) -> tuple[list[StageSummary], DatasetManifest]:
        """Run Stage 1 (public foundation) followed by Stage 2 (isolated restricted experts)."""
        manifest = manifest or DatasetManifest()
        summaries: list[StageSummary] = []
        tickets_map = stage_tickets or {}

        if self.config.public_steps > 0:
            summaries.append(
                self.train_domain_stage(
                    domain="public",
                    ingestor=ingestor,
                    num_steps=self.config.public_steps,
                    manifest=manifest,
                    split_role=split_role,
                    ticket=tickets_map.get("public"),
                )
            )

        if self.config.expert_steps_per_domain > 0:
            for dom in self.registry.restricted_domains:
                summaries.append(
                    self.train_domain_stage(
                        domain=dom,
                        ingestor=ingestor,
                        num_steps=self.config.expert_steps_per_domain,
                        manifest=manifest,
                        split_role=split_role,
                        ticket=tickets_map.get(dom),
                    )
                )

        return summaries, manifest

    def save_checkpoint(
        self,
        output_dir: str | Path,
        manifest: DatasetManifest,
        graph_audit: GraphAuditReport | MultiConfigGraphAuditReport | None = None,
        summaries: list[StageSummary] | None = None,
        eval_results: dict[str, Any] | None = None,
        tokenizer_path: str | Path | None = None,
        export_ticket: Ticket | None = None,
    ) -> Path:
        """Persist per-compartment weights, optimizer states, policy, and evidence (fail-closed without B0_ACTION)."""
        if export_ticket is None:
            raise PolicyViolationError(
                "Checkpoint export denied: explicit export_ticket with B0_ACTION (0x83) is required"
            )
        if not export_ticket.is_authorized(
            OP_MASK_REGISTRY["checkpoint_export"], authority=self.authority
        ):
            raise PolicyViolationError(
                "Checkpoint export denied: requires B0_ACTION | B1_SESSION | B7_WEIGHT (0x83), "
                "cond_byte=0x7F, and valid authority signature"
            )

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Map each parameter object id -> state_dict key
        param_id_to_name = {id(p): name for name, p in self.model.named_parameters()}
        partitions = partition_model_state(self.model, self.registry)
        state_cpu = {k: v.detach().to("cpu").contiguous() for k, v in self.model.state_dict().items()}

        weight_manifest: dict[str, dict[str, str]] = {}
        for dom, part in partitions.items():
            dom_tensors: dict[str, torch.Tensor] = {}
            for p in part.params:
                pname = param_id_to_name.get(id(p))
                if pname is None:
                    raise RuntimeError(f"Unmapped parameter id={id(p)} during split checkpoint save")
                dom_tensors[pname] = state_cpu[pname]
                weight_manifest[pname] = {"domain": dom, "file": f"weights_{dom}.safetensors"}
            save_safetensors(dom_tensors, str(out / f"weights_{dom}.safetensors"))
            torch.save(self.optimizer.domain_state_dict(dom), str(out / f"opt_{dom}.pt"))

        (out / "weight_manifest.json").write_text(
            json.dumps(weight_manifest, indent=2), encoding="utf-8"
        )

        self.model.config.save_json(out / "config.json")
        (out / "policy.json").write_text(
            json.dumps(self.policy.to_dict(), indent=2), encoding="utf-8"
        )
        manifest.save_json(out / "manifest.json")

        if graph_audit is not None:
            graph_audit.save_json(out / "graph_audit.json")

        if eval_results is not None:
            (out / "eval_results.json").write_text(
                json.dumps(eval_results, indent=2), encoding="utf-8"
            )

        summary_payload: dict[str, Any] = {
            "parameter_counts": self.model.parameter_counts(),
            "group_digests": self.optimizer.all_group_digests(),
            "training_config": self.config.to_dict(),
            "stages": [asdict(s) for s in (summaries or [])],
            "eval_results": eval_results,
        }
        (out / "training_summary.json").write_text(
            json.dumps(summary_payload, indent=2), encoding="utf-8"
        )

        if tokenizer_path is not None and Path(tokenizer_path).exists():
            src_tok = Path(tokenizer_path).resolve()
            dst_tok = (out / "tokenizer.json").resolve()
            if src_tok != dst_tok:
                shutil.copy2(src_tok, dst_tok)

        return out


def load_checkpoint(
    ckpt_dir: str | Path,
    device: str = "cpu",
    domains: Iterable[str] | None = None,
) -> tuple[OpenModelSLM, ModelConfig, GovernancePolicy]:
    """Restore OpenModelSLM from per-compartment safetensors (or legacy model.safetensors)."""
    ckpt = Path(ckpt_dir)
    config = ModelConfig.load_json(ckpt / "config.json")
    policy = GovernancePolicy.from_dict(
        json.loads((ckpt / "policy.json").read_text(encoding="utf-8"))
    )
    model = OpenModelSLM(config=config, policy=policy)

    selected_domains = list(domains) if domains is not None else list(policy.registry.domains)
    split_files = [ckpt / f"weights_{dom}.safetensors" for dom in selected_domains]

    if (ckpt / "weights_public.safetensors").exists():
        loaded_tensors: dict[str, torch.Tensor] = {}
        for dom, fpath in zip(selected_domains, split_files):
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Requested compartment '{dom}' weights missing at {fpath}"
                )
            loaded_tensors.update(load_safetensors(str(fpath), device="cpu"))
        strict_load = set(selected_domains) == set(policy.registry.domains)
        model.load_state_dict(loaded_tensors, strict=strict_load)
    elif (ckpt / "model.safetensors").exists():
        tensors = load_safetensors(str(ckpt / "model.safetensors"), device="cpu")
        model.load_state_dict(tensors, strict=True)
    else:
        raise FileNotFoundError(f"No weights_*.safetensors or model.safetensors found in {ckpt}")

    target_dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    model.to(target_dev)
    return model, config, policy
