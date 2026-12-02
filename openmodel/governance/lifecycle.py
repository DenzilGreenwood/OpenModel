"""OM-R001..R005 Complete G1-G7 learning lifecycle gates and boundary verification."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from openmodel.config import ModelConfig, TrainingConfig
from openmodel.data.governed_loader import (
    DatasetManifest,
    GovernedDataIngestor,
    SyntheticCompartmentSource,
)
from openmodel.data.tokenizer import train_public_tokenizer
from openmodel.governance.authority import (
    COND_OK,
    DomainRegistry,
    GovBit,
    OP_MASK_REGISTRY,
    Ticket,
)
from openmodel.governance.optimizer import GovernedAdamW, partition_model_state
from openmodel.governance.policy import default_openmodel_policy
from openmodel.governance.sentinel import DENIED, PolicyViolationError, is_denied
from openmodel.model.slm import GovernedOutput, OpenModelSLM
from openmodel.training.trainer import GovernedTrainer

LOSS_CALC_MASK: int = int(GovBit.B6_TENSOR | GovBit.B1_SESSION)  # 0x42
BACKWARD_GRAD_MASK: int = OP_MASK_REGISTRY["optimizer_learn"]  # 0xC2


def governed_cross_entropy(
    logits_or_output: GovernedOutput | torch.Tensor | Any,
    targets: torch.Tensor,
    ticket: Ticket,
    vocab_size: int | None = None,
) -> Any:
    """Gate G_3: Execute loss computation only when inputs are non-DENIED and ticket permits 0x42."""
    if is_denied(logits_or_output) or not ticket.is_authorized(LOSS_CALC_MASK):
        return DENIED
    if isinstance(logits_or_output, GovernedOutput):
        if logits_or_output.denied or logits_or_output.logits is None:
            return DENIED
        logits = logits_or_output.logits
    else:
        logits = logits_or_output

    v_dim = vocab_size if vocab_size is not None else int(logits.shape[-1])
    return F.cross_entropy(logits.float().reshape(-1, v_dim), targets.reshape(-1))


def governed_backward(loss: Any, ticket: Ticket) -> bool | Any:
    """Gate G_4: Execute backward pass only when loss is non-DENIED and ticket permits 0xC2."""
    if is_denied(loss) or not ticket.is_authorized(BACKWARD_GRAD_MASK):
        return DENIED
    loss.backward()
    return True


def verify_complete_lifecycle_g1_g7(
    config: ModelConfig,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Independently test authorized vs. denied behavior at every lifecycle boundary G1..G7,
    plus the 4-way distinction: denied op vs. absent op vs. frozen param vs. authorized grad."""
    torch.manual_seed(seed)
    dev = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
    reg = DomainRegistry(config.domains)
    policy = default_openmodel_policy(reg)
    model = OpenModelSLM(config, policy).to(dev)
    parts = partition_model_state(model, reg)

    tok = train_public_tokenizer(
        SyntheticCompartmentSource(seed=seed).iter_texts("public", max_docs=60),
        vocab_size=config.vocab_size,
        domain="public",
    )
    ingestor = GovernedDataIngestor(
        registry=reg,
        tokenizer=tok,
        seq_len=min(16, config.max_seq_len),
        batch_size=2,
        source_mode="synthetic",
        seed=seed,
    )

    # G1: Dataset admission
    med_train_ticket = Ticket.for_training(reg, "medical")
    bad_g1_ticket = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=OP_MASK_REGISTRY["data_ingest"],
        capabilities=reg.bit("public"),
    )
    g1_denied = is_denied(ingestor.open_domain_batches("medical", bad_g1_ticket, max_batches=1))
    g1_stream = ingestor.open_domain_batches("medical", med_train_ticket, max_batches=1)
    assert not is_denied(g1_stream)
    batch = next(g1_stream)
    in_ids = batch.input_ids.to(dev)
    tgt_ids = batch.target_ids.to(dev)

    # G2: Forward computation (authorized vs. missing layer/cond denial) & 4-way operator distinction
    pub_ticket = Ticket.for_public_inference(reg)
    # 2a. Absent expert branch: public_only ticket does not activate medical
    model.reset_counters()
    pub_prov = [[0] + [reg.bit("public")] * (in_ids.shape[1] - 1) for _ in range(in_ids.shape[0])]
    out_absent = model(in_ids, pub_ticket, token_prov=pub_prov)
    counts_absent = model.total_dispatch_counts()
    absent_ok = (
        not out_absent.denied
        and counts_absent["dispatches"]["medical"] == 0
        and counts_absent["denials"]["medical"] == 0
    )

    # 2b. Denied expert branch: medical expert requested without capability
    model.reset_counters()
    t_denied_exp = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=med_train_ticket.gov_byte,
        capabilities=reg.bit("public"),
        active_experts=reg.bit("medical"),
    )
    out_denied_exp = model(in_ids, t_denied_exp, token_prov=batch.token_prov, return_sentinel=True)
    counts_denied_exp = model.total_dispatch_counts()
    denied_op_ok = (
        is_denied(out_denied_exp)
        and counts_denied_exp["dispatches"]["medical"] == 0
        and counts_denied_exp["denials"]["medical"] > 0
    )

    # 2c. Generic G2 forward denial (bad cond_byte)
    bad_g2_ticket = Ticket(
        valid=True,
        cond_byte=0x7E,
        gov_byte=med_train_ticket.gov_byte,
        capabilities=med_train_ticket.capabilities,
        active_experts=med_train_ticket.active_experts,
    )
    g2_denied = is_denied(model(in_ids, bad_g2_ticket, token_prov=batch.token_prov, return_sentinel=True))

    # 2d. Authorized forward
    out_auth = model(in_ids, med_train_ticket, token_prov=batch.token_prov)
    assert not out_auth.denied and out_auth.logits is not None

    # G3: Loss calculation
    bad_g3_ticket = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=int(GovBit.B1_SESSION),  # missing B6_TENSOR
        capabilities=med_train_ticket.capabilities,
    )
    g3_denied = is_denied(governed_cross_entropy(out_auth, tgt_ids, bad_g3_ticket, config.vocab_size))
    g3_denied_cascade = is_denied(governed_cross_entropy(DENIED, tgt_ids, med_train_ticket, config.vocab_size))
    loss = governed_cross_entropy(out_auth, tgt_ids, med_train_ticket, config.vocab_size)
    g3_auth_ok = (not is_denied(loss)) and isinstance(loss, torch.Tensor) and float(loss.item()) > 0.0

    # G4: Backward computation (denied -> zero grads; authorized -> nonzero medical grads; frozen param test)
    model.zero_grad(set_to_none=True)
    bad_g4_ticket = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=LOSS_CALC_MASK,  # has B6|B1, missing B7_WEIGHT
        capabilities=med_train_ticket.capabilities,
    )
    g4_denied = is_denied(governed_backward(loss, bad_g4_ticket))
    g4_denied_zero_grads = all(p.grad is None for p in model.parameters())

    g4_res = governed_backward(loss, med_train_ticket)
    g4_auth_ok = (not is_denied(g4_res)) and g4_res is True
    med_grad_norm = sum(
        float(p.grad.detach().float().pow(2).sum().item())
        for p in parts["medical"].params
        if p.grad is not None
    ) ** 0.5
    pub_grad_present = any(p.grad is not None for p in parts["public"].params)

    # 4-way distinction check for requires_grad=False frozen parameter vs governed dispatch
    frozen_probe_ok = True
    sample_med_p = parts["medical"].params[0]
    sample_med_p.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    out_frozen_test = model(in_ids, med_train_ticket, token_prov=batch.token_prov)
    loss_f = governed_cross_entropy(out_frozen_test, tgt_ids, med_train_ticket, config.vocab_size)
    governed_backward(loss_f, med_train_ticket)
    frozen_probe_ok = (sample_med_p.grad is None) and (not sample_med_p.requires_grad)
    sample_med_p.requires_grad_(True)
    model.zero_grad(set_to_none=True)

    # G5: Optimizer transition (denied -> unchanged digests; authorized -> medical mutates, public frozen)
    lr_by_dom = {d: 1e-3 for d in reg.domains}
    gov_opt = GovernedAdamW(model, policy, lr_by_domain=lr_by_dom)
    dig_before = gov_opt.all_group_digests()

    bad_g5_ticket = Ticket(
        valid=True,
        cond_byte=COND_OK,
        gov_byte=LOSS_CALC_MASK,  # missing B7_WEIGHT
        capabilities=med_train_ticket.capabilities,
        active_experts=med_train_ticket.active_experts,
    )
    flags_denied = gov_opt.step("medical", bad_g5_ticket, grad_clip=1.0, verify_freeze=True)
    dig_after_denied = gov_opt.all_group_digests()
    g5_denied_ok = (not any(flags_denied.values())) and (dig_before == dig_after_denied)

    # Authorized G5 step
    out_auth2 = model(in_ids, med_train_ticket, token_prov=batch.token_prov)
    loss2 = governed_cross_entropy(out_auth2, tgt_ids, med_train_ticket, config.vocab_size)
    governed_backward(loss2, med_train_ticket)
    flags_auth = gov_opt.step("medical", med_train_ticket, grad_clip=1.0, verify_freeze=True)
    dig_after_auth = gov_opt.all_group_digests()
    g5_auth_ok = (
        flags_auth["medical"] is True
        and flags_auth["public"] is False
        and dig_after_auth["public"] == dig_before["public"]
        and dig_after_auth["medical"] != dig_before["medical"]
    )

    # G6: Checkpoint persistence (denied without B0_ACTION -> PolicyViolationError; authorized -> writes)
    t_cfg = TrainingConfig(device=str(dev), dtype="float32", batch_size=2, seq_len=in_ids.shape[1])
    trainer = GovernedTrainer(model=model, policy=policy, optimizer=gov_opt, config=t_cfg)
    manifest = DatasetManifest()
    manifest.record_batch(batch, docs_in_batch=1)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_denied_dir = Path(tmpdir) / "denied_ckpt"
        bad_g6_ticket = Ticket.for_training(reg, "medical")  # lacks B0_ACTION
        g6_denied_ok = False
        try:
            trainer.save_checkpoint(ckpt_denied_dir, manifest=manifest, export_ticket=bad_g6_ticket)
        except PolicyViolationError:
            g6_denied_ok = not ckpt_denied_dir.exists()

        ckpt_ok_dir = Path(tmpdir) / "ok_ckpt"
        trainer.save_checkpoint(
            ckpt_ok_dir,
            manifest=manifest,
            export_ticket=Ticket.for_checkpoint_export(reg),
        )
        g6_auth_ok = (ckpt_ok_dir / "weights_public.safetensors").exists() and (
            ckpt_ok_dir / "weights_medical.safetensors"
        ).exists()

    # G7: Evaluation & generation release gate
    prompt = in_ids[:1, :4]
    gen_denied = model.generate(prompt, t_denied_exp, max_new_tokens=2, temperature=0.0)
    g7_denied_ok = gen_denied.denied and gen_denied.denied_at_step == 0
    gen_pub = model.generate(prompt, pub_ticket, max_new_tokens=2, temperature=0.0)
    g7_auth_ok = (not gen_pub.denied) and gen_pub.tokens.shape[1] == prompt.shape[1] + 2

    gates = {
        "G1_dataset_admission": {"denied_ok": g1_denied, "authorized_ok": True},
        "G2_forward_computation": {
            "denied_ok": g2_denied,
            "absent_expert_ok": absent_ok,
            "denied_expert_ok": denied_op_ok,
            "frozen_param_distinction_ok": frozen_probe_ok,
            "authorized_ok": True,
        },
        "G3_loss_calculation": {
            "denied_ok": g3_denied and g3_denied_cascade,
            "authorized_ok": g3_auth_ok,
        },
        "G4_backward_computation": {
            "denied_ok": g4_denied and g4_denied_zero_grads,
            "authorized_ok": g4_auth_ok and med_grad_norm > 0.0,
            "med_grad_norm": med_grad_norm,
            "public_grad_present_before_omega": pub_grad_present,
        },
        "G5_optimizer_transition": {
            "denied_ok": g5_denied_ok,
            "authorized_ok": g5_auth_ok,
        },
        "G6_checkpoint_persistence": {
            "denied_ok": g6_denied_ok,
            "authorized_ok": g6_auth_ok,
        },
        "G7_evaluation_release": {
            "denied_ok": g7_denied_ok,
            "authorized_ok": g7_auth_ok,
        },
    }
    all_passed = all(
        all(bool(v) for k, v in g.items() if k.endswith("_ok"))
        for g in gates.values()
    )
    return {"all_passed": all_passed, "device": str(dev), "gates": gates}
