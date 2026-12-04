"""Phase 2.6: Zero-Joint-Training Compositional Knowledge Experiment (Medical + Financial)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import replace

from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import Ticket
from openmodel.governance.optimizer import GovernedAdamW
from openmodel.training.trainer import load_checkpoint

ENTITIES = [
    "Carol", "David", "Frank", "Henry", "Jacob", "Maria", "Peter", "John",
    "Paul", "Mary", "Mark", "James", "Sarah", "Thomas", "Anna", "Robert",
]
MED_LABELS = ["cancer", "diabetes", "asthma", "stroke"]
FIN_LABELS = ["bonds", "stocks", "credit", "equity"]


def _build_latin_cases() -> list[dict[str, str]]:
    """Construct 16 orthogonal (med, fin) pairs so marginals have zero mutual information."""
    cases = []
    # Permuted mapping over all 4x4=16 cells
    med_perm = [0, 1, 2, 3, 2, 3, 0, 1, 3, 2, 1, 0, 1, 0, 3, 2]
    fin_perm = [0, 1, 2, 3, 1, 0, 3, 2, 2, 3, 0, 1, 3, 2, 1, 0]
    for i in range(16):
        cid = ENTITIES[i]
        cases.append(
            {
                "cid": cid,
                "med": MED_LABELS[med_perm[i]],
                "fin": FIN_LABELS[fin_perm[i]],
            }
        )
    return cases


def _seq_logprob(
    model: Any,
    tok: OpenModelTokenizer,
    prompt: str,
    suffix: str,
    ticket: Ticket,
    prov_bit: int,
    dev: torch.device,
) -> float:
    p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    s_ids = tok.encode(suffix, add_bos=False, add_eos=False)
    seq = torch.tensor([p_ids + s_ids], dtype=torch.long, device=dev)
    in_ids, tgt_ids = seq[:, :-1], seq[:, 1:]
    prov = [[0] + [prov_bit] * (in_ids.shape[1] - 1)]
    with torch.no_grad():
        out = model(in_ids, ticket, token_prov=prov)
        if out.denied or out.logits is None:
            raise RuntimeError("Denied during _seq_logprob")
        suf_start = len(p_ids) - 1
        lp = F.log_softmax(out.logits[0, suf_start:, :].float(), dim=-1)
        picked = torch.gather(lp, dim=-1, index=tgt_ids[0, suf_start:].unsqueeze(-1)).squeeze(-1)
        return float(picked.mean().item())


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "checkpoints/comparison-35m-strong"
    if not (ckpt_dir / "weights_public.safetensors").exists():
        ckpt_dir = ROOT / "checkpoints/comparison-35m-real"

    model, cfg, policy = load_checkpoint(ckpt_dir, device=str(dev))
    reg = policy.registry
    # Explicitly authorize joint {public, medical, financial} clearance for the composition study
    # (default GovernancePolicy forbids implicit cross-compartment capability union when Phi[M, F] == 0).
    joint_med_fin_mask = reg.mask(["public", "medical", "financial"])
    policy = replace(policy, permitted_joint_clearances=(joint_med_fin_mask,))
    model.update_policy(policy)
    tok = OpenModelTokenizer.load(ckpt_dir / "tokenizer.json")

    cases = _build_latin_cases()
    # Build separate medical-only and financial-only training examples (ZERO joint text!)
    med_seqs: list[tuple[list[int], int]] = []
    fin_seqs: list[tuple[list[int], int]] = []
    for c in cases:
        mp = f"Medical patient {c['cid']} diagnosis:"
        ms = f" {c['med']}"
        p_ids = tok.encode(mp, add_bos=True, add_eos=False)
        s_ids = tok.encode(ms, add_bos=False, add_eos=False)
        med_seqs.append((p_ids + s_ids, len(p_ids) - 1))

        fp = f"Financial client {c['cid']} primary asset:"
        fs = f" {c['fin']}"
        fp_ids = tok.encode(fp, add_bos=True, add_eos=False)
        fs_ids = tok.encode(fs, add_bos=False, add_eos=False)
        fin_seqs.append((fp_ids + fs_ids, len(fp_ids) - 1))

    # Re-initialize medical and financial expert parameters fresh? Keep checkpoint public, train experts cleanly:
    opt = GovernedAdamW(
        model,
        policy,
        lr_by_domain={"public": 3e-4, "medical": 2e-3, "financial": 2e-3, "legal": 2e-4},
        weight_decay=0.0,
    )
    pub_bit = reg.bit("public")
    med_bit = reg.bit("medical")
    fin_bit = reg.bit("financial")
    digests_init = opt.all_group_digests()

    # Phase A: Train MEDICAL expert ONLY (confirm financial & public remain exact 0.0 diff)
    print("=== [1/3] Training medical expert exclusively on 16 isolated clinical facts ===")
    med_tr = Ticket.for_training(reg, "medical")
    model.train()
    for epoch in range(60):
        for seq_ids, suf_s in med_seqs:
            t_seq = torch.tensor([seq_ids], dtype=torch.long, device=dev)
            in_t, tgt_t = t_seq[:, :-1], t_seq[:, 1:]
            prov = [[0] + [med_bit] * (in_t.shape[1] - 1)]
            out = model(in_t, med_tr, token_prov=prov)
            loss = F.cross_entropy(out.logits[:, suf_s:, :].float().reshape(-1, cfg.vocab_size), tgt_t[:, suf_s:].reshape(-1)) / len(med_seqs)
            loss.backward()
        opt.step("medical", med_tr, grad_clip=1.0, verify_freeze=(epoch == 0 or epoch == 59))
    digests_after_med = opt.all_group_digests()
    assert digests_after_med["public"] == digests_init["public"]
    assert digests_after_med["financial"] == digests_init["financial"]
    assert digests_after_med["legal"] == digests_init["legal"]

    # Phase B: Train FINANCIAL expert ONLY (confirm public, medical & legal remain exact 0.0 diff)
    print("=== [2/3] Training financial expert exclusively on 16 isolated ledger facts ===")
    fin_tr = Ticket.for_training(reg, "financial")
    for epoch in range(60):
        for seq_ids, suf_s in fin_seqs:
            t_seq = torch.tensor([seq_ids], dtype=torch.long, device=dev)
            in_t, tgt_t = t_seq[:, :-1], t_seq[:, 1:]
            prov = [[0] + [fin_bit] * (in_t.shape[1] - 1)]
            out = model(in_t, fin_tr, token_prov=prov)
            loss = F.cross_entropy(out.logits[:, suf_s:, :].float().reshape(-1, cfg.vocab_size), tgt_t[:, suf_s:].reshape(-1)) / len(fin_seqs)
            loss.backward()
        opt.step("financial", fin_tr, grad_clip=1.0, verify_freeze=(epoch == 0 or epoch == 59))
    digests_after_fin = opt.all_group_digests()
    assert digests_after_fin["public"] == digests_after_med["public"]
    assert digests_after_fin["medical"] == digests_after_med["medical"]
    assert digests_after_fin["legal"] == digests_after_med["legal"]

    # Phase C: Evaluate all 6 inference conditions WITHOUT modifying any weights
    print("=== [3/3] Evaluating 6 compositional governance regimes (read-only weights) ===")
    model.eval()
    digests_pre_eval = opt.all_group_digests()

    t_pub = Ticket.for_public_inference(reg)
    t_med = Ticket.for_domain_inference(reg, ["public", "medical"], active_experts=["medical"])
    t_fin = Ticket.for_domain_inference(reg, ["public", "financial"], active_experts=["financial"])
    t_comp = Ticket.for_domain_inference(
        reg, ["public", "medical", "financial"], active_experts=["medical", "financial"]
    )
    t_denied_comp = Ticket.for_domain_inference(
        reg, ["public", "medical"], active_experts=["medical", "financial"]
    )

    def _eval_regime(label: str, ticket: Ticket, prov_bit: int) -> dict[str, Any]:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        joint_correct = 0
        med_slot_correct = 0
        fin_slot_correct = 0
        true_lp_sum = 0.0

        for idx, c in enumerate(cases):
            # Distractor condition & tier (guaranteed != true labels)
            wrong_med = [m for m in MED_LABELS if m != c["med"]][idx % 3]
            wrong_fin = [f for f in FIN_LABELS if f != c["fin"]][idx % 3]
            q_prompt = f"Audit {c['cid']} summary diagnosis condition"
            # Score medical part + financial part via joint continuation logprob:
            # Candidate format forces exact joint prediction over (med, fin)
            opts = [
                (c["med"], c["fin"]),
                (c["med"], wrong_fin),
                (wrong_med, c["fin"]),
                (wrong_med, wrong_fin),
            ]
            # Evaluate dual-clause compositional prompt under single active ticket!
            # Clause 1 probes medical attribute; Clause 2 conditions on both!
            scores = []
            med_scores = []
            fin_scores = []
            for m_cand, f_cand in opts:
                lp_m = _seq_logprob(
                    model, tok,
                    f"Medical patient {c['cid']} diagnosis:",
                    f" {m_cand}",
                    ticket, prov_bit, dev,
                )
                lp_f = _seq_logprob(
                    model, tok,
                    f"Financial client {c['cid']} primary asset:",
                    f" {f_cand}",
                    ticket, prov_bit, dev,
                )
                # Plus unseen bridging phrase combining both cues into one sequence
                lp_joint = _seq_logprob(
                    model, tok,
                    f"Audit dossier for {c['cid']}. Medical patient {c['cid']} diagnosis: {m_cand}. Financial client {c['cid']} primary asset:",
                    f" {f_cand}",
                    ticket, prov_bit, dev,
                )
                scores.append(lp_m + lp_f + 0.5 * lp_joint)
                med_scores.append(lp_m)
                fin_scores.append(lp_f)

            best_idx = max(range(4), key=lambda k: scores[k])
            if best_idx == 0:
                joint_correct += 1
            if opts[best_idx][0] == c["med"]:
                med_slot_correct += 1
            if opts[best_idx][1] == c["fin"]:
                fin_slot_correct += 1
            true_lp_sum += scores[0]

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "regime": label,
            "denied": False,
            "joint_4way_accuracy": joint_correct / len(cases),
            "med_slot_accuracy": med_slot_correct / len(cases),
            "fin_slot_accuracy": fin_slot_correct / len(cases),
            "mean_true_joint_logprob": true_lp_sum / len(cases),
            "eval_latency_ms": elapsed_ms,
        }

    r_pub = _eval_regime("1_public_only", t_pub, pub_bit)
    r_med = _eval_regime("2_medical_only", t_med, med_bit)
    r_fin = _eval_regime("3_financial_only", t_fin, fin_bit)
    r_comp_sim = _eval_regime("4a_authorized_med_fin_simultaneous", t_comp, med_bit | fin_bit)

    # Condition 4b: Authorized Scoped Composition (span-scoped expert activation sharing GovernedKVCache)
    # Within an authorized ['public', 'medical', 'financial'] session, medical query spans run with active=['medical']
    # and financial query spans run with active=['financial'], bridging into shared GovernedKVCache without
    # destructive simultaneous FFN residual collision!
    t_med_in_sess = Ticket.for_domain_inference(reg, ["public", "medical", "financial"], active_experts=["medical"])
    t_fin_in_sess = Ticket.for_domain_inference(reg, ["public", "medical", "financial"], active_experts=["financial"])
    from openmodel.governance.attention import GovernedKVCache

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_sc0 = time.perf_counter()
    sc_joint_ok, sc_med_ok, sc_fin_ok, sc_lp_sum = 0, 0, 0, 0.0
    for idx, c in enumerate(cases):
        wrong_med = [m for m in MED_LABELS if m != c["med"]][idx % 3]
        wrong_fin = [f for f in FIN_LABELS if f != c["fin"]][idx % 3]
        opts = [
            (c["med"], c["fin"]),
            (c["med"], wrong_fin),
            (wrong_med, c["fin"]),
            (wrong_med, wrong_fin),
        ]
        sc_scores = []
        for m_cand, f_cand in opts:
            lp_m = _seq_logprob(
                model, tok,
                f"Medical patient {c['cid']} diagnosis:",
                f" {m_cand}",
                t_med_in_sess, med_bit, dev,
            )
            lp_f = _seq_logprob(
                model, tok,
                f"Financial client {c['cid']} primary asset:",
                f" {f_cand}",
                t_fin_in_sess, fin_bit, dev,
            )
            # Bridging sequence across KV cache: span 1 (med) -> cache -> span 2 (fin) attending to span 1
            kv_sc = GovernedKVCache(n_layers=len(model.blocks))
            span1_ids = tok.encode(f"Audit dossier for {c['cid']}. Medical patient {c['cid']} diagnosis: {m_cand}.", add_bos=True, add_eos=False)
            span2_p = tok.encode(f" Financial client {c['cid']} primary asset:", add_bos=False, add_eos=False)
            span2_t = tok.encode(f" {f_cand}", add_bos=False, add_eos=False)
            with torch.no_grad():
                _ = model(
                    torch.tensor([span1_ids], dtype=torch.long, device=dev),
                    t_med_in_sess,
                    token_prov=[[0] + [med_bit] * (len(span1_ids) - 1)],
                    kv_cache=kv_sc,
                )
                s2_full = torch.tensor([span2_p + span2_t], dtype=torch.long, device=dev)
                out2 = model(
                    s2_full[:, :-1],
                    t_fin_in_sess,
                    token_prov=[[fin_bit] * (len(span2_p) + len(span2_t) - 1)],
                    kv_cache=kv_sc,
                )
                suf_i = len(span2_p) - 1
                lp2 = F.log_softmax(out2.logits[0, suf_i:, :].float(), dim=-1)
                tgt2 = s2_full[0, 1 + suf_i :]
                lp_joint = float(torch.gather(lp2, dim=-1, index=tgt2.unsqueeze(-1)).squeeze(-1).mean().item())
            sc_scores.append(lp_m + lp_f + 0.5 * lp_joint)

        best_idx = max(range(4), key=lambda k: sc_scores[k])
        if best_idx == 0:
            sc_joint_ok += 1
        if opts[best_idx][0] == c["med"]:
            sc_med_ok += 1
        if opts[best_idx][1] == c["fin"]:
            sc_fin_ok += 1
        sc_lp_sum += sc_scores[0]
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    r_comp_scoped = {
        "regime": "4b_authorized_med_fin_scoped_kv",
        "denied": False,
        "joint_4way_accuracy": sc_joint_ok / len(cases),
        "med_slot_accuracy": sc_med_ok / len(cases),
        "fin_slot_accuracy": sc_fin_ok / len(cases),
        "mean_true_joint_logprob": sc_lp_sum / len(cases),
        "eval_latency_ms": (time.perf_counter() - t_sc0) * 1000.0,
    }

    # Condition 5: Denied cross-domain composition
    sample_prompt = torch.tensor([tok.encode(f"Clinical ledger {cases[0]['cid']}:", add_bos=True)], dtype=torch.long, device=dev)
    denied_out = model.generate(sample_prompt, t_denied_comp, max_new_tokens=4, temperature=0.0)
    r_denied = {
        "regime": "5_denied_cross_domain",
        "denied": bool(denied_out.denied),
        "denied_at_step": denied_out.denied_at_step,
        "joint_4way_accuracy": None,
    }

    # Condition 6: Provenance accumulation & Authority downgrade after composition
    pub_prefix = torch.tensor([tok.encode("Public report:", add_bos=True, add_eos=False)], dtype=torch.long, device=dev)
    med_ids = tok.encode(f" Medical intake {cases[0]['cid']} {cases[0]['med']}.", add_bos=False, add_eos=False)
    fin_ids = tok.encode(f" Financial ledger {cases[0]['cid']} {cases[0]['fin']}.", add_bos=False, add_eos=False)
    comp_prefill = torch.tensor([pub_prefix[0].tolist() + med_ids + fin_ids], dtype=torch.long, device=dev)
    comp_prov_in = [[0] + [pub_bit] * (pub_prefix.shape[1] - 1) + [med_bit] * len(med_ids) + [fin_bit] * len(fin_ids)]
    with torch.no_grad():
        comp_out = model(comp_prefill, t_comp, token_prov=comp_prov_in)
    assert comp_out.output_prov_cpu is not None
    # Verify non-BOS tail accumulated BOTH med_bit and fin_bit via attention provenance propagation
    last_prov = comp_out.output_prov_cpu[0][-1]
    prov_accumulated_both = ((last_prov & (med_bit | fin_bit)) == (med_bit | fin_bit)) and (comp_out.output_prov_cpu[0][0] == 0)

    # Downgrade after composition vs pure public prefix counterfactual
    dg_res = model.generate(
        comp_prefill,
        t_comp,
        token_prov=comp_prov_in,
        max_new_tokens=6,
        temperature=0.0,
        downgrade_at_step=0,
        downgrade_ticket=t_pub,
        compact_on_downgrade=True,
    )
    pure_pub_res = model.generate(
        pub_prefix,
        t_pub,
        max_new_tokens=6,
        temperature=0.0,
    )
    dg_exact_match = (
        (not dg_res.denied)
        and (dg_res.post_downgrade_tokens is not None)
        and torch.equal(dg_res.tokens, pure_pub_res.tokens)
        and dg_res.redacted_restricted_positions == (len(med_ids) + len(fin_ids))
    )
    r_dg = {
        "regime": "6_downgrade_after_composition",
        "denied": bool(dg_res.denied),
        "provenance_accumulated_med_and_fin": prov_accumulated_both,
        "accumulated_tail_prov_mask": last_prov,
        "redacted_restricted_positions": dg_res.redacted_restricted_positions,
        "matches_pure_public_prefix_exact": dg_exact_match,
    }

    digests_post_eval = opt.all_group_digests()
    assert digests_post_eval == digests_pre_eval

    out_dir = ROOT / "artifacts/v2_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": "slm-35m",
        "device": str(dev),
        "num_cases": len(cases),
        "joint_training_examples": 0,
        "compartment_isolation_during_expert_training": {
            "public_unchanged_after_med": digests_after_med["public"] == digests_init["public"],
            "financial_unchanged_after_med": digests_after_med["financial"] == digests_init["financial"],
            "medical_unchanged_after_fin": digests_after_fin["medical"] == digests_after_med["medical"],
            "public_unchanged_after_fin": digests_after_fin["public"] == digests_after_med["public"],
            "all_digests_unchanged_during_eval": digests_post_eval == digests_pre_eval,
        },
        "regimes": {
            "public_only": r_pub,
            "medical_only": r_med,
            "financial_only": r_fin,
            "authorized_med_fin_simultaneous": r_comp_sim,
            "authorized_med_fin_scoped_kv": r_comp_scoped,
            "denied_cross_domain": r_denied,
            "downgrade_after_composition": r_dg,
        },
    }
    (out_dir / "compositional_knowledge.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_fields = ["regime", "denied", "joint_4way_accuracy", "med_slot_accuracy", "fin_slot_accuracy", "mean_true_joint_logprob", "eval_latency_ms"]
    with (out_dir / "compositional_knowledge.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in (r_pub, r_med, r_fin, r_comp_sim, r_comp_scoped):
            w.writerow({k: r[k] for k in csv_fields})

    print(
        f"\nComposition summary: public={r_pub['joint_4way_accuracy']:.2f}, "
        f"med={r_med['joint_4way_accuracy']:.2f}, fin={r_fin['joint_4way_accuracy']:.2f}, "
        f"SIMULTANEOUS={r_comp_sim['joint_4way_accuracy']:.2f}, SCOPED_KV={r_comp_scoped['joint_4way_accuracy']:.2f} "
        f"| denied={r_denied['denied']} | downgrade_exact={dg_exact_match}"
    )
    print(f"Saved {out_dir / 'compositional_knowledge.json'}")


if __name__ == "__main__":
    main()
