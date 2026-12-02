"""Governed inference, denied-branch demonstration, and live downgrade quarantine."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.data.tokenizer import OpenModelTokenizer
from openmodel.governance.authority import Ticket
from openmodel.training.trainer import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run governed inference with OpenModel SLM.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--load-domains", nargs="+", default=None)
    parser.add_argument("--prompt", type=str, default="Thermodynamics explains how energy")
    parser.add_argument("--domains", nargs="+", default=["public"])
    parser.add_argument("--active-experts", nargs="*", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--demo-downgrade", action="store_true")
    parser.add_argument("--demo-denied-branch", action="store_true")
    args = parser.parse_args()

    model, _, policy = load_checkpoint(
        args.checkpoint, device=args.device, domains=args.load_domains
    )
    registry = policy.registry
    dev = next(model.parameters()).device

    tok_path = Path(args.tokenizer) if args.tokenizer else Path(args.checkpoint) / "tokenizer.json"
    tokenizer = OpenModelTokenizer.load(tok_path)

    ids = tokenizer.encode_with_bos(args.prompt, max_len=model.config.max_seq_len - 1)
    prompt_tensor = torch.tensor([ids], dtype=torch.long, device=dev)

    ticket = Ticket.for_domain_inference(
        registry, domains=args.domains, active_experts=args.active_experts
    )
    res = model.generate(
        prompt_ids=prompt_tensor,
        ticket=ticket,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    decoded = tokenizer.decode(res.tokens[0].tolist(), skip_special_tokens=True)
    print(f"=== Authorized Generation (domains={args.domains}, experts={args.active_experts}) ===")
    print(f"Denied: {res.denied}")
    print(f"Output: {decoded}")

    if args.demo_denied_branch:
        bad_ticket = Ticket.for_domain_inference(
            registry, domains=["public"], active_experts=["medical"]
        )
        denied_res = model.generate(
            prompt_ids=prompt_tensor,
            ticket=bad_ticket,
            max_new_tokens=8,
        )
        print("\n=== Denied Expert Branch Check (active_experts=['medical'], capabilities=['public']) ===")
        print(f"Denied: {denied_res.denied} (denied_at_step={denied_res.denied_at_step})")

    if args.demo_downgrade:
        med_ticket = Ticket.for_domain_inference(
            registry, domains=["public", "medical"], active_experts=[]
        )
        pub_ticket = Ticket.for_public_inference(registry)
        prov_cpu = [[0] + [registry.bit("medical")] * (len(ids) - 1)]
        dg_res = model.generate(
            prompt_ids=prompt_tensor,
            ticket=med_ticket,
            token_prov=prov_cpu,
            max_new_tokens=16,
            temperature=args.temperature,
            top_k=args.top_k,
            downgrade_at_step=4,
            downgrade_ticket=pub_ticket,
        )
        dg_text = tokenizer.decode(dg_res.tokens[0].tolist(), skip_special_tokens=True)
        print("\n=== Live Authority Downgrade & Quarantine Demo ===")
        print(f"Quarantined KV positions at step 4: {dg_res.quarantined_positions}")
        print(f"Denied: {dg_res.denied} | Output: {dg_text}")


if __name__ == "__main__":
    main()
