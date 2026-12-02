"""Train the OpenModel public-only Byte-Level BPE tokenizer."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmodel.data.governed_loader import SyntheticCompartmentSource
from openmodel.data.registry import DEFAULT_DOMAIN_SPECS, iter_hf_domain_texts
from openmodel.data.tokenizer import train_public_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train public-only BPE tokenizer for OpenModel.")
    parser.add_argument("--source", choices=["hf", "synthetic"], default="hf")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--max-docs", type=int, default=15000)
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/tokenizer/openmodel_bpe.json",
    )
    args = parser.parse_args()

    if args.source == "hf":
        spec = DEFAULT_DOMAIN_SPECS["public"]
        texts, source_id = iter_hf_domain_texts(spec, max_docs=args.max_docs)
        print(f"Streaming public tokenizer corpus from {source_id} (max_docs={args.max_docs})...")
    else:
        src = SyntheticCompartmentSource(seed=42)
        texts = src.iter_texts("public", max_docs=args.max_docs)
        print(f"Using synthetic public tokenizer corpus (max_docs={args.max_docs})...")

    tok = train_public_tokenizer(
        texts_iter=texts,
        vocab_size=args.vocab_size,
        save_path=args.output,
        domain="public",
    )
    print(f"Saved public-only BPE tokenizer (vocab_size={tok.vocab_size}) -> {args.output}")


if __name__ == "__main__":
    main()
