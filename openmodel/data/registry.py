"""Hugging Face dataset mapping for OpenModel domain compartments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass(frozen=True)
class DomainDatasetSpec:
    """Specification for a Hugging Face Parquet/Arrow dataset mapped to a domain κ."""

    domain: str
    hf_path: str
    hf_name: str | None
    split: str
    format_type: str
    fallbacks: tuple[tuple[str, str | None, str], ...] = field(default_factory=tuple)


DEFAULT_DOMAIN_SPECS: dict[str, DomainDatasetSpec] = {
    "public": DomainDatasetSpec(
        domain="public",
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_name="sample-10BT",
        split="train",
        format_type="text",
        fallbacks=(
            ("HuggingFaceFW/fineweb-edu", "CC-MAIN-2024-10", "train"),
            ("Salesforce/wikitext", "wikitext-103-raw-v1", "train"),
        ),
    ),
    "medical": DomainDatasetSpec(
        domain="medical",
        hf_path="lavita/medical-qa-datasets",
        hf_name="all-processed",
        split="train",
        format_type="instruction",
        fallbacks=(
            ("openlifescienceai/MedQA-USMLE-4-options-hf", None, "train"),
            ("lavita/ChatDoctor-HealthCareMagic-100k", None, "train"),
        ),
    ),
    "financial": DomainDatasetSpec(
        domain="financial",
        hf_path="gbharti/finance-alpaca",
        hf_name=None,
        split="train",
        format_type="instruction",
        fallbacks=(
            ("sujet-ai/Sujet-Finance-Instruct-177k", None, "train"),
            ("takala/financial_phrasebank", "sentences_allagree", "train"),
        ),
    ),
    "legal": DomainDatasetSpec(
        domain="legal",
        hf_path="coastalcph/lex_glue",
        hf_name="ledgar",
        split="train",
        format_type="text",
        fallbacks=(
            ("coastalcph/lex_glue", "scotus", "train"),
            ("coastalcph/lex_glue", "case_hold", "train"),
        ),
    ),
}


def extract_text(row: dict[str, Any]) -> str:
    """Extract clean training text from heterogeneous Hugging Face dataset schemas."""
    # 1. Plain document text (fineweb-edu, lex_glue ledgar/scotus)
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"].strip()

    # 2. Instruction / Input / Output (finance-alpaca, Sujet-Finance, lavita)
    if "instruction" in row and ("output" in row or "response" in row):
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or row.get("response") or "").strip()
        parts = [f"Instruction: {inst}"] if inst else []
        if inp:
            parts.append(f"Context: {inp}")
        if out:
            parts.append(f"Response: {out}")
        if parts:
            return "\n".join(parts)

    # 3. MedQA-USMLE-4-options-hf schema (sent1, sent2, ending0..3, label)
    if "sent1" in row and "ending0" in row:
        q = str(row.get("sent1") or "").strip()
        s2 = str(row.get("sent2") or "").strip()
        endings = [str(row.get(f"ending{i}") or "").strip() for i in range(4)]
        lbl = row.get("label")
        ans = endings[lbl] if isinstance(lbl, int) and 0 <= lbl < len(endings) else ""
        opts = " | ".join(f"({chr(65 + i)}) {e}" for i, e in enumerate(endings) if e)
        lines = [f"Clinical Vignette: {q}"]
        if s2:
            lines.append(s2)
        if opts:
            lines.append(f"Options: {opts}")
        if ans:
            lines.append(f"Answer: {ans}")
        return "\n".join(lines)

    # 4. LexGLUE case_hold schema (context, endings/holdings, label)
    if "context" in row and ("endings" in row or "holdings" in row):
        ctx = str(row.get("context") or "").strip()
        choices = row.get("endings") or row.get("holdings") or []
        lbl = row.get("label")
        ans = str(choices[lbl]).strip() if isinstance(lbl, int) and 0 <= lbl < len(choices) else ""
        return f"Legal Context: {ctx}\nHolding: {ans}".strip()

    # 5. Generic QA schemas
    if "question" in row:
        q = str(row.get("question") or "").strip()
        a = str(row.get("answer") or row.get("output") or "").strip()
        ctx = str(row.get("context") or "").strip()
        parts = []
        if ctx:
            parts.append(f"Context: {ctx}")
        if q:
            parts.append(f"Question: {q}")
        if a:
            parts.append(f"Answer: {a}")
        if parts:
            return "\n".join(parts)

    if "user_prompt" in row and "answer" in row:
        return f"Prompt: {row['user_prompt']}\nAnswer: {row['answer']}".strip()

    # Fallback: concatenate non-empty string values
    str_vals = [str(v).strip() for v in row.values() if isinstance(v, str) and v.strip()]
    return "\n".join(str_vals)


def open_hf_stream(spec: DomainDatasetSpec) -> tuple[Any, str]:
    """Open a streaming Hugging Face dataset for spec, trying fallbacks on failure."""
    from datasets import load_dataset

    candidates = [(spec.hf_path, spec.hf_name, spec.split)] + list(spec.fallbacks)
    errors: list[str] = []
    for path, name, split in candidates:
        try:
            kwargs: dict[str, Any] = {"split": split, "streaming": True}
            if name is not None:
                ds = load_dataset(path, name=name, **kwargs)
            else:
                ds = load_dataset(path, **kwargs)
            source_id = f"{path}" + (f":{name}" if name else "") + f"[{split}]"
            return ds, source_id
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}({name}): {exc}")

    raise RuntimeError(
        f"Failed to stream Hugging Face dataset for domain '{spec.domain}'. Errors: "
        + " ; ".join(errors)
    )


def iter_hf_domain_texts(
    spec: DomainDatasetSpec,
    max_docs: int | None = None,
    min_chars: int = 20,
) -> tuple[Iterator[str], str]:
    """Return (text_iterator, resolved_source_id) for a Hugging Face domain compartment."""
    ds, source_id = open_hf_stream(spec)

    def _gen() -> Iterator[str]:
        yielded = 0
        for row in ds:
            txt = extract_text(row)
            if len(txt) < min_chars:
                continue
            yield txt
            yielded += 1
            if max_docs is not None and yielded >= max_docs:
                break

    return _gen(), source_id
