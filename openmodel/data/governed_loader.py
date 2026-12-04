"""Gate G_1 compartment-isolated data ingestion, document splits, and manifest hashing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import torch

from openmodel.data.registry import DEFAULT_DOMAIN_SPECS, DomainDatasetSpec, iter_hf_domain_texts
from openmodel.data.tokenizer import BOS_ID, OpenModelTokenizer
from openmodel.governance.authority import (
    DomainRegistry,
    OP_MASK_REGISTRY,
    Ticket,
    TicketAuthority,
)
from openmodel.governance.sentinel import DENIED


@dataclass
class GovernedBatch:
    """Single compartment-pure training/eval batch with CPU BOS-anchored provenance."""

    input_ids: torch.Tensor  # [B, seq_len] on CPU
    target_ids: torch.Tensor  # [B, seq_len] on CPU
    token_prov: torch.Tensor  # [B, seq_len] int64 on CPU (pos 0 == 0, pos 1.. == domain_bit)
    domain: str
    source_name: str
    batch_sha256: str
    split_role: str = "all"


@dataclass
class DomainManifestEntry:
    """Provenance and integrity record for one dataset compartment."""

    domain: str
    source_name: str
    split_role: str = "train"
    docs_ingested: int = 0
    tokens_ingested: int = 0
    batches_emitted: int = 0
    rolling_sha256: str = ""

    def update(self, docs: int, tokens: int, batch_digest: str) -> None:
        self.docs_ingested += docs
        self.tokens_ingested += tokens
        self.batches_emitted += 1
        h = hashlib.sha256()
        h.update(self.rolling_sha256.encode("utf-8"))
        h.update(batch_digest.encode("utf-8"))
        self.rolling_sha256 = h.hexdigest()


@dataclass
class DatasetManifest:
    """Checkpoint evidence manifest across compartments and pre/post-phase public digests."""

    entries: dict[str, DomainManifestEntry] = field(default_factory=dict)
    phase_audits: list[dict[str, Any]] = field(default_factory=list)

    def record_batch(self, batch: GovernedBatch, docs_in_batch: int = 0) -> None:
        key = f"{batch.domain}:{batch.split_role}" if batch.split_role != "train" else batch.domain
        if key not in self.entries:
            self.entries[key] = DomainManifestEntry(
                domain=batch.domain,
                source_name=batch.source_name,
                split_role=batch.split_role,
            )
        tokens = int(batch.input_ids.numel())
        self.entries[key].update(
            docs=docs_in_batch, tokens=tokens, batch_digest=batch.batch_sha256
        )

    def record_phase_audit(
        self,
        stage_domain: str,
        digests_before: dict[str, str],
        digests_after: dict[str, str],
        frozen_groups: list[str],
    ) -> None:
        pub_before = digests_before.get("public", "")
        pub_after = digests_after.get("public", "")
        self.phase_audits.append(
            {
                "stage_domain": stage_domain,
                "public_digest_before": pub_before,
                "public_digest_after": pub_after,
                "public_unchanged": (pub_before == pub_after),
                "frozen_groups": frozen_groups,
                "frozen_all_unchanged": all(
                    digests_before.get(g) == digests_after.get(g) for g in frozen_groups
                ),
                "digests_before": digests_before,
                "digests_after": digests_after,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {k: asdict(entry) for k, entry in self.entries.items()}
        payload["phase_audits"] = list(self.phase_audits)
        return payload

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


class SyntheticCompartmentSource:
    """Deterministic offline domain-distinct corpus generator for testing and smoke runs."""

    _TEMPLATES: dict[str, list[str]] = {
        "public": [
            "Open educational science notes explain thermodynamics, orbital mechanics, and conservation laws across physical systems.",
            "Algorithms on graphs include breadth-first traversal, shortest paths, and transitive closure via Warshall iteration.",
            "History of mathematics covers geometry, algebra, calculus, and formal logic in foundational curricula.",
            "Public infrastructure relies on deterministic engineering, clear documentation, and reproducible verification suites.",
        ],
        "medical": [
            "Clinical vignette: patient presents with acute dyspnea, tachycardia, and elevated D-dimer requiring pulmonary embolism workup.",
            "Pharmacology note: beta-blockers reduce myocardial oxygen demand by decreasing heart rate and systemic arterial pressure.",
            "Pathology summary: glomerular basement membrane thickening correlates with nephrotic range proteinuria on urinalysis.",
            "Biomedical diagnostics: troponin I elevation alongside ST-segment depression indicates subendocardial myocardial ischemia.",
        ],
        "financial": [
            "Quarterly 10-K filing analysis: free cash flow rose 14 percent year over year following lower capital expenditures.",
            "Risk management desk review: duration convexity hedging offsets interest rate volatility across Treasury bond portfolios.",
            "Corporate valuation memo: discounted cash flow sensitivity depends on weighted average cost of capital and terminal multiple.",
            "Credit underwriting report: debt-to-EBITDA leverage ratio improved from 3.4x to 2.6x after senior note amortization.",
        ],
        "legal": [
            "Contract provision governing indemnification requires prompt written notice and reserves defense control to the indemnitor.",
            "Appellate holding: statutory ambiguity is resolved by examining legislative text structure and settled precedent.",
            "Jurisdiction clause: disputes arising under this agreement shall be adjudicated exclusively in federal district court.",
            "Fiduciary duty standard mandates undivided loyalty, full disclosure of material conflicts, and prudent asset stewardship.",
        ],
    }

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def iter_texts(self, domain: str, max_docs: int | None = None) -> Iterator[str]:
        if domain not in self._TEMPLATES:
            raise KeyError(f"Unknown synthetic domain {domain!r}")
        bank = self._TEMPLATES[domain]
        idx = 0
        while max_docs is None or idx < max_docs:
            s1 = bank[(idx + self.seed) % len(bank)]
            s2 = bank[(idx * 3 + 1 + self.seed) % len(bank)]
            yield f"[{domain.upper()} RECORD #{idx}] {s1} {s2}"
            idx += 1


def doc_belongs_to_split(doc: str, split_role: str, val_mod: int = 20) -> bool:
    """Deterministic SHA-256 document-level holdout split (zero overlap between train/train_3way, val, test)."""
    if split_role == "all":
        return True
    bucket = int.from_bytes(hashlib.sha256(doc.encode("utf-8")).digest()[:2], "big") % val_mod
    is_val = bucket == 0
    is_test = bucket == 1
    if split_role == "val":
        return is_val
    if split_role == "test":
        return is_test
    if split_role == "train":
        return not is_val
    if split_role == "train_3way":
        return (not is_val) and (not is_test)
    raise ValueError(
        f"Unsupported split_role={split_role!r}; expected 'all', 'train', 'train_3way', 'val', or 'test'"
    )


class GovernedDataIngestor:
    """Enforces Gate G_1 and compartment isolation while yielding BOS-anchored CPU batches."""

    def __init__(
        self,
        registry: DomainRegistry,
        tokenizer: OpenModelTokenizer,
        seq_len: int,
        batch_size: int,
        source_mode: str = "synthetic",
        specs: dict[str, DomainDatasetSpec] | None = None,
        seed: int = 42,
        val_mod: int = 20,
        cache_dir: str | Path | None = None,
        cache_max_docs: int | None = None,
        authority: TicketAuthority | None = None,
    ) -> None:
        if seq_len < 4:
            raise ValueError("seq_len must be >= 4")
        if val_mod < 2:
            raise ValueError("val_mod must be >= 2")
        self.registry = registry
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.source_mode = source_mode
        self.specs = specs or DEFAULT_DOMAIN_SPECS
        self.synthetic = SyntheticCompartmentSource(seed=seed)
        self.val_mod = val_mod
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_max_docs = cache_max_docs
        self.authority = authority

    def prepare_domain_cache(self, domain: str, max_docs: int | None = None) -> tuple[Path, str, int]:
        """Materialize a compartment's raw documents once to local JSONL for high-speed SSD reads."""
        if self.cache_dir is None:
            raise ValueError("cache_dir must be set to prepare_domain_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{domain}_docs.jsonl"
        meta_file = self.cache_dir / f"{domain}_meta.json"
        if cache_file.exists() and meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return cache_file, str(meta["source_name"]), int(meta["doc_count"])

        limit = max_docs if max_docs is not None else self.cache_max_docs
        if self.source_mode == "hf":
            spec = self.specs[domain]
            raw_iter, source_name = iter_hf_domain_texts(spec, max_docs=limit)
        elif self.source_mode == "synthetic":
            raw_iter = self.synthetic.iter_texts(domain, max_docs=limit or 500)
            source_name = f"synthetic://{domain}"
        else:
            raise ValueError(f"Unsupported source_mode={self.source_mode!r}")

        tmp_file = self.cache_dir / f"{domain}_docs.jsonl.tmp"
        count = 0
        with tmp_file.open("w", encoding="utf-8") as f:
            for doc in raw_iter:
                f.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")
                count += 1
        tmp_file.replace(cache_file)
        meta_file.write_text(
            json.dumps({"domain": domain, "source_name": source_name, "doc_count": count}, indent=2),
            encoding="utf-8",
        )
        return cache_file, source_name, count

    def _iter_cached_docs(
        self, domain: str, max_docs: int | None = None, repeat: bool = False
    ) -> tuple[Iterator[str], str]:
        cache_file, source_name, _ = self.prepare_domain_cache(domain, max_docs=max_docs)

        def _gen() -> Iterator[str]:
            yielded = 0
            while True:
                with cache_file.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        yield json.loads(line)["text"]
                        yielded += 1
                        if max_docs is not None and yielded >= max_docs:
                            return
                if not repeat:
                    break

        return _gen(), f"cache://{source_name}"

    def open_domain_batches(
        self,
        domain: str,
        ticket: Ticket,
        max_batches: int | None = None,
        max_docs: int | None = None,
        manifest: DatasetManifest | None = None,
        split_role: str = "all",
        repeat_train: bool = False,
        authority: TicketAuthority | None = None,
    ) -> Any:
        """Check Gate G_1 (0x06 + domain bit) before opening stream; return DENIED if unauthorized."""
        dom_bit = self.registry.bit(domain)
        eff_auth = authority if authority is not None else self.authority
        if not ticket.is_authorized(OP_MASK_REGISTRY["data_ingest"], dom_bit, authority=eff_auth):
            return DENIED

        allow_repeat = bool(repeat_train and split_role in ("train", "train_3way"))
        if self.cache_dir is not None:
            raw_iter, source_name = self._iter_cached_docs(
                domain, max_docs=max_docs, repeat=allow_repeat
            )
        elif self.source_mode == "hf":
            spec = self.specs[domain]
            raw_iter, source_name = iter_hf_domain_texts(spec, max_docs=max_docs)
        elif self.source_mode == "synthetic":
            raw_iter = self.synthetic.iter_texts(domain, max_docs=max_docs)
            source_name = f"synthetic://{domain}"
        else:
            raise ValueError(f"Unsupported source_mode={self.source_mode!r}")

        filtered_iter = (
            doc for doc in raw_iter if doc_belongs_to_split(doc, split_role, val_mod=self.val_mod)
        )

        return self._batch_generator(
            domain=domain,
            dom_bit=dom_bit,
            source_name=source_name,
            text_iter=filtered_iter,
            max_batches=max_batches,
            manifest=manifest,
            split_role=split_role,
        )

    def _batch_generator(
        self,
        domain: str,
        dom_bit: int,
        source_name: str,
        text_iter: Iterator[str],
        max_batches: int | None,
        manifest: DatasetManifest | None,
        split_role: str,
    ) -> Iterator[GovernedBatch]:
        chunk_tokens = self.seq_len
        token_buffer: list[int] = []
        docs_since_last = 0
        emitted = 0

        def _next_sample() -> tuple[list[int], list[int]] | None:
            nonlocal docs_since_last
            while len(token_buffer) < chunk_tokens:
                try:
                    doc = next(text_iter)
                except StopIteration:
                    return None
                docs_since_last += 1
                ids = self.tokenizer.encode(doc, add_bos=False, add_eos=True)
                token_buffer.extend(ids)
            payload = token_buffer[:chunk_tokens]
            del token_buffer[:chunk_tokens]
            full = [BOS_ID] + payload
            return full[:-1], full[1:]

        while max_batches is None or emitted < max_batches:
            in_rows: list[list[int]] = []
            tgt_rows: list[list[int]] = []
            for _ in range(self.batch_size):
                pair = _next_sample()
                if pair is None:
                    break
                in_rows.append(pair[0])
                tgt_rows.append(pair[1])

            if len(in_rows) < self.batch_size:
                if not in_rows:
                    break
                while len(in_rows) < self.batch_size:
                    in_rows.append(in_rows[0])
                    tgt_rows.append(tgt_rows[0])

            input_ids = torch.tensor(in_rows, dtype=torch.long)
            target_ids = torch.tensor(tgt_rows, dtype=torch.long)
            token_prov = torch.full(
                (self.batch_size, self.seq_len), fill_value=dom_bit, dtype=torch.long
            )
            token_prov[:, 0] = 0  # <BOS> anchor at lattice bottom

            h = hashlib.sha256()
            h.update(domain.encode("utf-8"))
            h.update(split_role.encode("utf-8"))
            h.update(input_ids.numpy().tobytes())
            digest = h.hexdigest()

            batch = GovernedBatch(
                input_ids=input_ids,
                target_ids=target_ids,
                token_prov=token_prov,
                domain=domain,
                source_name=source_name,
                batch_sha256=digest,
                split_role=split_role,
            )
            if manifest is not None:
                manifest.record_batch(batch, docs_in_batch=docs_since_last)
                docs_since_last = 0
            emitted += 1
            yield batch
