"""OM-R005 Tiered & Scalable Compartment Freeze Verification.

Architecture:
- Tier 1 (Every Step): O(T) tensor-handle metadata checks (param/buffer `_version`, AdamW `step`,
  scheduler state, `p.grad is None`). Catches in-place ops under `no_grad` and mutate-then-restore
  attacks, does NOT catch raw `.data` storage writes, and can trigger on benign in-place no-ops.
- Tier 2 (Bounded In-Loop Sweep + Spot-Check): Reused pinned staging buffer(s) + parallel
  multi-threaded SHA-256 over a constant byte budget `<= shard_mb` per audit using a flat list of
  leaf digests (round-robin full coverage in M audits + seeded random spot-checks).
  Optional double-buffered async CUDA copy stream overlaps D2H transfer & CPU SHA-256 with the
  next GPU training step without buffer overwrite races.
- Tier 3 (Boundary Seal): Complete multi-threaded SHA-256 sweep & domain-separated Merkle tree root
  (`0x00` leaves, `0x01` internal nodes) verified at phase boundaries and G6 checkpoint exports.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import math
import random
import time
from typing import Any

import torch

from openmodel.governance.optimizer import GroupPartition


def _sha256_leaf(domain: str, shard_idx: int, total_bytes: int, payload: bytes | memoryview) -> str:
    h = hashlib.sha256()
    h.update(b"\x00")
    h.update(f"{domain}:{shard_idx}:{total_bytes}:".encode("utf-8"))
    h.update(payload)
    return h.hexdigest()


def _sha256_node(left_hex: str, right_hex: str) -> str:
    h = hashlib.sha256()
    h.update(b"\x01")
    h.update(bytes.fromhex(left_hex))
    h.update(bytes.fromhex(right_hex))
    return h.hexdigest()


def _sha256_root(tree_root_hex: str, leaf_count: int) -> str:
    h = hashlib.sha256()
    h.update(b"\x02")
    h.update(f"{leaf_count}:".encode("utf-8"))
    h.update(bytes.fromhex(tree_root_hex))
    return h.hexdigest()


class MerkleProof(list[tuple[str, bool]]):
    """RFC 6962 inclusion path (`list[(sibling_hex, sibling_is_left)]`) carrying `leaf_count`."""

    def __init__(self, steps: list[tuple[str, bool]], leaf_count: int) -> None:
        super().__init__(steps)
        self.leaf_count = int(leaf_count)


def compute_merkle_root(leaf_digests: list[str]) -> str:
    """Compute RFC 6962 domain-separated SHA-256 Merkle root with leaf-count binding (`0x02`).

    Odd levels promote the lone trailing node rather than duplicating it, and the finalized root
    binds `len(leaf_digests)` so `[a, b, c]` and `[a, b, c, c]` never collide.
    """
    if not leaf_digests:
        return hashlib.sha256(b"\x020:<empty_compartment>").hexdigest()
    level = list(leaf_digests)
    while len(level) > 1:
        next_level: list[str] = []
        pair_end = len(level) - (len(level) % 2)
        for i in range(0, pair_end, 2):
            next_level.append(_sha256_node(level[i], level[i + 1]))
        if len(level) % 2 == 1:
            next_level.append(level[-1])
        level = next_level
    return _sha256_root(level[0], len(leaf_digests))


def merkle_inclusion_proof(leaf_digests: list[str], index: int) -> MerkleProof:
    """Return RFC 6962 inclusion proof (`MerkleProof`) authenticating leaf `index`."""
    n_leaves = len(leaf_digests)
    if index < 0 or index >= n_leaves:
        raise IndexError(f"Leaf index {index} out of range [0, {n_leaves})")
    steps: list[tuple[str, bool]] = []
    level = list(leaf_digests)
    idx = index
    while len(level) > 1:
        is_odd_tail = (len(level) % 2 == 1) and (idx == len(level) - 1)
        if not is_odd_tail:
            if idx % 2 == 0:
                steps.append((level[idx + 1], False))
            else:
                steps.append((level[idx - 1], True))
        pair_end = len(level) - (len(level) % 2)
        next_level = [_sha256_node(level[i], level[i + 1]) for i in range(0, pair_end, 2)]
        if len(level) % 2 == 1:
            next_level.append(level[-1])
        idx = (len(next_level) - 1) if is_odd_tail else (idx // 2)
        level = next_level
    return MerkleProof(steps, leaf_count=n_leaves)


def verify_merkle_inclusion_proof(
    leaf_hex: str,
    proof: list[tuple[str, bool]],
    expected_root_hex: str,
    leaf_count: int | None = None,
) -> bool:
    """Verify a leaf digest + RFC 6962 inclusion path + leaf count against `expected_root_hex`."""
    eff_count = leaf_count if leaf_count is not None else getattr(proof, "leaf_count", None)
    if eff_count is None:
        raise ValueError(
            "leaf_count is required when verifying a plain list proof without MerkleProof metadata"
        )
    if eff_count <= 0:
        return False
    cur = leaf_hex
    for sibling_hex, sibling_is_left in proof:
        if sibling_is_left:
            cur = _sha256_node(sibling_hex, cur)
        else:
            cur = _sha256_node(cur, sibling_hex)
    return _sha256_root(cur, int(eff_count)) == expected_root_hex


def calibrate_shard_mb(
    step_ms: float,
    target_overhead_pct: float = 3.0,
    measured_gbps: float = 6.0,
    min_mb: float = 1.0,
    max_mb: float = 64.0,
) -> float:
    """Size per-audit byte budget as a target percentage of measured step time."""
    budget_sec = (max(0.1, step_ms) * (max(0.1, target_overhead_pct) / 100.0)) / 1000.0
    budget_bytes = budget_sec * (max(0.5, measured_gbps) * (1024**3))
    mb = budget_bytes / (1024 * 1024)
    return max(min_mb, min(max_mb, mb))


@dataclass(frozen=True)
class TensorSegment:
    """Contiguous byte range within a compartment tensor packed into one fixed-size shard.

    Optimizer state tensors are resolved dynamically via `(opt_ref, param_ref, state_key)` at
    copy/hash time so `offload_optimizer_state` and `reload_optimizer_state` never leave stale
    tensor references or pin old GPU allocations alive.
    """

    label: str
    byte_offset: int
    byte_length: int
    tensor_ref: torch.Tensor | None = None
    opt_ref: torch.optim.Optimizer | None = None
    param_ref: torch.Tensor | None = None
    state_key: str | None = None

    def resolve_tensor(self) -> torch.Tensor:
        if self.opt_ref is not None and self.param_ref is not None and self.state_key is not None:
            st = self.opt_ref.state.get(self.param_ref)
            if st is None or self.state_key not in st:
                raise RuntimeError(
                    f"Optimizer state tensor '{self.state_key}' missing at audit time for '{self.label}'"
                )
            val = st[self.state_key]
            if not isinstance(val, torch.Tensor):
                raise RuntimeError(
                    f"Optimizer state '{self.state_key}' for '{self.label}' is not a Tensor"
                )
            return val.detach()
        if self.tensor_ref is None:
            raise RuntimeError(f"TensorSegment '{self.label}' has no resolvable tensor")
        return self.tensor_ref


@dataclass(frozen=True)
class CompartmentShard:
    """Bounded byte-budget shard packed from one or more TensorSegments."""

    domain: str
    index: int
    segments: tuple[TensorSegment, ...]
    total_bytes: int


def _iter_compartment_tensor_specs(
    partition: GroupPartition,
    optimizer: torch.optim.Optimizer | None = None,
) -> list[tuple[str, torch.Tensor, torch.optim.Optimizer | None, torch.Tensor | None, str | None]]:
    specs: list[
        tuple[str, torch.Tensor, torch.optim.Optimizer | None, torch.Tensor | None, str | None]
    ] = []
    for i, p in enumerate(partition.params):
        specs.append((f"param_{i}", p.detach(), None, None, None))
    for i, b in enumerate(partition.buffers):
        specs.append((f"buffer_{i}", b.detach(), None, None, None))
    if optimizer is not None:
        for i, p in enumerate(partition.params):
            st = optimizer.state.get(p)
            if not st:
                continue
            for k in sorted(st.keys()):
                v = st[k]
                if isinstance(v, torch.Tensor) and k != "step":
                    specs.append((f"opt_{i}_{k}", v.detach(), optimizer, p, k))
    return specs


def build_compartment_shards(
    domain: str,
    partition: GroupPartition,
    optimizer: torch.optim.Optimizer | None = None,
    shard_bytes: int = 16 * 1024 * 1024,
) -> tuple[list[CompartmentShard], int]:
    """Partition Z_delta into flat fixed-budget shards (<= shard_bytes each)."""
    budget = max(4096, int(shard_bytes))
    raw_specs = _iter_compartment_tensor_specs(partition, optimizer=optimizer)

    shards: list[CompartmentShard] = []
    cur_segs: list[TensorSegment] = []
    cur_bytes = 0
    total_bytes = 0

    def _flush() -> None:
        nonlocal cur_segs, cur_bytes
        if cur_segs:
            shards.append(
                CompartmentShard(
                    domain=domain,
                    index=len(shards),
                    segments=tuple(cur_segs),
                    total_bytes=cur_bytes,
                )
            )
            cur_segs = []
            cur_bytes = 0

    for label, t_det, opt_ref, param_ref, state_key in raw_specs:
        t_bytes = int(t_det.numel()) * int(t_det.element_size())
        if t_bytes == 0:
            continue
        total_bytes += t_bytes
        pos = 0
        while pos < t_bytes:
            space = budget - cur_bytes
            if space <= 0:
                _flush()
                space = budget
            take = min(space, t_bytes - pos)
            cur_segs.append(
                TensorSegment(
                    label=label,
                    byte_offset=pos,
                    byte_length=take,
                    tensor_ref=None if opt_ref is not None else t_det,
                    opt_ref=opt_ref,
                    param_ref=param_ref,
                    state_key=state_key,
                )
            )
            cur_bytes += take
            pos += take
            if cur_bytes >= budget:
                _flush()

    _flush()
    return shards, total_bytes


def _copy_shard_to_staging(
    shard: CompartmentShard,
    staging_buf: torch.Tensor,
    stream: Any | None = None,
) -> bool:
    """Copy every segment in `shard` into `staging_buf[:shard.total_bytes]` cleanly.

    Returns True if any copied segment resided on CUDA (handling mixed GPU weights + CPU-offloaded
    optimizer moments cleanly without invalid stream transfers on CPU segments).
    """
    pos = 0
    has_cuda = False
    use_stream = stream is not None and torch.cuda.is_available()
    for seg in shard.segments:
        live_t = seg.resolve_tensor()
        t_flat = live_t.reshape(-1)
        if not t_flat.is_contiguous():
            t_flat = t_flat.contiguous()
        byte_view = t_flat.view(torch.uint8)[seg.byte_offset : seg.byte_offset + seg.byte_length]
        if byte_view.is_cuda:
            has_cuda = True
            if use_stream:
                with torch.cuda.stream(stream):
                    staging_buf[pos : pos + seg.byte_length].copy_(byte_view, non_blocking=True)
            else:
                staging_buf[pos : pos + seg.byte_length].copy_(
                    byte_view, non_blocking=staging_buf.is_pinned()
                )
        else:
            staging_buf[pos : pos + seg.byte_length].copy_(byte_view)
        pos += seg.byte_length
    return has_cuda


class PinnedParallelHasher:
    """Cheaper Wins #1 & #2: Reused pinned staging buffers + multi-threaded CPU SHA-256."""

    def __init__(
        self,
        shard_bytes: int = 16 * 1024 * 1024,
        num_workers: int = 4,
        use_pinned: bool = True,
    ) -> None:
        self.shard_bytes = max(4096, int(shard_bytes))
        self.num_workers = max(1, int(num_workers))
        self.use_pinned = bool(use_pinned and torch.cuda.is_available())
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers)
        self._buffers = [self._alloc_buf(self.shard_bytes) for _ in range(self.num_workers)]

    def _alloc_buf(self, size: int) -> torch.Tensor:
        if self.use_pinned:
            return torch.empty(size, dtype=torch.uint8, pin_memory=True)
        return torch.empty(size, dtype=torch.uint8)

    def hash_shard_sync(self, shard: CompartmentShard, slot: int = 0) -> str:
        buf = self._buffers[slot % len(self._buffers)]
        has_cuda = _copy_shard_to_staging(shard, buf, stream=None)
        if has_cuda:
            torch.cuda.synchronize()
        view = memoryview(buf[: shard.total_bytes].numpy())
        return _sha256_leaf(shard.domain, shard.index, shard.total_bytes, view)

    def hash_compartment_full(
        self,
        domain: str,
        partition: GroupPartition,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        shards, total_bytes = build_compartment_shards(
            domain, partition, optimizer=optimizer, shard_bytes=self.shard_bytes
        )
        if not shards:
            root = compute_merkle_root([])
            return {
                "domain": domain,
                "merkle_root": root,
                "leaf_digests": [],
                "shard_count": 0,
                "total_bytes": 0,
                "d2h_ms": 0.0,
                "hash_ms": 0.0,
                "total_ms": 0.0,
                "effective_gbps": 0.0,
            }

        leaf_digests: list[str] = [""] * len(shards)
        d2h_sec = 0.0
        hash_sec = 0.0
        n_bufs = len(self._buffers)
        has_cuda = any(p.is_cuda for p in partition.params)

        def _hash_buf(buf_idx: int, sh: CompartmentShard) -> tuple[int, str, float]:
            th0 = time.perf_counter()
            view = memoryview(self._buffers[buf_idx][: sh.total_bytes].numpy())
            dig = _sha256_leaf(sh.domain, sh.index, sh.total_bytes, view)
            return sh.index, dig, (time.perf_counter() - th0)

        for start in range(0, len(shards), n_bufs):
            batch = shards[start : start + n_bufs]
            td0 = time.perf_counter()
            batch_has_cuda = False
            for slot, sh in enumerate(batch):
                if _copy_shard_to_staging(sh, self._buffers[slot], stream=None):
                    batch_has_cuda = True
            if batch_has_cuda:
                torch.cuda.synchronize()
            d2h_sec += time.perf_counter() - td0

            futs = [self._pool.submit(_hash_buf, slot, sh) for slot, sh in enumerate(batch)]
            for fut in futs:
                idx, dig, h_dt = fut.result()
                leaf_digests[idx] = dig
                hash_sec += h_dt  # cumulative CPU thread time

        root = compute_merkle_root(leaf_digests)
        tot_sec = time.perf_counter() - t0
        gbps = (total_bytes / (1024**3)) / max(1e-9, tot_sec)
        return {
            "domain": domain,
            "merkle_root": root,
            "leaf_digests": leaf_digests,
            "shard_count": len(shards),
            "total_bytes": total_bytes,
            "d2h_ms": d2h_sec * 1000.0,
            "hash_cpu_thread_ms": hash_sec * 1000.0,
            "total_ms": tot_sec * 1000.0,
            "effective_gbps": gbps,
        }

    def close(self) -> None:
        self._pool.shutdown(wait=True)


@dataclass
class _DomainSnapshot:
    domain: str
    shards: list[CompartmentShard]
    total_bytes: int
    leaf_digests: list[str]
    merkle_root: str
    param_versions: list[int]
    buffer_versions: list[int]
    opt_steps: dict[int, Any]
    sched_snapshot: tuple[Any, Any, tuple[Any, ...]] | None
    gpu_fingerprint: float | None = None
    sweep_cursor: int = 0
    audits_done: int = 0


def gpu_noncrypto_fingerprint(partition: GroupPartition) -> dict[str, Any]:
    """Optional fast non-cryptographic GPU-resident weighted L2/L1 fingerprint.

    Explicitly non-cryptographic: suitable for low-cost diagnostic checks between
    cryptographic SHA-256 boundaries, NOT a collision-resistant security proof.
    """
    if not partition.params:
        return {"non_cryptographic": True, "fingerprint": 0.0}
    acc = torch.zeros((), dtype=torch.float64, device=partition.params[0].device)
    for idx, p in enumerate(partition.params):
        pf = p.detach().float()
        w1 = 1.0 + 0.00137 * (idx + 1)
        w2 = 0.371 * ((idx % 7) + 1)
        acc = acc + (pf.pow(2).sum(dtype=torch.float64) * w1) + (pf.abs().sum(dtype=torch.float64) * w2)
    return {"non_cryptographic": True, "fingerprint": float(acc.item())}


class TieredFreezeAuditor:
    """Scalable OM-R005 verifier combining Tier 1 metadata, Tier 2 flat rolling shards
    (sync or double-buffered async CUDA stream), and Tier 3 exact Merkle boundary seals."""

    def __init__(
        self,
        partitions: dict[str, GroupPartition],
        optimizers: dict[str, torch.optim.Optimizer],
        schedulers: dict[str, Any],
        *,
        shard_mb: float = 16.0,
        shards_per_audit: int = 1,
        spot_check_shards: int = 0,
        num_workers: int = 4,
        async_mode: bool = False,
        seed: int = 42,
        enable_gpu_fingerprint: bool = False,
    ) -> None:
        self.partitions = partitions
        self.optimizers = optimizers
        self.schedulers = schedulers
        self.shard_bytes = max(4096, int(shard_mb * 1024 * 1024))
        self.shards_per_audit = max(1, int(shards_per_audit))
        self.spot_check_shards = max(0, int(spot_check_shards))
        self.async_mode = bool(async_mode and torch.cuda.is_available())
        self.rng = random.Random(seed)
        self.enable_gpu_fingerprint = enable_gpu_fingerprint

        self.hasher = PinnedParallelHasher(
            shard_bytes=self.shard_bytes,
            num_workers=num_workers,
            use_pinned=torch.cuda.is_available(),
        )
        self._snapshots: dict[str, _DomainSnapshot] = {}

        # Double-buffered async CUDA state
        self._copy_stream = torch.cuda.Stream() if self.async_mode else None
        self._async_pool = ThreadPoolExecutor(max_workers=1) if self.async_mode else None
        self._async_bufs = (
            [torch.empty(self.shard_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            if self.async_mode
            else []
        )
        self._async_slot = 0
        self._inflight: list[Future[tuple[str, int, str, str]] | None] = [None, None]
        self._async_events: list[torch.cuda.Event] = (
            [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
            if self.async_mode
            else []
        )

    def _capture_metadata(self, domain: str) -> tuple[list[int], list[int], dict[int, Any], tuple[Any, Any, tuple[Any, ...]] | None]:
        part = self.partitions[domain]
        p_vers = [int(p._version) for p in part.params]
        b_vers = [int(b._version) for b in part.buffers]
        opt_steps: dict[int, Any] = {}
        opt = self.optimizers.get(domain)
        if opt is not None:
            for idx, p in enumerate(part.params):
                st = opt.state.get(p)
                if st and "step" in st:
                    sv = st["step"]
                    opt_steps[idx] = int(sv.item()) if isinstance(sv, torch.Tensor) else int(sv)
        sched_snap = None
        sched = self.schedulers.get(domain)
        if sched is not None:
            sched_snap = (sched.last_epoch, getattr(sched, "_step_count", 0), tuple(sched._last_lr))
        return p_vers, b_vers, opt_steps, sched_snap

    def seal_frozen_domains(self, domains: list[str]) -> dict[str, dict[str, Any]]:
        """Tier 3 full baseline seal: capture metadata + full parallel SHA-256 + Merkle root."""
        self.flush_async()
        sealed: dict[str, dict[str, Any]] = {}
        for dom in domains:
            part = self.partitions[dom]
            opt = self.optimizers.get(dom)
            res = self.hasher.hash_compartment_full(dom, part, optimizer=opt)
            shards, total_bytes = build_compartment_shards(
                dom, part, optimizer=opt, shard_bytes=self.shard_bytes
            )
            p_v, b_v, o_s, s_s = self._capture_metadata(dom)
            fp = gpu_noncrypto_fingerprint(part)["fingerprint"] if self.enable_gpu_fingerprint else None
            self._snapshots[dom] = _DomainSnapshot(
                domain=dom,
                shards=shards,
                total_bytes=total_bytes,
                leaf_digests=res["leaf_digests"],
                merkle_root=res["merkle_root"],
                param_versions=p_v,
                buffer_versions=b_v,
                opt_steps=o_s,
                sched_snapshot=s_s,
                gpu_fingerprint=fp,
            )
            sealed[dom] = res
        return sealed

    def check_tier1_metadata(self, domain: str) -> tuple[bool, list[str]]:
        """Tier 1 check: _version counters, optimizer steps, scheduler, p.grad is None.

        NOTE: Catches in-place ops under torch.no_grad() and mutate-then-restore, does NOT
        catch direct `.data` writes, and can trigger on benign in-place no-ops (`add_(0)`).
        """
        snap = self._snapshots.get(domain)
        if snap is None:
            raise KeyError(f"Domain '{domain}' was not sealed before Tier 1 audit")

        reasons: list[str] = []
        part = self.partitions[domain]
        for idx, p in enumerate(part.params):
            if int(p._version) != snap.param_versions[idx]:
                reasons.append(f"param[{idx}]._version changed {snap.param_versions[idx]} -> {int(p._version)}")
            if p.grad is not None:
                reasons.append(f"param[{idx}].grad is not None")
        for idx, b in enumerate(part.buffers):
            if int(b._version) != snap.buffer_versions[idx]:
                reasons.append(f"buffer[{idx}]._version changed {snap.buffer_versions[idx]} -> {int(b._version)}")

        opt = self.optimizers.get(domain)
        if opt is not None:
            for idx, p in enumerate(part.params):
                st = opt.state.get(p)
                cur_step = None
                if st and "step" in st:
                    sv = st["step"]
                    cur_step = int(sv.item()) if isinstance(sv, torch.Tensor) else int(sv)
                if cur_step != snap.opt_steps.get(idx):
                    reasons.append(f"opt.state[{idx}].step changed {snap.opt_steps.get(idx)} -> {cur_step}")

        sched = self.schedulers.get(domain)
        cur_sched = None if sched is None else (sched.last_epoch, getattr(sched, "_step_count", 0), tuple(sched._last_lr))
        if cur_sched != snap.sched_snapshot:
            reasons.append(f"scheduler state changed {snap.sched_snapshot} -> {cur_sched}")

        return (len(reasons) == 0), reasons

    def _consume_future(self, fut: Future[tuple[str, int, str, str]]) -> None:
        dom, idx, actual, expected = fut.result()
        if actual != expected:
            raise RuntimeError(
                f"OM-R005 TIER2 ASYNC VIOLATION: frozen domain='{dom}' shard={idx} mutated! "
                f"expected={expected[:12]} actual={actual[:12]}"
            )

    def _submit_async_shard(self, snap: _DomainSnapshot, sh: CompartmentShard, expected: str) -> None:
        assert self._copy_stream is not None and self._async_pool is not None
        slot = self._async_slot
        self._async_slot = 1 - self._async_slot

        # Wait ONLY on the prior future holding `slot` so buffers never overwrite while hashing
        if self._inflight[slot] is not None:
            self._consume_future(self._inflight[slot])  # type: ignore[arg-type]
            self._inflight[slot] = None

        has_cuda_seg = any(seg.resolve_tensor().is_cuda for seg in sh.segments)
        if has_cuda_seg:
            self._copy_stream.wait_stream(torch.cuda.current_stream())
        _copy_shard_to_staging(sh, self._async_bufs[slot], stream=self._copy_stream if has_cuda_seg else None)
        ev = self._async_events[slot]
        if has_cuda_seg:
            ev.record(self._copy_stream)
        buf = self._async_bufs[slot]

        def _worker() -> tuple[str, int, str, str]:
            if has_cuda_seg:
                ev.synchronize()
            view = memoryview(buf[: sh.total_bytes].numpy())
            actual = _sha256_leaf(sh.domain, sh.index, sh.total_bytes, view)
            return sh.domain, sh.index, actual, expected

        self._inflight[slot] = self._async_pool.submit(_worker)

    def flush_async(self, raise_on_violation: bool = True) -> None:
        for slot in (0, 1):
            fut = self._inflight[slot]
            if fut is not None:
                self._inflight[slot] = None
                if raise_on_violation:
                    self._consume_future(fut)
                else:
                    try:
                        fut.result()
                    except Exception:
                        pass

    def audit_step(
        self,
        frozen_domains: list[str],
        *,
        run_tier1: bool = True,
        run_tier2: bool = True,
        run_gpu_fingerprint: bool = False,
        raise_on_violation: bool = True,
    ) -> dict[str, Any]:
        """Run Tier 1 metadata check and/or Tier 2 bounded rolling-shard sweep (+ spot-checks)."""
        violations: list[str] = []
        tier1_violations: list[str] = []
        tier2_violations: list[str] = []
        shards_checked = 0

        for dom in frozen_domains:
            snap = self._snapshots.get(dom)
            if snap is None:
                raise KeyError(f"Domain '{dom}' must be sealed via seal_frozen_domains() before auditing")

            if run_tier1:
                t1_ok, t1_reasons = self.check_tier1_metadata(dom)
                if not t1_ok:
                    tier1_violations.extend([f"{dom}: {r}" for r in t1_reasons])

            if run_gpu_fingerprint and snap.gpu_fingerprint is not None:
                fp_now = gpu_noncrypto_fingerprint(self.partitions[dom])["fingerprint"]
                if fp_now != snap.gpu_fingerprint:
                    tier1_violations.append(f"{dom}: gpu_noncrypto_fingerprint changed {snap.gpu_fingerprint} -> {fp_now}")

            if run_tier2 and snap.shards:
                m = len(snap.shards)
                indices: list[int] = []
                for _ in range(min(self.shards_per_audit, m)):
                    indices.append(snap.sweep_cursor % m)
                    snap.sweep_cursor = (snap.sweep_cursor + 1) % m
                if self.spot_check_shards > 0:
                    for _ in range(self.spot_check_shards):
                        indices.append(self.rng.randrange(m))

                if self.async_mode:
                    for idx in indices:
                        self._submit_async_shard(snap, snap.shards[idx], snap.leaf_digests[idx])
                        shards_checked += 1
                elif self.hasher.num_workers > 1 and len(indices) > 1:
                    for b_start in range(0, len(indices), len(self.hasher._buffers)):
                        chunk = indices[b_start : b_start + len(self.hasher._buffers)]
                        chunk_has_cuda = False
                        for sl, idx in enumerate(chunk):
                            if _copy_shard_to_staging(snap.shards[idx], self.hasher._buffers[sl], stream=None):
                                chunk_has_cuda = True
                        if chunk_has_cuda:
                            torch.cuda.synchronize()
                        futs = []
                        for sl, idx in enumerate(chunk):
                            sh = snap.shards[idx]
                            futs.append(
                                (
                                    idx,
                                    self.hasher._pool.submit(
                                        lambda s=sl, shard=sh: _sha256_leaf(
                                            shard.domain,
                                            shard.index,
                                            shard.total_bytes,
                                            memoryview(self.hasher._buffers[s][: shard.total_bytes].numpy()),
                                        )
                                    ),
                                )
                            )
                        for idx, fut in futs:
                            actual = fut.result()
                            expected = snap.leaf_digests[idx]
                            shards_checked += 1
                            if actual != expected:
                                tier2_violations.append(f"{dom}: shard {idx} SHA-256 mismatch ({expected[:12]} != {actual[:12]})")
                else:
                    for idx in indices:
                        actual = self.hasher.hash_shard_sync(snap.shards[idx], slot=0)
                        expected = snap.leaf_digests[idx]
                        shards_checked += 1
                        if actual != expected:
                            tier2_violations.append(f"{dom}: shard {idx} SHA-256 mismatch ({expected[:12]} != {actual[:12]})")

            snap.audits_done += 1

        violations = tier1_violations + tier2_violations
        if violations and raise_on_violation:
            raise RuntimeError(f"OM-R005 AUDIT VIOLATION: {'; '.join(violations[:4])}")
        return {
            "passed": len(violations) == 0,
            "tier1_passed": len(tier1_violations) == 0,
            "tier2_passed": len(tier2_violations) == 0,
            "tier1_violations": tier1_violations,
            "tier2_violations": tier2_violations,
            "shards_checked": shards_checked,
        }

    def verify_boundary(self, frozen_domains: list[str], raise_on_violation: bool = True) -> dict[str, Any]:
        """Tier 3 boundary seal verification: flush async queue, check Tier 1, and verify full Merkle root."""
        self.flush_async()
        violations: list[str] = []
        roots: dict[str, dict[str, Any]] = {}
        for dom in frozen_domains:
            snap = self._snapshots[dom]
            t1_ok, t1_reasons = self.check_tier1_metadata(dom)
            if not t1_ok:
                violations.extend([f"{dom} [Tier1]: {r}" for r in t1_reasons])
            full = self.hasher.hash_compartment_full(
                dom, self.partitions[dom], optimizer=self.optimizers.get(dom)
            )
            if full["merkle_root"] != snap.merkle_root:
                violations.append(
                    f"{dom} [Tier3 Merkle]: expected={snap.merkle_root[:12]} actual={full['merkle_root'][:12]}"
                )
            roots[dom] = {
                "merkle_root_match": full["merkle_root"] == snap.merkle_root,
                "shard_count": full["shard_count"],
                "total_bytes": full["total_bytes"],
                "verify_ms": full["total_ms"],
                "merkle_root": full["merkle_root"],
            }
        if violations and raise_on_violation:
            raise RuntimeError(f"OM-R005 BOUNDARY SEAL VIOLATION: {'; '.join(violations[:4])}")
        return {"passed": len(violations) == 0, "violations": violations, "domains": roots}

    def coverage_stats(self, domain: str, audit_every: int = 1) -> dict[str, Any]:
        snap = self._snapshots[domain]
        m = max(1, len(snap.shards))
        window_audits = math.ceil(m / self.shards_per_audit)
        return {
            "domain": domain,
            "shard_count_M": m,
            "shard_budget_bytes": self.shard_bytes,
            "total_bytes": snap.total_bytes,
            "shards_per_audit": self.shards_per_audit,
            "spot_check_shards": self.spot_check_shards,
            "audit_every": audit_every,
            "full_coverage_window_audits": window_audits,
            "full_coverage_window_steps": window_audits * max(1, audit_every),
        }

    @staticmethod
    def spot_check_detection_probability(
        tampered_fraction: float,
        num_spot_audits: int,
        spot_shards_per_audit: int = 1,
    ) -> float:
        """Exact i.i.d. detection probability 1 - (1 - f)^(spot * t) for fraction f tampered."""
        f = max(0.0, min(1.0, float(tampered_fraction)))
        draws = max(0, int(num_spot_audits) * int(spot_shards_per_audit))
        return 1.0 - ((1.0 - f) ** draws)

    def close(self) -> None:
        try:
            self.flush_async(raise_on_violation=False)
        finally:
            self.hasher.close()
            if self._async_pool is not None:
                self._async_pool.shutdown(wait=True)
