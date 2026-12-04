"""OM-R004 & OM-R005: Preorder Φ (Warshall closure), provenance lattice, and Ω learning matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from openmodel.governance.authority import DomainRegistry
from openmodel.governance.sentinel import PolicyViolationError


def warshall_closure(matrix: Sequence[Sequence[int]]) -> list[list[int]]:
    """Compute reflexive-transitive closure Φ* of binary relation matrix via Warshall's algorithm."""
    k = len(matrix)
    closure = [[1 if (matrix[i][j] or i == j) else 0 for j in range(k)] for i in range(k)]
    for mid in range(k):
        for i in range(k):
            if closure[i][mid]:
                for j in range(k):
                    if closure[mid][j]:
                        closure[i][j] = 1
    return closure


@dataclass(frozen=True)
class GovernancePolicy:
    """Validated, deeply immutable information-flow preorder Φ and directed learning matrix Ω.

    Information-flow clearance semantics (`allowed_source_mask` / `can_flow`):
    - If capability set `c` has a Φ-upper-bound `w in c` (`∀ d in c: Φ[d, w] = 1`), allowed sources
      are the downward cone `{u : Φ[u, w] = 1}`.
    - If `c` combines Φ-incomparable compartments (e.g. `{medical, financial}` when `Φ[M, F] = Φ[F, M] = 0`)
      and no explicit joint clearance is permitted (`allow_joint_clearance=False` and
      `c not in permitted_joint_clearances`), allowed sources are restricted to the meet
      `⋂_{v in max_Φ(c)} {u : Φ[u, v] = 1}` rather than silently unioning incomparable compartments.
    """

    registry: DomainRegistry
    phi: tuple[tuple[int, ...], ...] | Sequence[Sequence[int]]
    omega: tuple[tuple[int, ...], ...] | Sequence[Sequence[int]]
    forbid_restricted_to_public: bool = True
    allow_joint_clearance: bool = False
    permitted_joint_clearances: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        k = len(self.registry)
        self._validate_binary_square(self.phi, k, "Phi")
        self._validate_binary_square(self.omega, k, "Omega")

        phi_imm = tuple(tuple(int(x) for x in row) for row in self.phi)
        omega_imm = tuple(tuple(int(x) for x in row) for row in self.omega)
        joins_imm = tuple(int(m) for m in self.permitted_joint_clearances)
        object.__setattr__(self, "phi", phi_imm)
        object.__setattr__(self, "omega", omega_imm)
        object.__setattr__(self, "permitted_joint_clearances", joins_imm)

        # 1. Reflexivity of Phi
        for d in range(k):
            if phi_imm[d][d] != 1:
                raise PolicyViolationError(
                    f"Phi must be reflexive: missing Phi[{self.registry.domains[d]}, {self.registry.domains[d]}] = 1"
                )

        # 2. Transitive closure invariant Phi* == Phi
        closure = warshall_closure(phi_imm)
        for i in range(k):
            for j in range(k):
                if closure[i][j] != phi_imm[i][j]:
                    src = self.registry.domains[i]
                    dst = self.registry.domains[j]
                    raise PolicyViolationError(
                        f"Phi is not transitively closed (Phi* != Phi): indirect flow edge ({src} -> {dst}) missing"
                    )

        # 3. Omega <= Phi consistency
        for i in range(k):
            for j in range(k):
                if omega_imm[i][j] == 1 and phi_imm[i][j] != 1:
                    src = self.registry.domains[i]
                    dst = self.registry.domains[j]
                    raise PolicyViolationError(
                        f"Omega[{src}, {dst}]=1 violates flow policy Phi[{src}, {dst}]=0"
                    )

        # 4. Prevent restricted -> public gradient/optimizer leakage
        if self.forbid_restricted_to_public:
            pub_idx = self.registry.index("public")
            for dom in self.registry.restricted_domains:
                d_idx = self.registry.index(dom)
                if omega_imm[d_idx][pub_idx] != 0:
                    raise PolicyViolationError(
                        f"Omega[{dom}, public]=1 is forbidden (would leak restricted gradients into shared foundation)"
                    )

    @staticmethod
    def _validate_binary_square(mat: Sequence[Sequence[int]], k: int, name: str) -> None:
        if len(mat) != k or any(len(row) != k for row in mat):
            raise PolicyViolationError(f"{name} must be a {k}x{k} matrix")
        for i in range(k):
            for j in range(k):
                if mat[i][j] not in (0, 1):
                    raise PolicyViolationError(f"{name}[{i}][{j}]={mat[i][j]} must be 0 or 1")

    def ceiling_domains(self, capabilities_mask: int) -> tuple[int, ...]:
        """Return indices `w` in `capabilities_mask` that Φ-dominate every active capability bit."""
        k = len(self.registry)
        active = [d for d in range(k) if (capabilities_mask & (1 << d)) != 0]
        if not active:
            return ()
        return tuple(w for w in active if all(self.phi[d][w] == 1 for d in active))

    def has_common_upper_bound(self, capabilities_mask: int) -> bool:
        """Return True iff `capabilities_mask` is empty or admits a single Φ-ceiling destination `w in c`."""
        k = len(self.registry)
        if (capabilities_mask & ((1 << k) - 1)) == 0:
            return True
        return len(self.ceiling_domains(capabilities_mask)) > 0

    def is_joint_clearance_permitted(self, capabilities_mask: int) -> bool:
        """Return True iff `capabilities_mask` either has a Φ-ceiling or is explicitly permitted as a join."""
        k = len(self.registry)
        masked = int(capabilities_mask) & ((1 << k) - 1)
        if masked == 0 or self.has_common_upper_bound(masked):
            return True
        if self.allow_joint_clearance:
            return True
        return masked in self.permitted_joint_clearances

    def _downward_cone(self, dst_idx: int) -> int:
        k = len(self.registry)
        mask = 0
        for u in range(k):
            if self.phi[u][dst_idx] == 1:
                mask |= 1 << u
        return mask

    def allowed_source_mask(self, capabilities_mask: int) -> int:
        """Bitmask of source domains `u` authorized to flow into a context with `capabilities_mask`."""
        k = len(self.registry)
        masked = int(capabilities_mask) & ((1 << k) - 1)
        if masked == 0:
            return 0

        ceilings = self.ceiling_domains(masked)
        if ceilings:
            return self._downward_cone(ceilings[0])

        active = [d for d in range(k) if (masked & (1 << d)) != 0]
        if self.allow_joint_clearance or masked in self.permitted_joint_clearances:
            allowed = 0
            for v in active:
                allowed |= self._downward_cone(v)
            return allowed

        # Strict Φ-preorder without joint destination: intersect over Φ-maximal capabilities in `c`
        maximal = [
            v for v in active if not any(w != v and self.phi[v][w] == 1 and self.phi[w][v] == 0 for w in active)
        ]
        if not maximal:
            maximal = active
        meet = (1 << k) - 1
        for v in maximal:
            meet &= self._downward_cone(v)
        return meet

    def source_mask_lookup_table(self) -> list[int]:
        """Precompute `allowed_source_mask(c)` for all `c in [0, 2^k)` for dynamic tensor indexing."""
        k = len(self.registry)
        if k > 16:
            raise ValueError(f"Lookup table only supported up to 16 domains; got {k}")
        return [self.allowed_source_mask(c) for c in range(1 << k)]

    def can_flow(self, prov_mask: int, capabilities_mask: int) -> bool:
        """Return True iff provenance bitmask `prov_mask` may legally flow to `capabilities_mask`."""
        if prov_mask == 0:
            return True
        allowed = self.allowed_source_mask(capabilities_mask)
        return (prov_mask & ~allowed) == 0

    def omega_allows(self, batch_domain: str, target_group: str) -> bool:
        """Return True iff Ω[batch_domain, target_group] == 1."""
        i = self.registry.index(batch_domain)
        j = self.registry.index(target_group)
        return self.omega[i][j] == 1

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "domains": list(self.registry.domains),
            "phi": [list(r) for r in self.phi],
            "omega": [list(r) for r in self.omega],
            "forbid_restricted_to_public": self.forbid_restricted_to_public,
        }
        if self.allow_joint_clearance:
            payload["allow_joint_clearance"] = True
        if self.permitted_joint_clearances:
            payload["permitted_joint_clearances"] = list(self.permitted_joint_clearances)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GovernancePolicy:
        reg = DomainRegistry(data["domains"])
        return cls(
            registry=reg,
            phi=data["phi"],
            omega=data["omega"],
            forbid_restricted_to_public=data.get("forbid_restricted_to_public", True),
            allow_joint_clearance=bool(data.get("allow_joint_clearance", False)),
            permitted_joint_clearances=tuple(data.get("permitted_joint_clearances", ())),
        )


def default_openmodel_policy(
    registry: DomainRegistry,
    allow_public_to_expert: bool = False,
    *,
    allow_joint_clearance: bool = False,
    permitted_joint_clearances: Iterable[int] = (),
) -> GovernancePolicy:
    """Create standard OpenModel compartment policy: public -> all, isolated restricted compartments."""
    k = len(registry)
    pub_idx = registry.index("public")

    phi = [[0] * k for _ in range(k)]
    omega = [[0] * k for _ in range(k)]

    for i in range(k):
        phi[i][i] = 1
        phi[pub_idx][i] = 1  # public may flow into every compartment
        omega[i][i] = 1

    if allow_public_to_expert:
        for i in range(k):
            omega[pub_idx][i] = 1

    return GovernancePolicy(
        registry=registry,
        phi=phi,
        omega=omega,
        allow_joint_clearance=allow_joint_clearance,
        permitted_joint_clearances=tuple(int(m) for m in permitted_joint_clearances),
    )
