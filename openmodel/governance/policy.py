"""OM-R004 & OM-R005: Preorder Φ (Warshall closure), provenance lattice, and Ω learning matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openmodel.governance.authority import DomainRegistry
from openmodel.governance.sentinel import PolicyViolationError


def warshall_closure(matrix: list[list[int]]) -> list[list[int]]:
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
    """Validated information-flow preorder Φ and directed learning matrix Ω."""

    registry: DomainRegistry
    phi: list[list[int]]
    omega: list[list[int]]
    forbid_restricted_to_public: bool = True

    def __post_init__(self) -> None:
        k = len(self.registry)
        self._validate_binary_square(self.phi, k, "Phi")
        self._validate_binary_square(self.omega, k, "Omega")

        # 1. Reflexivity of Phi
        for d in range(k):
            if self.phi[d][d] != 1:
                raise PolicyViolationError(
                    f"Phi must be reflexive: missing Phi[{self.registry.domains[d]}, {self.registry.domains[d]}] = 1"
                )

        # 2. Transitive closure invariant Phi* == Phi
        closure = warshall_closure(self.phi)
        for i in range(k):
            for j in range(k):
                if closure[i][j] != self.phi[i][j]:
                    src = self.registry.domains[i]
                    dst = self.registry.domains[j]
                    raise PolicyViolationError(
                        f"Phi is not transitively closed (Phi* != Phi): indirect flow edge ({src} -> {dst}) missing"
                    )

        # 3. Omega <= Phi consistency
        for i in range(k):
            for j in range(k):
                if self.omega[i][j] == 1 and self.phi[i][j] != 1:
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
                if self.omega[d_idx][pub_idx] != 0:
                    raise PolicyViolationError(
                        f"Omega[{dom}, public]=1 is forbidden (would leak restricted gradients into shared foundation)"
                    )

    @staticmethod
    def _validate_binary_square(mat: list[list[int]], k: int, name: str) -> None:
        if len(mat) != k or any(len(row) != k for row in mat):
            raise PolicyViolationError(f"{name} must be a {k}x{k} matrix")
        for i in range(k):
            for j in range(k):
                if mat[i][j] not in (0, 1):
                    raise PolicyViolationError(f"{name}[{i}][{j}]={mat[i][j]} must be 0 or 1")

    def allowed_source_mask(self, capabilities_mask: int) -> int:
        """Bitmask of all source domains u such that ∃ v in capabilities with Φ[u, v] = 1."""
        k = len(self.registry)
        allowed = 0
        for u in range(k):
            for v in range(k):
                if (capabilities_mask & (1 << v)) != 0 and self.phi[u][v] == 1:
                    allowed |= 1 << u
                    break
        return allowed

    def can_flow(self, prov_mask: int, capabilities_mask: int) -> bool:
        """Return True iff every provenance domain bit in prov_mask may flow to capabilities_mask."""
        allowed = self.allowed_source_mask(capabilities_mask)
        return (prov_mask & ~allowed) == 0

    def omega_allows(self, batch_domain: str, target_group: str) -> bool:
        """Return True iff Ω[batch_domain, target_group] == 1."""
        i = self.registry.index(batch_domain)
        j = self.registry.index(target_group)
        return self.omega[i][j] == 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "domains": list(self.registry.domains),
            "phi": [list(r) for r in self.phi],
            "omega": [list(r) for r in self.omega],
            "forbid_restricted_to_public": self.forbid_restricted_to_public,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GovernancePolicy:
        reg = DomainRegistry(data["domains"])
        return cls(
            registry=reg,
            phi=data["phi"],
            omega=data["omega"],
            forbid_restricted_to_public=data.get("forbid_restricted_to_public", True),
        )


def default_openmodel_policy(
    registry: DomainRegistry,
    allow_public_to_expert: bool = False,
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

    return GovernancePolicy(registry=registry, phi=phi, omega=omega)
