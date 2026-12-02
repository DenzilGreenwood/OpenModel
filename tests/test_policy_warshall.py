"""OM-R004 & OM-R005 policy tests: Warshall closure Φ* = Φ, Ω <= Φ, and provenance lattice."""

import pytest

from openmodel.governance.authority import BOS_PROVENANCE, DomainRegistry
from openmodel.governance.policy import GovernancePolicy, default_openmodel_policy, warshall_closure
from openmodel.governance.sentinel import PolicyViolationError


def test_warshall_rejects_non_transitive_laundering():
    reg = DomainRegistry(("public", "medical", "financial", "legal"))
    # Medical -> Financial -> Legal without Medical -> Legal must fail Φ* == Φ
    phi = [
        [1, 1, 1, 1],
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 0, 0, 1],
    ]
    omega = [[1 if i == j else 0 for j in range(4)] for i in range(4)]

    closure = warshall_closure(phi)
    assert closure[1][3] == 1

    with pytest.raises(PolicyViolationError, match="Phi\\* != Phi"):
        GovernancePolicy(registry=reg, phi=phi, omega=omega)


def test_policy_rejects_omega_violating_phi_and_restricted_to_public():
    reg = DomainRegistry(("public", "medical", "financial", "legal"))
    phi_closed = [
        [1, 1, 1, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    # Omega[medical, financial] = 1 violates Phi[medical, financial] = 0
    bad_omega = [
        [1, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    with pytest.raises(PolicyViolationError, match="violates flow policy"):
        GovernancePolicy(registry=reg, phi=phi_closed, omega=bad_omega)

    # Even if Phi allowed medical -> public, forbid_restricted_to_public blocks Omega[medical, public] = 1
    phi_leak = [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    omega_leak = [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    with pytest.raises(PolicyViolationError, match="forbid"):
        GovernancePolicy(registry=reg, phi=phi_leak, omega=omega_leak)


def test_provenance_lattice_can_flow_truth_table():
    reg = DomainRegistry(("public", "medical", "financial", "legal"))
    policy = default_openmodel_policy(reg)

    pub = reg.bit("public")
    med = reg.bit("medical")
    fin = reg.bit("financial")

    # BOS = 0 can flow anywhere
    assert policy.can_flow(BOS_PROVENANCE, pub)
    assert policy.can_flow(BOS_PROVENANCE, med)
    assert policy.can_flow(BOS_PROVENANCE, 0)

    # Public can flow to public and to restricted compartments (since Phi[public, d] = 1)
    assert policy.can_flow(pub, pub)
    assert policy.can_flow(pub, med)
    assert policy.can_flow(pub, fin)

    # Medical cannot flow to public or financial
    assert policy.can_flow(med, med)
    assert not policy.can_flow(med, pub)
    assert not policy.can_flow(med, fin)
    assert policy.can_flow(pub | med, med)
    assert not policy.can_flow(pub | med, pub)
