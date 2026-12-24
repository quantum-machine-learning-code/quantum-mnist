"""Fast deterministic mathematical, statistical, and hygiene invariant tests for quantum-mnist."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pennylane as qml
import torch
import torch.nn.functional as F

from qml_lab.hardware_topology import (
    build_coupling_graph,
    evaluate_routed_qcnn_mixed,
    execute_gates_statevector,
    extract_iqp_kernel_gates,
    extract_qcnn_spt_gates,
    route_circuit_to_topology,
    simulate_routed_qcnn_forward_mixed,
)
from qml_lab.models import DataReuploadingFidelityClassifier
from qml_lab.quantum import iqp_entanglement_pairs, iqp_feature_states
from qml_lab.quantum_phases import generate_cluster_ising_dataset, train_qcnn_spt
from qml_lab.stats import (
    exact_sign_flip_test,
    holm_bonferroni,
    holm_reject,
    mean_std,
    paired_ci,
    paired_test_pt,
    summary_stats,
)
from qml_lab.utils import set_seed


def test_local_2q_depolarizing_can_flip_sign() -> None:
    """Refute false local depolarizing sign-preservation claim while verifying readout preservation.

    Constructs a 2-qubit non-Clifford circuit whose noiseless polarization m = P(0) - 0.5 > 0 is
    strictly preserved under readout BitFlip(p_ro), yet FLIPS SIGN (m < 0) under interleaved local
    depolarizing noise because weight-1 and weight-2 Heisenberg Pauli terms attenuate unequally.
    """
    dev = qml.device("default.mixed", wires=2)

    @qml.qnode(dev)
    def exact_flip_circuit(p_local: float, p_ro: float):
        # Set <Z_0> = -0.50 (weight 1) and <X_0 Z_1> = +0.866 * cos(0.90) = +0.538 (weight 2)
        qml.RY(2.0943951023931953, wires=0)  # cos = -0.5, sin = +sqrt(3)/2
        qml.RY(0.90, wires=1)                # <Z_1> = cos(0.90) = 0.62161
        if p_local > 0.0:
            qml.DepolarizingChannel(p_local, wires=0)
            qml.DepolarizingChannel(p_local, wires=1)
        # Map Z_0 -> (Z_0 + X_0 Z_1) / sqrt(2) via CNOT(1,0) * RY(-pi/4 on 0) * CNOT(1,0)
        qml.CNOT(wires=[1, 0])
        qml.RY(-np.pi / 4.0, wires=0)
        qml.CNOT(wires=[1, 0])
        if p_ro > 0.0:
            qml.BitFlip(p_ro, wires=0)
        return qml.probs(wires=0)

    # Verify noiseless margin > 0
    p_clean = exact_flip_circuit(0.0, 0.0)
    m_clean = float(p_clean[0] - 0.5)
    assert m_clean > 0.01, f"Expected positive noiseless margin, got {m_clean}"

    # Readout BitFlip(0.10) strictly rescales m_noisy = (1 - 2*p_ro) * m_clean and preserves sign
    p_ro_res = exact_flip_circuit(0.0, 0.10)
    m_ro = float(p_ro_res[0] - 0.5)
    assert abs(m_ro - 0.80 * m_clean) < 1e-12
    assert m_ro > 0.0

    # Local depolarizing (p_local = 0.15) shrinks weight-2 <X_0 Z_1> by (1-4p/3)^2 = 0.64
    # vs weight-1 <Z_0> by (1-4p/3) = 0.80, flipping margin strictly negative!
    p_loc_res = exact_flip_circuit(0.15, 0.0)
    m_loc = float(p_loc_res[0] - 0.5)
    assert m_loc < -0.01, f"Local depolarizing must flip sign of near-boundary expectation, got {m_loc}"


def test_iqp_shared_factory_disambiguates_stride2_vs_full() -> None:
    """Verify shared IQP factory explicitly separates 12-edge stride2 vs 15-edge full circuits."""
    pairs_s2 = iqp_entanglement_pairs(6, entanglement="stride2")
    pairs_full = iqp_entanglement_pairs(6, entanglement="full")
    assert len(pairs_s2) == 12, f"Expected 12 stride2 edges on 6q, got {len(pairs_s2)}"
    assert len(pairs_full) == 15, f"Expected 15 all-to-all edges on 6q, got {len(pairs_full)}"

    rng = np.random.default_rng(7)
    x = rng.uniform(-1.0, 1.0, size=(2, 6))
    for mode, expected_2q in (("stride2", 24), ("full", 30)):
        gates_0 = extract_iqp_kernel_gates(6, reps=2, alpha=0.25, x=x[0], entanglement=mode)
        n_2q = sum(1 for g in gates_0 if len(g.wires) == 2)
        assert n_2q == expected_2q, f"{mode}: expected {expected_2q} 2Q gates, got {n_2q}"
        sv_gate = execute_gates_statevector(gates_0, 6)
        sv_qml = iqp_feature_states(x, 6, alpha=0.25, reps=2, entanglement=mode)[0]
        assert float(np.max(np.abs(sv_gate - sv_qml))) < 1e-12

    # Conflicting arguments must fail loudly
    raised = False
    try:
        extract_iqp_kernel_gates(6, reps=2, entanglement="stride2", full_entanglement=True)
    except ValueError:
        raised = True
    assert raised, "Conflicting entanglement and full_entanglement must raise ValueError"


def test_qcnn_single_function_determinism_across_report_configs() -> None:
    """Verify canonical train_qcnn_spt() produces bit-identical weights independent of prior RNG state."""
    ds = generate_cluster_ising_dataset(n_train=16, n_val=8, n_test=8, n_qubits=4, seed=0)
    X_tr, X_va = ds["states"]["X_train"], ds["states"]["X_val"]
    y_tr, y_va = ds["y_train"], ds["y_val"]

    # Simulate two different callers with completely different prior RNG histories
    torch.manual_seed(111)
    _ = torch.randn(100)
    m1, r1 = train_qcnn_spt(X_tr, y_tr, X_va, y_va, n_qubits=4, epochs=3, batch_size=8, lr=0.05, seed=2)

    torch.manual_seed(99999)
    _ = torch.randn(777)
    m2, r2 = train_qcnn_spt(X_tr, y_tr, X_va, y_va, n_qubits=4, epochs=3, batch_size=8, lr=0.05, seed=2)

    assert r1["best_val_acc"] == r2["best_val_acc"]
    assert r1["val_acc_curve"] == r2["val_acc_curve"]
    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2), f"QCNN weight {k1} drifted across calls"


def test_reupload_classifier_normalization_contract() -> None:
    """Verify DataReuploadingFidelityClassifier returns normalized class log-probabilities."""
    set_seed(0)
    model = DataReuploadingFidelityClassifier(n_qubits=4, n_layers=2, n_classes=10)
    x = torch.randn(6, 12)
    y = torch.randint(0, 10, (6,))
    with torch.no_grad():
        c_probs = model.class_probs(x)
        log_probs = model(x)
    assert torch.allclose(c_probs.sum(dim=-1), torch.ones(6), atol=1e-6)
    assert torch.allclose(torch.exp(log_probs).sum(dim=-1), torch.ones(6), atol=1e-6)
    assert abs(float(F.nll_loss(log_probs, y) - F.cross_entropy(log_probs, y))) < 1e-6


def test_heisenberg_dual_2n_minus_1_rescaling() -> None:
    """Verify Heisenberg dual POVM with 2^(n-1) rescaling matches forward default.mixed (<1e-10)."""
    rng = np.random.default_rng(13)
    graph = build_coupling_graph("heavy_hex", 4)
    gates = extract_qcnn_spt_gates(4)
    routed = route_circuit_to_topology(gates, graph, 4)
    states = rng.normal(size=(3, 16)) + 1j * rng.normal(size=(3, 16))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    fwd = simulate_routed_qcnn_forward_mixed(routed, states, 4, p_2q=0.01, p_ro=0.01)
    heis = evaluate_routed_qcnn_mixed(routed, states, 4, p_2q=0.01, p_ro=0.01)
    assert float(np.max(np.abs(fwd - heis))) < 1e-10


def test_exact_sign_flip_floor_n5_never_zero() -> None:
    """Verify exact sign-flip permutation lower bound at n=5 (0.0625 two-sided / 0.03125 one-sided)."""
    a = [1.0, 1.0, 1.0, 1.0, 1.0]
    b = [0.5, 0.5, 0.5, 0.5, 0.5]
    perm = exact_sign_flip_test([x - y for x, y in zip(a, b)])
    assert abs(float(perm["p_perm_two_sided"]) - 0.0625) < 1e-12
    assert abs(float(perm["p_perm_one_sided"]) - 0.03125) < 1e-12

    res = paired_test_pt(a, b)
    assert res["degenerate_zero_variance"] is True
    assert res["p_value_method"] == "exact_sign_flip_permutation"
    assert res["p_t"] is None
    assert abs(res["p_value"] - 0.0625) < 1e-6
    assert res["p_value"] > 0.0

    tests = {"deg": res, "tie": paired_test_pt(a, a)}
    out = holm_bonferroni(tests, digits=6)
    assert out is tests
    assert tests["deg"]["p_holm"] >= 0.0625
    assert tests["tie"]["p_value"] == 1.0

    # Verify cross-repo aligned paired_ci, summary_stats, mean_std, and holm_reject APIs
    raw = paired_ci(a, b)
    assert raw["n"] == 5 and abs(raw["mean_diff"] - 0.5) < 1e-12
    assert raw["degenerate_zero_variance"] is True
    assert abs(raw["p_value"] - 0.0625) < 1e-12
    st = summary_stats(a, digits=6, include_minmax=False)
    assert st["mean"] == 1.0 and st["n"] == 5 and "min" not in st
    ms = mean_std(a)
    assert ms["mean"] == 1.0 and ms["std"] == 0.0
    assert holm_reject({"a": 0.01, "b": 0.2}) == {"a": True, "b": False}


def test_zero_host_paths_in_tracked_files() -> None:
    """Guard against workstation absolute paths or WSL kernel leaks in tracked files."""
    proc = subprocess.run(
        ["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True, check=True
    )
    forbidden = re.compile(
        "|".join(
            [
                "/" + "home/",
                "/" + "Users/",
                r"C:\\" + "Users" + r"\\",
                "C:/" + "Users/",
                "/" + "mnt/c/",
                "//" + r"wsl\$",
                "WSL" + "2",
                "microsoft-" + "standard",
                "Work" + "Buddy",
                "ALLFile" + "Dir",
            ]
        )
    )
    text_exts = {".py", ".md", ".yml", ".yaml", ".toml", ".txt", ".json", ".sh", ".cfg"}
    hits: list[str] = []
    for rel in proc.stdout.splitlines():
        path = ROOT / rel
        if path.suffix.lower() not in text_exts or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(content.splitlines(), start=1):
            if forbidden.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert not hits, "Host-specific path or kernel leak detected:\n" + "\n".join(hits)
