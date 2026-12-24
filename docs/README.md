# Documentation & Decision Ledger — `quantum-mnist`

Single entry point for all binding user-approved scientific anchors and active documentation in `quantum-mnist`. Read this ledger before proposing architecture changes, modifying benchmark protocols, editing statistical helpers, or citing conclusions.

## User-Approved Anchors (`Authority: user-approved`)

Binding owner-approved scope and scientific invariants. Never override silently; surface tradeoffs and obtain explicit approval before altering any row.

| Domain | Binding Decision / Anchor | Scope | Date | Canonical Doc |
| --- | --- | --- | --- | --- |
| Three-Regime Discipline | Strictly separate Regime I (classical dequantized/matched), Regime II (classical templates on VQCs), and Regime III (zero-wrapper quantum-native models) with falsification-first, anti-hype framing. | Entire repo & reports | 2026-11-21 | [reports/01_mnist_three_regimes_report.md](reports/01_mnist_three_regimes_report.md) |
| IQP Circuit Identity | Never alias distinct IQP circuits; explicitly specify `entanglement="stride2"` (12 edges/rep = 24 2Q gates, Report 01) or `"full"` (15 edges/rep = 30 2Q gates, Report 03) via `iqp_entanglement_pairs()`. | `qml_lab/quantum.py` & `hardware_topology.py` | 2026-11-21 | [reports/03_hardware_topology_noise_report.md](reports/03_hardware_topology_noise_report.md) |
| Shared QCNN Training | Train 1D Cluster-Ising SPT QCNN exclusively via `qml_lab/quantum_phases.py::train_qcnn_spt()` so Report 02 and Report 03 noiseless checkpoints remain bit-identical. | `qml_lab/quantum_phases.py` & benchmarks | 2026-11-21 | [reports/02_cluster_ising_qcnn_report.md](reports/02_cluster_ising_qcnn_report.md) |
| Statistical Rigor | Single-source `qml_lab/stats.py` (API-aligned with `quantum-llm`); never emit `p = 0.0` at `se == 0`; report exact sign-flip floor (`0.0625` 2-sided / `0.03125` 1-sided at `n = 5`) and Holm-Bonferroni corrections. | All experiments & tests | 2026-11-21 | [reports/01_mnist_three_regimes_report.md](reports/01_mnist_three_regimes_report.md) |
| Mathematical Precision | Distinguish global depolarizing / readout `BitFlip` (uniform sign-preserving) from interleaved local 2Q depolarizing (can flip near-boundary signs); state $3^L$ Minkowski sum for trainable re-uploading and $2^{n-1}$ Heisenberg dual rescaling. | Reports 01–03 & contracts | 2026-11-21 | [reports/03_hardware_topology_noise_report.md](reports/03_hardware_topology_noise_report.md) |
| Accounting & Hygiene | Report `quantum / classical_wrapper / preprocessing_fitted` splits explicitly; call `set_seed(seed)` before construction; keep tests 100% offline (`synthetic` only for `--quick` smoke); zero host paths; never `git push` unless instructed. | Repo ops & CI | 2026-11-21 | [DEV_NOTES.md](DEV_NOTES.md) |

## Active Docs Routing Table

Every tracked Markdown document under `docs/` is indexed below with a concrete read trigger (mechanically enforced by `scripts/check_docs_architecture.py`).

| Document | Status | Authority | When to Read (Trigger) |
| --- | --- | --- | --- |
| [DEV_NOTES.md](DEV_NOTES.md) | `active` | `ai-derived` | Before setting up offline MNIST IDX data (`data/MNIST/raw/`), installing CPU PyTorch wheels, or troubleshooting local reproduction. |
| [REVIEW.md](REVIEW.md) | `active (archival audit log)` | `ai-derived` | **Archival chronological audit log (not standalone spec).** Consult only to trace historical seed/readout/encoding diagnostics; rely on `reports/01..03` for canonical truth. |
| [reports/01_mnist_three_regimes_report.md](reports/01_mnist_three_regimes_report.md) | `active` | `user-approved` | Before citing or modifying Track A MNIST Three-Regime benchmarks, finite-shot collapse, `stride2` IQP concentration, or dequantized quadratic-kernel baselines. |
| [reports/02_cluster_ising_qcnn_report.md](reports/02_cluster_ising_qcnn_report.md) | `active` | `user-approved` | Before editing `qml_lab/quantum_phases.py`, `train_qcnn_spt()`, or citing 1D Cluster-Ising $n=8$ PBC SPT phase classification results. |
| [reports/03_hardware_topology_noise_report.md](reports/03_hardware_topology_noise_report.md) | `active` | `user-approved` | Before modifying `qml_lab/hardware_topology.py`, 4-topology SABRE SWAP routing, `default.mixed` noise channels, or citing hardware degradation results. |
