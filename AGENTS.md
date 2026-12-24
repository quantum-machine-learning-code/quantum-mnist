# AGENTS.md — quantum-mnist

> **What this repo is**: Strictly controlled three-regime QML benchmark separating **Regime I** (classical dequantized / matched controls), **Regime II** (classical templates ported to VQCs), and **Regime III** (zero-wrapper quantum-native models on MNIST & 1D Cluster-Ising SPT states), plus 4-topology SABRE SWAP routing and `default.mixed` depolarizing noise. Preserve the crisp, falsification-first, anti-hype scientific voice.

## Navigation & Pre-Decision Gate (Read First)

- **Decision & Doc Ledger**: [`docs/README.md`](docs/README.md) — **read before any design choice, experiment-protocol edit, or documentation update** (lists all `user-approved` anchors and every tracked doc under `docs/` with read triggers).
- **Umbrella / Org Governance Upward Check**: Directory-based rule loaders stop at `.git`. Before cross-repo changes, shared `qml_lab/stats.py` edits, or org-profile updates, inspect `../AGENTS.md` and `../.github/AGENTS.md` via `git rev-parse --show-superproject-working-tree` or ancestor directory inspection.
- `qml_lab/stats.py` — Single source of truth (API-aligned with `quantum-llm`) for `mean_std`, `summary_stats`, `exact_sign_flip_test`, `paired_ci`, `paired_test_pt`, `holm_bonferroni`, and `holm_reject`.
- `qml_lab/quantum.py` — Shared `iqp_entanglement_pairs()` (`"stride2"` vs `"full"`) and canonical 3-QWC observables.
- `qml_lab/quantum_phases.py` — Canonical `train_qcnn_spt()` shared by Reports 02 and 03.
- `CONTRIBUTING.md` & [`docs/DEV_NOTES.md`](docs/DEV_NOTES.md) — Offline IDX setup, controlled-baseline rules, and verification commands.

## Hard Invariants

1. **Single-source stats & QCNN training**: Import summary, paired-CI, exact sign-flip permutation, and Holm helpers from `qml_lab/stats.py` (never hardcode `p = 0.0` at `se == 0`; at `n = 5`, the exact two-sided floor is `1/16 = 0.0625`). Train QCNN SPT models exclusively through `qml_lab/quantum_phases.py::train_qcnn_spt()` so Report 02 and Report 03 noiseless checkpoints remain bit-identical.
2. **Explicit IQP circuit identity**: Never alias distinct IQP circuits under an unqualified name. Always pass `entanglement="stride2"` (12 edges/rep = 24 2Q gates on 6q, Report 01) or `entanglement="full"` (15 edges/rep = 30 2Q gates on 6q, Report 03) via `iqp_entanglement_pairs()`.
3. **Mathematical rigor**:
   - Distinguish **global depolarizing / readout `BitFlip`** (strict uniform scaling `m_noisy = gamma * m`, sign-preserving analytically) from **interleaved local 2Q depolarizing** (weight-dependent attenuation across non-Clifford QCNN layers that CAN flip near-boundary predictions).
   - State trainable re-uploading spectra as the `$3^L$` incommensurate Minkowski sum (not fixed integer harmonics `{-L..L}`).
   - Include the `$2^{n-1}$` rescaling factor in the Heisenberg dual POVM formula and state the self-adjoint noise-placement premise for `K_ij = Tr(rho_i rho_j)`.
   - `DataReuploadingFidelityClassifier.forward(x)` returns normalized class log-probabilities (`exp(out).sum(-1) == 1`).
4. **Doc, parameter & test hygiene**: Every tracked `docs/**/*.md` must declare `Status:` and `Authority:` within its first 10 lines and be indexed in [`docs/README.md`](docs/README.md). Report `quantum / classical_wrapper / preprocessing_fitted` splits explicitly; call `set_seed(seed)` before model construction; keep tests 100% offline (`synthetic` only for `--quick` smoke, never scientific claims); zero host-specific absolute paths or machine-local kernel strings in tracked files. Never `git push` unless explicitly instructed.

## Verification Commands

```bash
ruff check .
.venv/bin/python scripts/check_docs_architecture.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tests/smoke_test.py
```
