<div align="center">
<h1>STEER-Mem</h1>
<p>Policy-guided memory evolution with null-space constrained updates</p>

[![Tests](https://github.com/sameshimamami/STEER-Mem/actions/workflows/tests.yml/badge.svg)](https://github.com/sameshimamami/STEER-Mem/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
</div>

## Overview

STEER-Mem combines an eight-action memory policy, online subspace tracking, auditable optimizer-update projection, and provenance-aware memory operations. This research release is organized from the working remote reconstruction. It includes RGMem storage/retrieval components with attribution. It is not a claim of bit-for-bit reproduction of historical paper experiments.

```mermaid
flowchart LR
    O[Observed evidence] --> E[Frozen text encoder]
    E --> T[Subspace tracker]
    E --> P[Memory policy]
    T --> P
    P --> A[Eight semantic actions]
    A --> M[Provenance-aware memory stores]
    M --> R[Retrieval and QA]
    T --> U[Constrained policy update]
    U --> P
```

## Installation

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install a CUDA-compatible PyTorch distribution for GPU experiments. Real encoders and the external RGMem services require the optional `encoder` and `services` extras; their original dependency snapshot is preserved in `docs/upstream_pyproject.toml`.

## Offline quick start

```bash
python -m steer_mem.smoke --mock --no-api --no-gpu --output outputs/smoke
python -m pytest tests_reconstruction -q
python -m pytest experiments/layerwise/test_layerwise_policy.py -q
```

The smoke test uses six authored events, a mock encoder and extractive scoring. Its output is a mechanism check, not a benchmark score. Choose a fresh output directory for each run.

## Two explicitly separated policy variants

| Variant | Entry | Direct constraints |
|---|---|---|
| Core reconstruction | `steer_mem/policy.py` | Three d-column blocks of the first affine weight's actual optimizer update |
| Layerwise revision | `experiments/layerwise/layerwise_policy.py` | Both policy affine layers, including biases through augmented inputs, using layer-specific bases |

The layerwise revision is opt-in; importing or running the core does not automatically enable it. With d=3072 and hidden width32, the core first weight is32x9222 and the final weight is8x32. The augmented layerwise weights are32x9223 and8x33. Text encoders and language models are outside these projections. Finite protected probes do not establish whole-network or persona invariance. See [implementation notes](docs/implementation.md).

## Source layout

```text
steer_mem/              policy, tracker, projection, objectives and execution
experiments/layerwise/  explicitly revised all-policy-layer constraints and tests
l0_memory/             upstream-derived observation memory
l1_memory/             upstream-derived graph memory
l2_retrieval/          upstream-derived retrieval interfaces
tests_reconstruction/  offline regression tests
configs/               protocol reference configuration
```

## Real data and API use

Obtain LOCOMO and PersonaMem from their original distributions; datasets, predictions, database snapshots, model weights and private credentials are excluded. Real services require your own databases, encoder weights and environment configuration. The portable offline example does not need them. `STEER_STORAGE_CONFIG` points to your local storage configuration when using LiveStore. The API budget ledger in `steer_mem/paid_api.py` must be configured explicitly before any paid experiment. No automatic experiment runner is started by installation or CI.

Historical paper scores, small diagnostic subsets, synthetic controls and revised-method results must be reported separately. No benchmark performance is claimed by this code release. Observed-prefix replay exists in the reconstruction and must not be described as a validated no-replay implementation.

## Provenance and license

See [source provenance](docs/source_provenance.json), [third-party notices](THIRD_PARTY_NOTICES.md), and the [MIT license](LICENSE). The upstream RGMem copyright notice is retained. Cite the corresponding papers when using their methods; publication metadata for STEER-Mem should be supplied by the authors rather than inferred from this repository.
