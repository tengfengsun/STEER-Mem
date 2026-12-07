<div align="center">
<h1>STEER-Mem</h1>
<p>Plug-in policy learning and null-space constrained updates for memory systems</p>

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/backend-PyTorch-orange)
[![Tests](https://github.com/tengfengsun/STEER-Mem/actions/workflows/tests.yml/badge.svg)](https://github.com/tengfengsun/STEER-Mem/actions/workflows/tests.yml)
</div>

## Scope

This repository contains the STEER-Mem method components: subspace tracking, stability scoring, an eight-action policy, optimizer-update projection, representation objectives and backend-independent action proposals. Supply your own frozen embeddings and memory-system interface.

The host application owns evidence extraction, memory storage, action execution, retrieval and language-model calls. The method receives tensors and optional structured evidence; it returns policy logits, semantic actions and constrained updates. No graph builder, database adapter, web service, API client, dataset loader, benchmark runner or evaluation pipeline is included.

## Install

```bash
python -m pip install -e .
# Optional method-level unit tests:
python -m pip install -e ".[dev]"
python -m pytest
```

The package uses PyTorch for tensor operations and SciPy for matching subspace directions through NumPy arrays. Install the appropriate PyTorch build for your hardware. Current method defaults use CPU float64 tensors; device support must be validated for your own host integration.

## Integrate with a memory system

```python
import torch
from steer_mem import ACTIONS, LayerwisePolicy, Tracker, TrackerConfig

torch.manual_seed(17)
d = 64  # Set to your frozen encoder's output dimension.
tracker = Tracker(TrackerConfig(d=d, k=8, backend="online_lowrank"))
policy = LayerwisePolicy(d=d, hidden=32)
optimizer = torch.optim.AdamW(policy.parameters(), lr=0.02, weight_decay=0.01)

# The host supplies the observed embedding, six auxiliary values and a
# supervision label obtained without consulting evaluation answers.
z = torch.randn(d, dtype=torch.float64)  # Tensor illustration, not an encoder.
partition = tracker.update(z)
aux = torch.zeros(6, dtype=torch.float64)
x = policy.features(z, partition, aux)
record = policy.learn(x, ACTIONS.index("Add"), partition.stable, optimizer)

# Only offer actions that the host can legally execute for this observation.
action, logits = policy.choose(x, allowed=["Keep", "Add"])
# Execute `action` through your own memory backend.
```

The random tensor illustrates the tensor interface only; real use requires your frozen semantic encoder. A policy must receive appropriate supervision before choosing actions. A single update in this example is not evidence of a trained useful policy.

## Components

| Module | Responsibility |
|---|---|
| `tracker.py`, `matching.py`, `scores.py` | Dense reference / online low-rank tracking, matched directions and temporal stability scores |
| `subspaces.py` | Stable, contextual and residual partitions |
| `policy.py` | Eight-action MLP and legacy first-weight-block constraints |
| `projection.py` | Project actual optimizer deltas, including momentum and weight decay |
| `layerwise.py` | Explicit layerwise policy constraints using layer-specific input bases |
| `encoders.py` | Caller-supplied frozen-encoder contract and local representation module |
| `objectives.py`, `trainer.py` | Representation objectives and observed-prefix training utilities |
| `operations.py`, `pseudo_labels.py` | Pure record/action contracts, evidence-based proposals and transitions; no persistence |

## Semantic actions

Keep, Add, Update, Merge, Delete, Summary, Promote and Demote are policy decisions. Their abstract primitive mapping is Keep→DISCARD incoming, Add→INSERT, Update/Promote/Demote→UPDATE, Merge→MERGE, Delete→DISCARD with an evidence-backed tombstone, Summary→INSERT or UPDATE depending on its target. `operations.py` provides pure validation/transition functions; the host implements the actual effects.

## Projection scope

For semantic dimension d and hidden width h, the policy input has3d+6 values; its affine weights have shapes h×(3d+6) and8×h. `Policy` constrains only the three d-column blocks of its first weight. `LayerwisePolicy` additionally constrains the output affine layer using its own hidden-input basis and includes biases through augmented inputs. With d=3072,h=32 the augmented weights are32×9223 and8×33.

For each augmented layer weight, the actual optimizer candidate delta is right-projected as `delta - (delta @ basis) @ basis.T`. Encoder/representation parameters are outside these policy constraints. The layerwise stable probes have zero auxiliary coordinates, leaving auxiliary first-layer columns free. Protected finite probes do not imply whole-input-space or persona invariance. See [method notes](docs/method.md).

## Research status

This is a research reconstruction with an explicitly identified layerwise revision. `Trainer.train_refresh` uses full observed-prefix replay; it must not be described as a no-replay algorithm. Dense and online low-rank tracking are separately implemented, with the latter an approximation. Representation losses and policy projection have distinct optimization paths. Synthetic mathematical tests do not establish downstream QA improvements.

## License

MIT; the existing copyright notice is preserved. The repository publishes method code only. No benchmark performance or external-system integration is claimed by this distribution.
