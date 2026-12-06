# Implementation and scope

The semantic action order is Keep, Add, Update, Merge, Delete, Summary, Promote, Demote. Execution primitives and their storage-side invariants are implemented in steer_mem/operations.py and consistency.py; backend-specific actions must be supported before policy execution.

Core inputs concatenate z, its protected component, its complement and six auxiliary values. Each of three input blocks has width d. Only these first-weight blocks are projected in the core. Biases and the output layer are not directly constrained there.

The experimental LayerwisePolicy subclasses Policy and exposes make_engine for explicit integration. It projects the actual AdamW candidate update, including momentum and weight decay, on each augmented layer input space. Its downstream basis is derived from hidden activations of finite stable probes. A rank-zero stable space recovers ordinary AdamW. Auxiliary inputs remain unconstrained by the semantic first-layer bases.

The reconstruction includes observed-prefix data access/replay; changing it requires a separately validated method revision. See source tests for exact invariants. No previously measured result is automatically evidence for the layerwise revision.

Real-store integration relies on external services and credentials provided by the operator. The source download was performed read-only; no remote experiments, databases or API configurations were modified for this release.
