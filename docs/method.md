# Method notes

## Host interface

Feed normalized fixed-encoder embeddings with consistent dimension. The caller supplies six auxiliary policy features, legal-action masks and supervision. Store construction, persistence, retrieval, answering and evaluation are host responsibilities. FixedEncoder wraps a caller function; it neither loads weights nor calls an external service. The lexical mock encoder is only a synthetic unit-test fixture.

## Layerwise protection

The first stable basis is block-diagonal over three semantic input blocks, with an extra constant coordinate for its bias. Downstream protection uses an orthonormal basis from the hidden activations of the pre-update finite stable probes z=0,+u_j,-u_j. Both affine layers' AdamW candidate deltas are projected before committing the constrained parameters. With zero stable rank, the revision recovers ordinary AdamW. All-policy-layer protection refers to these explicit bases, not invariance for every possible hidden activation. Auxiliary input columns remain free.

## Objectives and data access

The optional representation module exposes reconstruction, consistency, orthogonality, classification, alignment and text losses. Alignment accepts paired vectors from the host; it contains no graph construction or graph storage. The existing `graph` argument names an optional alignment-target tensor only. Nonzero gradients establish an active path, not improved QA. The optional Trainer retains observed embeddings and refreshes statistics with full observed-prefix replay. This behavior is explicit and is not a no-replay claim.

## Numerical scope

The tracker uses a post-update EMA centering convention. Dense reference decomposition and truncated online low-rank factorization are different implementations. Partition and tracker defaults currently use CPU float64. Applications must validate device, dtype, initialization, thresholds, supervision and legal actions for their integration.
