# Test scope

Offline CI runs the core regression suite and layerwise revision tests without LLM requests. Four tests require official data or historical audit artifacts and are explicitly skipped when those files are absent. The experiment-driver isolation module is not collected because the private historical paid scheduler is not redistributed. These omissions are not evidence of passing integration tests. Backend service integration and full benchmark reproduction are outside this release verification.

Upstream anonymous telemetry is disabled by default in this distribution; enabling it is an operator choice.

Release verification on 2026-12-06: Python 3.12, isolated remote checkout, 90 passed and 4 skipped in 23.82 seconds. One PyTorch warning concerns scalar conversion in a test. No paid API or full benchmark was executed. Checkpoint tests require a Git checkout with at least one commit.
