# Batch-Invariant Inference Lab

Explore why greedy token selection can change when a server changes the grouping of floating-point additions. This CPU project reproduces an fp16 rounding example, makes a toy scheduler choose different reduction partitions, and shows how a near-tied token choice changes the following prefix. Keeping the partition fixed makes this experiment invariant to batch size.

This is a small numerical teaching model. It runs without model weights, a GPU, an inference server, or API credentials.

## Run

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B -m batch_lab
python -B -m batch_lab --batch-sizes 1 4 8 32 --fixed-chunk-size 2
python -B -m unittest discover -s tests -v
```

On macOS/Linux, activate with `source .venv/bin/activate`. All other commands are the same. The CLI emits JSON to stdout and creates no files. Redirect it to an ignored `outputs/` directory if you want to retain results.

## What happens

The first experiment uses NumPy fp16 scalars:

```python
import numpy as np

a, b = np.float16(1024), np.float16(0.4)
print((a + b) + b)  # 1024.0
print(a + (b + b))  # 1025.0
```

The spacing above 1024 is 1. Adding either small value separately loses it to rounding; adding the small values first preserves enough to round the final result upward.

The second experiment always reduces the row `[1024, 0, 0.4, 0.4]`, explicitly rounding after each scalar addition. The scheduler chooses two-element chunks for batches below eight and a four-element chunk otherwise. This rule is deliberately transparent and illustrative; it does not model a particular GPU scheduler.

| Mode / batch size | Chunk size | fp16 reduction | Greedy completion |
|---|---:|---:|---|
| Adaptive / 1 | 2 | 1025 | `Queens , New York` |
| Adaptive / 8 or 32 | 4 | 1024 | `New York City` |
| Fixed / any positive size | 2 | 1025 | `Queens , New York` |

The first candidate score is computed from the reduction as `12 + (sum - 1024) / 1024`; the other is `12 + 1 / 2048`. Scores use float64 so the deliberately small difference remains observable. Argmax is deterministic. A tiny hand-written prefix grammar then chooses each following token greedily. The two observed completions arise from the calculated first-token scores, with no random sampling.

## Architecture

```mermaid
flowchart LR
    B[Batch size] --> P[Adaptive or fixed partition]
    X[Identical input row] --> R[Scalar fp16 chunk reductions]
    P --> R
    R --> L[Near-tied toy logits]
    L --> A[Greedy first token]
    A --> G[Prefix grammar]
    G --> J[JSON comparison]
```

## Code map

| File | Responsibility and connections |
|---|---|
| `batch_lab/__init__.py` | Declares the Python package. |
| `batch_lab/numerics.py` | Implements explicit fp16 left/chunk reductions, validates sizes, and reproduces the three-number rounding example. Used by the toy model and CLI. |
| `batch_lab/model.py` | Chooses reduction partitions, computes near-tied scores, runs the prefix grammar, and compares adaptive/fixed results. |
| `batch_lab/__main__.py` | Parses CLI options and combines numerical/model experiments into JSON. |
| `tests/test_lab.py` | Checks rounding, partition effects, repeated execution, invariance over 64 batch sizes, prefix divergence, invalid inputs, and CLI JSON/errors. |
| `requirements.txt` | Declares the sole runtime dependency, NumPy. |
| `.gitignore` | Excludes environments, caches, generated data, and local configuration. |

## Interpretation and limits

- This is a scalar CPU experiment, not a trained language model or GPU kernel implementation. It does not reproduce any published model-completion count, throughput, latency, or slowdown.
- Fixed grouping provides repeatability for the same inputs and arithmetic in this project. It does not recover the exact real-number sum: a fixed four-element chunk consistently returns 1024, while the decimal sum is 1024.8.
- Actual inference stacks have additional constraints, such as attention partitioning, cache boundaries, hardware, precision, kernel versions, and distributed execution. Fixing one reduction in a toy model does not establish whole-system determinism.
- No semantic accuracy or performance conclusion follows from these toy scores or token strings.

For production implementations and the underlying analysis, see [batch-invariant operations](https://github.com/thinking-machines-lab/batch_invariant_ops) and [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). These are references; this project does not vendor their kernels.
