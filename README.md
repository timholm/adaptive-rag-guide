# Adaptive RAG Guidance

Training-free adaptive guidance that dynamically calibrates trust in retrieved context for retrieval-augmented generation.

## What it does

RAG systems degrade when retrieved context is noisy, conflicting, or unreliable. This library solves that by computing a per-token signal-to-noise ratio (SNR) of the distributional shift between context-conditioned and unconditioned language model logits, then using a sigmoid mapping to dynamically scale guidance — strengthening it when context is reliable, suppressing it when noisy. Based on [arXiv:2603.17677](https://arxiv.org/abs/2603.17677).

## Install

```bash
pip install numpy
```

The library is a single Python module with no other dependencies. Copy `adaptive_rag_guide.py` into your project or install from source:

```bash
git clone https://github.com/timholm/adaptive-rag-guide.git
cd adaptive-rag-guide
pip install -e .
```

## Usage

### Adaptive generation

Implement the `LanguageModel` protocol for your model, then call `generate`:

```python
from adaptive_rag_guide import generate, GuidanceConfig

config = GuidanceConfig(
    gamma_min=0.0,   # suppress guidance for noisy context
    gamma_max=3.0,   # amplify guidance for reliable context
    alpha=5.0,       # sigmoid sensitivity
    tau=1.0,         # SNR threshold (sigmoid midpoint)
)

result = generate(model, query="What is X?", contexts=["doc1", "doc2"], config=config)
print(result.text)
print(f"Mean SNR: {result.mean_snr:.2f}, Mean gamma: {result.mean_gamma:.2f}")
```

### Pre-filtering noisy contexts

```python
from adaptive_rag_guide import filter_contexts, rank_contexts_by_snr

# Rank contexts by their SNR contribution (descending)
ranked = rank_contexts_by_snr(model, query, contexts)
for ctx, snr in ranked:
    print(f"SNR={snr:.2f}: {ctx[:50]}...")

# Keep only contexts above a threshold
clean = filter_contexts(model, query, contexts, snr_threshold=0.5)
result = generate(model, query, clean, config=config)
```

### Per-step diagnostics

```python
result = generate(model, query="What is X?", contexts=["doc1"], seed=42)
for step in result.steps:
    print(f"Token {step.token_id}: SNR={step.snr:.3f}, gamma={step.gamma:.3f}")
```

## API

### Functions

#### `generate(model, query, contexts, config=None, seed=None) -> GenerationResult`

Run adaptive-guided autoregressive generation. At each step: computes conditional and unconditional logits, measures the distributional shift SNR, maps it to an adaptive guidance scale, and samples the next token.

- **model** (`LanguageModel`): A language model satisfying the `LanguageModel` protocol.
- **query** (`str`): The user query / prompt.
- **contexts** (`list[str]`): Retrieved passages to condition on.
- **config** (`GuidanceConfig | None`): Guidance hyperparameters. Uses defaults if `None`.
- **seed** (`int | None`): Random seed for reproducibility.
- **Returns**: `GenerationResult` with `.text`, `.token_ids`, `.steps`, `.mean_snr`, `.mean_gamma`.

#### `rank_contexts_by_snr(model, query, contexts) -> list[tuple[str, float]]`

Rank retrieved contexts by their individual SNR contribution, sorted descending. Useful for pre-filtering noisy contexts before generation.

#### `filter_contexts(model, query, contexts, snr_threshold=0.5) -> list[str]`

Keep only contexts whose SNR exceeds the given threshold.

#### `compute_distributional_shift(logits_cond, logits_uncond) -> Logits`

Compute per-vocabulary distributional shift: `delta = logits_cond - logits_uncond`.

#### `compute_snr(delta) -> float`

Compute signal-to-noise ratio: `SNR = mean(delta)^2 / var(delta)`.

#### `adaptive_guidance_scale(snr, config) -> float`

Map SNR to a guidance scale via sigmoid: `gamma = gamma_min + (gamma_max - gamma_min) * sigmoid(alpha * (SNR - tau))`.

#### `apply_guidance(logits_uncond, delta, gamma) -> Logits`

Produce guided logits: `logits_guided = logits_uncond + gamma * delta`.

#### `top_k_filter(logits, k) -> Logits`

Zero out all logits except the top-k highest values.

#### `sample_token(logits, temperature, top_k, rng) -> int`

Sample a single token ID from logits with temperature scaling and optional top-k filtering.

### Classes

#### `GuidanceConfig`

Frozen dataclass of hyperparameters with validation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `gamma_min` | `float` | `0.0` | Minimum guidance scale (noisy context) |
| `gamma_max` | `float` | `3.0` | Maximum guidance scale (reliable context) |
| `alpha` | `float` | `5.0` | Sigmoid sensitivity |
| `tau` | `float` | `1.0` | SNR threshold (sigmoid midpoint) |
| `max_new_tokens` | `int` | `128` | Maximum tokens to generate |
| `temperature` | `float` | `1.0` | Sampling temperature |
| `top_k` | `int` | `0` | Top-k filtering (0 = disabled) |

#### `GenerationResult`

Dataclass holding generation output.

- `text` (`str`): Decoded generated text.
- `token_ids` (`list[int]`): Generated token IDs.
- `steps` (`list[StepDiagnostics]`): Per-token diagnostics.
- `mean_snr` (property): Average SNR across all steps.
- `mean_gamma` (property): Average guidance scale across all steps.

#### `StepDiagnostics`

Per-token diagnostics: `token_id`, `snr`, `gamma`.

#### `LanguageModel` (Protocol)

Runtime-checkable protocol that models must implement:

- `vocab_size: int` (property)
- `eos_token_id: int` (property)
- `logits_conditional(query: str, context: str, generated: list[int]) -> Logits`
- `logits_unconditional(query: str, generated: list[int]) -> Logits`
- `decode(token_ids: list[int]) -> str`

## Architecture

Single-module Python library (`adaptive_rag_guide.py`) organized into sections:

| Section | Contents |
|---------|----------|
| Types | `Logits` type alias, `LanguageModel` protocol |
| Config | `GuidanceConfig` dataclass with validation |
| Core computations | `compute_distributional_shift`, `compute_snr`, `adaptive_guidance_scale`, `apply_guidance` |
| Sampling utilities | `top_k_filter`, `sample_token` |
| Diagnostics | `StepDiagnostics`, `GenerationResult` dataclasses |
| Generation loop | `generate` — main autoregressive loop |
| Batch guidance | `rank_contexts_by_snr`, `filter_contexts` |

Data flow: `model logits → distributional shift → SNR → sigmoid → guidance scale → guided logits → sampling`.

## License

MIT
