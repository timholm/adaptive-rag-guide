# adaptive-rag-guide

## Build & Test

- Test: `make test` (runs `python3 -m pytest`)
- Lint: `make lint` (runs `python3 -m ruff check .`)
- No build step — single Python module

## Architecture

Single-module library in `adaptive_rag_guide.py`. No packages or submodules.

Sections in order:
1. **Types** — `Logits` NDArray alias, `LanguageModel` runtime-checkable Protocol
2. **Config** — `GuidanceConfig` frozen dataclass with validation in `__post_init__`
3. **Core computations** — pure functions: `compute_distributional_shift`, `compute_snr`, `adaptive_guidance_scale`, `apply_guidance`
4. **Sampling utilities** — `top_k_filter`, `sample_token`
5. **Diagnostics** — `StepDiagnostics` and `GenerationResult` dataclasses
6. **Generation loop** — `generate()` main entry point
7. **Batch guidance** — `rank_contexts_by_snr`, `filter_contexts`

Data flow: model logits → distributional shift (delta) → SNR → sigmoid mapping → guidance scale (gamma) → guided logits → token sampling.

## Patterns

- **Protocol-based interface**: `LanguageModel` is a `@runtime_checkable` Protocol — no base class inheritance needed
- **Frozen dataclass config**: `GuidanceConfig` is immutable, validates constraints in `__post_init__`
- **Pure functions for core math**: distributional shift, SNR, guidance scale are all stateless pure functions operating on numpy arrays
- **Logits type**: `NDArray[np.floating]` with shape `(vocab_size,)`
- **Testing**: pytest with class-based test organization, `MockLM` and `ContextAwareMockLM` stubs that implement the Protocol
- **No external dependencies** beyond numpy

## Common Tasks

- **Add a new core computation**: Add a function in the "Core computations" section of `adaptive_rag_guide.py`, add tests in `test_adaptive_rag_guide.py` following the existing class-per-function pattern
- **Add a new config parameter**: Add field to `GuidanceConfig` with default value, add validation in `__post_init__`, add test in `TestGuidanceConfig`
- **Add a new generation strategy**: Follow the pattern of `generate()` — use the `LanguageModel` protocol, compose core computation functions
- **Fix a bug**: Check test coverage in `test_adaptive_rag_guide.py`, reproduce with a test, then fix
- **Run tests**: `make test`
