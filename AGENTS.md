# adaptive-rag-guide

## Overview

A training-free adaptive guidance framework for retrieval-augmented generation (RAG). It dynamically calibrates how much to trust retrieved context by computing the signal-to-noise ratio (SNR) of the distributional shift between context-conditioned and unconditioned language model logits, then mapping that SNR to a guidance scale via a sigmoid function. When context is reliable, guidance is amplified; when noisy, the model falls back to its prior knowledge.

## Quick Start

```bash
pip install numpy
make test
```

## Key Files

- `adaptive_rag_guide.py` — Entire library: `LanguageModel` protocol, `GuidanceConfig` dataclass, core math functions (`compute_distributional_shift`, `compute_snr`, `adaptive_guidance_scale`, `apply_guidance`), sampling utilities (`top_k_filter`, `sample_token`), diagnostics (`StepDiagnostics`, `GenerationResult`), main `generate()` loop, and context ranking/filtering (`rank_contexts_by_snr`, `filter_contexts`)
- `test_adaptive_rag_guide.py` — Full test suite with `MockLM` and `ContextAwareMockLM` stubs, organized into test classes per function/feature
- `pyproject.toml` — Project metadata, requires Python >=3.11
- `Makefile` — `make test` (pytest), `make lint` (ruff)
- `SPEC.md` — Original requirements and design rationale

## How to Extend

- **New computation functions**: Add to the "Core computations" section in `adaptive_rag_guide.py`. These should be pure functions taking numpy arrays and returning numpy arrays or floats.
- **New config parameters**: Add a field with a default to the `GuidanceConfig` frozen dataclass, add validation in `__post_init__`.
- **New generation strategies**: Follow the `generate()` pattern — accept a `LanguageModel`, compose the core computation functions, return a `GenerationResult`.
- **New context processing**: Follow `rank_contexts_by_snr` / `filter_contexts` pattern in the "Batch guidance" section.
- **Interface**: Any model class implementing `vocab_size`, `eos_token_id`, `logits_conditional()`, `logits_unconditional()`, and `decode()` satisfies the `LanguageModel` protocol automatically (structural typing).

## Testing

- **Run tests**: `make test` (or `python3 -m pytest`)
- **Test organization**: One test class per function/feature (e.g., `TestComputeSNR`, `TestGenerate`, `TestFilterContexts`)
- **Mock models**: `MockLM` provides deterministic logits with configurable vocab size and EOS behavior; `ContextAwareMockLM` returns different logits based on context keywords ("reliable" vs "noisy")
- **Adding tests**: Create a new test class in `test_adaptive_rag_guide.py`, import the function under test, write methods prefixed with `test_`
- **Determinism**: Use the `seed` parameter in `generate()` for reproducible tests
