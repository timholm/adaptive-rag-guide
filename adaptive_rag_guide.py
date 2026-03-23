"""Adaptive RAG Guidance: training-free adaptive guidance for retrieval-augmented generation.

Dynamically calibrates trust in retrieved context based on the signal-to-noise
ratio (SNR) of the distributional shift between conditioned and unconditioned
language model outputs. Strengthens guidance when context provides reliable
corrective evidence; suppresses it when context is noisy or non-supportive.

Reference: https://arxiv.org/abs/2603.17677
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

Logits = NDArray[np.floating]  # shape (vocab_size,)


@runtime_checkable
class LanguageModel(Protocol):
    """Minimal interface a language model must satisfy."""

    @property
    def vocab_size(self) -> int: ...

    def logits_conditional(self, query: str, context: str, generated: list[int]) -> Logits:
        """Return next-token logits conditioned on *query + context*."""
        ...

    def logits_unconditional(self, query: str, generated: list[int]) -> Logits:
        """Return next-token logits conditioned on *query only*."""
        ...

    def decode(self, token_ids: list[int]) -> str:
        """Decode a list of token IDs to a string."""
        ...

    @property
    def eos_token_id(self) -> int: ...


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GuidanceConfig:
    """Hyperparameters for adaptive guidance."""

    gamma_min: float = 0.0
    """Minimum guidance scale (used when SNR is low / context is noisy)."""

    gamma_max: float = 3.0
    """Maximum guidance scale (used when SNR is high / context is reliable)."""

    alpha: float = 5.0
    """Sensitivity of the sigmoid mapping from SNR to guidance scale."""

    tau: float = 1.0
    """SNR threshold — midpoint of the sigmoid mapping."""

    max_new_tokens: int = 128
    """Maximum number of tokens to generate."""

    temperature: float = 1.0
    """Sampling temperature applied to guided logits."""

    top_k: int = 0
    """Top-k filtering (0 = disabled)."""

    def __post_init__(self) -> None:
        if self.gamma_min < 0:
            raise ValueError(f"gamma_min must be >= 0, got {self.gamma_min}")
        if self.gamma_max < self.gamma_min:
            raise ValueError(
                f"gamma_max ({self.gamma_max}) must be >= gamma_min ({self.gamma_min})"
            )
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------

def compute_distributional_shift(logits_cond: Logits, logits_uncond: Logits) -> Logits:
    """Compute per-vocabulary distributional shift between conditional and unconditional logits.

    delta[v] = logits_cond[v] - logits_uncond[v]  for each vocabulary token v.
    """
    return logits_cond - logits_uncond


def compute_snr(delta: Logits) -> float:
    """Compute the signal-to-noise ratio of a distributional shift vector.

    SNR = mean(delta)^2 / var(delta)

    A high SNR means the context is providing a strong, coherent signal
    (pointing clearly toward certain tokens). A low SNR means the context
    introduces diffuse noise across the vocabulary.
    """
    mu = float(np.mean(delta))
    var = float(np.var(delta))
    if var < 1e-12:
        # Near-zero variance means the shift is essentially uniform —
        # either no shift at all (mu ≈ 0 → SNR 0) or a perfectly uniform
        # boost (rare). Return a large SNR only if there is actual signal.
        return 0.0 if abs(mu) < 1e-12 else float("inf")
    return mu * mu / var


def adaptive_guidance_scale(snr: float, config: GuidanceConfig) -> float:
    """Map SNR to a guidance scale via a sigmoid curve.

    gamma = gamma_min + (gamma_max - gamma_min) * sigmoid(alpha * (SNR - tau))
    """
    x = config.alpha * (snr - config.tau)
    # Clamp to avoid overflow in exp
    x = max(-30.0, min(30.0, x))
    sig = 1.0 / (1.0 + math.exp(-x))
    return config.gamma_min + (config.gamma_max - config.gamma_min) * sig


def apply_guidance(
    logits_uncond: Logits,
    delta: Logits,
    gamma: float,
) -> Logits:
    """Produce guided logits.

    logits_guided = logits_uncond + gamma * delta
    """
    return logits_uncond + gamma * delta


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------

def top_k_filter(logits: Logits, k: int) -> Logits:
    """Zero out all logits except the top-k highest values (in-place safe)."""
    if k <= 0 or k >= len(logits):
        return logits
    threshold = np.partition(logits, -k)[-k]
    filtered = np.where(logits >= threshold, logits, -np.inf)
    return filtered


def sample_token(logits: Logits, temperature: float, top_k: int, rng: np.random.Generator) -> int:
    """Sample a single token ID from logits with temperature and optional top-k."""
    scaled = logits / temperature
    if top_k > 0:
        scaled = top_k_filter(scaled, top_k)
    # Numerically stable softmax
    shifted = scaled - np.max(scaled)
    probs = np.exp(shifted)
    total = probs.sum()
    if total < 1e-30:
        # Degenerate — pick the argmax of the original logits
        return int(np.argmax(logits))
    probs /= total
    return int(rng.choice(len(probs), p=probs))


# ---------------------------------------------------------------------------
# Step result (for diagnostics / interpretability)
# ---------------------------------------------------------------------------

@dataclass
class StepDiagnostics:
    """Per-token diagnostics from one generation step."""

    token_id: int
    snr: float
    gamma: float


@dataclass
class GenerationResult:
    """Output of the adaptive guided generation process."""

    text: str
    token_ids: list[int]
    steps: list[StepDiagnostics] = field(default_factory=list)

    @property
    def mean_snr(self) -> float:
        if not self.steps:
            return 0.0
        return sum(s.snr for s in self.steps) / len(self.steps)

    @property
    def mean_gamma(self) -> float:
        if not self.steps:
            return 0.0
        return sum(s.gamma for s in self.steps) / len(self.steps)


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------

def generate(
    model: LanguageModel,
    query: str,
    contexts: list[str],
    config: GuidanceConfig | None = None,
    seed: int | None = None,
) -> GenerationResult:
    """Run adaptive-guided autoregressive generation.

    At each step:
      1. Get conditional logits (query + joined context) and unconditional logits (query only).
      2. Compute distributional shift delta.
      3. Compute SNR of delta.
      4. Map SNR → adaptive guidance scale gamma via sigmoid.
      5. Produce guided logits and sample next token.

    Args:
        model: A language model satisfying the LanguageModel protocol.
        query: The user query / prompt.
        contexts: Retrieved passages to condition on.
        config: Guidance hyperparameters (uses defaults if None).
        seed: Random seed for reproducibility.

    Returns:
        GenerationResult with generated text, token IDs, and per-step diagnostics.
    """
    if config is None:
        config = GuidanceConfig()

    rng = np.random.default_rng(seed)
    joined_context = "\n\n".join(contexts) if contexts else ""

    generated_ids: list[int] = []
    steps: list[StepDiagnostics] = []

    for _ in range(config.max_new_tokens):
        logits_cond = model.logits_conditional(query, joined_context, generated_ids)
        logits_uncond = model.logits_unconditional(query, generated_ids)

        delta = compute_distributional_shift(logits_cond, logits_uncond)
        snr = compute_snr(delta)
        gamma = adaptive_guidance_scale(snr, config)
        guided = apply_guidance(logits_uncond, delta, gamma)

        token_id = sample_token(guided, config.temperature, config.top_k, rng)
        generated_ids.append(token_id)
        steps.append(StepDiagnostics(token_id=token_id, snr=snr, gamma=gamma))

        if token_id == model.eos_token_id:
            break

    text = model.decode(generated_ids)
    return GenerationResult(text=text, token_ids=generated_ids, steps=steps)


# ---------------------------------------------------------------------------
# Batch guidance (context-level SNR analysis)
# ---------------------------------------------------------------------------

def rank_contexts_by_snr(
    model: LanguageModel,
    query: str,
    contexts: list[str],
) -> list[tuple[str, float]]:
    """Rank retrieved contexts by their individual SNR contribution.

    Useful for pre-filtering noisy contexts before generation. Each context
    is evaluated independently by computing the logit shift it induces and
    measuring the resulting SNR.

    Returns:
        List of (context, snr) tuples sorted by SNR descending.
    """
    logits_uncond = model.logits_unconditional(query, [])
    scored: list[tuple[str, float]] = []
    for ctx in contexts:
        logits_cond = model.logits_conditional(query, ctx, [])
        delta = compute_distributional_shift(logits_cond, logits_uncond)
        snr = compute_snr(delta)
        scored.append((ctx, snr))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def filter_contexts(
    model: LanguageModel,
    query: str,
    contexts: list[str],
    snr_threshold: float = 0.5,
) -> list[str]:
    """Keep only contexts whose SNR exceeds a threshold.

    Useful as a pre-processing step to remove noisy or non-supportive
    documents before running full adaptive generation.
    """
    ranked = rank_contexts_by_snr(model, query, contexts)
    return [ctx for ctx, snr in ranked if snr >= snr_threshold]
