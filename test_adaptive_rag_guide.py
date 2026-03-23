"""Tests for adaptive_rag_guide."""

from __future__ import annotations

import math

import numpy as np
import pytest

from adaptive_rag_guide import (
    GenerationResult,
    GuidanceConfig,
    LanguageModel,
    StepDiagnostics,
    adaptive_guidance_scale,
    apply_guidance,
    compute_distributional_shift,
    compute_snr,
    filter_contexts,
    generate,
    rank_contexts_by_snr,
    sample_token,
    top_k_filter,
)


# ---------------------------------------------------------------------------
# Mock language model
# ---------------------------------------------------------------------------

class MockLM:
    """A deterministic mock language model for testing.

    The model's behavior is controlled by a logit map that specifies what
    logits to return for conditional vs unconditional calls depending on
    the context content.
    """

    def __init__(
        self,
        vocab_size: int = 10,
        eos_id: int = 0,
        cond_logits: np.ndarray | None = None,
        uncond_logits: np.ndarray | None = None,
        max_steps: int = 5,
    ):
        self._vocab_size = vocab_size
        self._eos_id = eos_id
        self._cond_logits = (
            cond_logits if cond_logits is not None else np.zeros(vocab_size)
        )
        self._uncond_logits = (
            uncond_logits if uncond_logits is not None else np.zeros(vocab_size)
        )
        self._max_steps = max_steps
        self._call_count = 0

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def eos_token_id(self) -> int:
        return self._eos_id

    def logits_conditional(self, query: str, context: str, generated: list[int]) -> np.ndarray:
        if len(generated) >= self._max_steps - 1:
            # Force EOS on last step
            logits = np.full(self._vocab_size, -10.0)
            logits[self._eos_id] = 10.0
            return logits
        return self._cond_logits.copy()

    def logits_unconditional(self, query: str, generated: list[int]) -> np.ndarray:
        if len(generated) >= self._max_steps - 1:
            logits = np.full(self._vocab_size, -10.0)
            logits[self._eos_id] = 10.0
            return logits
        return self._uncond_logits.copy()

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(str(t) for t in token_ids)


# A mock whose conditional logits depend on context content
class ContextAwareMockLM(MockLM):
    """Returns different conditional logits depending on context keywords."""

    def __init__(self, vocab_size: int = 10, eos_id: int = 0, max_steps: int = 3):
        super().__init__(vocab_size=vocab_size, eos_id=eos_id, max_steps=max_steps)
        self._uncond_logits = np.zeros(vocab_size)

    def logits_conditional(self, query: str, context: str, generated: list[int]) -> np.ndarray:
        if len(generated) >= self._max_steps - 1:
            logits = np.full(self._vocab_size, -10.0)
            logits[self._eos_id] = 10.0
            return logits

        logits = np.zeros(self._vocab_size)
        if "reliable" in context.lower():
            # Strong, focused signal: boost token 3 significantly
            logits[3] = 5.0
        elif "noisy" in context.lower():
            # Diffuse noise: small random-ish values everywhere
            logits = np.array([0.1 * (i % 3 - 1) for i in range(self._vocab_size)])
        return logits


# ---------------------------------------------------------------------------
# Tests: compute_distributional_shift
# ---------------------------------------------------------------------------

class TestDistributionalShift:
    def test_zero_shift(self):
        logits = np.array([1.0, 2.0, 3.0])
        delta = compute_distributional_shift(logits, logits)
        np.testing.assert_array_almost_equal(delta, [0.0, 0.0, 0.0])

    def test_positive_shift(self):
        cond = np.array([2.0, 4.0, 6.0])
        uncond = np.array([1.0, 2.0, 3.0])
        delta = compute_distributional_shift(cond, uncond)
        np.testing.assert_array_almost_equal(delta, [1.0, 2.0, 3.0])

    def test_negative_shift(self):
        cond = np.array([0.0, 0.0])
        uncond = np.array([1.0, 2.0])
        delta = compute_distributional_shift(cond, uncond)
        np.testing.assert_array_almost_equal(delta, [-1.0, -2.0])


# ---------------------------------------------------------------------------
# Tests: compute_snr
# ---------------------------------------------------------------------------

class TestComputeSNR:
    def test_zero_delta_gives_zero_snr(self):
        delta = np.zeros(100)
        assert compute_snr(delta) == 0.0

    def test_uniform_shift_gives_inf(self):
        # All values identical and nonzero → var=0, mu≠0 → inf
        delta = np.full(100, 2.5)
        assert compute_snr(delta) == float("inf")

    def test_high_snr_for_coherent_signal(self):
        # Strong mean, low variance
        delta = np.full(100, 5.0)
        delta[0] = 4.9  # tiny perturbation
        snr = compute_snr(delta)
        assert snr > 100  # very high

    def test_low_snr_for_noisy_signal(self):
        # Zero mean, high variance
        delta = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        snr = compute_snr(delta)
        assert snr == 0.0  # mean is 0

    def test_moderate_snr(self):
        # Mean=1, values spread around 1
        delta = np.array([0.0, 1.0, 2.0])
        snr = compute_snr(delta)
        # mean=1, var=2/3, SNR=1/(2/3)=1.5
        assert pytest.approx(snr, rel=1e-6) == 1.5


# ---------------------------------------------------------------------------
# Tests: adaptive_guidance_scale
# ---------------------------------------------------------------------------

class TestAdaptiveGuidanceScale:
    def test_low_snr_gives_near_gamma_min(self):
        config = GuidanceConfig(gamma_min=0.0, gamma_max=3.0, alpha=5.0, tau=1.0)
        gamma = adaptive_guidance_scale(0.0, config)
        # sigmoid(5*(0-1)) = sigmoid(-5) ≈ 0.0067
        assert gamma < 0.1

    def test_high_snr_gives_near_gamma_max(self):
        config = GuidanceConfig(gamma_min=0.0, gamma_max=3.0, alpha=5.0, tau=1.0)
        gamma = adaptive_guidance_scale(5.0, config)
        assert gamma > 2.9

    def test_at_threshold_gives_midpoint(self):
        config = GuidanceConfig(gamma_min=0.0, gamma_max=2.0, alpha=5.0, tau=1.0)
        gamma = adaptive_guidance_scale(1.0, config)
        # sigmoid(0) = 0.5 → gamma = 0 + 2*0.5 = 1.0
        assert pytest.approx(gamma, rel=1e-6) == 1.0

    def test_custom_gamma_range(self):
        config = GuidanceConfig(gamma_min=1.0, gamma_max=5.0, alpha=10.0, tau=2.0)
        # SNR far above tau → near gamma_max
        gamma = adaptive_guidance_scale(10.0, config)
        assert gamma > 4.9
        # SNR far below tau → near gamma_min
        gamma = adaptive_guidance_scale(0.0, config)
        assert gamma < 1.1

    def test_monotonically_increasing(self):
        config = GuidanceConfig()
        snr_values = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
        gammas = [adaptive_guidance_scale(s, config) for s in snr_values]
        for i in range(1, len(gammas)):
            assert gammas[i] >= gammas[i - 1]

    def test_handles_extreme_snr_without_overflow(self):
        config = GuidanceConfig()
        gamma = adaptive_guidance_scale(1e10, config)
        assert gamma == pytest.approx(config.gamma_max, abs=1e-6)
        gamma = adaptive_guidance_scale(-1e10, config)
        assert gamma == pytest.approx(config.gamma_min, abs=1e-6)


# ---------------------------------------------------------------------------
# Tests: apply_guidance
# ---------------------------------------------------------------------------

class TestApplyGuidance:
    def test_gamma_zero_returns_unconditional(self):
        uncond = np.array([1.0, 2.0, 3.0])
        delta = np.array([10.0, 20.0, 30.0])
        guided = apply_guidance(uncond, delta, 0.0)
        np.testing.assert_array_almost_equal(guided, uncond)

    def test_gamma_one_returns_conditional(self):
        uncond = np.array([1.0, 2.0, 3.0])
        delta = np.array([0.5, 0.5, 0.5])
        guided = apply_guidance(uncond, delta, 1.0)
        np.testing.assert_array_almost_equal(guided, [1.5, 2.5, 3.5])

    def test_gamma_amplifies(self):
        uncond = np.array([0.0, 0.0])
        delta = np.array([1.0, -1.0])
        guided = apply_guidance(uncond, delta, 3.0)
        np.testing.assert_array_almost_equal(guided, [3.0, -3.0])


# ---------------------------------------------------------------------------
# Tests: sampling utilities
# ---------------------------------------------------------------------------

class TestTopKFilter:
    def test_k_zero_returns_original(self):
        logits = np.array([1.0, 2.0, 3.0])
        result = top_k_filter(logits, 0)
        np.testing.assert_array_equal(result, logits)

    def test_k_larger_than_vocab_returns_original(self):
        logits = np.array([1.0, 2.0, 3.0])
        result = top_k_filter(logits, 10)
        np.testing.assert_array_equal(result, logits)

    def test_k_1_keeps_only_max(self):
        logits = np.array([1.0, 5.0, 3.0, 2.0])
        result = top_k_filter(logits, 1)
        assert result[1] == 5.0
        assert result[0] == -np.inf
        assert result[2] == -np.inf

    def test_k_2_keeps_top_two(self):
        logits = np.array([1.0, 5.0, 3.0, 2.0])
        result = top_k_filter(logits, 2)
        assert result[1] == 5.0
        assert result[2] == 3.0
        assert result[0] == -np.inf
        assert result[3] == -np.inf


class TestSampleToken:
    def test_deterministic_with_low_temperature(self):
        logits = np.array([0.0, 0.0, 100.0, 0.0])
        rng = np.random.default_rng(42)
        token = sample_token(logits, temperature=0.01, top_k=0, rng=rng)
        assert token == 2  # overwhelmingly likely

    def test_top_k_restricts_sampling(self):
        logits = np.array([1.0, 1.0, 10.0, 1.0, 1.0])
        rng = np.random.default_rng(42)
        tokens = {sample_token(logits, 0.01, top_k=1, rng=rng) for _ in range(20)}
        assert tokens == {2}

    def test_uniform_logits_sample_all(self):
        logits = np.zeros(5)
        rng = np.random.default_rng(42)
        tokens = {sample_token(logits, 1.0, 0, rng) for _ in range(200)}
        assert len(tokens) > 1  # not all the same


# ---------------------------------------------------------------------------
# Tests: GuidanceConfig validation
# ---------------------------------------------------------------------------

class TestGuidanceConfig:
    def test_defaults(self):
        config = GuidanceConfig()
        assert config.gamma_min == 0.0
        assert config.gamma_max == 3.0
        assert config.alpha == 5.0
        assert config.tau == 1.0

    def test_negative_gamma_min_raises(self):
        with pytest.raises(ValueError, match="gamma_min"):
            GuidanceConfig(gamma_min=-1.0)

    def test_gamma_max_lt_gamma_min_raises(self):
        with pytest.raises(ValueError, match="gamma_max"):
            GuidanceConfig(gamma_min=5.0, gamma_max=2.0)

    def test_zero_alpha_raises(self):
        with pytest.raises(ValueError, match="alpha"):
            GuidanceConfig(alpha=0.0)

    def test_zero_temperature_raises(self):
        with pytest.raises(ValueError, match="temperature"):
            GuidanceConfig(temperature=0.0)

    def test_zero_max_tokens_raises(self):
        with pytest.raises(ValueError, match="max_new_tokens"):
            GuidanceConfig(max_new_tokens=0)


# ---------------------------------------------------------------------------
# Tests: StepDiagnostics and GenerationResult
# ---------------------------------------------------------------------------

class TestGenerationResult:
    def test_mean_snr_empty(self):
        result = GenerationResult(text="", token_ids=[])
        assert result.mean_snr == 0.0
        assert result.mean_gamma == 0.0

    def test_mean_snr(self):
        steps = [
            StepDiagnostics(token_id=1, snr=2.0, gamma=1.0),
            StepDiagnostics(token_id=2, snr=4.0, gamma=3.0),
        ]
        result = GenerationResult(text="1 2", token_ids=[1, 2], steps=steps)
        assert result.mean_snr == pytest.approx(3.0)
        assert result.mean_gamma == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# Tests: generate (end-to-end)
# ---------------------------------------------------------------------------

class TestGenerate:
    def test_basic_generation(self):
        model = MockLM(vocab_size=10, eos_id=0, max_steps=3)
        result = generate(model, "test query", ["some context"], seed=42)
        assert isinstance(result, GenerationResult)
        assert len(result.token_ids) > 0
        assert result.text  # non-empty

    def test_respects_max_new_tokens(self):
        # Model never produces EOS naturally — relies on max_new_tokens
        model = MockLM(vocab_size=10, eos_id=9, max_steps=100)
        # Override to always return the same logits (token 1 is always highest)
        model._cond_logits = np.array([0, 10, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        model._uncond_logits = np.array([0, 5, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        config = GuidanceConfig(max_new_tokens=5, temperature=0.01)
        result = generate(model, "q", ["c"], config=config, seed=42)
        assert len(result.token_ids) == 5

    def test_stops_at_eos(self):
        # EOS is token 0, model forces EOS on step 2
        model = MockLM(vocab_size=10, eos_id=0, max_steps=2)
        config = GuidanceConfig(max_new_tokens=100)
        result = generate(model, "q", ["c"], config=config, seed=42)
        assert result.token_ids[-1] == 0  # ended with EOS
        assert len(result.token_ids) <= 2

    def test_empty_contexts(self):
        model = MockLM(vocab_size=10, eos_id=0, max_steps=3)
        result = generate(model, "test", [], seed=42)
        assert isinstance(result, GenerationResult)

    def test_diagnostics_populated(self):
        model = MockLM(vocab_size=10, eos_id=0, max_steps=3)
        result = generate(model, "q", ["ctx"], seed=42)
        assert len(result.steps) == len(result.token_ids)
        for step in result.steps:
            assert isinstance(step.snr, float)
            assert isinstance(step.gamma, float)

    def test_high_snr_context_gets_high_gamma(self):
        """Reliable context should produce higher guidance scales."""
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        result = generate(model, "q", ["reliable data"], seed=42)
        # At least the first step should have high SNR / gamma
        assert result.steps[0].snr > 0
        assert result.steps[0].gamma > 0

    def test_noisy_context_gets_low_gamma(self):
        """Noisy context should produce lower guidance scales."""
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        config = GuidanceConfig(tau=5.0)  # high threshold
        result = generate(model, "q", ["noisy stuff"], config=config, seed=42)
        # With noisy context and high tau, gamma should be near gamma_min
        assert result.steps[0].gamma < 0.5

    def test_deterministic_with_seed(self):
        model = MockLM(vocab_size=10, eos_id=0, max_steps=4)
        model._cond_logits = np.array([0, 1, 2, 1, 0, 0, 0, 0, 0, 0], dtype=float)
        model._uncond_logits = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        r1 = generate(model, "q", ["c"], seed=123)
        r2 = generate(model, "q", ["c"], seed=123)
        assert r1.token_ids == r2.token_ids

    def test_default_config_used_when_none(self):
        model = MockLM(vocab_size=10, eos_id=0, max_steps=2)
        result = generate(model, "q", ["c"])
        assert isinstance(result, GenerationResult)


# ---------------------------------------------------------------------------
# Tests: rank_contexts_by_snr
# ---------------------------------------------------------------------------

class TestRankContexts:
    def test_ranking_order(self):
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        contexts = ["noisy garbage", "reliable data"]
        ranked = rank_contexts_by_snr(model, "question", contexts)
        # "reliable" should rank higher than "noisy"
        assert ranked[0][0] == "reliable data"
        assert ranked[0][1] >= ranked[1][1]

    def test_empty_contexts(self):
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        ranked = rank_contexts_by_snr(model, "q", [])
        assert ranked == []

    def test_single_context(self):
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        ranked = rank_contexts_by_snr(model, "q", ["reliable info"])
        assert len(ranked) == 1


# ---------------------------------------------------------------------------
# Tests: filter_contexts
# ---------------------------------------------------------------------------

class TestFilterContexts:
    def test_filters_noisy_contexts(self):
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        contexts = ["noisy junk", "reliable answer"]
        # Use a threshold that filters out the noisy one
        # "noisy" context has near-zero SNR, "reliable" has positive SNR
        reliable_snr = rank_contexts_by_snr(model, "q", ["reliable answer"])[0][1]
        noisy_snr = rank_contexts_by_snr(model, "q", ["noisy junk"])[0][1]
        # Pick threshold between the two
        threshold = (reliable_snr + noisy_snr) / 2
        filtered = filter_contexts(model, "q", contexts, snr_threshold=threshold)
        assert "reliable answer" in filtered

    def test_zero_threshold_keeps_all(self):
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        contexts = ["noisy junk", "reliable answer", "other"]
        filtered = filter_contexts(model, "q", contexts, snr_threshold=-1.0)
        assert len(filtered) == 3

    def test_very_high_threshold_removes_all_noisy(self):
        model = ContextAwareMockLM(vocab_size=10, max_steps=3)
        contexts = ["noisy junk"]
        # Noisy context has very low SNR
        filtered = filter_contexts(model, "q", contexts, snr_threshold=100.0)
        assert filtered == []


# ---------------------------------------------------------------------------
# Tests: protocol conformance
# ---------------------------------------------------------------------------

class TestProtocol:
    def test_mock_satisfies_protocol(self):
        model = MockLM()
        assert isinstance(model, LanguageModel)

    def test_context_aware_mock_satisfies_protocol(self):
        model = ContextAwareMockLM()
        assert isinstance(model, LanguageModel)
