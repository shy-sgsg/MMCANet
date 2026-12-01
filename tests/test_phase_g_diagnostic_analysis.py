import numpy as np
import pytest


def test_diagnostic_low_and_high_frequency_error_decomposition():
    from experiments.phase_g_sar_jdsr_20261201.diagnostic_analysis import frequency_error_metrics

    reference = np.full((32, 32), 0.5, dtype=np.float32)
    constant_error = reference + 0.1
    metrics = frequency_error_metrics(constant_error, reference)

    assert metrics["low_frequency_mae"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["high_frequency_mae"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["reference_high_frequency_mean_abs"] == pytest.approx(0.0, abs=1e-6)

    impulse_error = reference.copy()
    impulse_error[16, 16] += 0.5
    impulse_metrics = frequency_error_metrics(impulse_error, reference)
    assert impulse_metrics["high_frequency_mae"] > impulse_metrics["low_frequency_mae"]
    with pytest.raises(ValueError):
        frequency_error_metrics(reference, reference, sigma=1.0)


def test_diagnostic_analysis_entrypoint_imports():
    from experiments.phase_g_sar_jdsr_20261201 import analyze_diagnostic

    assert callable(analyze_diagnostic.analyze)
