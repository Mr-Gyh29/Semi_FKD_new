import numpy as np

from src.wireless.channel import NormalizedRayleighChannel
from src.wireless.computation import generate_computation_profile
from src.wireless.payload import compute_logit_payload_bits


def test_channel_seed_reproduces_average_and_round_gain():
    first = NormalizedRayleighChannel(20, [0.1, 1.0], 2026)
    second = NormalizedRayleighChannel(20, [0.1, 1.0], 2026)
    np.testing.assert_allclose(
        first.average_channel_gain, second.average_channel_gain
    )
    np.testing.assert_allclose(
        first.sample_round(3).channel_gain,
        second.sample_round(3).channel_gain,
    )
    assert not np.array_equal(
        first.sample_round(3).channel_gain,
        first.sample_round(4).channel_gain,
    )


def test_exponential_channel_power_has_configured_mean():
    channel = NormalizedRayleighChannel(20000, [0.5, 0.5], 7)
    realized = channel.sample_round(0).channel_gain
    assert np.all(realized > 0)
    assert abs(realized.mean() - 0.5) < 0.02


def test_statistical_csi_does_not_expose_instantaneous_gain():
    csi = NormalizedRayleighChannel(3, [0.1, 1.0], 1).statistical_csi()
    assert hasattr(csi, "average_channel_gain")
    assert not hasattr(csi, "channel_gain")


def test_computation_profile_is_reproducible_and_architecture_aware():
    config = {
        "cpu_frequency_hz_range": [0.5e9, 2.0e9],
        "compute_factor_range": [0.8, 1.2],
        "cycles_per_sample_by_arch": {
            "small_cnn": 1.0e4,
            "tiny_cnn": 2.0e4,
        },
    }
    architectures = ["small_cnn", "tiny_cnn"]
    first = generate_computation_profile(architectures, config, 2026)
    second = generate_computation_profile(architectures, config, 2026)
    np.testing.assert_allclose(first.cpu_frequency_hz, second.cpu_frequency_hz)
    np.testing.assert_allclose(first.cycles_per_sample, second.cycles_per_sample)
    np.testing.assert_allclose(
        first.cycles_per_sample / first.compute_factor,
        np.asarray([1.0e4, 2.0e4]),
    )


def test_sparse_logit_payload_uses_local_class_count():
    present = np.asarray(
        [[True, True, False], [False, True, False]], dtype=bool
    )
    payload = compute_logit_payload_bits(
        present,
        num_classes=3,
        quantization_bits=32,
        protocol_overhead_bits=16,
    )
    np.testing.assert_array_equal(payload, np.asarray([208.0, 112.0]))
