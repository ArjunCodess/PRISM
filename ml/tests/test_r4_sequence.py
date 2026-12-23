import numpy as np
import pytest
import r4_data
import r4_protocol as P
from r4_sequence import (
    SEQUENCE_CHANNELS,
    ChannelScaler,
    RandomKernelEncoder,
    SequenceFeatures,
    sequence_tensor,
)

SETTINGS = {
    "length": 8,
    "kernels": 20,
    "kernel_seed": 3,
    "kernel_lengths": [2, 3],
    "dilations": [1, 2],
    "max_channels": 3,
}
WIDTH = 2 * len(SEQUENCE_CHANNELS) + 2


def history(times, risks=None, event_id=1, **extra):
    risks = np.linspace(-9, -7, len(times)) if risks is None else risks
    columns = ["time_to_tca", "risk", *extra]
    values = np.column_stack([times, risks, *extra.values()])
    return P.EventHistory(
        event_id, "development", 2.0, tuple(columns), values, ("DEBRIS",) * len(times)
    )


def test_tensor_is_right_aligned_with_masks_intervals_and_shared_lags():
    values, mask = sequence_tensor([history([5.0, 4.0, 2.5], [-9.0, -8.0, -6.5])], length=5)
    assert values.shape == (1, 5, WIDTH)
    assert mask.tolist() == [[False, False, True, True, True]]
    risk, lag = 0, len(SEQUENCE_CHANNELS)
    assert values[0, 2:, risk].tolist() == [-9.0, -8.0, -6.5]
    assert np.isnan(values[0, 2, lag])
    assert values[0, 3:, lag].tolist() == [1.0, 1.5]
    assert values[0, 3:, -2].tolist() == [1.0, 1.5]  # days since the previous message
    assert values[0, 2:, -1].tolist() == [3.0, 2.0, 0.5]  # days left before the horizon


def test_long_histories_keep_the_last_messages_and_their_true_lag():
    times = np.linspace(7.0, 2.0, 12)
    values, mask = sequence_tensor([history(times, np.arange(12.0) - 12)], length=8)
    assert mask.all()
    assert values[0, :, 0].tolist() == (np.arange(4.0, 12.0) - 12).tolist()
    assert values[0, 0, len(SEQUENCE_CHANNELS)] == 1.0  # from the message before the window


def test_one_message_missing_columns_and_irregular_gaps_give_finite_features():
    histories = [
        history([6.9], [-30.0]),
        history([6.9, 6.899999, 2.0], [-30.0, -6.0, -30.0], miss_distance=[np.nan, 5.0, np.nan]),
    ]
    step = SequenceFeatures(SETTINGS).fit(histories)
    features = step.transform(histories)
    assert features.shape == (2, 3 * SETTINGS["kernels"] + 1)
    assert np.isfinite(features).all()
    assert features[:, -1].tolist() == [1 / 8, 3 / 8]


def test_padding_and_batch_do_not_change_an_event():
    population = r4_data.synthetic_population(60, seed=2)
    step = SequenceFeatures(SETTINGS).fit(population.histories)
    together = step.transform(population.histories)
    alone = step.transform(population.histories[7:8])
    assert np.array_equal(together[7:8], alone)


def test_scaler_reads_only_observed_training_entries():
    values = np.array([[[99.0], [1.0]], [[2.0], [3.0]]])
    mask = np.array([[False, True], [True, True]])
    scaler = ChannelScaler.fit(values, mask)
    assert scaler.mean.tolist() == [2.0]
    assert scaler.transform(values, mask)[0, 0, 0] == 0.0


def test_normalisation_and_features_ignore_everything_after_the_horizon():
    frame = r4_data.synthetic_cdm_frame(80, seed=6)
    changed = frame.copy()
    later = changed["time_to_tca"] < 2.0
    for name in changed.columns.drop(["event_id", "time_to_tca", "c_object_type"]):
        changed.loc[later, name] = -1.5
    a, b = (r4_data.population_from_frame(f).histories for f in (frame, changed))
    first, second = SequenceFeatures(SETTINGS).fit(a), SequenceFeatures(SETTINGS).fit(b)
    assert np.array_equal(first.scaler.mean, second.scaler.mean)
    assert np.array_equal(first.scaler.scale, second.scaler.scale)
    assert np.array_equal(first.transform(a), second.transform(b))


def test_kernels_are_fixed_by_the_seed_and_causal():
    first, second = (RandomKernelEncoder(4, kernels=10, seed=5) for _ in range(2))
    rng = np.random.default_rng(0)
    scaled, mask = rng.standard_normal((3, 8, 4)), np.ones((3, 8), dtype=bool)
    assert np.array_equal(first.transform(scaled, mask), second.transform(scaled, mask))
    # The latest output depends on the last few messages only.
    early = scaled.copy()
    early[:, 0] += 100.0
    assert np.array_equal(
        first.transform(early, mask)[:, 2:-1:3], first.transform(scaled, mask)[:, 2:-1:3]
    )


def test_transform_needs_a_fit():
    with pytest.raises(ValueError):
        SequenceFeatures(SETTINGS).transform([history([3.0])])
