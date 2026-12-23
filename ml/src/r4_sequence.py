"""Fixed sequence encoding of the last messages of an event (round 4, WP3).

Nothing here is trained except the channel means and scales, which come from the training
histories alone. The kernels are drawn once from a seed. Every input is an ``EventHistory``,
so no message after the horizon can reach a sequence or its normalisation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from r4_protocol import EventHistory

SEQUENCE_CHANNELS = (
    "risk",
    "risk_clipped",
    "max_risk_estimate",
    "miss_distance",
    "relative_speed",
    "mahalanobis_distance",
    "t_sigma_r",
    "t_sigma_t",
    "t_sigma_n",
    "c_sigma_r",
    "c_sigma_t",
    "c_sigma_n",
    "t_obs_used",
    "c_obs_used",
)
# Heavy tailed and non-negative in the ESA data.
LOG_CHANNELS = frozenset(SEQUENCE_CHANNELS[3:]) - {"relative_speed"}
RISK_CLIP = -10.0


def signed_log(values):
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


def channel_values(history: EventHistory, name: str) -> np.ndarray:
    """One transformed channel per message. A column the history lacks is all missing."""
    if name == "risk_clipped":
        return np.maximum(history.risk, RISK_CLIP)
    if name not in history.columns:
        return np.full(history.n_messages, np.nan)
    values = history.column(name)
    return signed_log(values) if name in LOG_CHANNELS else np.array(values, dtype=float)


def sequence_tensor(histories: Sequence[EventHistory], length: int = 8):
    """(events x length x channels) values, right aligned, and the (events x length) mask.

    Channels are the message values, their change since the previous message, the days since
    the previous message and the days left before the horizon. The first message of an event
    has no previous one, so its changes and interval are missing.
    """
    width = 2 * len(SEQUENCE_CHANNELS) + 2
    values = np.full((len(histories), length, width), np.nan)
    mask = np.zeros((len(histories), length), dtype=bool)
    for row, history in enumerate(histories):
        series = np.column_stack([channel_values(history, name) for name in SEQUENCE_CHANNELS])
        lag = np.full_like(series, np.nan)
        lag[1:] = np.diff(series, axis=0)
        times = history.time_to_tca
        interval = np.r_[np.nan, -np.diff(times)]
        steps = np.column_stack([series, lag, interval, times - history.horizon_days])
        kept = min(length, history.n_messages)
        values[row, -kept:] = steps[-kept:]
        mask[row, -kept:] = True
    return values, mask


@dataclass(frozen=True)
class ChannelScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray, mask: np.ndarray) -> ChannelScaler:
        observed = values[mask]
        finite = np.isfinite(observed)
        count = np.maximum(finite.sum(axis=0), 1)
        filled = np.where(finite, observed, 0.0)
        mean = filled.sum(axis=0) / count
        variance = np.where(finite, (observed - mean) ** 2, 0.0).sum(axis=0) / count
        scale = np.sqrt(variance)
        return cls(mean, np.where(scale > 1e-12, scale, 1.0))

    def transform(self, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Standardised values. Padding and missing entries become 0, the training mean."""
        scaled = np.clip((values - self.mean) / self.scale, -8.0, 8.0)
        return np.where(mask[..., None] & np.isfinite(scaled), scaled, 0.0)


class RandomKernelEncoder:
    """Fixed causal convolutions: per kernel the maximum, share positive and latest output."""

    def __init__(
        self,
        n_channels: int,
        kernels: int = 100,
        seed: int = 2026,
        lengths=(2, 3),
        dilations=(1, 2),
        max_channels: int = 3,
    ):
        rng = np.random.default_rng(seed)
        self.kernels = []
        for _ in range(kernels):
            length = int(rng.choice(lengths))
            dilation = int(rng.choice(dilations))
            count = int(rng.integers(1, max_channels + 1))
            channels = np.sort(rng.choice(n_channels, size=count, replace=False))
            weights = rng.standard_normal((length, count))
            weights /= np.sqrt((weights**2).sum())
            bias = float(rng.uniform(-1.0, 1.0))
            self.kernels.append((channels, weights, dilation, bias))

    def transform(self, scaled: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """(events x 3 kernels + 1) features; the last one is the filled share of the window."""
        events, steps, _ = scaled.shape
        result = np.empty((events, 3 * len(self.kernels) + 1))
        observed = mask.sum(axis=1)
        for index, (channels, weights, dilation, bias) in enumerate(self.kernels):
            selected = scaled[:, :, channels]
            output = np.full((events, steps), bias)
            for lag, weight in enumerate(weights):
                shift = lag * dilation
                if shift < steps:
                    output[:, shift:] += selected[:, : steps - shift] @ weight
            valid = np.where(mask, output, -np.inf)
            result[:, 3 * index] = valid.max(axis=1)
            result[:, 3 * index + 1] = (mask & (output > 0)).sum(axis=1) / observed
            result[:, 3 * index + 2] = output[:, -1]
        result[:, -1] = observed / steps
        return result


class SequenceFeatures:
    """Training-fitted scaler and fixed encoder, as one feature step."""

    def __init__(self, settings: dict):
        self.length = settings["length"]
        self.encoder = RandomKernelEncoder(
            2 * len(SEQUENCE_CHANNELS) + 2,
            kernels=settings["kernels"],
            seed=settings["kernel_seed"],
            lengths=settings["kernel_lengths"],
            dilations=settings["dilations"],
            max_channels=settings["max_channels"],
        )
        self.scaler: ChannelScaler | None = None

    def fit(self, histories: Sequence[EventHistory]) -> SequenceFeatures:
        self.scaler = ChannelScaler.fit(*sequence_tensor(histories, self.length))
        return self

    def transform(self, histories: Sequence[EventHistory]) -> np.ndarray:
        if self.scaler is None:
            raise ValueError("fit the sequence scaler on training histories first")
        values, mask = sequence_tensor(histories, self.length)
        return self.encoder.transform(self.scaler.transform(values, mask), mask)
