"""Minimal delayed-feedback integration contract for an arbitrary online host."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from parc_st import PARCST


@dataclass
class StoredForecast:
    """Host output retained until its label matures."""

    raw_output: Tensor
    drift_signal: Tensor | float | None

    @classmethod
    def from_host(cls, raw_output: Tensor, drift_signal: Tensor | float | None) -> "StoredForecast":
        signal = drift_signal.detach() if isinstance(drift_signal, Tensor) else drift_signal
        return cls(raw_output=raw_output.detach(), drift_signal=signal)


def calibrated_forecast(
    calibrator: PARCST,
    raw_host_output: Tensor,
    drift_signal: Tensor | float | None,
) -> Tensor:
    """Return a calibrated forecast without modifying the host graph."""
    return calibrator(raw_host_output, drift_signal)


def update_from_matured_feedback(
    calibrator: PARCST,
    optimizer: torch.optim.Optimizer,
    stored: StoredForecast,
    truth: Tensor,
) -> float:
    """Update only PARC-ST after the stored forecast's label becomes available."""
    optimizer.zero_grad(set_to_none=True)
    corrected = calibrator(stored.raw_output, stored.drift_signal)
    loss = torch.mean((corrected - truth) ** 2)
    loss.backward()
    optimizer.step()
    return float(loss.detach())
