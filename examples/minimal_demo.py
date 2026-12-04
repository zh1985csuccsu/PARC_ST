"""Small synthetic demonstration of identity initialization and isolated updates."""

from __future__ import annotations

import torch

from integrations.host_api import StoredForecast, calibrated_forecast, update_from_matured_feedback
from parc_st import PARCST


def main() -> None:
    torch.manual_seed(2025)
    batch, horizon, channels = 16, 24, 7
    host_output = torch.randn(batch, horizon, channels, requires_grad=True)
    time = torch.linspace(0, 2 * torch.pi, horizon).view(1, horizon, 1)
    structured_residual = 0.25 * torch.sin(time) + 0.10
    truth = host_output.detach() - structured_residual

    calibrator = PARCST(channels, horizon)
    optimizer = torch.optim.Adam(calibrator.parameters(), lr=1e-2)
    initial = calibrated_forecast(calibrator, host_output, drift_signal=0.2)
    initial_loss = torch.mean((initial - truth) ** 2).item()

    stored = StoredForecast.from_host(host_output, drift_signal=0.2)
    for _ in range(80):
        final_loss = update_from_matured_feedback(calibrator, optimizer, stored, truth)

    assert host_output.grad is None, "calibration gradient entered the host graph"
    print(f"identity-initialized loss: {initial_loss:.6f}")
    print(f"loss after isolated calibration updates: {final_loss:.6f}")
    print(f"host gradient from calibration: {host_output.grad}")
    print(f"trainable PARC-ST parameters: {calibrator.trainable_parameters}")


if __name__ == "__main__":
    main()
