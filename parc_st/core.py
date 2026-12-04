"""Official PARC-ST reference module.

This file contains only the authors' post-adaptation calibrator. Forecasting
backbones and online-host implementations are intentionally not vendored.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PARCST(nn.Module):
    """Spectral-temporal post-adaptation residual calibrator.

    Args:
        num_vars: Number of forecast channels.
        pred_len: Forecast horizon.
        groups: Maximum number of spectral correction groups.
        rank: Rank of the per-channel temporal correction.
        spectral: Enable the spectral correction branch.
        temporal: Enable the temporal correction branch.

    The host output is detached inside ``forward``. Consequently, a calibration
    loss updates this module but cannot enter the host computation graph.
    """

    def __init__(
        self,
        num_vars: int,
        pred_len: int,
        groups: int = 8,
        rank: int = 4,
        spectral: bool = True,
        temporal: bool = True,
    ) -> None:
        super().__init__()
        if num_vars < 1 or pred_len < 2 or groups < 1 or rank < 1:
            raise ValueError("num_vars, pred_len, groups, and rank must be positive")

        self.num_vars = num_vars
        self.pred_len = pred_len
        self.spectral = spectral
        self.temporal = temporal
        freq_bins = pred_len // 2 + 1
        self.groups = min(groups, freq_bins)
        self.group_size = freq_bins // self.groups

        if spectral:
            self.lambda_amp = nn.Parameter(torch.zeros(self.groups, num_vars, 1))
            self.lambda_phi = nn.Parameter(torch.zeros(self.groups, num_vars, 1))
            self.spectral_gate = self._make_gate(initial_bias=-2.0)

        if temporal:
            self.time_A = nn.Parameter(torch.empty(pred_len, rank))
            self.time_B = nn.Parameter(torch.zeros(rank, pred_len, num_vars))
            self.time_b = nn.Parameter(torch.zeros(pred_len, num_vars))
            self.time_alpha = nn.Parameter(torch.full((num_vars,), 0.1))
            nn.init.xavier_normal_(self.time_A)
            self.temporal_gate = self._make_gate(initial_bias=-4.0)

    @staticmethod
    def _make_gate(initial_bias: float) -> nn.Sequential:
        gate = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(gate[2].weight)
        nn.init.constant_(gate[2].bias, initial_bias)
        return gate

    def _drift_input(self, drift_mag: Tensor | float | None, reference: Tensor) -> Tensor:
        if drift_mag is None:
            drift = torch.zeros((), device=reference.device, dtype=reference.dtype)
        else:
            drift = torch.as_tensor(drift_mag, device=reference.device, dtype=reference.dtype)
            drift = drift.detach().mean().clamp_min(0)
        return torch.log1p(drift).reshape(1, 1)

    def forward(self, host_output: Tensor, drift_mag: Tensor | float | None = None) -> Tensor:
        if host_output.ndim != 3:
            raise ValueError(f"expected [batch, horizon, channels], got {host_output.shape}")
        if host_output.shape[1:] != (self.pred_len, self.num_vars):
            raise ValueError(
                f"expected trailing shape {(self.pred_len, self.num_vars)}, "
                f"got {tuple(host_output.shape[1:])}"
            )

        raw = host_output.detach()
        drift = self._drift_input(drift_mag, raw)
        output = raw

        if self.spectral:
            spectrum = torch.fft.rfft(raw.permute(0, 2, 1), dim=-1)
            amplitude = torch.abs(spectrum)
            phase = torch.angle(spectrum)
            gate = torch.sigmoid(self.spectral_gate(drift)).reshape(())
            calibrated = torch.zeros_like(spectrum)
            freq_bins = spectrum.shape[-1]

            for group in range(self.groups):
                start = group * self.group_size
                end = freq_bins if group == self.groups - 1 else (group + 1) * self.group_size
                amp_delta = self.lambda_amp[group].unsqueeze(0)
                phase_delta = self.lambda_phi[group].unsqueeze(0)
                corrected = amplitude[:, :, start:end] * (1 + amp_delta)
                corrected = corrected * torch.exp(1j * (phase[:, :, start:end] + phase_delta))
                calibrated[:, :, start:end] = (
                    gate * corrected + (1 - gate) * spectrum[:, :, start:end]
                )

            output = torch.fft.irfft(calibrated, n=self.pred_len, dim=-1).permute(0, 2, 1)

        if self.temporal:
            temporal_map = torch.einsum("lr,rkv->lkv", self.time_A, self.time_B)
            temporal_input = torch.tanh(self.time_alpha.view(1, 1, -1) * raw)
            residual = torch.einsum("blv,lkv->bkv", temporal_input, temporal_map)
            residual = residual + self.time_b
            gate = torch.sigmoid(self.temporal_gate(drift)).view(1, 1, 1)
            output = output + gate * residual

        return output

    @property
    def trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @torch.no_grad()
    def gate_values(self, drift_mag: Tensor | float | None = None) -> dict[str, float]:
        reference = next(self.parameters())
        drift = self._drift_input(drift_mag, reference)
        values: dict[str, float] = {}
        if self.spectral:
            values["spectral"] = float(torch.sigmoid(self.spectral_gate(drift)).item())
        if self.temporal:
            values["temporal"] = float(torch.sigmoid(self.temporal_gate(drift)).item())
        return values
