# PARC-ST

Official implementation of **Spectral-Temporal Post-Adaptation Residual
Calibration for Online Time Series Forecasting**, accepted at AAAI-27.

PARC-ST is an output calibrator for a continually adapting online forecaster.
It applies grouped amplitude-phase spectral correction and a low-rank temporal
residual to a detached host forecast. The calibrator is trained with matured
feedback through its own optimizer, so its gradients do not alter the host's
adaptation trajectory.

## Repository scope

This repository contains only the original PARC-ST implementation:

- `parc_st/core.py`: spectral-temporal calibrator;
- `integrations/host_api.py`: host-agnostic delayed-feedback interface;
- `examples/minimal_demo.py`: identity and gradient-isolation demonstration;
- `tests/test_core.py`: unit tests for identity initialization, branch shapes,
  and gradient isolation.

No implementation of ADAPT-Z, SOLID, ST-TTC, ADCSD, forecasting backbones, or
comparison baselines is redistributed. Those systems remain under the terms of
their respective authors and repositories.

## Installation

Python 3.8 or newer and PyTorch are required.

```bash
pip install -r requirements.txt
```

For editable installation:

```bash
pip install -e .
```

## Verification

```bash
python -m unittest discover -s tests -v
python -m examples.minimal_demo
```

## Minimal use

```python
import torch
from parc_st import PARCST

calibrator = PARCST(num_vars=7, pred_len=24)
host_forecast = torch.randn(1, 24, 7)
drift = torch.tensor(0.0)

# The host forecast is detached inside PARC-ST.
calibrated_forecast = calibrator(host_forecast, drift)
```

See `integrations/host_api.py` for the update contract using fully matured
targets. Host forecasts should be recorded before their corresponding feedback
update, and the calibrator should use an optimizer separate from the host.

## Citation

```bibtex
@inproceedings{zhang2027parcst,
  title     = {Spectral-Temporal Post-Adaptation Residual Calibration for Online Time Series Forecasting},
  author    = {Zhang, Hu and Zhou, Pianran and Chen, Jian and Chen, Jie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The proceedings DOI and final bibliographic details will be added when they
become available.

## License

The public open-source license will be added before this repository is
published. The former confidential peer-review license does not apply to this
release directory and is not included here.
