from pathlib import Path

import numpy as np
import torch
from torch import nn

from octopus.config import ForecastConfig
from octopus.forecasting.baselines import Baseline, features
from octopus.tracking.history import History


class GRU(nn.Module):
    def __init__(self, config: ForecastConfig):
        super().__init__()
        self.future_steps = config.future_steps
        self.recurrent = nn.GRU(11, config.hidden_size, batch_first=True)
        residual_output = nn.Linear(config.hidden_size, 2 * self.future_steps)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            residual_output,
        )
        nn.init.zeros_(residual_output.weight)
        if residual_output.bias is not None:
            nn.init.zeros_(residual_output.bias)

    def forward(self, history: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        _, hidden = self.recurrent(history)
        return prior + self.head(hidden[-1]).reshape(-1, self.future_steps, 2)


def masked_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.smooth_l1_loss(prediction[mask], target[mask], beta=0.01)


class Learned:
    model_id = "gru"

    def __init__(self, checkpoint: Path, config: ForecastConfig, device: str):
        self.config = config
        self.device = device
        artifact = torch.load(checkpoint, map_location=self.device, weights_only=True)
        if artifact["architecture"] != architecture(config):
            raise ValueError("GRU checkpoint architecture or sampling contract is incompatible")
        self.model = GRU(config).to(self.device)
        self.model.load_state_dict(artifact["state_dict"])
        self.model.eval()

    def predict(self, history: History, diagonal: float) -> np.ndarray:
        prior = Baseline("constant_velocity", self.config).predict(history, diagonal)
        with torch.inference_mode():
            return (
                self.model(
                    torch.as_tensor(features(history, diagonal)[None], device=self.device),
                    torch.as_tensor(prior[None], dtype=torch.float32, device=self.device),
                )[0]
                .cpu()
                .numpy()
            )


def architecture(config: ForecastConfig) -> dict:
    return {
        key: getattr(config, key)
        for key in ("future_steps", "sample_rate_hz", "past_steps", "hidden_size")
    }
