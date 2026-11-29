"""Served model: named pregame features in, home-win probability out.

MLflow copies this file into each model package, so it imports nothing from this project.
"""

import json

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn


class HomeWinModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        torch.set_num_threads(1)
        with open(context.artifacts["spec"]) as f:
            self.spec = json.load(f)
        self.network = nn.Sequential(
            nn.Linear(len(self.spec["features"]), 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.network.load_state_dict(torch.load(context.artifacts["weights"], weights_only=True))
        self.network.eval()

    def predict(self, context, model_input, params=None):
        spec = self.spec
        missing = [name for name in spec["features"] if name not in model_input]
        if missing:
            raise ValueError(f"Missing pregame features: {missing}")
        values = model_input[spec["features"]].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Pregame features contain missing or infinite values.")
        scaled = (values - np.array(spec["mean"])) / np.array(spec["std"])
        with torch.no_grad():
            logits = self.network(torch.from_numpy(scaled.astype(np.float32)))
            probability = torch.sigmoid(logits.squeeze(1)).numpy().astype(float)
        return pd.DataFrame({
            "home_win_probability": probability,
            "baseline_probability": spec["home_win_rate"],
            "model_version": spec["model_version"],
        })


mlflow.models.set_model(HomeWinModel())
