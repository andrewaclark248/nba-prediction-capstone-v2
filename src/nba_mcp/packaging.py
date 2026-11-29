"""Build, publish and reload MLflow model packages."""

import json
import os
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.models import ModelSignature
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.types import ColSpec, Schema

from nba_mcp.modeling import PREGAME_FEATURES
from nba_mcp.report import model_store

os.environ.setdefault("MLFLOW_UV_AUTO_DETECT", "false")  # the package lists its own requirements
INFERENCE = Path(__file__).with_name("inference.py")


def build_package(path: Path, network, mean, std, spec: dict) -> None:
    """Write weights, ordered features, fitted scaling and inference code as one MLflow model."""
    spec = {**spec, "features": PREGAME_FEATURES, "mean": list(map(float, mean)),
            "std": list(map(float, std))}
    signature = ModelSignature(
        inputs=Schema([ColSpec("double", name) for name in PREGAME_FEATURES]),
        outputs=Schema([ColSpec("double", "home_win_probability"),
                        ColSpec("double", "baseline_probability"),
                        ColSpec("string", "model_version")]),
    )
    with tempfile.TemporaryDirectory() as folder:
        weights, spec_file = Path(folder, "weights.pt"), Path(folder, "spec.json")
        torch.save(network.state_dict(), weights)
        spec_file.write_text(json.dumps(spec))
        mlflow.pyfunc.save_model(
            str(path), python_model=str(INFERENCE), signature=signature,
            artifacts={"weights": str(weights), "spec": str(spec_file)},
            pip_requirements=[f"mlflow=={mlflow.__version__}", f"numpy=={np.__version__}",
                              f"pandas=={pd.__version__}",
                              f"torch=={torch.__version__.split('+')[0]}"],
        )


def publish(path: Path, name: str) -> None:
    get_artifact_repository(f"{model_store()}/{name}").log_artifacts(str(path))


def download(name: str, path: Path) -> None:
    path.mkdir(parents=True)
    get_artifact_repository(f"{model_store()}/{name}").download_artifacts("", str(path))


def load_predictor(path: Path):
    """A function from a feature frame to the package's predictions, loaded from disk."""
    model = mlflow.pyfunc.load_model(str(path))
    return lambda frame: model.predict(frame[PREGAME_FEATURES].astype(float))


def check_predictions(output: pd.DataFrame, expected, version: str) -> None:
    """Raise unless a package reproduces the trained network's probabilities."""
    p = output["home_win_probability"].to_numpy(float)
    if len(p) != len(expected) or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError(f"Model {version} returned invalid probabilities.")
    if set(output["model_version"]) != {version}:
        raise ValueError(f"The package does not identify itself as {version}.")
    gap = float(np.max(np.abs(p - expected)))
    if gap > 1e-6:
        raise ValueError(f"Model {version} differs from training by up to {gap:.2e}.")
