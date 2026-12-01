from __future__ import annotations

import copy
import math
import platform
from pathlib import Path
from typing import Any, Dict

import torch
import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "exp_name": "hyperprior_mse",
    "data": {
        "train_dir": "data/train",
        "kodak_dir": "data/kodak",
        "patch_size": 256,
        "patches_per_image": 8,
        "max_train_images": None,
        "val_fraction": 0.2,
    },
    "model": {
        "arch": "scale_hyperprior",
        "num_features": 64,
        "latent_channels": 64,
        "hyper_channels": 48,
    },
    "loss": {"type": "mse", "lmbda": 0.01},
    "train": {
        "seed": 42,
        "batch_size": 1,
        "grad_accum_steps": 8,
        "epochs": 20,
        "lr": 0.0001,
        "grad_clip": 1.0,
        "amp": False,
        "num_workers": 0,
        "run_dir": "runs",
        "exp_name": None,
    },
    "eval": {
        "pad_multiple": 64,
        "output_csv": "runs/summary_metrics_v2.csv",
    },
}


def normalize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping.")

    normalized = copy.deepcopy(DEFAULT_CONFIG)
    for section, values in config.items():
        if section not in normalized:
            normalized[section] = copy.deepcopy(values)
            continue
        if isinstance(values, dict) and isinstance(normalized[section], dict):
            normalized[section].update(values)
        else:
            normalized[section] = values

    model = normalized["model"]
    if "num_features" not in config.get("model", {}) and "num_channels" in config.get("model", {}):
        model["num_features"] = int(config["model"]["num_channels"])

    loss = normalized["loss"]
    if "loss_type" in loss:
        loss["type"] = loss["loss_type"]

    train = normalized["train"]
    if "seed" in config and "seed" not in config.get("train", {}):
        train["seed"] = config["seed"]
    for key in ("batch_size", "grad_accum_steps", "num_workers"):
        if key in config.get("data", {}) and key not in config.get("train", {}):
            train[key] = config["data"][key]
    if train.get("save_dir") and "run_dir" not in config.get("train", {}):
        train["run_dir"] = train["save_dir"]
    if config.get("exp_name") and not train.get("exp_name"):
        train["exp_name"] = config["exp_name"]

    validate_config(normalized)
    return normalized


def validate_config(config: Dict[str, Any]) -> None:
    data = config["data"]
    model = config["model"]
    loss = config["loss"]
    train = config["train"]
    evaluation = config["eval"]

    if int(data["patch_size"]) < 64 or int(data["patch_size"]) % 64:
        raise ValueError("data.patch_size must be a positive multiple of 64.")
    if not 0.0 < float(data["val_fraction"]) < 1.0:
        raise ValueError("data.val_fraction must be between 0 and 1.")
    if int(data["patches_per_image"]) < 1:
        raise ValueError("data.patches_per_image must be positive.")
    if loss["type"] not in {"mse", "l2", "msssim", "ms-ssim", "ms_ssim"}:
        raise ValueError(f"Unsupported loss.type: {loss['type']!r}")
    if not math.isfinite(float(loss["lmbda"])) or float(loss["lmbda"]) <= 0:
        raise ValueError("loss.lmbda must be positive.")
    if int(train["epochs"]) < 1 or int(train["batch_size"]) < 1:
        raise ValueError("train.epochs and train.batch_size must be positive.")
    if int(train["grad_accum_steps"]) < 1:
        raise ValueError("train.grad_accum_steps must be positive.")
    if int(evaluation["pad_multiple"]) < 1:
        raise ValueError("eval.pad_multiple must be positive.")
    for key in ("num_features", "latent_channels", "hyper_channels"):
        if int(model[key]) < 1:
            raise ValueError(f"model.{key} must be positive.")


def load_config(config_path: str | Path | None) -> Dict[str, Any]:
    if config_path is None:
        return normalize_config({})
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as file:
        loaded = yaml.safe_load(file) or {}
    return normalize_config(loaded)


def save_run_metadata(config: Dict[str, Any], run_dir: str | Path) -> None:
    target = Path(run_dir)
    target.mkdir(parents=True, exist_ok=True)
    with (target / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)

    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with (target / "environment.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(environment, file, sort_keys=False, allow_unicode=True)
