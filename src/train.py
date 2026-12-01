import argparse
import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config, normalize_config, save_run_metadata
from src.datasets import EvalImageDataset, TrainPatchDataset, list_images, split_image_paths
from src.eval_rd import compute_bpp_from_likelihoods, compute_psnr, pad_to_multiple
from src.losses import RateDistortionLoss
from src.models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cfg_get(cfg: Dict[str, Any], section: str, key: str, default: Any) -> Any:
    if isinstance(cfg.get(section), dict) and key in cfg[section]:
        return cfg[section][key]
    if key in cfg:
        return cfg[key]
    return default


def build_train_dataset(
    train_dir: str,
    patch_size: int,
    patches_per_image: int,
    image_paths: Optional[List[Path]] = None,
) -> TrainPatchDataset:
    dataset = TrainPatchDataset(
        root_dir=train_dir,
        patch_size=patch_size,
        patches_per_image=patches_per_image,
        image_paths=image_paths,
    )
    return dataset


def resolve_resume_path(resume_arg: Optional[str], ckpt_dir: Path) -> Optional[Path]:
    if not resume_arg:
        return None
    token = str(resume_arg).strip()
    if token.lower() in {"last", "latest"}:
        candidate = ckpt_dir / "last.pt"
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint '{candidate}' not found for --resume last.")
        return candidate
    if token.lower() == "best":
        candidate = ckpt_dir / "best.pt"
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint '{candidate}' not found for --resume best.")
        return candidate
    path = Path(token)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {token}")
    return path


def _to_float(val: Any) -> float:
    if isinstance(val, torch.Tensor):
        return float(val.detach().item())
    return float(val)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    eval_loader: DataLoader,
    device: torch.device,
    pad_multiple: int = 64,
) -> Dict[str, float]:
    model.eval()
    bpps: List[float] = []
    psnrs: List[float] = []

    for batch in eval_loader:
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        elif isinstance(batch, dict):
            x = batch["image"]
        else:
            x = batch

        x = x.to(device, non_blocking=True)
        _, _, h, w = x.shape
        x_pad, orig_h, orig_w = pad_to_multiple(x, multiple=pad_multiple)

        out = model(x_pad)
        x_hat_pad = torch.clamp(out["x_hat"], 0.0, 1.0)
        x_hat = x_hat_pad[:, :, :orig_h, :orig_w]

        num_pixels = x.shape[0] * h * w
        bpp = _to_float(compute_bpp_from_likelihoods(out["likelihoods"], num_pixels=num_pixels))
        psnr = _to_float(compute_psnr(x, x_hat))

        bpps.append(bpp)
        psnrs.append(psnr)

    return {
        "val_bpp": float(np.mean(bpps)) if bpps else math.nan,
        "val_psnr": float(np.mean(psnrs)) if psnrs else math.nan,
    }


def append_log_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    fieldnames = list(row.keys())
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def train(cfg: Dict[str, Any], cli_overrides: Optional[Dict[str, Any]] = None) -> Path:
    cfg = normalize_config(cfg)
    cli_overrides = cli_overrides or {}

    def pick(section: str, key: str, default: Any) -> Any:
        if key in cli_overrides and cli_overrides[key] is not None:
            return cli_overrides[key]
        return _cfg_get(cfg, section, key, default)

    seed = int(pick("train", "seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dir = str(pick("data", "train_dir", "data/train"))
    kodak_dir = str(pick("data", "kodak_dir", "data/kodak"))
    patch_size = int(pick("data", "patch_size", 256))
    max_train_images = pick("data", "max_train_images", 150)
    patches_per_image = int(pick("data", "patches_per_image", 8))

    batch_size = int(pick("train", "batch_size", 2))
    grad_accum_steps = max(1, int(pick("train", "grad_accum_steps", 4)))
    epochs = int(pick("train", "epochs", 5))
    lr = float(pick("train", "lr", 1e-4))
    grad_clip = float(pick("train", "grad_clip", 1.0))
    use_amp = bool(pick("train", "amp", False)) and (device.type == "cuda")
    num_workers = int(pick("train", "num_workers", 0))
    resume_arg = pick("train", "resume", None)

    loss_type = str(cli_overrides.get("loss_type") or pick("loss", "type", "mse"))
    lmbda = float(pick("loss", "lmbda", 0.01))

    arch = str(pick("model", "arch", "scale_hyperprior"))
    num_features = int(pick("model", "num_features", 64))
    latent_ch = int(pick("model", "latent_channels", 64))
    hyper_ch = int(pick("model", "hyper_channels", 48))

    exp_name = str(
        pick(
            "train",
            "exp_name",
            None,
        )
        or pick("train", "run_name", cfg.get("exp_name", f"{arch}_{loss_type}_lam{lmbda}"))
    )
    run_dir = Path(str(pick("train", "run_dir", "runs"))) / exp_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv = run_dir / "train_log.csv"
    resolved_config = normalize_config(cfg)
    resolved_config["data"].update(
        {
            "train_dir": train_dir,
            "patch_size": patch_size,
            "patches_per_image": patches_per_image,
            "max_train_images": max_train_images,
            "val_fraction": float(pick("data", "val_fraction", 0.2)),
        }
    )
    resolved_config["train"].update(
        {
            "seed": seed,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "epochs": epochs,
            "lr": lr,
            "grad_clip": grad_clip,
            "amp": use_amp,
            "num_workers": num_workers,
            "run_dir": str(run_dir.parent),
            "exp_name": exp_name,
        }
    )
    resolved_config["exp_name"] = exp_name
    resolved_config["loss"].update({"type": loss_type, "lmbda": lmbda})
    resolved_config["model"].update(
        {
            "arch": arch,
            "num_features": num_features,
            "latent_channels": latent_ch,
            "hyper_channels": hyper_ch,
        }
    )
    save_run_metadata(resolved_config, run_dir)

    train_paths, val_paths = split_image_paths(
        list_images(train_dir),
        val_fraction=float(pick("data", "val_fraction", 0.2)),
        seed=seed,
        max_images=int(max_train_images) if max_train_images is not None else None,
    )
    train_dataset = build_train_dataset(
        train_dir=train_dir,
        patch_size=patch_size,
        patches_per_image=patches_per_image,
        image_paths=train_paths,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        generator=torch.Generator().manual_seed(seed),
    )

    validation_dataset = EvalImageDataset(root_dir=train_dir, image_paths=val_paths)
    eval_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    with (run_dir / "data_split.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "seed": seed,
                "train_images": [path.relative_to(train_dir).as_posix() for path in train_paths],
                "validation_images": [path.relative_to(train_dir).as_posix() for path in val_paths],
                "kodak_is_training_validation": False,
            },
            file,
            indent=2,
        )

    model = build_model(
        {
            "arch": arch,
            "num_features": num_features,
            "latent_channels": latent_ch,
            "hyper_channels": hyper_ch,
        }
    ).to(device)

    criterion = RateDistortionLoss(loss_type=loss_type, lmbda=lmbda).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    global_step = 0
    best_val_psnr = -float("inf")

    resume_path = resolve_resume_path(resume_arg, ckpt_dir)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_val_psnr = float(ckpt.get("best_val_psnr", -float("inf")))
        prev_metrics = ckpt.get("metrics", {})
        if "val_psnr" in prev_metrics:
            try:
                prev_psnr = float(prev_metrics["val_psnr"])
                if math.isfinite(prev_psnr):
                    best_val_psnr = max(best_val_psnr, prev_psnr)
            except (TypeError, ValueError):
                pass
        print(
            f"[RESUME] Loaded '{resume_path}' | start_epoch={start_epoch} | "
            f"global_step={global_step} | best_val_psnr={best_val_psnr:.4f}"
        )

    if start_epoch > epochs:
        print(f"[INFO] start_epoch ({start_epoch}) > epochs ({epochs}). Nothing to train.")
        return run_dir

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_bpp = 0.0
        running_dist = 0.0
        step_count = 0

        for batch_idx, batch in enumerate(train_loader):
            if isinstance(batch, (list, tuple)):
                x = batch[0]
            elif isinstance(batch, dict):
                x = batch["image"]
            else:
                x = batch

            x = x.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(x)
                loss_dict = criterion(x, out["x_hat"], out["likelihoods"])
                raw_loss = loss_dict["loss"]
                accumulation_start = (batch_idx // grad_accum_steps) * grad_accum_steps
                accumulation_size = min(
                    grad_accum_steps,
                    len(train_loader) - accumulation_start,
                )
                scaled_loss = raw_loss / float(accumulation_size)

            if not torch.isfinite(raw_loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch={epoch}, batch={batch_idx}")

            scaler.scale(scaled_loss).backward()

            is_accum_boundary = ((batch_idx + 1) % grad_accum_steps == 0) or (
                (batch_idx + 1) == len(train_loader)
            )
            if is_accum_boundary:
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            running_loss += float(raw_loss.item())
            running_bpp += float(loss_dict["bpp_loss"].item())
            running_dist += float(loss_dict["distortion"].item())
            step_count += 1

        avg_loss = running_loss / max(1, step_count)
        avg_bpp = running_bpp / max(1, step_count)
        avg_dist = running_dist / max(1, step_count)

        val_metrics = evaluate_validation(
            model,
            eval_loader,
            device=device,
            pad_multiple=int(pick("eval", "pad_multiple", 64)),
        )

        if math.isfinite(val_metrics["val_psnr"]) and val_metrics["val_psnr"] > best_val_psnr:
            best_val_psnr = val_metrics["val_psnr"]

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(avg_loss, 6),
            "train_bpp": round(avg_bpp, 6),
            "train_distortion": round(avg_dist, 6),
            "val_bpp": round(val_metrics["val_bpp"], 6) if math.isfinite(val_metrics["val_bpp"]) else "nan",
            "val_psnr": round(val_metrics["val_psnr"], 4) if math.isfinite(val_metrics["val_psnr"]) else "nan",
            "best_val_psnr": round(best_val_psnr, 4) if math.isfinite(best_val_psnr) else "nan",
        }
        append_log_row(log_csv, row)

        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_psnr": best_val_psnr,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
                "config": resolved_config,
            "metrics": row,
        }
        save_checkpoint(ckpt_dir / "last.pt", ckpt_payload)

        if math.isfinite(val_metrics["val_psnr"]) and val_metrics["val_psnr"] >= best_val_psnr:
            save_checkpoint(ckpt_dir / "best.pt", ckpt_payload)

        print(
            f"Epoch [{epoch}/{epochs}] | loss={avg_loss:.5f} "
            f"(bpp={avg_bpp:.4f}, dist={avg_dist:.5f}) | "
            f"val_bpp={row['val_bpp']} | val_psnr={row['val_psnr']} | best={row['best_val_psnr']}"
        )

    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch Hyperprior LIC model on 4GB VRAM.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--arch", type=str, default=None, help="scale_hyperprior | mean_scale_hyperprior | residual_hyperprior")
    parser.add_argument("--loss-type", type=str, default=None, help="mse | msssim")
    parser.add_argument("--lmbda", type=float, default=None, help="Rate-distortion trade-off lambda.")
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size (e.g., 2 or 4 for 4GB VRAM).")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--epochs", type=int, default=None, help="Target total epochs.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--patch-size", type=int, default=None, help="Training patch size (e.g., 256).")
    parser.add_argument("--max-train-images", type=int, default=None, help="Limit number of training images (e.g., 150).")
    parser.add_argument("--patches-per-image", type=int, default=None, help="Patches sampled per image.")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment directory name under runs/.")
    parser.add_argument("--run-name", type=str, default=None, help="Alias for --exp-name.")
    parser.add_argument("--resume", type=str, default=None, help="Resume from 'last', 'best', or a checkpoint path.")
    parser.add_argument("--amp", action="store_true", default=None, help="Enable CUDA AMP fp16.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    exp_name = args.exp_name if args.exp_name is not None else args.run_name
    overrides = {
        "arch": args.arch,
        "loss_type": args.loss_type,
        "lmbda": args.lmbda,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "epochs": args.epochs,
        "lr": args.lr,
        "patch_size": args.patch_size,
        "max_train_images": args.max_train_images,
        "patches_per_image": args.patches_per_image,
        "exp_name": exp_name,
        "resume": args.resume,
        "amp": args.amp,
        "seed": args.seed,
    }
    train(cfg=cfg, cli_overrides=overrides)


if __name__ == "__main__":
    main()
