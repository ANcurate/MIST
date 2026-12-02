"""Shared training utilities."""
from __future__ import annotations
import copy
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import cohen_kappa_score, f1_score


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def tensor_loader(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    generator_seed: int,
) -> DataLoader:
    tx = torch.as_tensor(x, dtype=torch.float32, device=device)
    ty = torch.as_tensor(y, dtype=torch.long, device=device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(generator_seed)
    return DataLoader(
        TensorDataset(tx, ty),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator if shuffle else None,
    )

def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)

def atomic_torch(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)

def snapshot(model):
    return copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

def train_epoch(model: nn.Module, loader: DataLoader, optimizer: Adam, loss_fn):
    model.train()
    total_loss, total = 0.0, 0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(y)
        total += len(y)
    return {"optimized_loss": total_loss / total}

def fused_scores(output):
    global_logp, branch_logps = output[:2]
    count = len(branch_logps)
    if count not in (2, 3, 4, 5):
        raise ValueError(count)
    # Preserve floating-point arithmetic for the four-branch fusion.
    weight = 0.6 if count == 4 else 1.0 - 0.1 * count
    return weight * global_logp + 0.1 * torch.stack(branch_logps).sum(dim=0)

def comparison_settings(
    model, *, primary_decision="single_classifier", seed=42, overrides=None, **training
):
    """Build model configurations for each dataset and protocol."""
    configs = {}
    for dataset, channels, classes in (
        ("BCI2a", 22, 4),
        ("BCI2b", 3, 2),
        ("OpenBMI", 20, 2),
    ):
        for protocol in ("sd", "si"):
            c = dict(
                dataset=dataset,
                protocol=protocol,
                model=model,
                channels=channels,
                classes=classes,
                seed=seed,
                primary_decision=primary_decision,
                augmentation="e6" if dataset == "BCI2a" else "e0_author_sr",
                max_epochs_stage1=1500,
                max_epochs_stage2=600,
                patience=100,
                learning_rate=0.001,
                batch_size=64 if protocol == "sd" else 128,
            )
            c.update(training)
            c.update((overrides or {}).get((dataset, protocol), {}))
            configs[dataset, protocol] = c
    return configs

@torch.no_grad()
def evaluate_classifier(model, loader, loss_fn, *, score_fn, head):
    model.eval()
    targets, predictions = [], []
    total_loss, count = 0.0, 0
    for x, y in loader:
        output = model(x)
        scores = score_fn(output)
        if (
            scores.ndim != 2
            or scores.shape[0] != len(y)
            or not torch.isfinite(scores).all()
        ):
            raise ValueError("Invalid classifier scores")
        total_loss += float(loss_fn(output, y)) * len(y)
        count += len(y)
        targets.append(y.cpu().numpy())
        predictions.append(scores.argmax(1).cpu().numpy())
    truth, prediction = np.concatenate(targets), np.concatenate(predictions)
    metrics = dict(
        accuracy=float(np.mean(truth == prediction)),
        kappa=float(cohen_kappa_score(truth, prediction)),
        macro_f1=float(f1_score(truth, prediction, average="macro")),
        targets=truth,
        predictions=prediction,
    )
    return dict(joint_loss=total_loss / count, **{head: metrics})
