"""Two-stage fold training and comparison experiments."""
from __future__ import annotations
import copy
import json
import random
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from utils import (
    atomic_json, atomic_torch, evaluate_classifier, set_seed, snapshot,
    tensor_loader, train_epoch,
)


def save_progress(path, model, opt, state, loaders, started, previous):
    state = dict(
        state,
        model=snapshot(model),
        optimizer=copy.deepcopy(opt.state_dict()),
        elapsed_sec=previous + time.perf_counter() - started,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all(),
        numpy_rng=np.random.get_state(),
        python_rng=random.getstate(),
        loader_rng={
            name: loader.generator.get_state()
            for name, loader in loaders.items()
            if loader.generator is not None
        },
    )
    atomic_torch(path, state)


def train_fold(
    args,
    c,
    subject,
    fold,
    indices,
    arrays,
    meta,
    base,
    *,
    model_fn,
    loss_fn,
    score_fn,
):
    d = (
        args.output_dir
        / c["model"]
        / args.protocol.upper()
        / f"sub{subject:02d}/fold{fold}"
    )
    if (d / "result.json").exists():
        r = json.loads((d / "result.json").read_text())
        if r["run_config"] != c or r["data"] != meta:
            raise ValueError("Completed result mismatch")
        for name in (
            "history.json",
            "predictions.npz",
            "final_checkpoint.pth",
            "best_validation_checkpoint.pth",
            "split_indices.npz",
        ):
            if not (d / name).is_file():
                raise FileNotFoundError(d / name)
        return r
    progress = d / "progress.pt"
    if d.exists() and any(d.iterdir()) and not progress.exists():
        raise FileExistsError("Nonresumable partial fold " + str(d))
    d.mkdir(parents=True, exist_ok=True)
    dx, dy, ex, ey = arrays
    ti, vi = indices
    fold_seed = (
        c["seed"] + subject * 1000 + fold + (100000 if args.protocol == "si" else 0)
    )
    set_seed(fold_seed)
    device = torch.device(args.device)
    batch = c["batch_size"]
    model = model_fn(c).to(device)
    model.load_state_dict(base)
    loss = loss_fn
    evaluator = partial(
        evaluate_classifier, score_fn=score_fn, head=c["primary_decision"]
    )
    opt = torch.optim.Adam(model.parameters(), lr=c["learning_rate"])
    loaders = dict(
        train=tensor_loader(dx[ti, None], dy[ti], batch, True, device, fold_seed),
        validation=tensor_loader(dx[vi, None], dy[vi], batch, False, device, fold_seed),
        full=tensor_loader(
            dx[np.concatenate((ti, vi)), None],
            dy[np.concatenate((ti, vi))],
            batch,
            True,
            device,
            fold_seed + 1,
        ),
    )
    head = c["primary_decision"]
    state = dict(
        config=c,
        data=meta,
        stage=1,
        epoch=0,
        history=[],
        best_accuracy=-1.0,
        best_epoch=0,
        best_train_loss=float("inf"),
        early_min=float("inf"),
        stale=0,
        best_state=None,
        best_optimizer=None,
    )
    previous = 0.0
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=False)
        if state["config"] != c or state["data"] != meta:
            raise ValueError("Progress configuration/data mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        previous = state["elapsed_sec"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        for name, rng in state["loader_rng"].items():
            loaders[name].generator.set_state(rng)
    started = time.perf_counter()
    if not progress.exists():
        np.savez_compressed(d / "split_indices.npz", train=ti, validation=vi)
        save_progress(progress, model, opt, state, loaders, started, previous)
    if state["stage"] == 1:
        end = (
            c["max_epochs_stage1"] if state["stale"] < c["patience"] else state["epoch"]
        )
        for epoch in range(state["epoch"] + 1, end + 1):
            training = train_epoch(model, loaders["train"], opt, loss)
            tr = evaluator(model, loaders["train"], loss)
            va = evaluator(model, loaders["validation"], loss)
            if not all(
                np.isfinite(x)
                for x in (*training.values(), tr["joint_loss"], va["joint_loss"])
            ):
                raise ValueError("Nonfinite stage1")
            acc = va[head]["accuracy"]
            ina = 1.0 - acc
            if acc >= state["best_accuracy"]:
                state.update(
                    best_accuracy=acc,
                    best_epoch=epoch,
                    best_train_loss=tr["joint_loss"],
                    best_state=snapshot(model),
                    best_optimizer=copy.deepcopy(opt.state_dict()),
                )
            threshold = (
                (1.0 - 1e-6) if state["early_min"] > 0 else (1.0 + 1e-6)
            ) * state["early_min"]
            if ina <= threshold and ina != 0:
                state.update(early_min=ina, stale=1)
            else:
                state["stale"] += 1
            state["history"].append(
                dict(
                    stage=1,
                    epoch=epoch,
                    **training,
                    train_loss=tr["joint_loss"],
                    val_loss=va["joint_loss"],
                    val_accuracy=acc,
                )
            )
            state["epoch"] = epoch
            if epoch == 1 or epoch % 25 == 0:
                print(
                    f'{args.dataset} {args.model} {args.protocol} sub{subject:02d} fold{fold} S1 epoch={epoch} val={acc:.4f} best={state["best_epoch"]} stale={state["stale"]}',
                    flush=True,
                )
            stop = state["stale"] >= c["patience"] or epoch == c["max_epochs_stage1"]
            if epoch % 25 == 0 or stop:
                save_progress(progress, model, opt, state, loaders, started, previous)
            if stop:
                break
        atomic_torch(d / "best_validation_checkpoint.pth", state["best_state"])
        model.load_state_dict(state["best_state"])
        opt.load_state_dict(state["best_optimizer"])
        state.update(
            stage=2,
            epoch=0,
            stage1_epochs=sum(x["stage"] == 1 for x in state["history"]),
        )
        save_progress(progress, model, opt, state, loaders, started, previous)
    reason = "stage2_epoch_cap"
    if state["stage"] == 2:
        for epoch in range(state["epoch"] + 1, c["max_epochs_stage2"] + 1):
            training = train_epoch(model, loaders["full"], opt, loss)
            tr = evaluator(model, loaders["full"], loss)
            va = evaluator(model, loaders["validation"], loss)
            if not all(
                np.isfinite(x)
                for x in (*training.values(), tr["joint_loss"], va["joint_loss"])
            ):
                raise ValueError("Nonfinite stage2")
            state["history"].append(
                dict(
                    stage=2,
                    epoch=epoch,
                    **training,
                    train_loss=tr["joint_loss"],
                    val_loss=va["joint_loss"],
                    val_accuracy=va[head]["accuracy"],
                )
            )
            state["epoch"] = epoch
            if epoch == 1 or epoch % 25 == 0:
                print(
                    f'{args.dataset} {args.model} {args.protocol} sub{subject:02d} fold{fold} S2 epoch={epoch} val_loss={va["joint_loss"]:.6f} threshold={state["best_train_loss"]:.6f}',
                    flush=True,
                )
            if va["joint_loss"] < state["best_train_loss"]:
                reason = "validation_loss_below_stage1_training_loss"
            stop = reason != "stage2_epoch_cap" or epoch == c["max_epochs_stage2"]
            if stop:
                state.update(stage=3, stop_reason=reason)
            if epoch % 25 == 0 or stop:
                save_progress(progress, model, opt, state, loaders, started, previous)
            if stop:
                break
    test = tensor_loader(ex[:, None], ey, batch, False, device, fold_seed)
    ev = evaluator(model, test, loss)[head]
    atomic_torch(d / "final_checkpoint.pth", snapshot(model))
    np.savez_compressed(
        d / "predictions.npz",
        predictions=ev["predictions"],
        targets=ey,
        test_original_indices=np.array(meta["test_original_indices"]),
    )
    atomic_json(d / "history.json", state["history"])
    result = dict(
        dataset=args.dataset,
        model=c["model"],
        protocol=args.protocol,
        subject=subject,
        fold=fold,
        seed=c["seed"],
        primary_decision=head,
        run_config=c,
        data=meta,
        best_stage1_epoch=state["best_epoch"],
        stage1_epochs=state["stage1_epochs"],
        stage2_epochs=state["epoch"],
        stage2_stop_reason=state["stop_reason"],
        stage1_best_training_loss=state["best_train_loss"],
        test_accuracy=ev["accuracy"],
        test_kappa=ev["kappa"],
        test_macro_f1=ev["macro_f1"],
        elapsed_sec=previous + time.perf_counter() - started,
    )
    atomic_json(d / "result.json", result)
    print(
        f'COMPLETED {args.dataset} {args.model} {args.protocol} sub{subject:02d} fold{fold} {head}={ev["accuracy"]:.6f}',
        flush=True,
    )
    return result


def run_comparison(
    dataset,
    protocol,
    *,
    configs,
    model_fn,
    loss_fn,
    score_fn,
    input_fn,
    subjects=None,
    folds=(1, 2, 3, 4, 5),
    data_root="data",
    output_root="out/runs",
    device="cuda:0",
    initial_state_fn=None,
):
    if (dataset, protocol) not in configs:
        raise ValueError("Expected BCI2a/BCI2b/OpenBMI and sd/si")
    maximum = 54 if dataset == "OpenBMI" else 9
    subjects = list(range(1, maximum + 1)) if subjects is None else list(subjects)
    if (
        not subjects
        or len(set(subjects)) != len(subjects)
        or not set(subjects) <= set(range(1, maximum + 1))
    ):
        raise ValueError("Invalid subjects")
    folds = list(folds)
    if not folds or len(set(folds)) != len(folds) or not set(folds) <= set(range(1, 6)):
        raise ValueError("Invalid folds")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    c = copy.deepcopy(configs[dataset, protocol])
    c.update(subjects=sorted(subjects), fold_indices=folds)
    args = SimpleNamespace(
        dataset=dataset,
        protocol=protocol,
        model=c["model"],
        device=device,
        output_dir=Path(output_root) / dataset,
    )
    set_seed(c["seed"])
    base = snapshot(model_fn(c)) if initial_state_fn is None else initial_state_fn(c)
    rows = []
    for subject, arrays, meta, splits in input_fn(
        dataset, protocol, sorted(subjects), data_root, seed=c["seed"]
    ):
        for fold, indices in enumerate(splits, 1):
            if fold in folds:
                rows.append(
                    train_fold(
                        args,
                        c,
                        subject,
                        fold,
                        indices,
                        arrays,
                        meta,
                        base,
                        model_fn=model_fn,
                        loss_fn=loss_fn,
                        score_fn=score_fn,
                    )
                )
    means = {
        str(s): float(np.mean([r["test_accuracy"] for r in rows if r["subject"] == s]))
        for s in sorted(subjects)
    }
    summary = dict(
        dataset=dataset,
        protocol=protocol,
        model=c["model"],
        completed_folds=len(rows),
        subject_means=means,
        mean_accuracy=float(np.mean(list(means.values()))),
    )
    atomic_json(
        args.output_dir / c["model"] / protocol.upper() / "summary.json", summary
    )
    return summary
