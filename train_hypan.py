from inspect import getfile

from Mamba3D import Mamba

"""Train SS3D-FMamba H8 on the Pavia, Botswana or WDC data using resumable FP32 optimization."""

import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hypan_model import ConvNet3D

DATASET_BANDS = {"Pavia": 102, "Botswana": 145, "WDC": 191}


class ERGAS(torch.nn.Module):
    def __init__(self, ratio=4):
        super().__init__()
        self.ratio = ratio

    def forward(self, img, gt):
        b, c, _, _ = img.shape
        a1 = torch.mean((img - gt) ** 2, dim=(-2, -1))
        a2 = torch.mean(gt, dim=(-2, -1)) ** 2
        com = (a1 / a2).view(b, c)
        summ = torch.sum(com, dim=-1)
        ergas = 100 * (1 / self.ratio) * (summ / c) ** 0.5
        ergas = ergas.mean()
        return ergas


GIB = 1024**3
PATCH_COUNTS = {"Botswana": (799, 89), "Pavia": (1512, 168), "WDC": (921, 103)}
TILE = 64
FIELDS = ("GT", "MS", "PAN")


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_torch(path, state):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CachedPatches:
    def __init__(self, path, bands, expected_count, limit):
        began = perf_counter()
        shapes = (
            (expected_count, bands, TILE, TILE),
            (expected_count, bands, 16, 16),
            (expected_count, 1, TILE, TILE),
        )
        self.tensors = []
        self.count = min(expected_count, limit) if limit else expected_count
        self.info = {"path": str(path), "count": self.count, "fields": {}}
        with h5py.File(path, "r") as file:
            for name, shape in zip(FIELDS, shapes, strict=True):
                dataset = file[name]
                if dataset.shape != shape:
                    raise ValueError(f"{path}: {name} shape {dataset.shape}, expected {shape}")
                values = np.empty((self.count, *shape[1:]), dtype=np.float32)
                dataset.read_direct(values, source_sel=np.s_[: self.count])
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"{path}: {name} contains nonfinite values")
                if name == "GT" and np.any(values.mean(axis=(2, 3), dtype=np.float64) <= 0):
                    raise ValueError(f"{path}: a GT band has a nonpositive patch mean")
                for i in {0, self.count // 2, self.count - 1}:
                    if not np.array_equal(values[i], np.asarray(dataset[i], dtype=np.float32)):
                        raise ValueError(f"{path}: cached {name} differs from source patch {i}")
                self.info["fields"][name] = {
                    "shape": list(values.shape),
                    "source_dtype": str(dataset.dtype),
                    "fp32_sha256": hashlib.sha256(memoryview(values)).hexdigest(),
                }
                self.tensors.append(torch.from_numpy(values))
        gib = sum((t.numel() * t.element_size() for t in self.tensors)) / GIB
        print(
            f"CACHE {path.name} patches={self.count} fields=GT,MS,PAN GiB={gib:.3f} seconds={perf_counter() - began:.2f}",
            flush=True,
        )

    def cuda_sample(self, index):
        return tuple(
            (t[index : index + 1].pin_memory().to("cuda", non_blocking=True) for t in self.tensors)
        )


def cuda_setup(budget):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    limit = min(budget * GIB, free - 2 * GIB)
    if limit < 6 * GIB:
        raise torch.cuda.OutOfMemoryError(f"Only {free / GIB:.2f} GiB free before 2 GiB headroom")
    torch.cuda.set_per_process_memory_fraction(limit / total)
    print(
        f"GPU {torch.cuda.get_device_name()} free={free / GIB:.2f} GiB allocator_limit={limit / GIB:.2f} GiB",
        flush=True,
    )


def objective(model, batch, ergas):
    target, hs, pan = batch
    prediction = model(hs, pan)
    if prediction.dtype != torch.float32:
        raise TypeError(f"Expected FP32 output, got {prediction.dtype}")
    return F.l1_loss(prediction, target) + 3e-05 * ergas(prediction, target)


def validate(model, dataset, ergas):
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for i in range(dataset.count):
            total += float(objective(model, dataset.cuda_sample(i), ergas))
    value = total / dataset.count
    if not np.isfinite(value):
        raise FloatingPointError("Validation loss is nonfinite")
    return value


def publish_progress(out, config, state, stage, last_block_seconds=None):
    count = config["train"]["count"]
    record = {
        "stage": stage,
        "epoch": min(state["epoch"], config["epochs"]),
        "epochs": config["epochs"],
        "samples_in_epoch": count,
        "position": state["position"],
        "updates": state["updates"],
        "avg_loss_epoch_so_far": state["loss_sum"] / state["position"]
        if state["position"]
        else None,
        "last_block_seconds_per_step": last_block_seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
        "best": state["best"],
        "elapsed_training_seconds": state["elapsed"],
    }
    write_json(out / "progress.json", record)


def save_latest(out, config, state, model, optimizer, scheduler):
    payload = {
        "config": config,
        "state": state,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    save_torch(out / "latest.pt", payload)


def train(args):
    run = args.out
    run.mkdir(parents=True, exist_ok=True)
    weights = run / "weights"
    weights.mkdir(exist_ok=True)
    cuda_setup(args.memory_budget_gib)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    train_count, valid_count = PATCH_COUNTS[args.dataset]
    bands = DATASET_BANDS[args.dataset]
    train_path = args.data_dir / f"Train_{args.dataset}.h5"
    valid_path = args.data_dir / f"Valid_{args.dataset}.h5"
    train_digest, valid_digest = (file_sha(train_path), file_sha(valid_path))
    train_set = CachedPatches(train_path, bands, train_count, args.limit_samples)
    valid_set = CachedPatches(valid_path, bands, valid_count, args.limit_samples)
    train_set.info["h5_sha256"] = train_digest
    valid_set.info["h5_sha256"] = valid_digest
    model = ConvNet3D(spectral_dim=bands, spe_channel=32, spa_channel=24).cuda()
    recompute_start = len(model.spectral_layers) - args.activation_checkpoint_stages
    for index, layer in enumerate(model.spectral_layers):
        block = layer.block
        if (
            block.bimamba_type != "v10"
            or not block.strict_v10_restore
            or block.v10_scan_curve != "h8"
        ):
            raise ValueError("Expected eight 3D Hilbert routes with exact restoration")
        if index >= recompute_start:
            layer.forward = partial(
                checkpoint, layer.forward, use_reentrant=False, preserve_rng_state=False
            )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=0.5)
    ergas = ERGAS(4)
    code_files = (Path(__file__), Path(getfile(ConvNet3D)), Path(getfile(Mamba)))
    config = {
        "dataset": args.dataset,
        "precision": "FP32",
        "tf32": False,
        "tile": TILE,
        "batch_size": 1,
        "stages": 4,
        "activation_checkpoint_stages": args.activation_checkpoint_stages,
        "scan": "H8",
        "restore": "strict",
        "spectral_width": 32,
        "spatial_width": 24,
        "epochs": args.epochs,
        "seed": args.seed,
        "lr": args.lr,
        "lr_step": args.lr_step,
        "lr_decay": 0.5,
        "ergas_weight": 3e-05,
        "validate_every": args.validate_every,
        "checkpoint_every": args.checkpoint_every,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "train": train_set.info,
        "valid": valid_set.info,
        "code_sha256": {p.name: file_sha(p) for p in code_files},
    }
    configuration = run / "config.json"
    if configuration.exists():
        if json.loads(configuration.read_text(encoding="utf-8")) != config:
            raise ValueError("The run's configuration or input fingerprint has changed")
    else:
        write_json(configuration, config)
    state = {
        "epoch": 1,
        "position": 0,
        "updates": 0,
        "loss_sum": 0.0,
        "elapsed": 0.0,
        "epoch_elapsed": 0.0,
        "best": None,
        "history": [],
    }
    latest = run / "latest.pt"
    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Checkpoint configuration differs from the current run")
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        state = saved["state"]
        if state["best"] and (not (weights / state["best"]["file"]).is_file()):
            raise FileNotFoundError("The checkpoint's selected validation weights are missing")
        del saved
        print(
            f"RESUME epoch={state['epoch']} position={state['position']} updates={state['updates']}",
            flush=True,
        )
    publish_progress(run, config, state, "TRAINING")
    for epoch in range(state["epoch"], args.epochs + 1):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        order = torch.randperm(train_set.count, generator=generator).tolist()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        block_started = perf_counter()
        block_offset = state["position"]
        for position in range(state["position"], train_set.count):
            start = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, train_set.cuda_sample(order[position]), ergas)
            loss.backward()
            value = float(loss.detach())
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite loss: epoch={epoch} patch={order[position]}")
            optimizer.step()
            torch.cuda.synchronize()
            step_seconds = perf_counter() - start
            state["elapsed"] += step_seconds
            state["epoch_elapsed"] += step_seconds
            state["position"] = position + 1
            state["updates"] += 1
            state["loss_sum"] += value
            if state["updates"] == 1 or state["updates"] % args.checkpoint_every == 0:
                save_latest(run, config, state, model, optimizer, scheduler)
            if position == 0 or (position + 1) % 25 == 0:
                seconds = (perf_counter() - block_started) / (position + 1 - block_offset)
                publish_progress(run, config, state, "TRAINING", seconds)
                print(
                    f"TRAIN epoch={epoch}/{args.epochs} patch={position + 1}/{train_set.count} updates={state['updates']} mean_loss={state['loss_sum'] / (position + 1):.8f} s_per_step={seconds:.3f}",
                    flush=True,
                )
                block_started = perf_counter()
                block_offset = position + 1
            if args.max_updates and state["updates"] >= args.max_updates:
                save_latest(run, config, state, model, optimizer, scheduler)
                publish_progress(run, config, state, "PAUSED")
                print(f"PAUSED updates={state['updates']}", flush=True)
                return
        average = state["loss_sum"] / train_set.count
        validation = None
        valid_seconds = None
        if epoch == 1 or epoch % args.validate_every == 0 or epoch == args.epochs:
            publish_progress(run, config, state, "VALIDATING")
            valid_started = perf_counter()
            validation = validate(model, valid_set, ergas)
            valid_seconds = perf_counter() - valid_started
            filename = f"epoch_{epoch:03d}.pth"
            save_torch(weights / filename, model.state_dict())
            if state["best"] is None or validation < state["best"]["loss"]:
                state["best"] = {"epoch": epoch, "loss": validation, "file": filename}
        row = {
            "epoch": epoch,
            "updates": state["updates"],
            "lr": lr,
            "train_loss": average,
            "valid_loss": validation,
            "train_seconds": state["epoch_elapsed"],
            "valid_seconds": valid_seconds,
        }
        state["history"].append(row)
        scheduler.step()
        state.update(epoch=epoch + 1, position=0, loss_sum=0.0, epoch_elapsed=0.0)
        save_latest(run, config, state, model, optimizer, scheduler)
        write_json(run / "epochs.json", state["history"])
        print("EPOCH " + json.dumps(row), flush=True)
    if state["best"] is None or len(state["history"]) != args.epochs:
        raise RuntimeError(
            "Training finished without a complete epoch history and a selected checkpoint"
        )
    write_json(run / "selected.json", state["best"])
    publish_progress(run, config, state, "TRAINED")
    print(f"TRAINED updates={state['updates']} selected={state['best']['file']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(PATCH_COUNTS), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--activation-checkpoint-stages", type=int, choices=(0, 2, 4), default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--lr-step", type=int, default=50)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--memory-budget-gib", type=float, default=30.0)
    parser.add_argument(
        "--limit-samples", type=int, help="Limit both splits for an isolated pilot run"
    )
    parser.add_argument("--max-updates", type=int, help="Stop at an update, for a restart check")
    args = parser.parse_args()
    if min(args.epochs, args.lr_step, args.validate_every, args.checkpoint_every) < 1:
        parser.error("Epochs, intervals and the LR step must be positive")
    if args.limit_samples is not None and args.limit_samples < 1:
        parser.error("--limit-samples must be positive")
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("--max-updates must be positive")
    try:
        train(args)
    except torch.cuda.OutOfMemoryError as error:
        print(f"GPU_MEMORY_RETRY {error}", flush=True)
        raise SystemExit(75) from error


if __name__ == "__main__":
    main()
