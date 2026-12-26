"""Train all active parameters of the six-stage WV3 model from random initialization."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from inspect import getfile
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from Mamba3D import Mamba, _v10_scan_permutations
from pan_model import ConvNet3D


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, doc):
    path.write_text(json.dumps(doc, indent=2), encoding="utf8")


DATA_HASHES = {
    "train_wv3.h5": "f9e7ec381390ff36ddffd0714df7af07a3c5f456078b219a25f3e18372228f82",
    "valid_wv3.h5": "ba883e57408d1f3c2263cc2818a9fbbf2dbe8e62554c531288f9e8bf9f59dc87",
}
DATA_SHAPES = {"gt": (8, 64, 64), "ms": (8, 16, 16), "pan": (1, 64, 64)}
SUFFIXES = ("", "_b", "_c", "_d", "_e", "_f", "_g", "_h")


class WV3Patches(Dataset):
    def __init__(self, path, expected_count):
        self.path = path
        self.count = expected_count
        self.handle = None
        with h5py.File(path, "r") as handle:
            for name, shape in DATA_SHAPES.items():
                if handle[name].shape != (expected_count, *shape):
                    raise ValueError(f"Unexpected {name} shape in {path}: {handle[name].shape}")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self.handle is None:
            self.handle = h5py.File(self.path, "r")
        return tuple(
            (
                torch.from_numpy(
                    np.asarray(self.handle[name][index], dtype=np.float32) / np.float32(2047)
                )
                for name in ("gt", "ms", "pan")
            )
        )


@torch.no_grad()
def initialize_direction_steps(model, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed + 1000)
    ranges = []
    for module in model.modules():
        kind = getattr(module, "bimamba_type", None)
        suffixes = SUFFIXES if kind == "v10" else SUFFIXES[:4] if kind == "v6" else ()
        for suffix in suffixes:
            projection = getattr(module, "dt_proj" + suffix)
            bound = module.dt_rank ** (-0.5)
            weights = torch.empty(projection.weight.shape).uniform_(
                -bound, bound, generator=generator
            )
            dt = (
                torch.empty(projection.bias.shape)
                .uniform_(math.log(0.001), math.log(0.1), generator=generator)
                .exp()
            )
            projection.weight.copy_(weights)
            projection.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            projection.bias._no_reinit = True
            ranges.append((float(dt.min()), float(dt.max())))
    if len(ranges) != 96:
        raise RuntimeError(f"Expected 96 active direction projections, initialized {len(ranges)}")
    return {
        "directions": len(ranges),
        "min_dt": min((x[0] for x in ranges)),
        "max_dt": max((x[1] for x in ranges)),
    }


def model_fingerprint(model):
    sha = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        sha.update(name.encode("utf-8"))
        sha.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def scan_digest():
    routes = _v10_scan_permutations(8, 64, 64, torch.device("cpu"))
    labels = torch.arange(8 * 64 * 64)
    if len(routes) != 8 or any((not torch.equal(idx[inv], labels) for idx, inv in routes)):
        raise ValueError("Invalid H8 permutation")
    return hashlib.sha256(routes[0][0].numpy().tobytes()).hexdigest()


def save_checkpoint(out, model, optimizer, config, step, validation_loss):
    state = {
        "config": config,
        "step": step,
        "validation_l1": validation_loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    target = out / f"step_{step:06d}.pt"
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_suffix(".pt.partial")
    with temporary.open("xb") as stream:
        torch.save(state, stream)
    temporary.rename(target)
    return target.name


@torch.no_grad()
def validate(model, patches, count, batch):
    model.eval()
    accumulator = 0.0
    loader = DataLoader(
        patches, batch_size=batch, sampler=list(range(count)), num_workers=0, pin_memory=True
    )
    for gt, ms, pan in loader:
        gt, ms, pan = (x.cuda(non_blocking=True) for x in (gt, ms, pan))
        accumulator += float(F.l1_loss(model(ms, pan), gt)) * len(gt)
    model.train()
    return accumulator / count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", dest="data_root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--steps", type=int, required=True, help="absolute target count of optimizer steps"
    )
    parser.add_argument("--resume", type=Path, help="checkpoint written by this training entry")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--val-count", type=int, default=1080)
    parser.add_argument("--val-every", type=int, default=2428 * 10)
    return parser.parse_args()


def main():
    args = parse_args()
    effective_batch = 4
    if args.steps < 1 or not 1 <= args.val_count <= 1080 or args.val_every < 1:
        raise ValueError("Invalid training or validation budget")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = args.out.resolve()
    paths = {name: args.data_root / name for name in DATA_HASHES}
    for name, path in paths.items():
        if sha256(path) != DATA_HASHES[name]:
            raise ValueError(f"Dataset SHA-256 mismatch: {path}")
    train = WV3Patches(paths["train_wv3.h5"], 9714)
    valid = WV3Patches(paths["valid_wv3.h5"], 1080)
    steps_per_epoch = len(train) // effective_batch
    out.mkdir(parents=True, exist_ok=False)
    model = ConvNet3D( )
    dt = initialize_direction_steps(model, args.seed)
    initial_hash = model_fingerprint(model)
    config = {
        "scan": "h8",
        "restoration": "strict",
        "layers": 6,
        "width": 88,
        "seed": args.seed,
        "dtype": "float32",
        "tf32": False,
        "tile": 64,
        "microbatch": args.microbatch,
        "effective_batch": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "code_sha256": {
            p.name: sha256(p)
            for p in [Path(__file__), Path(getfile(Mamba)), Path(getfile(ConvNet3D))]
        },
        "data_sha256": DATA_HASHES,
        "initial_model_sha256": initial_hash,
        "direction_init": dt,
        "scan_order_sha256": scan_digest(),
        "learning_rate": 0.0001,
        "lr_step_epochs": 120,
        "lr_decay": 0.5,
        "optimizer": "Adam",
        "objective": "RR L1",
    }
    model = model.cuda()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config["learning_rate"])
    step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if config != checkpoint["config"]:
            raise ValueError("Checkpoint experiment configuration differs")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        step = checkpoint["step"]
        del checkpoint
    if step >= args.steps:
        raise ValueError("Target steps must exceed checkpoint steps")
    start_step = step
    write_json(
        out / "config.json",
        {
            **config,
            "command": sys.argv,
            "validation_count": args.val_count,
            "validation_every": args.val_every,
            "data_paths": {k: str(v) for k, v in paths.items()},
            "start_step": step,
            "target_steps": args.steps,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
    )
    model.train()
    last_val = None
    timings = []
    max_allocated = max_reserved = 0
    first_parameter = model.raise_spe_dim[0].weight
    first_update_ready = False
    accumulation = effective_batch // args.microbatch
    with (out / "training.jsonl").open("x", encoding="utf-8", buffering=1) as log:
        while step < args.steps:
            epoch, position = divmod(step, steps_per_epoch)
            order = torch.randperm(
                len(train), generator=torch.Generator().manual_seed(args.seed + epoch)
            )
            indexes = order[position * effective_batch : steps_per_epoch * effective_batch].tolist()
            loader = iter(
                DataLoader(
                    train,
                    batch_size=args.microbatch,
                    sampler=indexes,
                    num_workers=0,
                    pin_memory=True,
                )
            )
            for group in optimizer.param_groups:
                group["lr"] = config["learning_rate"] * config["lr_decay"] ** (
                    epoch // config["lr_step_epochs"]
                )
            for _ in range(position, steps_per_epoch):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                sampled_losses = []
                if not first_update_ready:
                    previous = first_parameter.detach().clone()
                for _ in range(accumulation):
                    gt, ms, pan = (x.cuda(non_blocking=True) for x in next(loader))
                    loss = F.l1_loss(model(ms, pan), gt) / accumulation
                    sampled_losses.append(loss.detach())
                    loss.backward()
                objective = float(torch.stack(sampled_losses).sum())
                if not math.isfinite(objective):
                    raise FloatingPointError(f"Nonfinite training loss at step {step + 1}")
                gradient_norm = None
                if not first_update_ready:
                    gradient_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            trainable, float("inf"), error_if_nonfinite=True
                        )
                    )
                optimizer.step()
                if not first_update_ready:
                    if not gradient_norm or torch.equal(previous, first_parameter):
                        raise RuntimeError("First step did not update the backbone")
                    first_update_ready = True
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                step += 1
                peak = torch.cuda.max_memory_allocated()
                reserved = torch.cuda.max_memory_reserved()
                max_allocated = max(max_allocated, peak)
                max_reserved = max(max_reserved, reserved)
                if 5 < step - start_step <= 300:
                    timings.append(seconds)
                if step - start_step <= 5 or step % 25 == 0 or step == args.steps:
                    record = {
                        "step": step,
                        "epoch": epoch + 1,
                        "train_l1": objective,
                        "seconds": seconds,
                        "allocated_bytes": peak,
                        "reserved_bytes": reserved,
                    }
                    if gradient_norm is not None:
                        record["first_gradient_norm"] = gradient_norm
                    log.write(json.dumps(record) + "\n")
                    print(json.dumps(record), flush=True)
                if step % args.val_every == 0 or step == args.steps:
                    last_val = validate(model, valid, args.val_count, args.microbatch)
                    if not math.isfinite(last_val):
                        raise FloatingPointError("Nonfinite validation loss")
                    artifact = save_checkpoint(out, model, optimizer, config, step, last_val)
                    event = {"step": step, "validation_l1": last_val, "checkpoint": artifact}
                    log.write(json.dumps(event) + "\n")
                    print(json.dumps(event), flush=True)
                if step == args.steps:
                    break
    report = {
        "scan": "h8",
        "start_step": start_step,
        "step": step,
        "validation_count": args.val_count,
        "validation_l1": last_val,
        "initial_model_sha256": initial_hash,
        "checkpoint": f"step_{step:06d}.pt",
        "trainable_parameters": sum((p.numel() for p in trainable)),
        "peak_allocated_bytes": max_allocated,
        "peak_reserved_bytes": max_reserved,
        "median_step_seconds": float(np.median(timings)) if timings else None,
    }
    write_json(out / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
