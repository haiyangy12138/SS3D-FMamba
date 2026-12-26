import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import savemat

from utils import predict, recipe


@torch.inference_mode()
def infer_hsi(name, d, out, model):
    with h5py.File(d / ("Test_" + name + ".h5"), "r") as f:
        ms = torch.from_numpy(np.asarray(f["MS"], dtype=np.float32))
        pan = torch.from_numpy(np.asarray(f["PAN"], dtype=np.float32))
    n, c = ms.shape[:2]
    side = pan.shape[-1]
    assert (n, side, c) == {
        "Pavia": (2, 400, 102),
        "Botswana": (4, 128, 145),
        "WDC": (4, 128, 191),
    }[name]
    starts, windows, axis, _ = recipe(side)
    norm = (axis[:, None] * axis[None, :])[..., None]
    result = np.zeros((n, side, side, c), dtype=np.float32)
    for k in range(n):
        for i, y in enumerate(starts):
            for j, x in enumerate(starts):
                a = ms[k : k + 1, :, y // 4 : y // 4 + 16, x // 4 : x // 4 + 16].contiguous().cuda()
                b = pan[k : k + 1, :, y : y + 64, x : x + 64].contiguous().cuda()
                tile = model(a, b)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                assert tile.shape == (64, 64, c) and np.isfinite(tile).all()
                result[k, y : y + 64, x : x + 64] += (
                    tile * (windows[i, :, None] * windows[j, None, :])[..., None]
                )
        result[k] /= norm
        print(name, "scene", k + 1, "/", n, flush=True)
    f = out / "SS3D_FMamba.mat"
    savemat(f, dict(output=result.clip(0, 1)), do_compression=True)


@torch.inference_mode()
def infer_wv3(d, out, model):

    def forward(ms, pan):
        return (
            model(torch.from_numpy(ms)[None].cuda(), torch.from_numpy(pan)[None].cuda())[0]
            .cpu()
            .numpy()
        )

    for split, filename in [
        ("rr", "test_wv3_multiExm1.h5"),
        ("fr", "test_wv3_OrigScale_multiExm1.h5"),
    ]:
        with h5py.File(d / filename, "r") as h:
            side = 256 if split == "rr" else 512
            if h["pan"].shape != (20, 1, side, side) or h["ms"].shape != (
                20,
                8,
                side // 4,
                side // 4,
            ):
                raise ValueError(f"Check the WV3 split and NCHW shapes in {filename}")
            for i in range(20):
                sr, geometry = predict(forward, h["ms"][i], h["pan"][i], 16)
                assert geometry["tile_count"] == (25 if split == "rr" else 121)
                number = i + int(split == "fr")
                savemat(out / f"{split}_{number:02d}.mat", {"sr": sr}, do_compression=True)
                print("WV3", split, "scene", i + 1, "/", 20, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("WV3", "Botswana", "Pavia", "WDC"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    name = args.dataset
    torch.manual_seed(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if name == "WV3":
        from pan_model import ConvNet3D

        model = ConvNet3D( )
    else:
        from hypan_model import ConvNet3D

        model = ConvNet3D(
            spectral_dim={"Botswana": 145, "Pavia": 102, "WDC": 191}[name],
            spe_channel=32,
            spa_channel=24,
        )
    weights = args.weights or Path(__file__).parent / "weights" / f"{name}.pth"
    obj = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(obj.get("model", obj.get("state_dict", obj)), strict=True)
    model.cuda().eval()
    out = args.out / name
    if out.exists():
        out = out.with_name(name + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    if name == "WV3":
        infer_wv3(args.data_dir, out, model)
    else:
        infer_hsi(name, args.data_dir, out, model)
    with (out / "SHA256SUMS").open("x") as fp:
        for f in sorted(out.glob("*.mat")):
            with f.open("rb") as stream:
                print(hashlib.file_digest(stream, "sha256").hexdigest(), f.name, sep="  ", file=fp)
    print("READY", out)


if __name__ == "__main__":
    main()
