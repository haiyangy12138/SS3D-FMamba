"""Check strict loading and optionally run a CUDA forward and backward pass."""

import argparse
from pathlib import Path

import torch

from hypan_model import ConvNet3D as HSI
from Mamba3D import _v10_scan_permutations
from pan_model import ConvNet3D as WV3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda", action="store_true", help="Also test gradients on one synthetic tile per dataset"
    )
    args = parser.parse_args()
    torch.manual_seed(1)
    for name, c in [("WV3", 8), ("Botswana", 145), ("Pavia", 102), ("WDC", 191)]:
        model = WV3( ) if name == "WV3" else HSI(spectral_dim=c)
        f = Path(__file__).parent / "weights" / f"{name}.pth"
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True), strict=True)
        pairs = _v10_scan_permutations(c, 64, 64, torch.device("cpu"))
        assert len(pairs) == 8
        for i, (order, inv) in enumerate(pairs):
            assert torch.equal(order[inv], torch.arange(c * 64 * 64))
            if i >= 4:
                assert torch.equal(order, pairs[i - 4][0].flip(0))
        if args.cuda:
            model.cuda().train()
            pred = model(
                torch.rand(1, c, 16, 16, device="cuda"), torch.rand(1, 1, 64, 64, device="cuda")
            )
            assert pred.shape == (1, c, 64, 64) and torch.isfinite(pred).all()
            pred.abs().mean().backward()
            for key, p in model.named_parameters():
                if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all()):
                    raise ValueError(key)
            del pred
        print(name, sum(p.numel() for p in model.parameters()), "OK")
        del model


if __name__ == "__main__":
    main()
