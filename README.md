# SS3D-FMamba

SS3D-FMamba fuses a panchromatic image with a lower-resolution multispectral or hyperspectral image. It combines a 2D spatial branch, eight 3D Hilbert traversals and spectral attention.

| Dataset | Bands | Released epoch | Inference weights |
|---|---:|---:|---|
| WV3 | 8 | 140 | [WV3.pth](weights/WV3.pth) |
| Pavia | 102 | 130 | [Pavia.pth](weights/Pavia.pth) |
| Botswana | 145 | 130 | [Botswana.pth](weights/Botswana.pth) |
| WDC | 191 | 130 | [WDC.pth](weights/WDC.pth) |

The WV3 model is defined in [pan_model.py](pan_model.py) and the hyperspectral model in [hypan_model.py](hypan_model.py). Both use the scan module in [Mamba3D.py](Mamba3D.py).

## Environment

Run commands from the repository root on Linux with an NVIDIA GPU.

**Adjust the environment for your GPU.** The versions below describe the RTX 5090 D v2 reference machine. Other GPUs can use the same versions if supported. Check your GPU architecture and driver before selecting a [PyTorch CUDA build](https://pytorch.org/get-started/previous-versions/). When compiling extensions, also check that the local CUDA toolkit supports your GPU and is compatible with the selected PyTorch build.

| Component | RTX 5090 D v2 reference environment |
|---|---|
| Python / PyTorch | 3.12.3 / 2.8.0+cu129 (CUDA 12.9) |
| Mamba | 1.1.1 from [Vim](https://github.com/hustvl/Vim) revision `b9cf48f`, subdirectory `mamba-1p1p1` |
| causal-conv1d / Triton | 1.1.0 / 3.4.0 |
| NumPy / SciPy / h5py / einops | 1.26.4 / 1.14.1 / 3.14.0 / 0.8.1 |

The installation example uses the reference PyTorch wheel. Adapt the Python and PyTorch commands as needed. The requirements file leaves the general Python dependencies unpinned.

~~~bash
nvidia-smi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
(cd weights && sha256sum -c SHA256SUMS)
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.version.cuda)"
nvcc --version
~~~

### Building the CUDA extensions for another GPU

Install `causal-conv1d` and the Vim-compatible `mamba-ssm` in the same environment. Both extensions on the reference machine were built from source with `-gencode arch=compute_120,code=sm_120`. This flag targets compute capability 12.0. Check the capability reported above or consult [NVIDIA's GPU table](https://developer.nvidia.com/cuda-gpus).

| Example GPU | Compute capability | Example NVCC target |
|---|---|---|
| RTX 3090 | 8.6 | `arch=compute_86,code=sm_86` |
| RTX 4080 SUPER / RTX 4090 | 8.9 | `arch=compute_89,code=sm_89` |
| RTX 5090 D v2 | 12.0 | `arch=compute_120,code=sm_120` |

If the extension builds hard-code a target in `setup.py`, adjust the [NVCC flags](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html) for **both** extensions before compiling. Rebuild if the existing binaries do not support your GPU or PyTorch environment. Changing GPU alone does not require changing the model weights or Python package versions. Preserve the Vim scan API when selecting another build.

[Mamba3D.py](Mamba3D.py) imports two scan functions directly. Check both functions before running any model entry point. No replacement of installed Python files is needed.

~~~bash
python -c "import torch; from causal_conv1d import causal_conv1d_fn; from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn_no_out_proj; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
python verify.py
python verify.py --cuda
~~~

[verify.py](verify.py) checks strict weight loading, inverse permutations and reversed routes. Even the CPU checks import the extension. The optional CUDA check also runs a forward and backward pass on a random tile per dataset.

## Data

### Test data downloads

- **Multispectral pansharpening (WV3)** — Download both the reduced-resolution (RR) and full-resolution (FR) WorldView-3 test sets in HDF5 format from [PanCollection](https://liangjiandeng.github.io/PanCollection.html).
- **Hyperspectral pansharpening (Pavia, Botswana, WDC)** — Follow the download links in [HyperPanCollection](https://github.com/liangjiandeng/HyperPanCollection.git) for Pavia Center, Botswana and Washington DC Mall. Extract the corresponding test HDF5 files.

### File layout

For inference, only the test files listed below are required. All arrays use NCHW order. PAN has four times the MS height and width.

| Directory | Training and validation files | Test files |
|---|---|---|
| `data/WV3` | `train_wv3.h5`, `valid_wv3.h5` | `test_wv3_multiExm1.h5` (RR), `test_wv3_OrigScale_multiExm1.h5` (FR) |
| `data/Pavia` | `Train_Pavia.h5`, `Valid_Pavia.h5` | `Test_Pavia.h5` |
| `data/Botswana` | `Train_Botswana.h5`, `Valid_Botswana.h5` | `Test_Botswana.h5` |
| `data/WDC` | `Train_WDC.h5`, `Valid_WDC.h5` | `Test_WDC.h5` |

WV3 uses 11-bit digital numbers for `ms` and `pan`, plus `gt` for training and validation. The two training inputs contain 9,714 and 1,080 patches. [train_pan.py](train_pan.py) checks the entire HDF5 file before training. Recompression or changes to metadata can fail this check even when arrays are identical. Keep the original files and compare their digests with the expected values below.

~~~bash
(cd data/WV3 && sha256sum train_wv3.h5 valid_wv3.h5)
~~~

~~~text
f9e7ec381390ff36ddffd0714df7af07a3c5f456078b219a25f3e18372228f82  train_wv3.h5
ba883e57408d1f3c2263cc2818a9fbbf2dbe8e62554c531288f9e8bf9f59dc87  valid_wv3.h5
~~~

Hyperspectral inputs use normalized `MS` and `PAN`, plus `GT` for training and validation. Expected training/validation counts are 1,512/168 for Pavia, 799/89 for Botswana and 921/103 for WDC. Training patches use 16 × 16 MS and 64 × 64 PAN.

## Inference

Run [test.py](test.py) for the dataset you want to evaluate. It automatically loads the corresponding checkpoint from `weights/`. The WV3 command processes both RR and FR.

~~~bash
python test.py WV3 --data-dir data/WV3
python test.py Pavia --data-dir data/Pavia
python test.py Botswana --data-dir data/Botswana
python test.py WDC --data-dir data/WDC
~~~

Use `--weights PATH` for a compatible checkpoint or `--out DIR` to change the output root. The default is `results/DATASET`. Repeated runs append a timestamp. Each directory includes `SHA256SUMS`. Predictions are clipped to [0, 1].

| Dataset | MAT files | Variable and shape |
|---|---|---|
| WV3 RR | `rr_00.mat` through `rr_19.mat` | `sr`, 256 × 256 × 8 |
| WV3 FR | `fr_01.mat` through `fr_20.mat` | `sr`, 512 × 512 × 8 |
| Pavia | `SS3D_FMamba.mat` | `output`, 2 × 400 × 400 × 102 |
| Botswana | `SS3D_FMamba.mat` | `output`, 4 × 128 × 128 × 145 |
| WDC | `SS3D_FMamba.mat` | `output`, 4 × 128 × 128 × 191 |

## Training

Use [train_pan.py](train_pan.py) for WV3 and [train_hypan.py](train_hypan.py) for Pavia, Botswana and WDC. Choose a fresh output directory for each run.

~~~bash
python train_pan.py --data-dir data/WV3 --out runs/wv3 --steps 388480 --val-every 24280

python train_hypan.py --dataset Pavia --data-dir data/Pavia --out runs/pavia --epochs 200
python train_hypan.py --dataset Botswana --data-dir data/Botswana --out runs/botswana --epochs 200
python train_hypan.py --dataset WDC --data-dir data/WDC --out runs/wdc --epochs 200
~~~

Both protocols use seed 1, FP32 and disabled TF32. WV3 uses six stages, width 88, L1 loss and effective batch size four. Each epoch has 2,428 updates. The command trains for 160 epochs. Epoch 140 corresponds to `step_339920.pt`.

Hyperspectral training uses four stages, spectral/spatial widths 32/24, batch size one and L1 plus 3 × 10⁻⁵ times ERGAS. Activation checkpointing defaults to four stages. The commands train for 200 epochs. For the released epoch use `weights/epoch_130.pth` inside the run directory. The validation minimum in `selected.json` may occur at a different epoch.

## License

**Source code.** SS3D-FMamba is licensed under the [GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`). See [NOTICE](NOTICE) for third-party credits and license texts.

**Pretrained weights.** The four checkpoints are covered by a [separate license](weights/LICENSE). You may use them for inference, evaluation, reproduction and fine-tuning in noncommercial research and teaching. Commercial use or redistribution of the original or adapted weights requires separate permission from the relevant rights holders.

## Citation

If you use SS3D-FMamba in your research, please cite the manuscript below. The same citation is available in [CITATION.cff](CITATION.cff).

~~~bibtex
@unpublished{yu2026ss3dfmamba,
  author = {Yu, Haiyang and Cao, Zi-Han and Ding, Yiheng and Deng, Liang-Jian and Vivone, Gemine},
  title  = {{SS3D-FMamba}: A Spatial-Spectral {3D} {Mamba} Framework for Remote Sensing Image Sharpening},
  year   = {2026},
  note   = {Unpublished manuscript}
}
~~~
