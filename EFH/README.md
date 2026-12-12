# EFH reproduction

Follow [upstream EFH](https://github.com/zhangcj13/EFH) for its dependencies, submodules, and pretrained RsHNet checkpoint. The recovered adapter processes raw PKU-H5 directly instead of generating a separate converted dataset.

```bash
git clone --recursive https://github.com/zhangcj13/EFH.git
cd EFH
git submodule update --init --recursive
# Activate the dedicated environment installed following upstream instructions.
python -m pip install h5py hdf5plugin
cp "$PROJECT_ROOT/EFH/eval_pku_h5.py" .
cp "$PROJECT_ROOT/EFH/visualize_efh_pku.py" .
```

Place the authors' trusted checkpoint at the relative path expected by the evaluator:

```text
YOLOX_outputs/RsHN_PKUSOD/RsHNet/resnet34t/TS8_RSR_CDFNFPN_hwMosaic_kk975/best_ckpt.pth
```

The evaluator uses `configs/PKUSOD/cfg_RsHN.py`, strict checkpoint loading, CUDA inference, batch size 1, BGR frame order by default, and 8 simulation steps (4.85 ms per bin). Frame channel order was not independently verified. Run from the upstream repository root:

```bash
# Real-data smoke test
python -u eval_pku_h5.py --root "$PKU_ROOT" --limit-per-condition 1 --steps 8 --smoke-only
# Small trial
python -u eval_pku_h5.py --root "$PKU_ROOT" --limit-per-condition 128 --batch-size 1 --steps 8
# Full evaluation
set -o pipefail
python -u eval_pku_h5.py --root "$PKU_ROOT" --batch-size 1 --steps 8 2>&1 | tee efh_pku_full.log
# Optional visualization
python -u visualize_efh_pku.py --root "$PKU_ROOT" --condition all --frames 300 --step 8 --out videos/efh
```

## CUDA extension troubleshooting

The DAGr extension may need rebuilding. Use a CUDA toolkit compatible with the installed PyTorch build and a supported C/C++ compiler. Inspect `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"` before choosing build settings.

If the CUDA toolkit and compiler are installed inside the active Conda environment, the following is an example; otherwise use their actual installation paths. Set `CC` and `CXX` to your compatible compiler executables if needed. Avoid hard-coding a GPU architecture from another machine.

```bash
export CUDA_HOME="$CONDA_PREFIX" # only if toolkit lives here
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST=$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
export MAX_JOBS=2 # adjust for available RAM
# If needed: export CUDAHOSTCXX="$CXX"
python -m pip install -e libs/dagr --no-build-isolation
```

If dependency resolution requires a constraints file, use a verified compatible lock from the actual environment. The original project-specific constraints file was not recovered; this command is guidance, not a tested replacement for that lock. Do not upgrade a working environment blindly.
