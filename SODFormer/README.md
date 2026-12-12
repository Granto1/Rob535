# SODFormer reproduction

Follow [upstream SODFormer](https://github.com/dianzl/SODFormer) to install dependencies and compile its deformable attention CUDA extension. Obtain the trusted original `sodformer.pth` checkpoint. The recovered adapter loads checkpoint arguments, uses the original transforms and event-image rendering, and computes COCO bbox AP from raw PKU-H5 recordings.

```bash
git clone https://github.com/dianzl/SODFormer.git
cd SODFormer
# Activate the dedicated upstream environment and build its CUDA ops.
python -m pip install h5py hdf5plugin pycocotools
cp "$PROJECT_ROOT/SODFormer/eval_sodformer_h5.py" .
# Place checkpoint at checkpoints/sodformer.pth, or supply another path.
```

The recovered trial command (32 frames per recording, first target skipped to match EFH T8 indexing):

```bash
python -u eval_sodformer_h5.py --root "$PKU_ROOT" \
  --checkpoint checkpoints/sodformer.pth --limit-per-sequence 32 \
  --skip-first --out results/pku_trial
```

For a full evaluation, omit the limit (defaults to zero) and use a fresh output directory:

```bash
python -u eval_sodformer_h5.py --root "$PKU_ROOT" \
  --checkpoint checkpoints/sodformer.pth --skip-first --out results/pku_full
```

The latter is the full-run command inferred from the recovered script and trial, not a recovered full-run terminal command. Verify against the original final run. The trial confirmed 44 recordings, 8 reference frames, event-image representation, 300 queries, and input shape (1,3,352,468). The script caches predictions and writes `metrics.json`; use separate output directories for different settings. `run_config.json` contains local paths; sanitize before publishing. Only load trusted checkpoints because PyTorch deserialization may execute code.
