# Training & Model Fitting

This directory holds the training and fitting scripts for the detector and cutter models.

## Cutter models (`frame.json`, `gate.json`)

`fit_cutter.py` fits the logistic framing model (does a candidate box frame one character?) and
acceptance gate (should a transcribed placement be kept?) on annotated pages:

```sh
uv run python training/fit_cutter.py collect --bench path/to/cut-bench --split val
uv run python training/fit_cutter.py fit --bench path/to/cut-bench --out training/out
uv run python training/fit_cutter.py measure --bench path/to/cut-bench --models training/out --split test
```

## Character detector (`detector.onnx`)

`train_detector.py` trains the class-agnostic RT-DETR ResNet-18 detector over 1024×1024 tiles, and
`export_onnx.py` exports the trained checkpoint to ONNX:

```sh
uv run --group train python training/train_detector.py --config training/detector.yaml
uv run --group train python training/export_onnx.py <checkpoint> detector.onnx
uv run --group train python training/sweep_nms.py <checkpoint>
```

## Specialized dictionary headword detector (`couvreur_headword_v3.onnx`)

`training/couvreur/` trains a compact 1-class stride-4 ResNet-18 FPN detector for mixed-script
movable-type dictionaries (see `docs/specialized-headword-cutter.md` and
`benchmarks/data/couvreur-1911-headwords.json`):

```sh
uv run --group train python -m training.couvreur.train dataset_v3.json couvreur_headword_v3.safetensors --steps 2000
uv run --group train python -m training.couvreur.export_onnx couvreur_headword_v3.safetensors couvreur_headword_v3.onnx
```
