"""Export a trained CouvreurHeadwordDetector .safetensors checkpoint to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from .model import FORMAT, TARGET_WIDTH, CouvreurHeadwordDetector


def export(checkpoint: Path, out_onnx: Path) -> None:
    with safe_open(checkpoint, framework="pt", device="cpu") as archive:
        meta = archive.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"Unexpected checkpoint format: {meta.get('format')}")
        model = CouvreurHeadwordDetector(pretrained=False)
        model.load_state_dict({k: archive.get_tensor(k) for k in list(archive.keys())})
    model.eval()
    dummy = torch.zeros(1, 3, 1440, TARGET_WIDTH, dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        input_names=["image"],
        output_names=["pred"],
        dynamic_axes={"image": {2: "height", 3: "width"}, "pred": {2: "feat_h", 3: "feat_w"}},
        opset_version=18,
        dynamo=False,
    )
    print(f"Exported ONNX to {out_onnx} ({out_onnx.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out_onnx", type=Path)
    args = ap.parse_args()
    export(args.checkpoint, args.out_onnx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
