"""Train the specialized Couvreur (1911) headword-only Hanzi detector on CUDA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from torchvision.ops import nms

from .model import FORMAT, PITCH, STRIDE, TARGET_WIDTH, CouvreurHeadwordDetector

WINDOW = 512
BATCH = 8


def normalize_page(image: Image.Image) -> tuple[np.ndarray, float]:
    """Resize page to fixed TARGET_WIDTH so headwords have uniform ~PITCH px size."""
    scale = TARGET_WIDTH / image.width
    size = (TARGET_WIDTH, round(image.height * scale))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    rgb = cv2.resize(np.asarray(image.convert("RGB")), size, interpolation=method)
    return rgb, scale


class PagePool:
    """Pack normalized pages and headword boxes on GPU for fast random-crop training."""

    def __init__(self, records: list[dict], device: str) -> None:
        pixels, targets, index = [], [], []
        offset = 0
        for rec in records:
            with Image.open(rec["image"]) as im:
                rgb, scale = normalize_page(im)
            h, w = rgb.shape[:2]
            boxes = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4) * scale
            pixels.append(torch.as_tensor(rgb.reshape(-1, 3), device=device))
            targets.append(torch.as_tensor(boxes, device=device))
            index.append((offset, w, h, len(boxes)))
            offset += w * h
        self.index = torch.tensor(index, device=device)
        self.pixels = torch.cat(pixels)
        self.boxes = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=-1.0)
        self.device = device
        self.records = records

    def draw(self, n: int, augment: bool) -> tuple[torch.Tensor, torch.Tensor]:
        def rand(*shape: int) -> torch.Tensor:
            return torch.rand(*shape, device=self.device)

        pages = torch.randint(len(self.index), (n,), device=self.device)
        offset, width, height, count = self.index[pages].T
        boxes = self.boxes[pages]
        focus_ids = (rand(n) * count.clamp_min(1)).long()
        focus = boxes[torch.arange(n, device=self.device), focus_ids]
        center = (focus[:, :2] + focus[:, 2:4]) / 2

        scale = torch.ones((n, 1), device=self.device)
        if augment:
            scale = torch.exp2((2 * rand(n, 1) - 1) * 0.30)  # ~0.81x..1.23x

        origin = center - (0.12 + 0.76 * rand(n, 2)) * WINDOW / scale
        # 30% of windows sample anywhere on the page (hard negatives: Latin, inline Hanzi, drawings, headers).
        bg_mask = rand(n) < 0.30
        background = rand(n, 2) * self.index[pages, 1:3] - WINDOW / (2 * scale)
        origin = torch.where(bg_mask[:, None], background, origin)

        axis = (torch.arange(WINDOW, device=self.device) + 0.5) / scale
        x = (axis + origin[:, 0:1]).floor().long()
        y = (axis + origin[:, 1:2]).floor().long()
        valid = ((x >= 0) & (x < width[:, None]))[:, None, :] & ((y >= 0) & (y < height[:, None]))[:, :, None]
        ids = offset[:, None, None] + y[:, :, None] * width[:, None, None] + x[:, None, :]
        rgb = self.pixels[ids.masked_fill(~valid, 0)].masked_fill(~valid[..., None], 255)
        image = rgb.permute(0, 3, 1, 2).float() / 255.0

        if augment:
            # Faint ink, slight bleed-through, paper tint & noise.
            image = (1.0 - (1.0 - image) * (0.60 + 0.55 * rand(n, 1, 1, 1))).clamp_min(0.0)
            image = image - 0.08 * rand(n, 1, 1, 1) * (1.0 - image.flip(3))
            gain = 0.90 + 0.14 * rand(n, 1, 1, 1) + 0.06 * rand(n, 3, 1, 1)
            image = (image * gain + torch.randn_like(image) * 0.015).clamp(0.0, 1.0)

        mid = ((boxes[:, :, :2] + boxes[:, :, 2:4]) / 2 - origin[:, None]) * scale[:, None] / STRIDE
        size = (boxes[:, :, 2:4] - boxes[:, :, :2]) * scale[:, None] / PITCH
        side = WINDOW // STRIDE
        cell = mid.floor()
        valid_box = boxes[:, :, 0] >= 0
        inside = ((mid >= 0) & (mid < side)).all(-1) & valid_box

        location = (cell[:, :, 0] + cell[:, :, 1] * side).long().masked_fill(~inside, side * side)
        slots = torch.full((n, side * side + 1), boxes.size(1), device=self.device, dtype=torch.long)
        order = torch.arange(boxes.size(1), device=self.device).expand_as(location)
        slots.scatter_reduce_(1, location, order, "amin")

        hit = valid_box.float().unsqueeze(-1)
        label = torch.cat([hit, mid - cell - 0.5, size], dim=2)
        chosen = F.pad(label, (0, 0, 0, 1)).gather(1, slots[:, :-1, None].expand(-1, -1, 5))
        return image, chosen.reshape(n, side, side, 5).permute(0, 3, 1, 2)


def giou_loss(pred: torch.Tensor, truth: torch.Tensor, *, clipping_weight: float = 2.5) -> torch.Tensor:
    def corners(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mid = t[:, :2] * (STRIDE / PITCH)
        half = t[:, 2:4] * 0.5
        return mid - half, mid + half

    def area(delta: torch.Tensor) -> torch.Tensor:
        return delta[:, 0] * delta[:, 1]

    a, b = corners(pred)
    c, d = corners(truth)
    inter = area((torch.minimum(b, d) - torch.maximum(a, c)).clamp_min(0))
    union = area(b - a) + area(d - c) - inter
    cover = area(torch.maximum(b, d) - torch.minimum(a, c))
    giou = inter / union.clamp_min(1e-6) - (cover - union) / cover.clamp_min(1e-6)
    clipped = 1.0 - inter / area(d - c).clamp_min(1e-6)
    inward = torch.maximum(a - c, d - b).clamp_min(0)
    worst = (inward / (d - c).clamp_min(1e-6)).amax(1)
    return 1.0 - giou + clipping_weight * (clipped + worst)


def compute_loss(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    hit = target[:, 0]
    logit = output[:, 0] - 3.0
    near = F.max_pool2d(hit, 3, 1, 1) - hit
    bce = F.binary_cross_entropy_with_logits(logit, hit, reduction="none")
    focal = (hit - logit.sigmoid()).square() * bce
    center = focal * (1.0 + 0.5 * hit - 0.65 * near)
    box = giou_loss(output[:, 1:5], target[:, 1:5], clipping_weight=2.5)
    offset = F.smooth_l1_loss(output[:, 1:3], target[:, 1:3], reduction="none", beta=0.15).sum(1)
    geometry = 0.4 * offset + 1.4 * box
    return center.sum() / hit.sum().clamp_min(1) + (geometry * hit).sum() / hit.sum().clamp_min(1)


@torch.inference_mode()
def evaluate_pages(
    model: CouvreurHeadwordDetector, records: list[dict], device: str, threshold: float = 0.45
) -> dict:
    """Measure exact page-level Precision, Recall, F1, and mean IoU on validation pages."""
    model.eval()
    tp = fp = fn = 0
    ious: list[float] = []
    for rec in records:
        with Image.open(rec["image"]) as im:
            rgb, scale = normalize_page(im)
            w_orig, h_orig = im.size
        inp = torch.as_tensor(rgb, device=device).permute(2, 0, 1)[None].float() / 255.0
        out = model(inp)[0]
        scores = (out[0] - 3.0).sigmoid()
        ys, xs = (scores >= threshold).nonzero(as_tuple=True)
        if len(xs):
            vals = out[:, ys, xs].T
            mid = (torch.stack([xs, ys], 1) + 0.5 + vals[:, 1:3]) * STRIDE
            half = vals[:, 3:5] * (PITCH / 2.0)
            corners = torch.cat([mid - half, mid + half], dim=1) / scale
            corners[:, [0, 2]] = corners[:, [0, 2]].clamp(0, w_orig)
            corners[:, [1, 3]] = corners[:, [1, 3]].clamp(0, h_orig)
            keep = nms(corners, scores[ys, xs], 0.35)
            preds = corners[keep].cpu().numpy()
        else:
            preds = np.zeros((0, 4), dtype=np.float32)

        gts = np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
        matched_gt: set[int] = set()
        for p in preds:
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if j in matched_gt:
                    continue
                ix0, iy0 = max(p[0], g[0]), max(p[1], g[1])
                ix1, iy1 = min(p[2], g[2]), min(p[3], g[3])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                if inter <= 0:
                    continue
                ua = (p[2] - p[0]) * (p[3] - p[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
                iou = inter / max(ua, 1e-6)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.50 and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
                ious.append(best_iou)
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    prec = tp / max(tp + fp, 1)
    rec_val = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_val / max(prec + rec_val, 1e-9)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec_val, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
    }


def train(dataset_json: Path, checkpoint: Path, steps: int = 1200) -> dict:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    device = "cuda"

    data = json.loads(dataset_json.read_text(encoding="utf-8"))
    train_recs = [r for r in data["pages"] if r["split"] == "train"]
    val_recs = [r for r in data["pages"] if r["split"] == "val"]
    print(f"Loading {len(train_recs)} train pages and {len(val_recs)} val pages...", flush=True)

    train_pool = PagePool(train_recs, device)
    model = CouvreurHeadwordDetector(pretrained=True).to(device, memory_format=torch.channels_last)

    rates = [2e-4, 1e-3, 1e-3]
    optimizer = torch.optim.AdamW(
        [{"params": m.parameters()} for m in (model.backbone, model.lateral, model.output)],
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rates, total_steps=steps, pct_start=0.1)

    best_f1 = -1.0
    best_metrics: dict = {}
    t0 = time.time()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for step in range(1, steps + 1):
        model.train()
        image, target = train_pool.draw(BATCH, augment=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cost = compute_loss(model(image), target)
        cost.backward()
        optimizer.step()
        schedule.step()

        if step % 150 == 0 or step == steps:
            metrics = evaluate_pages(model, val_recs, device)
            elapsed = time.time() - t0
            print(
                f"step {step:4d}/{steps} | loss={cost.item():.4f} | "
                f"val P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"F1={metrics['f1']:.4f} mIoU={metrics['mean_iou']:.4f} "
                f"(TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']}) | {elapsed:.1f}s",
                flush=True,
            )
            if metrics["f1"] > best_f1 or (
                metrics["f1"] == best_f1 and metrics["mean_iou"] > best_metrics.get("mean_iou", 0.0)
            ):
                best_f1 = metrics["f1"]
                best_metrics = {**metrics, "step": step}
                state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
                save_file(
                    state,
                    checkpoint,
                    metadata={
                        "format": FORMAT,
                        "target_width": str(TARGET_WIDTH),
                        "pitch": str(PITCH),
                        "step": str(step),
                        "val_f1": str(metrics["f1"]),
                        "val_miou": str(metrics["mean_iou"]),
                    },
                )
    return best_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    best = train(args.dataset, args.checkpoint, steps=args.steps)
    print("BEST:", json.dumps(best))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
