# Specialized Book-Specific Headword Cutters

When cutting a large movable-type dictionary whose pages mix large Hanzi headwords (字頭) with
Latin glosses, small inline Hanzi, section letters, and woodcut illustrations, a general
whole-page character detector catches everything—including body text and drawings. Training a
compact **single-class stride-4 ResNet-18 FPN center+box detector** specifically for one book
takes under one minute on a single GPU and reaches near-100% precision and recall on headwords
alone.

## Reference case: Couvreur (1911)

- **Book:** Séraphin Couvreur, *Dictionnaire classique de la langue chinoise* (3rd ed., Ho Kien
  Fou, Imprimerie de la Mission Catholique, 1911), public domain (`dictionnairecla00couv` on
  Internet Archive, 1,054 body pages `leaf 17`–`1070`, native ~3478×5007 RGB scans).
- **Target:** Strictly the large movable-type Hanzi headwords (~120×121 px native) in 3-column
  reading order (single headwords, vertical variant stacks, and horizontal variant rows),
  excluding all French/Latin text, inline small Hanzi, giant section letters (`A`–`Z`),
  illustrations, diagrams, front matter, and the back radical index (*Table des lettres*).

## 3-stage methodology

1. **Stroke-width bootstrap (`training/couvreur/bootstrap.py`)**
   - Sample 30 evenly spaced body pages (24 train, 6 held-out val).
   - Separate the 3 columns via vertical divider rules, compute the Euclidean distance transform
     (`cv2.distanceTransform`) to isolate thick ~24pt headword strokes from thin 9pt Latin/inline
     Hanzi, merge split-radical components within a glyph envelope, and chain horizontal variant
     rows starting from each column's left edge.
2. **Visual GT audit and hard-negative mining (`v1 → v2 → v3`)**
   - Train a baseline detector (`v1`) on 512×512 random crops from pages normalized to 1024 px
     wide (30% whole-page background windows, focal center loss + GIoU loss with clipping
     penalty `clipping_weight=2.5` + Smooth L1 center offset).
   - Run `v1` across the entire 1,054-page book, inspect the lowest-scoring crops (`score`
     0.45–0.52), and add the hardest negative pages (illustrations, palace floorplans, 9-grid
     diagrams, giant section letters, title banners, and inline Latin+Hanzi pairs) to training
     with only genuine headwords labeled.
   - Audit all original training/validation boxes against model disagreements to remove any
     polluted bootstrap labels and add missed headwords (`v3`: 40 train + 6 val = 46 pages,
     1,110 verified headword boxes).
3. **Single-pass ONNX inference (`glyph-cutter headwords`)**
   - Export the best checkpoint to a single self-contained ONNX file (`couvreur_headword_v3.onnx`,
     45.3 MB, opset 18).
   - At inference, resize each page to `TARGET_WIDTH = 1024` (one forward pass per page, no
     tiling seams), decode stride-4 centers and boxes back to native pixel coordinates, apply NMS,
     sort in 3-column reading order, and cut padded square crops.

## Measured progression (Couvreur 1911)

| Iteration | Train / Val pages | Val P / R / F1 (168 val boxes) | Full-book crops (1,054 pp) | `lowest_40` pure Hanzi | `lowest_40` Latin / drawings / inline |
|---|---:|---|---:|---:|---:|
| **v1** (bootstrap) | 24 / 6 | 0.994 / 0.988 / 0.991 | 25,126 | 33 / 40 | 1 / 2 / 4 |
| **v2** (+7 hard-neg pages) | 31 / 6 | 0.994 / 0.988 / 0.991 | 25,082 | 26 / 40 | 2 / 4 / 8 |
| **v3** (clean 16 GT + 9 hard-neg) | **40 / 6** | **1.000 / 1.000 / 1.000** | **25,073** | **40 / 40** | **0 / 0 / 0** |

The single 0-crop page across all 1,054 body pages (`leaf 215`, printed p. 199) is a genuine
continuation page with no headwords.

## Usage

```sh
uv run glyph-cutter fetch --specialist couvreur
uv run glyph-cutter headwords scans/ --specialist couvreur --out crops/couvreur
```

## Reproducing the training data and model

The 46 visually verified pages and 1,110 headword boxes live in
`benchmarks/data/couvreur-1911-headwords.json` (public domain, referencing Internet Archive
`dictionnairecla00couv` leaf numbers and IIIF URLs), and the benchmark metrics live in
`benchmarks/results/couvreur-1911-headwords.json`. Training scripts live under
`training/couvreur/`.
