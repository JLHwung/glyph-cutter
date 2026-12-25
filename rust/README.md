# glyph-cutter in Rust

A port of the `glyph-cutter` command line to Rust. It takes the same commands and options, reads the same
models, and writes the same `manifest.jsonl`, `run.json`, `layout.jsonl` and crops as the Python package in
[`src/glyph_cutter`](../src/glyph_cutter). It builds to one program that needs no Python, OpenCV or ONNX
Runtime installed.

The Python package stays the reference: [training](../training/README.md) and the
[benchmarks](../benchmarks/README.md) use it, and this port is checked against it.

## Build

You need Rust 1.92 or later, a C and C++ compiler, CMake, make and libclang, and NASM on x86-64.

```sh
cd rust
cargo build --release
./target/release/glyph-cutter fetch      # about 200 MB of model weights
./target/release/glyph-cutter cut book.pdf --out crops/book
```

Build in this directory. [`.cargo/config.toml`](.cargo/config.toml) sets a compiler flag that keeps two
JPEG libraries apart, and the build stops with an explanation if the flag is missing. To install from
elsewhere, set it yourself:

```sh
CFLAGS=-DFZ_HIDE_INTERNAL_JPEG cargo install --git https://github.com/mkpoli/glyph-cutter glyph-cutter
```

| Feature | Meaning |
| --- | --- |
| `pdf` (default) | read PDFs with MuPDF. MuPDF is AGPL-3.0: see [Licences](#licences) |
| `cuda` | run the models on an NVIDIA GPU with `--device auto` or `cuda` |

The `cuda` build needs CUDA 13 and cuDNN 9 on the library path. Where a model cannot run on the GPU, the
command says why and uses the CPU.

`cargo build --release --no-default-features` leaves PDF input out.

## Use

The commands are those of the [main README](../README.md): `fetch`, `cut`, `layout`, `annotate`,
`headwords`, `info` and `version`. The models are shared too: both tools look in `$GLYPH_CUTTER_MODELS`, or
in `~/.cache/glyph-cutter/models`.

The crate is also a library. `segment::cut_page`, `cut::Cutter`, `typeset::cut_typeset_page` and
`layout::analyze` are its entry points, and `classify::Classify` and `detect::FindBoxes` are the traits to
implement for other models.

## Speed

The ONNX models do nearly all the work of finding characters, and both tools run them with ONNX Runtime. The
port asks less of them and keeps more cores busy:

- **It reads only the boxes that matter.** Page mode has many more candidate boxes than characters, and the
  classifier reads each one in Python. The port starts every candidate at the best score any reading could
  give it, reads those on the best path through the column, and repeats until that path holds none unread.
  No other reading could then change the choice, so the cut is the same. On a dense dictionary page it read
  2,767 boxes of 6,598.
- **It runs a model several times at once**: up to four classifier sessions, and on macOS two detector tiles.
  The extra sessions take memory. The third command below peaks at 1.7 GB, against 0.9 GB with one session of
  each.
- **It writes crops on every core.**

Whole commands on an Apple M1 Max, start-up and model loading included; the fastest of two or three runs:

| Command | Python | Rust | |
| --- | ---: | ---: | ---: |
| `cut --mode typeset`, one page, 76 crops | 7.58 s | 0.13 s | 58x |
| `layout`, six pages | 1.02 s | 0.54 s | 1.9x |
| `cut`, part of a page, 86 crops | 15.97 s | 3.47 s | 4.6x |
| the same with `--format jpeg` | 8.36 s | 3.36 s | 2.5x |
| `cut`, three dictionary pages, 3,038 crops, one run | 550 s | 84 s | 6.5x |

PNGs are also compressed less hard (see [Known differences](#known-differences)), to which the first row owes
much of its gain. `--mode lines` weighs every candidate against every character, so it reads them all, and
gains only from the extra sessions.

Single stages, on the 760 x 980 test page:

| Stage | Python, ms | Rust, ms | |
| --- | ---: | ---: | ---: |
| read the JPEG page | 2.51 | 1.93 | 1.3x |
| ink map | 14.88 | 5.22 | 2.8x |
| page layout | 127.71 | 43.26 | 3.0x |
| cut typeset lines | 7.42 | 0.77 | 9.6x |
| cut and resize a crop to 384 px | 1.70 | 1.25 | 1.4x |
| write it as PNG | 77.46 | 9.59 | 8.1x |
| write it as JPEG | 1.17 | 1.21 | 1.0x |
| write it as WebP | 10.20 | 10.46 | 1.0x |
| detect characters, one tile | 588.65 | 525.22 | 1.1x |
| classify 64 crops | 702.01 | 400.98 | 1.8x |

To measure again, from the repository's root:

```sh
export GLYPH_CUTTER_MODELS=~/.cache/glyph-cutter/models    # without it, the two model stages are left out
uv run python rust/tools/bench.py stages
uv run python rust/tools/bench.py commands -- cut page.png --mode typeset --lines lines.jsonl
```

`cargo bench` in `rust/` runs the Rust half alone, with [criterion](benches/stages.rs).

## Same behaviour

The port does not call OpenCV, Pillow or NumPy. It has its own versions of the operations the cutter uses,
written to give the same bits: resizing, colour conversion, thresholds, morphology and connected components,
and the order in which NumPy adds and fuses. JPEG, WebP and ONNX go through the same C and C++ libraries that
the Python packages wrap.

What was compared with the Python package on an Apple M1 Max, with NumPy 2.5.5, OpenCV 5.0.0.93, Pillow
13.0.0, ONNX Runtime 1.32.0 and PyMuPDF 2.1:

| Compared | Result |
| --- | --- |
| `cut` on three full dictionary pages | all 3,038 rows and crops identical, probabilities included |
| `cut --mode typeset` on three drawn pages | all 1,317 rows and crops identical |
| `cut --mode lines` on part of a drawn page | all 42 rows and crops identical |
| `cut` on windows whose last candidate Python reads by itself | all 91 rows and crops identical |
| `layout` on six pages, and on a three-page PDF | every row and overlay identical |
| `headwords` on three dictionary pages | all 84 boxes and scores those of the Python detector |
| `annotate` | the same answers, thumbnail and saved file |
| each image operation, on every RGB colour | identical |

A crop is identical when its pixels are. The files' bytes may differ.

Three tools repeat the comparison. Run them from the repository's root, after
`cargo build --release --bins --examples`:

```sh
uv run python rust/tools/parity.py primitives page.jpg   # each image operation, against Pillow and OpenCV
uv run python rust/tools/parity.py runs out-py out-rs    # two output directories: every row and crop pixel
uv run python rust/tools/golden.py                       # records tests/golden/expected.json again
```

`cargo test` needs neither Python nor the models. [`tests/golden.rs`](tests/golden.rs) holds the port to
results recorded from the Python package on a drawn page.

### What the models' last bits depend on

Two things about ONNX Runtime decide whether the port's numbers match to the last bit:

- **The detector's output changes with its thread count** on ARM. Each session therefore keeps ONNX
  Runtime's own number, as in Python. On an x86-64 processor (Ryzen 7 9800X3D) it was the same at 1 to 16
  threads.
- **The classifier's output changes for a crop read by itself.** Python reads candidates 32 at a time, so the
  last is alone when their number is one over a multiple of 32. The port reads that one alone, and no other.

### Known differences

- **PNG files** hold the same pixels, but are compressed at level 6 where Pillow's `optimize` takes level 9.
  They come out about 6% larger, in about a tenth of the time. JPEG and WebP bytes may differ too.
- **`headwords`** works here. In the Python package the command stops with an error: it calls
  functions that `crop.py` does not have. The port writes the rows that code describes, and its detections
  match the Python detector's.
- **`annotate`** says so when a page could not be saved, and stays on it. The Python tool stays on it too, but
  says nothing.
- **Help and error texts** are laid out differently. Exit codes are the same: 2 for a bad option, 1 for a
  failed run.
- **Ties in `--mode lines`.** Two placements of a line may cost exactly the same, and the last bit of a sum
  then decides. NumPy's matrix product rounds differently from one platform to the next, and so may pick the
  other placement. Ties are common, for the reason in the next section.
- **x86-64.** On one full dictionary page, all 2,507 crops and boxes match Python's. The library `ort` links
  gives other last bits than the ONNX Runtime wheel for the same input: 33 probabilities differ by 1e-6, and
  12 rows number two equally scored detections the other way round. OpenCV's x86-64 wheels enlarge with
  Intel IPP, which `headwords` meets on pages under 1,024 px wide: about 4% of values differ by 1.
- **CUDA** rounds differently from the CPU, in both tools. On small writing the detector's borderline boxes
  set how far the page is enlarged, so the two may cut a page differently: 830 crops against 861 on part of
  a dictionary page. With `--no-sized`, 421 of 436 boxes were the same.
- **PDF pages** are rendered by MuPDF 1.27, and by 1.28 in PyMuPDF 2.1.

### A quirk kept as it is

`--mode lines` is meant to weigh how well each box looks like its character. In both tools it does not: the
published `classes.json` names classes `U+306E`, and `tokens_of` looks them up as `の`. No character is
found, so every one costs the same, and only the framing model and the order of the text place them.

It shows in the acceptance model. `gate.json` was fitted on data where 96% of characters were known and
their mean cost was 0.72; it is now given 0% and 9.21. The precision in [MODELS.md](../MODELS.md) does not
describe that. The port keeps the behaviour so that both tools give the same output. A fix belongs in both,
with the gate measured again.

## Layout of the code

| Module | Python | What it does |
| --- | --- | --- |
| `cli`, `annotate`, `models`, `sources`, `transcript` | the same names | commands, annotator, weights, pages, line records |
| `layout`, `ink`, `typeset` | the same names | page borders, ink maps, line strips |
| `detect`, `classify`, `headwords`, `onnx` | the same names; `onnxruntime` | the ONNX models |
| `cut`, `segment` | the same names | the lattice for transcribed lines, the segmenter for others |
| `crop`, `codec`, `json` | `crop`; Pillow, `json` | squares, image files, manifest rows |
| `cv`, `raster`, `num` | OpenCV; Pillow; NumPy | the image and number operations |
| `pool` | none | work shared between threads |

[How it works](../docs/how-it-works.md) describes the method, which is the same.

## Licences

The code is MIT, like the rest of the repository. MuPDF is AGPL-3.0, and the default build links it into the
program, so a program you pass on with PDF input falls under the AGPL. Build with `--no-default-features` to
leave it out. The Python package reads PDFs with PyMuPDF, which carries the same licence.
