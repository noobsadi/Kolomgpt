# KolomGPT — PenGPT Hand Studio

A local-first web app for turning **1 page of English handwriting** into a custom **PenGPT** handwriting style using your pen tablet — no cloud APIs or PyTorch installation required.

## Workflow

1. **Upload 1 Page of English Handwriting**
   - Drag & drop or pick a photo/scan of a handwritten English page (`PNG`, `JPG`, `WebP`).
2. **Word Bounding Boxes & Labeling**
   - Click **Auto-Detect Words** (powered by PenGPT's connected-component word finder) or draw, move, and resize bounding boxes manually around selected words.
   - Type each word's English label (`Enter` jumps straight to the next unlabeled box) and choose which words to include for tracing.
3. **Trace Selected Words on a Pen Tablet**
   - Zoomed-in tracing canvas with the cropped word image ghosted underneath (adjustable opacity).
   - High-frequency stylus capture (`Pointer Events` + `getCoalescedEvents()`), live canvas-rendered dual-contrast stylus reticle (always visible even on Linux/Wayland tablets), optional **Stylus-only palm rejection**, draggable baseline guide (or PenGPT auto-baseline), undo/clear/replay, and a live **PenGPT `0.02`-grid curve reconstruction preview**.
4. **Pick Up a New Hand & Generate Handwriting**
   - Runs PenGPT's *"pick up a new hand"* style-fitting process: freezes the 8-layer PenGPT transformer (`hand.npz`), optimizes the 208-dim writer embedding via Adam in pure NumPy, and calibrates sampling temperature to match the writer's entropy.
   - Displays the loss convergence curve and a verification strip showing PenGPT rewriting your traced words.
   - Type any new English text to generate vector handwriting in your fitted hand (or compare against PenGPT's 1,192 built-in writers) with animated stroke-by-stroke pen playback, ruled/blank paper toggle, ink color swatches, and exports to **`.npy`** (compatible with `pen.py --writer`), **`.svg`**, and **`.png`**.

## Quick Start

### Requirements
- Python 3.10+
- `numpy`, `scipy`, `pillow`

```bash
pip install numpy scipy pillow
```

### Run the Web App

```bash
python3 server.py --port 8765
```

On first launch, `models/hand.npz` (~5.8 MB, pretrained English PenGPT handwriting weights) is automatically downloaded from the [`greydanus/pengpt`](https://github.com/greydanus/pengpt) release if not already present.

Open **[http://127.0.0.1:8765/](http://127.0.0.1:8765/)** in your browser.

## Project Structure

```text
├── server.py               # Zero-dependency stdlib HTTP server + JSON API
├── hand_engine.py          # Word detection, stroke standardization, pure-NumPy PenGPT style fitting & generation
├── pengpt_runtime/
│   ├── pen.py              # PenGPT NumPy inference runtime (Apache-2.0)
│   └── LICENSE.pengpt      # Upstream PenGPT Apache-2.0 license
├── web/
│   ├── index.html          # 4-step studio UI
│   ├── styles.css          # Layout, theming, high-contrast SVG cursor fallback
│   ├── app.js              # Interactive bbox editor, pen-tablet tracer + reticle, fit & animated generation UI
│   └── grid.js             # Live PenGPT 0.02-grid tokenizer & Chaikin curve preview
└── models/                 # Auto-downloaded hand.npz (gitignored)
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/status` | Model metadata, featured built-in writers, and fitted hands |
| `GET` | `/api/writers` | Full list of built-in PenGPT writer IDs |
| `POST` | `/api/detect-words` | Auto-detect word bounding boxes on an uploaded page image |
| `POST` | `/api/fit-hand` | Standardize traced words, fit a 208-dim PenGPT writer style vector, calibrate temperature, and return verification preview + `.npy` |
| `POST` | `/api/generate` | Generate vector handwriting strokes and SVG for arbitrary English text |

## Attribution & License

- Built on [Sam Greydanus's PenGPT](https://github.com/greydanus/pengpt) (Apache-2.0, see `pengpt_runtime/LICENSE.pengpt`).
- Grid preview and pen-tablet collection patterns adapted from KolomGPT.
