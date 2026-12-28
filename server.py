#!/usr/bin/env python3
"""Local web server for PenGPT Hand Studio.

Zero external web dependencies (uses stdlib ThreadingHTTPServer + hand_engine.py).
Run:
    python3 server.py --port 8765
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import hand_engine as he

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ROOT_DIR / "models" / "hand.npz"

_PEN_LOCK = threading.Lock()
_PEN: he.mini.Pen | None = None
_HANDS: dict[str, dict] = {}


def get_pen() -> he.mini.Pen:
    global _PEN
    with _PEN_LOCK:
        if _PEN is None:
            _PEN = he.mini.Pen(str(MODEL_PATH))
        return _PEN


def _decode_data_url(data_url: str) -> bytes:
    if "," in data_url and data_url.startswith("data:"):
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    return base64.b64decode(b64)


def _npy_base64(style: np.ndarray, temperature: float) -> str:
    buf = io.BytesIO()
    np.save(buf, np.r_[style.astype(np.float32), np.float32(temperature)])
    return base64.b64encode(buf.getvalue()).decode("ascii")


class HandStudioHandler(BaseHTTPRequestHandler):
    server_version = "PenGPTHandStudio/1.0"

    def log_message(self, fmt: str, *args) -> None:
        # Keep logs concise and readable
        sys_msg = fmt % args
        print(f"[{self.address_string()}] {sys_msg}", flush=True)

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 50 * 1024 * 1024:
            raise ValueError("Invalid or too large request body (max 50 MB)")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        if rel_path in ("", "/"):
            rel_path = "index.html"
        else:
            rel_path = rel_path.lstrip("/")
        target = (WEB_DIR / rel_path).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", (mime or "application/octet-stream") + ("; charset=utf-8" if mime and mime.startswith("text/") or mime == "application/javascript" else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/status":
                pen = get_pen()
                featured = [w for w in ("sam", "iam-a01-000u", "iam-a01-011u", "iam-a02-000") if w in pen.writers]
                if len(featured) < 6:
                    for w in pen.writers[1:25]:
                        if w not in featured:
                            featured.append(w)
                        if len(featured) >= 8:
                            break
                self._send_json({
                    "ok": True,
                    "model": MODEL_PATH.name,
                    "layers": pen.n_layer,
                    "heads": pen.n_head,
                    "embedDim": pen.n_head * pen.hd,
                    "grid": pen.grid,
                    "writersCount": len(pen.writers) - 1,
                    "featuredWriters": featured,
                    "fittedHands": [
                        {"handId": hid, "name": h["name"], "words": h["words"], "temperature": h["temperature"]}
                        for hid, h in _HANDS.items()
                    ],
                })
                return
            if path == "/api/writers":
                pen = get_pen()
                self._send_json({"writers": pen.writers[1:]})
                return
            self._serve_static(path)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            data = self._read_json()

            if path == "/api/detect-words":
                image_data = data.get("image")
                if not image_data:
                    self._send_json({"ok": False, "error": "Missing image data"}, status=HTTPStatus.BAD_REQUEST)
                    return
                img_bytes = _decode_data_url(image_data)
                max_boxes = int(data.get("maxBoxes", 40))
                t0 = time.time()
                result = he.detect_word_boxes(img_bytes, max_boxes=max_boxes)
                result["ok"] = True
                result["elapsedSec"] = round(time.time() - t0, 2)
                self._send_json(result)
                return

            if path == "/api/fit-hand":
                words_in = data.get("words", [])
                if len(words_in) < 1:
                    self._send_json({"ok": False, "error": "Trace at least 1 word (3–8 words recommended)"}, status=HTTPStatus.BAD_REQUEST)
                    return
                steps = max(5, min(60, int(data.get("steps", 30))))
                lr = float(data.get("lr", 0.3))
                name = str(data.get("name", "My Custom Hand")).strip() or "My Custom Hand"

                pen = get_pen()
                t0 = time.time()
                std_words = he.standardize_words(words_in)
                texts = [w["text"] for w in std_words]
                points_list = [w["points"] for w in std_words]

                style, temperature, losses = he.fit_style_numpy(
                    pen, texts, points_list, steps=steps, lr=lr
                )
                elapsed = round(time.time() - t0, 2)

                # Verification preview: rewrite the exact traced words in the newly fitted hand
                same_preview = he.generate_text(
                    pen,
                    " ".join(texts),
                    writer=style,
                    temperature=temperature,
                    top_k=5,
                    seed=0,
                    line_width=9.5,
                    color="#1d3557",
                )

                hand_id = uuid.uuid4().hex[:12]
                _HANDS[hand_id] = {
                    "name": name,
                    "style": style,
                    "temperature": temperature,
                    "words": texts,
                    "losses": losses,
                }
                self._send_json({
                    "ok": True,
                    "handId": hand_id,
                    "name": name,
                    "words": texts,
                    "style": [round(float(x), 6) for x in style.tolist()],
                    "temperature": round(float(temperature), 4),
                    "losses": losses,
                    "elapsedSec": elapsed,
                    "sameWordsPreview": same_preview,
                    "npyBase64": _npy_base64(style, temperature),
                })
                return

            if path == "/api/generate":
                text = str(data.get("text", "")).strip()
                if not text:
                    self._send_json({"ok": False, "error": "Enter some English text to generate"}, status=HTTPStatus.BAD_REQUEST)
                    return
                pen = get_pen()
                hand_id = data.get("handId")
                style_arr = data.get("style")
                writer_name = data.get("writer")

                if hand_id and hand_id in _HANDS:
                    writer = _HANDS[hand_id]["style"]
                    default_temp = _HANDS[hand_id]["temperature"]
                elif style_arr is not None:
                    writer = np.asarray(style_arr, dtype=np.float32)
                    default_temp = 0.4
                elif writer_name and writer_name in pen.writers:
                    writer = writer_name
                    default_temp = 0.0
                else:
                    writer = ""
                    default_temp = 0.0

                temperature = float(data["temperature"]) if data.get("temperature") is not None else default_temp
                top_k_raw = data.get("top_k", 5 if not isinstance(writer, str) else None)
                top_k = int(top_k_raw) if top_k_raw not in (None, "", 0) else None
                seed = int(data.get("seed", 0))
                line_width = float(data.get("lineWidth", 7.5))
                color = str(data.get("color", "#1a237e"))
                stroke_width = float(data.get("strokeWidth", 2.2))

                t0 = time.time()
                res = he.generate_text(
                    pen,
                    text,
                    writer=writer,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed,
                    line_width=line_width,
                    color=color,
                    stroke_width=stroke_width,
                )
                res["ok"] = True
                res["elapsedSec"] = round(time.time() - t0, 2)
                res["temperatureUsed"] = round(temperature, 4)
                self._send_json(res)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API endpoint")
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="PenGPT Hand Studio local web server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    # Pre-warm model at startup
    t0 = time.time()
    pen = get_pen()
    print(f"Loaded PenGPT ({MODEL_PATH.name}, {len(pen.writers) - 1} writers) in {time.time() - t0:.2f}s", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), HandStudioHandler)
    print(f"PenGPT Hand Studio running at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
