"""SoundStorm web UI server (standard library http.server only).

Tabs: Generate (inference) and Train (edit configs, run train.py, watch logs).

Usage:
    python web_ui/server.py                      # opens http://127.0.0.1:7860
    python web_ui/server.py --ckpt path/to/last.ckpt --port 8000 --no-browser

The browser decodes any audio format it supports, converts it to 24 kHz mono
WAV, and posts it here as base64 JSON. Results are written to
outputs/web_ui/<id>/ and served back as WAV files.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from utils.audio import save_audio, to_mono  # noqa: E402
from utils.inference import GenerationParams, SoundStormEngine  # noqa: E402

import config_assist  # noqa: E402
import memory_estimate  # noqa: E402
import trainer_process as training  # noqa: E402  (web_ui/ is on sys.path)
from folder_dialog import pick_folder  # noqa: E402
from api_error import ApiError  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUT_DIR = ROOT / "outputs" / "web_ui"
CKPT_SEARCH_DIRS = ("lightning_logs", "checkpoints", "outputs")
MAX_BODY_BYTES = 200 * 1024 * 1024  # 200 MB of JSON (base64 audio)
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".wav": "audio/wav",
    ".json": "application/json",
}


# --------------------------------------------------------------------- state
class AppState:
    """Holds the loaded engine. A lock serialises GPU work across requests."""

    def __init__(self) -> None:
        self.engine: SoundStormEngine | None = None
        self.lock = threading.Lock()

    def load(self, ckpt: str, device: str | None) -> dict:
        path = Path(ckpt)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise ApiError("ckpt_not_found", ckpt, HTTPStatus.NOT_FOUND)
        with self.lock:
            self.engine = None  # free the old model before loading a new one
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.engine = SoundStormEngine(str(path), device=device or None)
            return self.engine.describe()

    def unload(self) -> None:
        with self.lock:
            self.engine = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def status(self) -> dict:
        return {
            "loaded": self.engine is not None,
            "model": self.engine.describe() if self.engine else None,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }


STATE = AppState()
TRAINING = training.TrainingManager()


# ------------------------------------------------------------------- helpers
def find_checkpoints() -> list[dict]:
    """List *.ckpt files under the usual training output folders, newest first."""
    found = []
    for name in CKPT_SEARCH_DIRS:
        base = ROOT / name
        if base.is_dir():
            found.extend(base.rglob("*.ckpt"))
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "path": str(p.relative_to(ROOT)),
            "size_mb": round(p.stat().st_size / 2**20, 1),
            "mtime": p.stat().st_mtime,
        }
        for p in found
    ]


def decode_audio_field(data: str | None) -> tuple[torch.Tensor, int] | None:
    """base64 (optionally a data: URL) WAV -> mono waveform and sample rate."""
    if not data:
        return None
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        array, sample_rate = sf.read(
            io.BytesIO(base64.b64decode(data)), dtype="float32", always_2d=True
        )
    except Exception as exc:  # soundfile raises several error types
        raise ApiError("bad_audio", str(exc)) from exc
    if array.shape[0] == 0:
        raise ApiError("empty_audio")
    return to_mono(torch.from_numpy(array.T.copy())), sample_rate


def parse_params(body: dict) -> GenerationParams:
    """Validate and clamp user parameters."""
    p = body.get("params", {})
    try:
        seed = p.get("seed")
        return GenerationParams(
            first_level_steps=max(1, min(64, int(p.get("first_level_steps", 16)))),
            other_level_steps=max(1, min(16, int(p.get("other_level_steps", 1)))),
            temperature=max(0.0, min(3.0, float(p.get("temperature", 1.0)))),
            greedy_last_step=bool(p.get("greedy_last_step", True)),
            seed=None if seed in (None, "") else int(seed),
            prompt_seconds=max(0.0, float(p.get("prompt_seconds", 0.0))),
        )
    except (TypeError, ValueError) as exc:
        raise ApiError("bad_params", str(exc)) from exc


def run_generation(body: dict) -> dict:
    """Decode inputs, run the engine, save WAVs and metadata."""
    if STATE.engine is None:
        raise ApiError("no_model", status=HTTPStatus.CONFLICT)
    content = decode_audio_field(body.get("content"))
    if content is None:
        raise ApiError("no_input")
    prompt = (
        decode_audio_field(body.get("prompt"))
        if body.get("prompt_mode") == "file"
        else None
    )
    params = parse_params(body)
    if body.get("prompt_mode") != "head":
        params.prompt_seconds = 0.0

    with STATE.lock:
        engine = STATE.engine
        content_wav = engine.prepare(*content)
        prompt_wav = engine.prepare(*prompt) if prompt else None
        if content_wav.shape[-1] < engine.codec.frame_size * 2:
            raise ApiError("too_short")
        result = engine.generate(content_wav, prompt_wav, params)
        sr = engine.sample_rate

    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
    folder = OUTPUT_DIR / run_id
    files = {
        "input": result.content,
        "resynth": result.resynthesis,
        "generated": result.generated,
    }
    if prompt_wav is not None:
        files["prompt"] = prompt_wav.cpu()
    for name, wav in files.items():
        save_audio(folder / f"{name}.wav", wav, sr)

    meta = {
        "id": run_id,
        "created": time.time(),
        "name": body.get("name") or "untitled",
        "ckpt": engine.ckpt_path,
        "params": params.__dict__,
        "prompt_mode": body.get("prompt_mode", "none"),
        "stats": result.stats,
        "files": {name: f"/outputs/{run_id}/{name}.wav" for name in files},
    }
    (folder / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def list_history(limit: int = 50) -> list[dict]:
    if not OUTPUT_DIR.is_dir():
        return []
    items = []
    for meta_path in OUTPUT_DIR.glob("*/meta.json"):
        try:
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    items.sort(key=lambda m: m.get("created", 0), reverse=True)
    return items[:limit]


def safe_join(base: Path, relative: str) -> Path:
    """Join without allowing '..' to escape `base`."""
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ApiError("bad_path", status=HTTPStatus.FORBIDDEN)
    return path


# ------------------------------------------------------------------- handler
class Handler(BaseHTTPRequestHandler):
    server_version = "SoundStormUI/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quieter console
        if not self.path.startswith(("/static", "/outputs")):
            sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")

    # --- responses
    def send_json(self, payload, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path) -> None:
        if not path.is_file():
            raise ApiError("not_found", status=HTTPStatus.NOT_FOUND)
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type", CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY_BYTES:
            raise ApiError("too_large", status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as exc:
            raise ApiError("bad_json") from exc

    def handle_errors(self, func) -> None:
        try:
            func()
        except ApiError as exc:
            self.send_json(exc.payload(), exc.status)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.send_json(ApiError("oom").payload(), HTTPStatus.INSUFFICIENT_STORAGE)
        except Exception as exc:  # report unexpected failures to the UI
            traceback.print_exc()
            self.send_json(
                {"error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    # --- routes
    def do_GET(self) -> None:
        def route():
            url = urlparse(self.path)
            path = unquote(url.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if path in ("/", "/index.html"):
                self.send_file(STATIC_DIR / "index.html")
            elif path.startswith("/static/"):
                self.send_file(safe_join(STATIC_DIR, path[len("/static/") :]))
            elif path.startswith("/outputs/"):
                self.send_file(safe_join(OUTPUT_DIR, path[len("/outputs/") :]))
            elif path == "/api/status":
                self.send_json(STATE.status())
            elif path == "/api/checkpoints":
                self.send_json(find_checkpoints())
            elif path == "/api/history":
                self.send_json(list_history())
            elif path == "/api/configs":
                self.send_json(training.list_configs())
            elif path == "/api/config":
                self.send_json(
                    {
                        "name": query.get("name", ""),
                        "text": training.read_config(query.get("name", "")),
                    }
                )
            elif path == "/api/config/schema":
                self.send_json(config_assist.schema())
            elif path == "/api/config/class":
                self.send_json(config_assist.class_args(query.get("path", "")))
            elif path == "/api/train/runs":
                self.send_json(training.list_runs())
            elif path == "/api/train/run_config":
                run_id = query.get("run_id", "")
                self.send_json(
                    {"run_id": run_id, "text": training.read_run_config(run_id)}
                )
            elif path == "/api/train/status":
                self.send_json(TRAINING.status(int(query.get("since", 0) or 0)))
            else:
                raise ApiError("not_found", status=HTTPStatus.NOT_FOUND)

        self.handle_errors(route)

    def do_POST(self) -> None:
        def route():
            path = urlparse(self.path).path
            body = self.read_json()
            if path == "/api/load":
                if TRAINING.running:
                    raise ApiError("train_busy_gpu", status=HTTPStatus.CONFLICT)
                self.send_json(
                    STATE.load(str(body.get("ckpt", "")), body.get("device"))
                )
            elif path == "/api/generate":
                if TRAINING.running:
                    raise ApiError("train_busy_gpu", status=HTTPStatus.CONFLICT)
                self.send_json(run_generation(body))
            elif path == "/api/config/save":
                name = training.save_config(
                    str(body.get("name", "")),
                    str(body.get("text", "")),
                    bool(body.get("overwrite")),
                )
                self.send_json({"name": name})
            elif path == "/api/config/validate":
                self.send_json(training.validate_config(str(body.get("text", ""))))
            elif path == "/api/config/format":
                self.send_json(
                    {"text": config_assist.format_yaml(str(body.get("text", "")))}
                )
            elif path == "/api/config/estimate":
                self.send_json(memory_estimate.estimate(str(body.get("text", ""))))
            elif path == "/api/pick_folder":
                self.send_json(
                    {
                        "path": pick_folder(
                            str(body.get("initial", "")), str(body.get("title", ""))
                        )
                    }
                )
            elif path == "/api/train/start":
                STATE.unload()  # free GPU memory for training
                self.send_json(
                    TRAINING.start(
                        str(body.get("text", "")),
                        str(body.get("name", "")),
                        body.get("resume_run_id") or None,
                    )
                )
            elif path == "/api/train/interrupt":
                self.send_json(TRAINING.interrupt())  # like Ctrl+C: save and exit
            elif path == "/api/train/kill":
                self.send_json(TRAINING.kill())  # immediate, unsaved progress is lost
            else:
                raise ApiError("not_found", status=HTTPStatus.NOT_FOUND)

        self.handle_errors(route)


def main() -> None:
    parser = argparse.ArgumentParser(description="SoundStorm web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--ckpt", default=None, help="Checkpoint to load at startup")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.ckpt:
        print(f"Loading {args.ckpt} ...", flush=True)
        STATE.load(args.ckpt, args.device)
    config_assist.prefetch_schema()  # editor completion data (runs train.py --help)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"SoundStorm UI: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
