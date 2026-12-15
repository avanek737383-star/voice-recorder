#!/usr/bin/env python3
"""Voice Recorder & Transcriber — tailnet-only, local Whisper transcription.

Stdlib-only HTTP server. Binds 127.0.0.1; Tailscale Serve provides the
tailnet-only HTTPS front door (a secure context, so browser mic access works).
Recordings and transcripts live on this machine; nothing leaves the home
network. Transcription runs locally via whisper.cpp (whisper-cli) + ffmpeg.
"""
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent
VERSION = (ROOT / "VERSION").read_text().strip() if (ROOT / "VERSION").exists() else "0.0.0"
HOST = os.environ.get("VOICE_RECORDER_HOST", "127.0.0.1")
PORT = int(os.environ.get("VOICE_RECORDER_PORT", "8488"))
DATA_DIR = Path(os.environ.get("VOICE_RECORDER_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("VOICE_RECORDER_MODELS_DIR", ROOT / "models"))
WHISPER_BIN = os.environ.get("WHISPER_BIN") or shutil.which("whisper-cli") or ""
FFMPEG_BIN = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or ""
FFPROBE_BIN = os.environ.get("FFPROBE_BIN") or shutil.which("ffprobe") or ""
THREADS = os.environ.get("WHISPER_THREADS", "4")
MAX_UPLOAD = 250 * 1024 * 1024  # 250 MB

MODELS = {
    "tiny.en": {"file": "ggml-tiny.en.bin", "label": "Tiny · fast"},
    "base.en": {"file": "ggml-base.en.bin", "label": "Base · more accurate"},
}
DEFAULT_MODEL = "tiny.en"
AUDIO_EXTS = {".webm", ".mp4", ".m4a", ".mp3", ".wav", ".ogg", ".opus",
              ".flac", ".aac", ".amr", ".3gp", ".mov", ".mkv"}
MIME_BY_EXT = {
    ".webm": "audio/webm", ".mp4": "audio/mp4", ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg",
    ".opus": "audio/opus", ".flac": "audio/flac", ".aac": "audio/aac",
    ".amr": "audio/amr", ".3gp": "audio/3gpp", ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
}
ID_RE = re.compile(r"^[0-9a-f]{32}$")
ACTIVE = {"queued", "converting", "transcribing"}

META_DIR = DATA_DIR / "meta"
AUDIO_DIR = DATA_DIR / "audio"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
for d in (META_DIR, AUDIO_DIR, TRANSCRIPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()
_recordings = {}          # id -> meta dict
_jobs = queue.Queue()     # (recording_id, model_id)


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def save_meta(meta):
    tmp = META_DIR / (meta["id"] + ".json.tmp")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(META_DIR / (meta["id"] + ".json"))


def load_all():
    for p in sorted(META_DIR.glob("*.json")):
        try:
            meta = json.loads(p.read_text())
        except Exception:
            continue
        if not ID_RE.match(meta.get("id", "")):
            continue
        # A restart mid-job must not leave a forever-spinning status.
        if meta.get("status") in ("converting", "transcribing"):
            meta["status"] = "error"
            meta["error"] = "Interrupted by a service restart — tap Transcribe to retry."
            meta["progress"] = None
            save_meta(meta)
        _recordings[meta["id"]] = meta
        if meta.get("status") == "queued":
            _jobs.put((meta["id"], meta.get("model") or DEFAULT_MODEL))


def engine_status():
    models = []
    for mid, m in MODELS.items():
        models.append({"id": mid, "label": m["label"],
                       "present": (MODELS_DIR / m["file"]).is_file()})
    available = bool(WHISPER_BIN and Path(WHISPER_BIN).exists()
                     and FFMPEG_BIN and any(m["present"] for m in models))
    return {"available": available, "binary": WHISPER_BIN or None,
            "ffmpeg": bool(FFMPEG_BIN), "models": models,
            "default_model": DEFAULT_MODEL}


def public_meta(meta):
    return {k: meta.get(k) for k in (
        "id", "title", "created", "filename", "ext", "mime", "size",
        "duration", "status", "model", "progress", "error", "transcript",
        "segments", "transcribe_seconds", "transcribed_at")}


def probe_duration(path):
    if not FFPROBE_BIN:
        return None
    try:
        out = subprocess.run(
            [FFPROBE_BIN, "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=30)
        return round(float(out.stdout.strip()), 1)
    except Exception:
        return None


def set_status(meta, status, **kw):
    with _lock:
        meta["status"] = status
        meta.update(kw)
        save_meta(meta)


def transcribe_job(rec_id, model_id):
    with _lock:
        meta = _recordings.get(rec_id)
    if not meta:
        return
    eng = engine_status()
    model_file = MODELS_DIR / MODELS[model_id]["file"]
    if not eng["available"] or not model_file.is_file():
        set_status(meta, "error", progress=None,
                   error="Transcription engine not installed on the NUC "
                         "(needs whisper.cpp + a model in models/). "
                         "The recording itself is saved.")
        return
    audio_path = AUDIO_DIR / (rec_id + meta["ext"])
    if not audio_path.is_file():
        set_status(meta, "error", progress=None, error="Audio file is missing on disk.")
        return
    started = time.time()
    wav_path = AUDIO_DIR / (rec_id + ".16k.wav")
    out_base = TRANSCRIPT_DIR / rec_id
    try:
        set_status(meta, "converting", progress=None, error=None, model=model_id)
        conv = subprocess.run(
            [FFMPEG_BIN, "-y", "-v", "error", "-i", str(audio_path),
             "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
            capture_output=True, text=True, timeout=300)
        if conv.returncode != 0 or not wav_path.is_file():
            raise RuntimeError("ffmpeg could not decode this audio: "
                               + (conv.stderr.strip()[-300:] or "unknown error"))
        duration = meta.get("duration") or probe_duration(wav_path) or 60
        # The NUC CPU is slow (no AVX2, shared with other services): allow
        # generous time, but always time out with an honest error.
        timeout = min(3600, max(600, int(duration * 30)))
        set_status(meta, "transcribing", progress=0)
        proc = subprocess.Popen(
            [WHISPER_BIN, "-m", str(model_file), "-t", THREADS,
             "-bs", "1", "-bo", "1", "-l", "en", "-pp", "-oj",
             "-of", str(out_base), str(wav_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        deadline = time.time() + timeout
        last_saved = 0
        try:
            for line in proc.stderr:
                m = re.search(r"progress\s*=\s*(\d+)%", line)
                if m:
                    pct = int(m.group(1))
                    if pct != meta.get("progress") and time.time() - last_saved > 1:
                        last_saved = time.time()
                        set_status(meta, "transcribing", progress=pct)
                if time.time() > deadline:
                    proc.kill()
                    raise RuntimeError(
                        f"Transcription timed out after {timeout // 60} minutes. "
                        "Try the Tiny model or a shorter recording.")
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("Transcription engine did not exit cleanly.")
        if proc.returncode != 0:
            raise RuntimeError(f"whisper-cli failed (exit {proc.returncode}).")
        result = json.loads((TRANSCRIPT_DIR / (rec_id + ".json")).read_text())
        segments = [{"start": s["offsets"]["from"] / 1000.0,
                     "end": s["offsets"]["to"] / 1000.0,
                     "text": s["text"].strip()}
                    for s in result.get("transcription", []) if s["text"].strip()]
        transcript = " ".join(s["text"] for s in segments).strip()
        (TRANSCRIPT_DIR / (rec_id + ".txt")).write_text(transcript + "\n")
        set_status(meta, "done", progress=100, transcript=transcript,
                   segments=segments, error=None,
                   transcribe_seconds=round(time.time() - started, 1),
                   transcribed_at=now_iso())
    except subprocess.TimeoutExpired:
        set_status(meta, "error", progress=None,
                   error="Audio conversion timed out (5 minutes).")
    except Exception as e:  # honest error state, never a fake transcript
        set_status(meta, "error", progress=None, error=str(e))
    finally:
        wav_path.unlink(missing_ok=True)


def worker():
    while True:
        rec_id, model_id = _jobs.get()
        try:
            transcribe_job(rec_id, model_id)
        finally:
            _jobs.task_done()


class Handler(BaseHTTPRequestHandler):
    server_version = "VoiceRecorder/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)

    # -- helpers ---------------------------------------------------------
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > 65536:
            return {}
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def get_rec(self, rec_id):
        if not ID_RE.match(rec_id or ""):
            return None
        with _lock:
            return _recordings.get(rec_id)

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self.serve_file(ROOT / "public" / "index.html", "text/html; charset=utf-8")
        if path == "/favicon.svg":
            body = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
                    "<text y='.9em' font-size='90'>🎙️</text></svg>").encode()
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if path == "/api/status":
            with _lock:
                active = sum(1 for m in _recordings.values() if m["status"] in ACTIVE)
            return self.send_json({"version": VERSION, "engine": engine_status(),
                                   "active_jobs": active, "queued": _jobs.qsize()})
        if path == "/api/recordings":
            with _lock:
                items = [public_meta(m) for m in _recordings.values()]
            items.sort(key=lambda m: m["created"], reverse=True)
            return self.send_json({"recordings": items})
        m = re.match(r"^/api/recordings/([0-9a-f]{32})/(audio|transcript)$", path)
        if m:
            meta = self.get_rec(m.group(1))
            if not meta:
                return self.send_json({"error": "not found"}, 404)
            if m.group(2) == "audio":
                return self.serve_audio(meta)
            txt = TRANSCRIPT_DIR / (meta["id"] + ".txt")
            if not txt.is_file():
                return self.send_json({"error": "no transcript yet"}, 404)
            name = re.sub(r"[^\w\- ]", "", meta["title"]).strip() or "transcript"
            return self.serve_file(txt, "text/plain; charset=utf-8",
                                   download=name + ".txt")
        return self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/recordings":
            return self.upload()
        m = re.match(r"^/api/recordings/([0-9a-f]{32})/(transcribe|rename)$", path)
        if m:
            meta = self.get_rec(m.group(1))
            if not meta:
                return self.send_json({"error": "not found"}, 404)
            body = self.read_json()
            if m.group(2) == "rename":
                title = str(body.get("title", "")).strip()[:200]
                if title:
                    with _lock:
                        meta["title"] = title
                        save_meta(meta)
                return self.send_json(public_meta(meta))
            model = body.get("model") or DEFAULT_MODEL
            if model not in MODELS:
                return self.send_json({"error": "unknown model"}, 400)
            if meta["status"] in ACTIVE:
                return self.send_json({"error": "already transcribing"}, 409)
            eng = engine_status()
            if not eng["available"] or not (MODELS_DIR / MODELS[model]["file"]).is_file():
                return self.send_json(
                    {"error": "Transcription engine not installed on the NUC "
                              "(needs whisper.cpp + a model in models/)."}, 503)
            set_status(meta, "queued", progress=None, error=None, model=model)
            _jobs.put((meta["id"], model))
            return self.send_json(public_meta(meta), 202)
        return self.send_json({"error": "not found"}, 404)

    def do_DELETE(self):
        m = re.match(r"^/api/recordings/([0-9a-f]{32})$", urlparse(self.path).path)
        if not m:
            return self.send_json({"error": "not found"}, 404)
        meta = self.get_rec(m.group(1))
        if not meta:
            return self.send_json({"error": "not found"}, 404)
        if meta["status"] in ACTIVE:
            return self.send_json({"error": "wait for transcription to finish first"}, 409)
        with _lock:
            _recordings.pop(meta["id"], None)
        for p in (AUDIO_DIR / (meta["id"] + meta["ext"]),
                  META_DIR / (meta["id"] + ".json"),
                  TRANSCRIPT_DIR / (meta["id"] + ".txt"),
                  TRANSCRIPT_DIR / (meta["id"] + ".json")):
            p.unlink(missing_ok=True)
        return self.send_json({"deleted": meta["id"]})

    # -- pieces ----------------------------------------------------------
    def upload(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self.send_json({"error": "empty upload"}, 400)
        if length > MAX_UPLOAD:
            return self.send_json({"error": "file too large (250 MB max)"}, 413)
        filename = unquote(self.headers.get("X-File-Name", "recording.webm"))
        ext = Path(filename).suffix.lower()
        if ext not in AUDIO_EXTS:
            return self.send_json(
                {"error": f"unsupported file type '{ext or '?'}' — audio files only"}, 415)
        title = unquote(self.headers.get("X-Title", "")).strip()[:200] \
            or Path(filename).stem or "Recording"
        model = self.headers.get("X-Model") or DEFAULT_MODEL
        if model not in MODELS:
            model = DEFAULT_MODEL
        want_transcribe = self.headers.get("X-Transcribe", "1") == "1"
        rec_id = uuid.uuid4().hex
        audio_path = AUDIO_DIR / (rec_id + ext)
        remaining = length
        with open(audio_path, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        if remaining > 0:
            audio_path.unlink(missing_ok=True)
            return self.send_json({"error": "upload was cut off — try again"}, 400)
        meta = {
            "id": rec_id, "title": title, "created": now_iso(),
            "filename": Path(filename).name, "ext": ext,
            "mime": self.headers.get("Content-Type") or MIME_BY_EXT.get(ext, "audio/*"),
            "size": length, "duration": probe_duration(audio_path),
            "status": "saved", "model": model, "progress": None,
            "error": None, "transcript": None, "segments": None,
            "transcribe_seconds": None, "transcribed_at": None,
        }
        with _lock:
            _recordings[rec_id] = meta
            save_meta(meta)
        if want_transcribe:
            eng = engine_status()
            if eng["available"] and (MODELS_DIR / MODELS[model]["file"]).is_file():
                set_status(meta, "queued")
                _jobs.put((rec_id, model))
            else:
                set_status(meta, "error",
                           error="Saved. Transcription engine not installed on the NUC "
                                 "(needs whisper.cpp + a model in models/).")
        return self.send_json(public_meta(meta), 201)

    def serve_file(self, path, ctype, download=None):
        if not path.is_file():
            return self.send_json({"error": "not found"}, 404)
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition",
                             f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(body)

    def serve_audio(self, meta):
        path = AUDIO_DIR / (meta["id"] + meta["ext"])
        if not path.is_file():
            return self.send_json({"error": "audio missing"}, 404)
        size = path.stat().st_size
        name = re.sub(r"[^\w\- ]", "", meta["title"]).strip() or "recording"
        rng = self.headers.get("Range", "")
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        start, end, code = 0, size - 1, 200
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # suffix range
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", MIME_BY_EXT.get(meta["ext"], "audio/*"))
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Disposition",
                         f'inline; filename="{name}{meta["ext"]}"')
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main():
    load_all()
    threading.Thread(target=worker, daemon=True, name="transcribe-worker").start()
    eng = engine_status()
    print(f"Voice Recorder v{VERSION} on http://{HOST}:{PORT} "
          f"(engine available: {eng['available']}, models: "
          f"{[m['id'] for m in eng['models'] if m['present']]})", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
