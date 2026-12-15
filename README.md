# 🎙️ Voice Recorder & Transcriber

Record in the browser (or upload an audio file) and get a transcript from
**Whisper running locally on the NUC** — tailnet-only, nothing leaves the home
network. No cloud, no account, no per-minute fees.

- **Live:** https://nucwol3-ssd.taile72a68.ts.net:8488/ (tailnet only)
- **Version:** see `VERSION` (1.0.2)
- **Stack:** Python 3 stdlib server (no pip deps) + `whisper.cpp` + `ffmpeg`

## Features

- In-browser recording (MediaRecorder) with timer, live level meter,
  pause/resume, preview before saving. Mic needs a secure context — the
  tailnet HTTPS address provides it; over plain HTTP the page says so honestly
  and upload still works.
- Upload alternative: mp3/m4a/wav/ogg/webm/flac/opus/… up to 250 MB,
  drag-and-drop or file picker, with upload progress.
- Local transcription queue (one job at a time) with real progress %,
  elapsed/queued states, and honest timeouts/errors — never a fake transcript.
  If the engine isn't installed, the UI says exactly what's missing and
  recordings are still saved.
- Model picker: **Tiny · fast** (`ggml-tiny.en`, default) or
  **Base · more accurate** (`ggml-base.en`). English models.
- Recordings library on the NUC: playback (with seeking), copy transcript,
  download audio / transcript `.txt`, re-transcribe with the other model,
  rename, delete.

## Speed reality

The NUC is a Pentium N3700 (4 cores, no AVX2) shared with the rest of the
fleet, so transcription is **slower than realtime** — measured Dec 15, 2026
under load: a 5.5 s clip took ~19 s (Tiny) / ~24 s (Base) with greedy
decoding. Budget roughly **3–5× the recording length**; a 1-minute note is a
few minutes. Jobs run in the background — leave the page and come back.
Timeout is generous (30× duration, 10 min floor, 60 min cap) and reported
honestly if hit.

## Privacy

The server binds `127.0.0.1:8488`; Tailscale Serve is the only front door
(tailnet-only HTTPS). Audio and transcripts are stored under `data/` on the
NUC and transcribed by a local binary. The only network fetch ever needed is
the one-time model download.

## Run / operate

```sh
# One-time setup on the NUC (Alpine):
sudo apk add whisper.cpp ffmpeg
cd ~/voice-recorder && sh tools/download-models.sh   # ~216 MB, then offline

# Service (OpenRC):
sudo cp voice-recorder.initd /etc/init.d/voice-recorder
sudo chmod +x /etc/init.d/voice-recorder
sudo rc-update add voice-recorder default
sudo rc-service voice-recorder start      # restart / stop / status likewise

# Tailnet HTTPS front door (once):
tailscale serve --bg --https=8488 http://127.0.0.1:8488

# Foreground/dev:
python3 server.py                          # http://127.0.0.1:8488
```

Offline instructions (if the service is down): on the NUC,
`sudo rc-service voice-recorder restart`; if that fails check
`~/voice-recorder/server-error.log`. If the page loads but says the engine
isn't installed, run the two setup commands above. If the page doesn't load
at all, confirm `tailscale serve status` still lists `:8488` and re-run the
serve command above.

Env overrides: `VOICE_RECORDER_PORT`, `VOICE_RECORDER_HOST`,
`VOICE_RECORDER_DATA_DIR`, `VOICE_RECORDER_MODELS_DIR`, `WHISPER_BIN`,
`FFMPEG_BIN`, `FFPROBE_BIN`, `WHISPER_THREADS` (default 4).

## Layout

- `server.py` — stdlib HTTP server + transcription queue worker
- `public/index.html` — the whole UI (mobile-first, no build step)
- `data/` — recordings, metadata, transcripts (gitignored)
- `models/` — ggml model files (gitignored; `tools/download-models.sh`)
- `voice-recorder.initd` — OpenRC service definition
- `test_voice_recorder.py` — tests (stub whisper-cli; no model needed)

## Tests

```sh
python3 -m unittest test_voice_recorder -v
```

- v1.0.1 (Dec 15, 2026): mic failures now name the actual error (NotAllowedError / NotReadableError / ...) with the fix for each, plus an "Open Voice Recorder directly" fallback link. Root cause of the Dec 15 "permission denied" with no prompt: the Service Launcher viewer iframe was not delegating `microphone` to this cross-origin frame (fixed in launcher v1.0.11).

- v1.0.2 (Dec 15, 2026): page is its own momentum scroll container (`overflow-y:auto` + `-webkit-overflow-scrolling:touch` + `overscroll-behavior:contain`), so it scrolls inside the Service Launcher's fixed viewer frame on iOS (same fix as Subscription Tracker v1.0.1).
