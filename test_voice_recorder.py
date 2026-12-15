#!/usr/bin/env python3
"""Tests: run server.py on an ephemeral port with a stub whisper-cli.

Run: python3 -m unittest test_voice_recorder -v   (or python3 test_voice_recorder.py)
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STUB_WHISPER = """#!/bin/sh
# stub whisper-cli: writes <out>.json like the real -oj output
out=""
prev=""
for a in "$@"; do [ "$prev" = "-of" ] && out="$a"; prev="$a"; done
echo "whisper_print_progress_callback: progress = 50%" >&2
cat > "$out.json" <<'JSON'
{"transcription":[{"offsets":{"from":0,"to":1200},"text":" Hello stub world."},
{"offsets":{"from":1200,"to":2400},"text":" Second segment."}]}
JSON
echo "whisper_print_progress_callback: progress = 100%" >&2
"""


def req(port, method, path, body=None, headers=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                               data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


class VoiceRecorderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        (base / "models").mkdir()
        (base / "models" / "ggml-tiny.en.bin").write_bytes(b"stub-model")
        stub = base / "whisper-cli"
        stub.write_text(STUB_WHISPER)
        stub.chmod(0o755)
        # tiny real wav via python wave module
        import wave
        cls.wav = base / "sample.wav"
        with wave.open(str(cls.wav), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 16000)
        cls.port = 18988
        env = {**os.environ,
               "VOICE_RECORDER_PORT": str(cls.port),
               "VOICE_RECORDER_DATA_DIR": str(base / "data"),
               "VOICE_RECORDER_MODELS_DIR": str(base / "models"),
               "WHISPER_BIN": str(stub)}
        cls.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "server.py")], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for _ in range(50):
            try:
                code, _, _ = req(cls.port, "GET", "/api/status")
                if code == 200:
                    break
            except Exception:
                time.sleep(0.2)
        else:
            raise RuntimeError("server did not start: " + cls.proc.stdout.read())

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.tmp.cleanup()

    def upload(self, transcribe="1", name="sample.wav", title="Test%20clip"):
        return req(self.port, "POST", "/api/recordings",
                   body=self.wav.read_bytes(),
                   headers={"Content-Type": "audio/wav", "X-File-Name": name,
                            "X-Title": title, "X-Transcribe": transcribe,
                            "X-Model": "tiny.en"})

    def wait_done(self, rec_id):
        for _ in range(60):
            _, _, body = req(self.port, "GET", "/api/recordings")
            rec = [r for r in json.loads(body)["recordings"] if r["id"] == rec_id][0]
            if rec["status"] in ("done", "error"):
                return rec
            time.sleep(0.5)
        self.fail("transcription never finished")

    def test_status_engine_ready(self):
        code, _, body = req(self.port, "GET", "/api/status")
        data = json.loads(body)
        self.assertEqual(code, 200)
        self.assertTrue(data["engine"]["available"])
        self.assertEqual(data["version"], (ROOT / "VERSION").read_text().strip())

    def test_upload_transcribe_flow(self):
        code, _, body = self.upload()
        self.assertEqual(code, 201)
        rec = self.wait_done(json.loads(body)["id"])
        self.assertEqual(rec["status"], "done", rec.get("error"))
        self.assertEqual(rec["transcript"], "Hello stub world. Second segment.")
        self.assertEqual(len(rec["segments"]), 2)
        code, _, body = req(self.port, "GET", f"/api/recordings/{rec['id']}/transcript")
        self.assertEqual(code, 200)
        self.assertIn(b"Hello stub world", body)

    def test_audio_range(self):
        _, _, body = self.upload(transcribe="0")
        rec_id = json.loads(body)["id"]
        code, headers, body = req(self.port, "GET", f"/api/recordings/{rec_id}/audio",
                                  headers={"Range": "bytes=0-99"})
        self.assertEqual(code, 206)
        self.assertEqual(len(body), 100)
        self.assertIn("bytes 0-99/", headers["Content-Range"])

    def test_rejects_bad_type_and_traversal(self):
        code, _, _ = self.upload(name="evil.exe")
        self.assertEqual(code, 415)
        code, _, _ = req(self.port, "GET", "/api/recordings/../../etc/passwd/audio")
        self.assertEqual(code, 404)
        code, _, _ = req(self.port, "DELETE", "/api/recordings/" + "0" * 32)
        self.assertEqual(code, 404)

    def test_rename_and_delete(self):
        _, _, body = self.upload(transcribe="0")
        rec_id = json.loads(body)["id"]
        code, _, body = req(self.port, "POST", f"/api/recordings/{rec_id}/rename",
                            body=json.dumps({"title": "Renamed"}).encode(),
                            headers={"Content-Type": "application/json"})
        self.assertEqual(json.loads(body)["title"], "Renamed")
        code, _, _ = req(self.port, "DELETE", f"/api/recordings/{rec_id}")
        self.assertEqual(code, 200)
        code, _, _ = req(self.port, "GET", f"/api/recordings/{rec_id}/audio")
        self.assertEqual(code, 404)

    def test_index_served(self):
        code, _, body = req(self.port, "GET", "/")
        self.assertEqual(code, 200)
        self.assertIn(b"Voice Recorder", body)
        self.assertNotIn(b"requestFullscreen", body)


class ScrollContainer(unittest.TestCase):
    def test_page_is_its_own_scroll_container(self):
        # Regression sweep (Dec 15, 2026): same iOS launcher-iframe scroll
        # refusal fixed in Subscription Tracker v1.0.1.
        html = (Path(__file__).parent / 'public' / 'index.html').read_text()
        self.assertIn("overflow-y:auto", html)
        self.assertIn("-webkit-overflow-scrolling:touch", html)
        self.assertIn("overscroll-behavior:contain", html)

if __name__ == "__main__":
    unittest.main(verbosity=2)
