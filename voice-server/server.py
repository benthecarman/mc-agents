#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "fastapi>=0.115",
#   "uvicorn>=0.32",
#   "python-multipart>=0.0.12",
#   "faster-whisper>=1.1.0",
#   "kokoro-onnx>=0.4.7",
#   "soundfile>=0.12.1",
#   "numpy>=1.26",
#   "httpx>=0.27",
# ]
# ///
"""
Local zero-OpenAI Speech server for mc-agents Voice of God.

Exposes OpenAI-compatible endpoints on 127.0.0.1:8791:
  - GET  /health
  - POST /v1/audio/transcriptions  (faster-whisper int8 on CPU, auto-converts webm/ogg via ffmpeg)
  - POST /v1/audio/speech          (Kokoro-82M ONNX neural TTS, default voice: am_onyx)

Model files are cached under /mnt/llm-models/mc-voice (or $MC_VOICE_MODEL_DIR).
"""

import io
import os
import subprocess
import tempfile
from pathlib import Path

import httpx
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from pydantic import BaseModel

MODEL_DIR = Path(os.environ.get("MC_VOICE_MODEL_DIR", "/mnt/llm-models/mc-voice"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

WHISPER_SIZE = os.environ.get("MC_WHISPER_MODEL", "small.en")
WHISPER_THREADS = int(os.environ.get("MC_WHISPER_THREADS", "8"))
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)


def download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[mc-voice] downloading {url} -> {dest}", flush=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
    tmp.replace(dest)
    print(f"[mc-voice] downloaded {dest.name} ({dest.stat().st_size // 1_048_576} MB)", flush=True)
    return dest


print(f"[mc-voice] loading faster-whisper ({WHISPER_SIZE}, int8, {WHISPER_THREADS} threads)...", flush=True)
whisper = WhisperModel(
    WHISPER_SIZE,
    device="cpu",
    compute_type="int8",
    cpu_threads=WHISPER_THREADS,
    download_root=str(MODEL_DIR / "whisper"),
)

kokoro_model = download_if_missing(KOKORO_MODEL_URL, MODEL_DIR / "kokoro-v1.0.onnx")
kokoro_voices = download_if_missing(KOKORO_VOICES_URL, MODEL_DIR / "voices-v1.0.bin")
print("[mc-voice] loading Kokoro-82M ONNX...", flush=True)
kokoro = Kokoro(str(kokoro_model), str(kokoro_voices))
print("[mc-voice] ready!", flush=True)

app = FastAPI(title="mc-agents local voice server")


@app.get("/health")
def health():
    return {
        "ok": True,
        "whisper": WHISPER_SIZE,
        "tts": "kokoro-v1.0.onnx",
        "voices": ["am_onyx", "am_adam", "bm_george", "bm_lewis", "af_heart"],
    }


def decode_to_wav16k(raw_bytes: bytes, suffix: str = ".webm") -> Path:
    """Normalizes any browser audio (webm/opus, ogg, mp4, wav) into 16kHz mono PCM WAV."""
    in_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    out_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    in_path = Path(in_file.name)
    out_path = Path(out_file.name)
    in_file.write(raw_bytes)
    in_file.close()
    out_file.close()
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(in_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "wav",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "ffmpeg decode failed")
        return out_path
    finally:
        in_path.unlink(missing_ok=True)


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    ctype = (request.headers.get("content-type") or "").lower()
    language = "en"
    suffix = ".webm"
    if "multipart/form-data" in ctype:
        form = await request.form()
        file = form.get("file")
        language = str(form.get("language") or "en")
        if file is None:
            return JSONResponse({"text": ""})
        raw = await file.read()
        suffix = Path(getattr(file, "filename", None) or "clip.webm").suffix or ".webm"
    else:
        raw = await request.body()
        if "wav" in ctype or raw[:4] == b"RIFF":
            suffix = ".wav"
        elif "ogg" in ctype:
            suffix = ".ogg"
        elif "mp4" in ctype or "m4a" in ctype:
            suffix = ".mp4"
    if len(raw) < 200:
        return JSONResponse({"text": ""})
    wav_path = None
    try:
        wav_path = decode_to_wav16k(raw, suffix=suffix)
        audio, _sr = sf.read(str(wav_path), dtype="float32")
        segments, _info = whisper.transcribe(
            audio,
            language=language or "en",
            vad_filter=True,
            beam_size=1,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return JSONResponse({"text": text})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT failed: {exc}") from exc
    finally:
        if wav_path is not None:
            wav_path.unlink(missing_ok=True)


class SpeechRequest(BaseModel):
    model: str = "kokoro"
    input: str
    voice: str = "am_onyx"
    speed: float = 0.96
    response_format: str = "wav"


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    text = req.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="empty input")
    voice = req.voice or "am_onyx"
    try:
        samples, sample_rate = kokoro.create(text, voice=voice, speed=req.speed, lang="en-us")
    except Exception:
        samples, sample_rate = kokoro.create(text, voice="am_onyx", speed=0.96, lang="en-us")
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return Response(content=buf.getvalue(), media_type="audio/wav")


if __name__ == "__main__":
    port = int(os.environ.get("MC_VOICE_PORT", "8791"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
