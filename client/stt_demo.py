#!/usr/bin/env python3
"""Demo: speech-to-text with Groq Whisper-compatible API.

Run:
    python client/stt_demo.py --audio outputs/tts_demo.mp3

Requires GROQ_API_KEY in .env or the shell environment.
"""

from __future__ import annotations

import argparse
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

from common import env_or_default, load_project_env, require_env


def transcribe_audio(
    api_key: str,
    audio_path: Path,
    model: str,
    language: str | None,
    timeout: float,
) -> dict[str, Any]:
    if not audio_path.exists():
        raise SystemExit(f"Audio file does not exist: {audio_path}")
    if not audio_path.is_file():
        raise SystemExit(f"Not a file: {audio_path}")

    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    mime_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
    data: dict[str, str] = {
        "model": model,
        "response_format": "json",
        "temperature": "0",
    }
    if language:
        data["language"] = language

    headers = {"Authorization": f"Bearer {api_key}"}
    with audio_path.open("rb") as f:
        files = {"file": (audio_path.name, f, mime_type)}
        response = requests.post(url, headers=headers, files=files, data=data, timeout=timeout)

    if response.status_code != 200:
        raise SystemExit(f"Groq STT returned HTTP {response.status_code}: {response.text[:1000]}")
    return response.json()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="STT demo using Groq Whisper.")
    parser.add_argument("--audio", type=Path, required=True, help="Audio file: mp3, wav, m4a, flac, etc.")
    parser.add_argument(
        "--model",
        default=None,
        help="Groq STT model. Default: GROQ_STT_MODEL or whisper-large-v3-turbo",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional ISO language code, for example en or zh.",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def main() -> None:
    load_project_env()
    args = build_parser().parse_args()

    api_key = require_env(
        "GROQ_API_KEY",
        "Fix it: add GROQ_API_KEY to .env. Do not confuse it with GEMINI_API_KEY.",
    )
    model = args.model or env_or_default("GROQ_STT_MODEL", "whisper-large-v3-turbo")

    started = time.perf_counter()
    data = transcribe_audio(
        api_key=api_key,
        audio_path=args.audio,
        model=model,
        language=args.language,
        timeout=args.timeout,
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    print(f"STT model: {model}")
    print(f"Audio: {args.audio}")
    print(f"Client elapsed: {elapsed_ms} ms")
    print("\nTranscript:\n")
    print((data.get("text") or "").strip())


if __name__ == "__main__":
    main()
