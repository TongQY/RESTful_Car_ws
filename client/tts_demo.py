#!/usr/bin/env python3
"""Demo: text-to-speech with gTTS.

Run:
    python client/tts_demo.py --text "RESTful car workspace demo." --output outputs/tts_demo.mp3

This uses Google's public TTS endpoint through gTTS, so it needs internet access.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
from pathlib import Path

from common import ensure_parent_dir, env_or_default, load_project_env


def synthesize(text: str, lang: str, output: Path, slow: bool) -> None:
    from gtts import gTTS

    ensure_parent_dir(output)
    tts = gTTS(text=text, lang=lang, slow=slow)
    tts.save(str(output))


def play_file(path: Path) -> None:
    system = platform.system().lower()
    try:
        if system == "darwin":
            subprocess.Popen(["open", str(path)])
        elif system == "windows":
            os.startfile(path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as exc:
        print(f"Could not auto-play {path}: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TTS demo using gTTS.")
    parser.add_argument(
        "--text",
        default=(
            "RESTful Car workspace: local YOLO detects objects, and language models "
            "help summarize useful research scenes."
        ),
        help="Text to synthesize.",
    )
    parser.add_argument(
        "--text-file",
        type=Path,
        help="Optional UTF-8 text file. If set, it overrides --text.",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="gTTS language code. Default: TTS_LANG or en. Use zh-CN for Mandarin.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/tts_demo.mp3"))
    parser.add_argument("--slow", action="store_true", help="Generate slower speech.")
    parser.add_argument("--play", action="store_true", help="Open the generated audio file.")
    return parser


def main() -> None:
    load_project_env()
    args = build_parser().parse_args()

    text = args.text
    if args.text_file:
        text = args.text_file.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("No text provided.")

    lang = args.lang or env_or_default("TTS_LANG", "en")
    synthesize(text=text, lang=lang, output=args.output, slow=args.slow)

    print(f"TTS audio saved to: {args.output}")
    print(f"Language: {lang}")
    print(f"Characters: {len(text)}")

    if args.play:
        play_file(args.output)


if __name__ == "__main__":
    main()
