#!/usr/bin/env python3
"""Demo: call the cloud LLM service, Google Gemini.

Run:
    python client/cloud_llm_demo.py --prompt "Write a short dataset triage note."

Requires GEMINI_API_KEY in .env or the shell environment.
"""

from __future__ import annotations

import argparse
import time

from common import env_or_default, load_project_env, require_env


def call_gemini(api_key: str, model: str, prompt: str) -> str:
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cloud LLM demo using Google Gemini.")
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model. Default: GEMINI_MODEL or gemini-2.5-flash",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "For a robotics course project called RESTful_Car_ws, write a concise "
            "research note explaining why combining YOLO detections with a cloud LLM "
            "is useful for car-mounted camera dataset triage."
        ),
    )
    return parser


def main() -> None:
    load_project_env()
    args = build_parser().parse_args()

    api_key = require_env(
        "GEMINI_API_KEY",
        "Fix it: copy .env.example to .env and put a real Gemini API key there.",
    )
    model = args.model or env_or_default("GEMINI_MODEL", "gemini-2.5-flash")

    started = time.perf_counter()
    text = call_gemini(api_key=api_key, model=model, prompt=args.prompt)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    print(f"Cloud LLM: {model}")
    print(f"Client elapsed: {elapsed_ms} ms")
    print("\nResponse:\n")
    print(text)


if __name__ == "__main__":
    main()
