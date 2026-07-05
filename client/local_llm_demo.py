#!/usr/bin/env python3
"""Demo: call a local LLM through Ollama's HTTP API.

Start Ollama first, for example:
    ollama serve
    ollama pull llama3.2:3b

Then run:
    python client/local_llm_demo.py --prompt "Explain this project in one sentence."
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import requests

from common import env_or_default, load_project_env


def call_ollama(
    base_url: str,
    model: str,
    prompt: str,
    system: str,
    timeout: float,
    temperature: float,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }

    started = time.perf_counter()
    try:
        response = requests.post(url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise SystemExit(
            f"Could not reach Ollama at {url}: {exc}\n"
            "Fix it: run `ollama serve`, then `ollama pull llama3.2:3b`."
        ) from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    if response.status_code != 200:
        raise SystemExit(
            f"Ollama returned HTTP {response.status_code}: {response.text[:800]}\n"
            f"Check that model `{model}` exists: `ollama list`."
        )

    data = response.json()
    data["client_elapsed_ms"] = elapsed_ms
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local LLM demo using Ollama.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Ollama base URL. Default: OLLAMA_BASE_URL or http://127.0.0.1:11434",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model. Default: OLLAMA_MODEL or llama3.2:3b",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "I am building a RESTful service for car-mounted camera research. "
            "Give me three practical use cases for a local LLM in this project."
        ),
        help="User prompt sent to the local model.",
    )
    parser.add_argument(
        "--system",
        default=(
            "You are a concise robotics research assistant. Be concrete and avoid hype."
        ),
        help="System message for the local model.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--json", action="store_true", help="Print raw JSON response.")
    return parser


def main() -> None:
    load_project_env()
    args = build_parser().parse_args()

    base_url = args.base_url or env_or_default("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    model = args.model or env_or_default("OLLAMA_MODEL", "llama3.2:3b")

    data = call_ollama(
        base_url=base_url,
        model=model,
        prompt=args.prompt,
        system=args.system,
        timeout=args.timeout,
        temperature=args.temperature,
    )

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    print(f"Local LLM: {model}")
    print(f"Endpoint: {base_url.rstrip('/')}/api/generate")
    print(f"Client elapsed: {data.get('client_elapsed_ms')} ms")
    print("\nResponse:\n")
    print((data.get("response") or "").strip())


if __name__ == "__main__":
    main()
