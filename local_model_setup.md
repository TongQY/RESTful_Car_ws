# Local model setup

This project uses two local components:

1. Ultralytics YOLO11n for local object detection in the FastAPI server.
2. Ollama + Llama 3.2 3B for the optional local LLM client demo.

## 1. Local YOLO setup

Install Python dependencies:

```bash
pip install -r requirements.txt
```

The first request to `/detect` downloads `yolo11n.pt` automatically if it is not already present.

CPU-only execution is fine for the course demo. YOLO11n is intentionally small. GPU is faster, but not required.

Configure YOLO in `.env`:

```env
YOLO_MODEL=yolo11n.pt
YOLO_CONFIDENCE=0.25
```

If you use a custom model, commit only the setup instructions, not huge model weights. Put weights in `models/` locally and keep them out of Git.

## 2. Local LLM setup with Ollama

Install Ollama from its official installer for your OS, then start the service:

```bash
ollama serve
```

In another terminal, pull the recommended small CPU-friendly model:

```bash
ollama pull llama3.2:3b
```

Check that the model exists:

```bash
ollama list
```

Configure the client demo in `.env`:

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
```

Run the demo from the project root:

```bash
python client/local_llm_demo.py --prompt "Explain one useful local LLM role in this project."
```

If this fails, do not blame FastAPI. The local LLM demo talks directly to Ollama, so the usual causes are: Ollama is not running, the model has not been pulled, or the URL is wrong.
