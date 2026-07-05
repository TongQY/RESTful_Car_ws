# RESTful_Car_ws

A FastAPI service for car-mounted camera research: it detects road-scene objects with a self-hosted YOLO model running inside the FastAPI server, then asks Gemini to turn the result into a useful research note.

## Why this exists

In autonomous driving and mobile robotics research, raw camera frames are cheap but useful annotations are not. A vehicle or robot can collect large amounts of visual data, but manually reviewing every frame is slow, repetitive, and expensive.

This project helps triage frames from a car or robot camera stream by combining a self-hosted local detector with a remote vision-language model. The goal is not to replace a validated safety stack. The goal is to quickly identify frames worth manual review: pedestrians, crowded traffic, near-field objects, traffic-control cues, or out-of-distribution obstacles.

## What it uses

- **REST API:** FastAPI with OpenAPI docs at `/docs`
- **Self-hosted local component:** Ultralytics YOLO11n running inside the FastAPI server for object detection
- **Remote AI service:** Google Gemini 2.5 Flash for multimodal scene reasoning
- **Secrets:** `.env` loaded with `python-dotenv` / Pydantic settings; API keys are never committed
- **Client demos:** live remote YOLO viewer, local Ollama LLM, cloud Gemini LLM, gTTS TTS, and Groq Whisper STT

## Architecture

```text
Camera / Video / Image
        |
        | HTTP request with base64 image
        v
FastAPI Server
        |
        | Local/self-hosted inference
        v
Ultralytics YOLO11n
        |
        | detections: labels, confidence scores, bounding boxes
        v
Risk Heuristic Layer
        |
        | optional scene reasoning request
        v
Google Gemini 2.5 Flash
        |
        v
JSON response: detections + risks + research note
```

The client does not run YOLO locally. The client captures frames, sends them to the REST API, receives JSON detection results, and visualizes the returned bounding boxes. YOLO inference runs inside the FastAPI server.

This distinction matters:

- **Client:** captures webcam/video frames and displays results.
- **FastAPI server:** runs the YOLO model and exposes REST endpoints.
- **Gemini cloud API:** provides remote scene reasoning.

## Endpoints

| Method | Path | Input | Output |
| ------ | ---- | ----- | ------ |
| GET | `/health` | none | JSON status for local and remote components |
| POST | `/detect` | JSON with `image_base64`, optional `confidence` | JSON YOLO detections and boxes |
| POST | `/scene/describe` | JSON with `image_base64`, `research_context`, optional `question` | JSON Gemini scene summary |
| POST | `/scene/assess` | JSON with `image_base64`, `research_context`, optional `confidence` | JSON combining YOLO detections, local risks, and Gemini recommendation |

This gives more than the required three endpoints. The main endpoint is `/scene/assess` because it uses both the self-hosted YOLO component and the remote AI service.

## OpenAPI documentation

After starting the server, open:

```text
http://127.0.0.1:8000/docs
```

Example screenshot:

![FastAPI docs](./data/docs.png)

## Project structure

```text
RESTful_Car_ws/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── local_model_setup.md
├── server/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── utils.py
│   └── services/
│       ├── yolo_service.py
│       ├── gemini_service.py
│       └── risk_service.py
├── client/
│   ├── README.md
│   ├── common.py
│   ├── live_yolo_client.py
│   ├── local_llm_demo.py
│   ├── cloud_llm_demo.py
│   ├── tts_demo.py
│   └── stt_demo.py
├── data/
│   ├── docs.png
│   ├── Yolo_screenshots.png
│   └── test_video.mp4
└── outputs/
    └── yolo_output.mp4
```

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/RESTful_Car_ws.git
cd RESTful_Car_ws

python -m venv .venv
. .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set the API keys you actually use.

Start the server:

```bash
uvicorn server.main:app --reload
```

Or expose it to other machines on the same network:

```bash
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## Environment variables

Create `.env` from `.env.example`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
YOLO_MODEL=yolo11n.pt
YOLO_CONFIDENCE=0.25
APP_NAME=RESTful_Car_ws
MAX_IMAGE_MB=8

# Optional client demos
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
GROQ_API_KEY=your_groq_api_key_here
GROQ_STT_MODEL=whisper-large-v3-turbo
TTS_LANG=en
```

Never commit `.env`.

## Quick API test

Run the server first:

```bash
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

Then test with an image:

```bash
bash scripts/test_api.sh ./img.jpg
```

The script checks:

1. `/health`
2. `/detect`
3. `/scene/assess`

A successful `/detect` response should look like this:

```json
{
  "model": "yolo11n.pt",
  "image_width": 1242,
  "image_height": 375,
  "inference_ms": 1008.98,
  "detections": [
    {
      "label": "car",
      "confidence": 0.8112,
      "box_xyxy": [167.63, 210.8, 380.79, 373.88],
      "area_px": 34759.74
    }
  ]
}
```

## Example curl usage

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Object detection

```bash
python - <<'PY'
import base64
import json
from pathlib import Path

image_path = Path("img.jpg")
payload = {
    "image_base64": base64.b64encode(image_path.read_bytes()).decode("ascii"),
    "confidence": 0.25
}

Path("detect_payload.json").write_text(json.dumps(payload), encoding="utf-8")
PY

curl -sS -X POST http://127.0.0.1:8000/detect \
  -H "Content-Type: application/json" \
  --data-binary @detect_payload.json | python -m json.tool
```

### Scene assessment

```bash
python - <<'PY'
import base64
import json
from pathlib import Path

image_path = Path("img.jpg")
payload = {
    "image_base64": base64.b64encode(image_path.read_bytes()).decode("ascii"),
    "research_context": "autonomous driving perception validation",
    "confidence": 0.25
}

Path("assess_payload.json").write_text(json.dumps(payload), encoding="utf-8")
PY

curl -sS -X POST http://127.0.0.1:8000/scene/assess \
  -H "Content-Type: application/json" \
  --data-binary @assess_payload.json | python -m json.tool
```

## Live camera/video client

This repo includes a small OpenCV client that opens a webcam or video file, calls the FastAPI `/detect` endpoint remotely, and displays YOLO bounding boxes on the frame.

Example screenshot:

![YOLO live client screenshot](./data/Yolo_screenshots.png)

The saved annotated video is located at:

```text
./outputs/yolo_output.mp4
```

Start the server first:

```bash
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

Webcam:

```bash
python client/live_yolo_client.py --source 0
```

Video file:

```bash
python client/live_yolo_client.py --source ./data/test_video.mp4
```

Remote server on another machine:

```bash
python client/live_yolo_client.py \
  --source 0 \
  --api-url http://192.168.1.50:8000/detect
```

Useful options:

```bash
python client/live_yolo_client.py \
  --source ./data/test_video.mp4 \
  --api-url http://127.0.0.1:8000/detect \
  --confidence 0.35 \
  --detect-every 3 \
  --resize-width 960 \
  --output outputs/annotated.mp4
```

Options:

- `--detect-every 3`: sends one frame every three frames.
- `--resize-width 960`: resizes frames before sending them to reduce payload and latency.
- `--output`: saves the annotated video.
- Press `q` or `ESC` to quit.
- Press `s` to save a screenshot.

## Client demos for local/cloud/voice components

The `client/` folder also contains four standalone demos:

| Script | Component | What it proves |
| ------ | --------- | -------------- |
| `client/local_llm_demo.py` | Ollama local LLM | Local text reasoning works without cloud calls |
| `client/cloud_llm_demo.py` | Gemini cloud LLM | Cloud text reasoning works with `GEMINI_API_KEY` |
| `client/tts_demo.py` | gTTS | Text can be converted to MP3 speech |
| `client/stt_demo.py` | Groq Whisper | Audio can be transcribed back to text |

## Local LLM demo: Ollama

This demo proves that a local LLM can run without sending text to a cloud service.

Start Ollama in one terminal:

```bash
ollama serve
```

Open another terminal and pull the recommended model:

```bash
ollama pull llama3.2:3b
```

Check that the model exists:

```bash
ollama list
```

Run the demo:

```bash
python client/local_llm_demo.py
```

Custom prompt:

```bash
python client/local_llm_demo.py \
  --model llama3.2:3b \
  --prompt "Summarize why a local LLM is useful for a robotics perception service."
```

Environment variables:

```env
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
```

## Cloud LLM demo: Gemini

This demo proves that the cloud LLM component works separately from the image endpoints.

Set a real key in `.env`:

```env
GEMINI_API_KEY=your_real_gemini_key
GEMINI_MODEL=gemini-2.5-flash
```

Run:

```bash
python client/cloud_llm_demo.py
```

Custom prompt:

```bash
python client/cloud_llm_demo.py \
  --prompt "Write a 100-word dataset triage note for a car-mounted camera image with many vehicles."
```

If this fails with `API key not valid`, the key is bad. The script is not the problem.

## TTS demo: gTTS

This demo generates an MP3 file from text. It needs internet access because `gTTS` uses Google's TTS service.

English example:

```bash
python client/tts_demo.py \
  --text "RESTful car workspace demo. Local YOLO detects objects and language models summarize scenes." \
  --output outputs/tts_demo.mp3
```

Mandarin example:

```bash
python client/tts_demo.py \
  --lang zh-CN \
  --text "This is a Mandarin speech demo for an autonomous driving perception service." \
  --output outputs/tts_demo_zh.mp3
```

Italian example:

```bash
python client/tts_demo.py \
  --lang it \
  --text "Questa è una demo vocale per un servizio di percezione nella guida autonoma." \
  --output outputs/tts_demo_it.mp3
```

Optional auto-open:

```bash
python client/tts_demo.py --text "Demo audio." --play
```

## STT demo: Groq Whisper

This demo transcribes an audio file with Groq's Whisper-compatible endpoint.

Set a real key in `.env`:

```env
GROQ_API_KEY=your_real_groq_key
GROQ_STT_MODEL=whisper-large-v3-turbo
```

Run it on the English TTS output:

```bash
python client/stt_demo.py --audio outputs/tts_demo.mp3
```

Mandarin audio example:

```bash
python client/stt_demo.py --audio outputs/tts_demo_zh.mp3 --language zh
```

Italian audio example:

```bash
python client/stt_demo.py --audio outputs/tts_demo_it.mp3 --language it
```

This demo intentionally takes an audio file instead of recording from a microphone. Microphone recording adds OS/audio-driver problems and does not prove anything about STT. Use a file first; once that works, add microphone capture only if it is actually needed.

## Italian TTS + STT end-to-end test

```bash
python client/tts_demo.py \
  --lang it \
  --text "Il sistema rileva veicoli e pedoni e genera una descrizione della scena." \
  --output outputs/tts_demo_it.mp3

python client/stt_demo.py --audio outputs/tts_demo_it.mp3 --language it
```

## Quick sanity run

A practical sequence:

```bash
python client/local_llm_demo.py --prompt "Give me one local LLM use case."
python client/cloud_llm_demo.py --prompt "Give me one cloud LLM use case."
python client/tts_demo.py --text "This is a speech synthesis demo." --output outputs/tts_demo.mp3
python client/stt_demo.py --audio outputs/tts_demo.mp3
```

If these four commands work, the project has clean evidence for local LLM, cloud LLM, TTS, and STT demos.

## Local model setup

The recommended local detector is:

```text
Ultralytics YOLO11n
```

The recommended local LLM is:

```text
Ollama + llama3.2:3b
```

Install Ollama, then run:

```bash
ollama serve
ollama pull llama3.2:3b
```

The YOLO model is loaded by the FastAPI server. The first run may download `yolo11n.pt`. After that, the model is cached locally.

For more details, read:

```text
local_model_setup.md
```


