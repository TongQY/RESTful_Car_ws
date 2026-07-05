# Client demos

This folder contains small client-side demos for the project. They are intentionally separate from the FastAPI server so you can prove that the system works as a REST service and that the recommended local/cloud/voice components are usable.

## 0. Install dependencies

From the project root:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add the keys you actually use. Do not commit `.env`.

## 1. Live remote YOLO viewer

This client opens a webcam, video file, or video stream URL. It sends frames to the RESTful_Car_ws FastAPI `/detect` endpoint and draws the returned YOLO bounding boxes on the live image.

The client does not run YOLO locally. YOLO runs inside the FastAPI server. That is the whole point: the camera/video process is separate from the REST service.

Start the server first:

```bash
uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

Check:

```bash
curl http://127.0.0.1:8000/health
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

- `--detect-every 3`: send one frame every three frames. This is much more realistic than hammering the server on every frame.
- `--resize-width 960`: send smaller frames to reduce network payload and latency.
- `--output`: save the annotated video.
- Press `q` or `ESC` to quit.
- Press `s` to save a screenshot.

## 2. Local LLM demo: Ollama

This proves the local LLM component can run without sending text to the cloud.

Install and start Ollama, then pull the recommended small model:

```bash
ollama serve
ollama pull llama3.2:3b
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

## 3. Cloud LLM demo: Gemini

This proves the cloud LLM component works separately from the image endpoints.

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

## 4. TTS demo: gTTS

This generates an MP3 file from text. It needs internet access because `gTTS` uses Google's TTS service.

```bash
python client/tts_demo.py \
  --text "RESTful car workspace demo. Local YOLO detects objects and language models summarize scenes." \
  --output outputs/tts_demo.mp3
```

Mandarin example:

```bash
python client/tts_demo.py \
  --lang zh-CN \
  --text "这是一个自动驾驶感知服务的语音演示。" \
  --output outputs/tts_demo_zh.mp3
```

Italian example:

```bash
python client/tts_demo.py \
  --lang it \
  --text "Questa è una demo vocale per un servizio di percezione nella guida autonoma." \
  --output outputs/tts_demo_it.mp3
```


## 5. STT demo: Groq Whisper

This transcribes an audio file with Groq's Whisper-compatible endpoint.

Set a real key in `.env`:

```env
GROQ_API_KEY=your_real_groq_key
GROQ_STT_MODEL=whisper-large-v3-turbo
```

Run it on the TTS output:

```bash
python client/stt_demo.py --audio outputs/tts_demo.mp3
```

Chinese audio example:

```bash
python client/stt_demo.py --audio outputs/tts_demo_zh.mp3 --language zh
```

Italian audio example:

```bash
python client/stt_demo.py --audio outputs/tts_demo_it.mp3 --language it
```

End-to-end Italian voice test:

```bash
python client/tts_demo.py \
  --lang it \
  --text "Il sistema rileva veicoli e pedoni e genera una descrizione della scena." \
  --output outputs/tts_demo_it.mp3

python client/stt_demo.py --audio outputs/tts_demo_it.mp3 --language it
```

This demo intentionally takes an audio file instead of recording from a microphone. Microphone recording adds OS/audio-driver pain and proves nothing about STT. Use a file first; once that works, add microphone capture if you actually need it.

## Quick sanity run

A practical sequence:

```bash
python client/local_llm_demo.py --prompt "Give me one local LLM use case."
python client/cloud_llm_demo.py --prompt "Give me one cloud LLM use case."
python client/tts_demo.py --text "This is a speech synthesis demo." --output outputs/tts_demo.mp3
python client/stt_demo.py --audio outputs/tts_demo.mp3
```

If these four commands work, you have clean evidence for local LLM, cloud LLM, TTS, and STT demos.
