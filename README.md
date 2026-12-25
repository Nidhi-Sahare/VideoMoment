# VideoMoment

**Multimodal video moment retrieval using computer vision, speech understanding, and evidence-grounded AI.**

[Live demo](https://nidhisahare-videomoment-cpu.hf.space/) · [Run locally](#run-locally)

VideoMoment lets you search inside videos using natural language. Find a specific spoken phrase, visual scene, object, or piece of on-screen text without watching the entire video. It returns relevant moments with timestamps, previews, and direct playback. You can also ask questions about a video and receive answers supported by timestamped evidence.

## Product demo

https://github.com/user-attachments/assets/f4cdee22-8bcd-433e-b8fb-e5611c6fc3d6

## Features

- **Multimodal search:** Search visual content, speech, detected objects, and on-screen text.
- **Natural language queries:** Describe the moment you want to find rather than specifying an exact timestamp.
- **Temporal localization:** Retrieve ranked time intervals and jump directly to relevant moments.
- **Video question answering:** Ask questions and receive answers with supporting evidence and clickable timestamps.
- **Video indexing:** Upload MP4 or WebM videos, or explore three pre-indexed samples.
- **Interactive playback:** Browse timestamped previews and seek directly to matching video segments.

Example queries:

- "What launch window does NASA announce?"
- "Find a laptop showing woodland footage."
- "What does Anthony Bourdain discuss in his speech?"

## Architecture

![VideoMoment architecture showing the browser, FastAPI website, ZeroGPU worker, storage, Neon, and Groq](docs/architecture.svg)

[Editable architecture diagram](docs/architecture.mmd)

VideoMoment uses a split CPU/GPU architecture. The [website Space](https://huggingface.co/spaces/nidhisahare/VideoMoment-CPU) serves the frontend, API, search, and question answering. The [ZeroGPU worker](https://huggingface.co/spaces/nidhisahare/VideoMoment) performs compute-intensive indexing. PostgreSQL stores video and session metadata, while the website imports and reuses precomputed feature indexes for retrieval.

## How it works

### 1. Video ingestion

The API validates uploaded videos, records ownership, and sends the media to the GPU worker for indexing. FFmpeg and FFprobe support video/audio processing and validation.

### 2. Multimodal feature extraction

| Modality | Model | Extracted evidence |
| --- | --- | --- |
| Visual | SigLIP base patch16 224 | Timestamped frame embeddings |
| Speech | Whisper base | Transcribed speech segments |
| Semantic text | all-MiniLM-L6-v2 | Transcript embeddings |
| Object detection | YOLO11n | Detected objects and confidence scores |
| On-screen text | EasyOCR | Timestamped OCR text |

The worker exports a portable feature index. The website validates its manifest and checksums before importing it. A video is indexed once and its stored features are reused for subsequent queries.

### 3. Search and multimodal fusion

The query is analyzed to determine which modalities are most useful. Reliability-aware fusion combines visual, speech, object, and OCR similarity scores, adjusting their weights according to evidence quality.

### 4. Temporal localization

Retrieval candidates are refined using scene boundaries, visual similarity peaks, transcript intervals, and OCR evidence. Overlapping intervals are deduplicated and ranked, producing timestamped video moments rather than isolated frames.

### 5. Evidence-grounded question answering

The query router distinguishes moment retrieval from factual questions. An LLM receives relevant transcript and OCR evidence, generates an answer, and returns supporting citations. Citations are validated against the retrieved evidence; when support is insufficient, the system can report that instead.

### 6. Interactive playback

The frontend displays matching intervals, previews, and answer citations. Selecting a result seeks to the corresponding moment. HTTP range requests support efficient video playback.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Frontend | HTML, CSS, Vanilla JavaScript |
| Backend | Python, FastAPI, Gradio |
| Deep learning | PyTorch, Hugging Face Transformers, Sentence Transformers |
| Computer vision | SigLIP, YOLO11n, EasyOCR, OpenCV |
| Speech recognition | OpenAI Whisper |
| Language models | Groq (hosted), Ollama with Llama 3.2 3B (local) |
| Media processing | FFmpeg, FFprobe |
| Database | PostgreSQL, Neon, SQLAlchemy, Psycopg |
| Deployment | Hugging Face Spaces, ZeroGPU |

## Security and data handling

- Visitor sessions and video ownership protect private uploads, search, and playback.
- Private media uses time-limited playback tickets, and worker requests are authenticated server-to-server.
- The public deployment uses a two-hour retention window for visitor uploads and scheduled cleanup.
- Credentials belong in environment variables or hosting secrets, never in source control.

## Repository structure

```text
app.py                  Website Space entry point
backend/                API, retrieval, localization, auth, cleanup
frontend/               Web interface and interactive playback
worker/                 ZeroGPU indexing and feature export
deploy/website/         Website deployment configuration
docs/                   Architecture documentation
```

## Run locally

Requirements: Python 3.12, PostgreSQL, FFmpeg/FFprobe, and Git.

```bash
git clone https://github.com/Nidhi-Sahare/VideoMoment.git
cd VideoMoment
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment using `.\.venv\Scripts\Activate.ps1`.

Create a local PostgreSQL database and an untracked `.env` file in the repository root:

```dotenv
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/videomoment
DEPLOY_MODE=local
VIDEOMOMENT_INDEXING_PROVIDER=local
LLM_PROVIDER=ollama
FRONTEND_ORIGINS=http://127.0.0.1:8000
```

Replace the database placeholders with your own credentials. Place the official YOLO11n weights (`yolo11n.pt`) at the repository root. Other model files are acquired when needed. For local question answering, run Ollama with `llama3.2:3b`, or use `LLM_PROVIDER=groq` with your own `GROQ_API_KEY`. Search works independently of the LLM provider.

```bash
python backend/models.py
python -m uvicorn main:app --app-dir backend --env-file .env --host 127.0.0.1 --port 8000
```

Open [the local application](http://127.0.0.1:8000/) or [API documentation](http://127.0.0.1:8000/docs).

The repository excludes hosted demo media, generated indexes, and model weights. You can use your own videos locally.

## Tests

```bash
python -m unittest discover -s backend -p test_video_lifecycle.py
python -m unittest discover -s backend -p test_retrieval_regression.py
python backend/query_router.py
python backend/temporal_localization.py --self-test
node --check frontend/script.js
node frontend/test_playback.js
```

## Limitations

- Free hosted GPU quotas and cold starts may affect indexing time.
- The public demo supports authorized MP4 and WebM uploads up to 250 MiB and five minutes. YouTube import is not available in public mode.
- Retrieval quality depends on the video, audio clarity, text visibility, and query specificity. Answers rely on retrieved evidence.
