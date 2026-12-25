# VideoMoment

**Live demo:** [Open VideoMoment](https://nidhisahare-videomoment-cpu.hf.space/) · [Hosting status](https://huggingface.co/spaces/nidhisahare/VideoMoment-CPU) · [Run locally](#run-locally)

The hosted site was restored and MP4/WebM upload, ZeroGPU indexing, search, and question answering were verified on 25 December 2026. Free hosting may experience cold starts.

VideoMoment searches inside videos with natural language. A viewer can locate a spoken phrase, an object, an action, or on-screen text without scrubbing through an entire recording. Results include time ranges and previews. Questions about the video return an answer with evidence links when the retrieved material supports one.

Try one of the three indexed demos or upload an MP4 or WebM. Search for “a laptop showing woodland footage” in the citizen-science demo, or ask the Artemis II demo “What launch window does NASA announce?” Selecting a result or a citation jumps directly to that part of the video.

## Product demo

https://github.com/user-attachments/assets/f4cdee22-8bcd-433e-b8fb-e5611c6fc3d6

## Architecture

![VideoMoment architecture showing the browser, FastAPI website, ZeroGPU worker, storage, Neon, and Groq](docs/architecture.svg)

[Mermaid source](docs/architecture.mmd)

The [website Space](https://huggingface.co/spaces/nidhisahare/VideoMoment-CPU) serves the UI, API, and CPU retrieval. The [worker Space](https://huggingface.co/spaces/nidhisahare/VideoMoment) runs indexing on ZeroGPU. Hugging Face hosts both apps, Neon stores metadata, and Groq answers questions from retrieved evidence. The verified deployment used no paid hosting and needs no local server.

## Indexing and retrieval

### Index once on the GPU

The website validates the upload, records ownership, and submits the file to the worker with a server-side credential. The worker builds four timestamped sources of evidence.

| Evidence | Model and role |
| --- | --- |
| Visual content | **SigLIP base patch16 224** produces embeddings for sampled video frames and encodes text queries into the same visual-language space. |
| Spoken content | **Whisper base** transcribes the soundtrack into segments. **all-MiniLM-L6-v2** embeds those segments for semantic matching against the query. |
| Objects | **YOLO11n** records detected classes and confidence scores at sampled timestamps. |
| On-screen text | **EasyOCR** records recognized text and confidence at sampled timestamps. |

The worker exports a portable index ZIP. The website checks the manifest, file checksums, the source-video hash, archive entries, and size before importing features. The three public demos use prebuilt indexes. Search reuses stored video features while encoding the incoming query on the website.

### Rank and localize on the CPU

Query analysis estimates which modalities are likely to help. Reliability-aware fusion adjusts those weights using each modality’s score separation, dispersion, and evidence count. Nearby matches are grouped, then temporal localization uses shot boundaries, visual peaks, transcript intervals, and OCR evidence to refine the result windows. Overlapping intervals are deduplicated. Explicit spoken-phrase searches can return an empty result when the retrieved transcript contains no matching phrase.

### Answer from video evidence

The query router distinguishes timestamp search from factual questions and combined requests. Groq receives a bounded set of retrieved transcript and OCR evidence. The website validates the citations against that evidence and keeps their timestamps within the video’s duration. If it cannot validate support, it reports insufficient evidence. If the provider is unavailable, the matched moments remain available.

### Deliver media efficiently

The demo gallery preloads three small JPEGs. Timeline previews come from frames extracted every two seconds and served at 240 pixels wide. Uploaded videos get thumbnails after indexing. Demo MP4s put playback metadata at the beginning of the file, and the server supports HTTP byte ranges for playback and seeking. Private media uses a video-bound playback ticket whose expiry cannot extend beyond the visitor session.

## Technology stack

- **Application** — Python 3.12, FastAPI, Gradio, vanilla JavaScript, HTML, and CSS.
- **ML and media** — PyTorch, Transformers, Sentence Transformers, Whisper, Ultralytics YOLO, EasyOCR, OpenCV, FFmpeg, and FFprobe.
- **Cloud and data** — Hugging Face Spaces and ZeroGPU, PostgreSQL on Neon through SQLAlchemy and Psycopg, and Groq for hosted Q&A. Local Q&A can use Ollama.

## Verified production results

The measurements below come from live tests on 14 December 2026. Browser timings were single runs. The late reload could reuse cached JPEGs, and the search timings reflect a small concurrent sample.

| Check | Observed result |
| --- | --- |
| Demo thumbnail rendering | First image **14.56 s → 8.72 s** in the initial before-and-after runs. All three images appeared by **10.21 s** after the first media release and **1.27 s** on a later reload that could reuse cached JPEGs. |
| Search latency with two concurrent clients | **20/20** successful calls. Public HTTP median **4.05 s**, P95 **26.92 s**. Server-reported retrieval median **0.257 s**, P95 **0.309 s**. |
| Short synthetic MP4 and WebM uploads | Both completed upload, ZeroGPU indexing, archive import, private JPEG delivery, search, grounded Q&A, and range playback. Worker-reported GPU computation was **6.47 s** for the 12-second MP4 and **6.06 s** for the 8-second WebM. |
| Upload size boundary | Exactly **250 MiB** `(262,144,000 bytes)` returned **HTTP 201**. One byte more returned **HTTP 413**. |
| GPU quota rejection | A live ZeroGPU refusal produced a retry-after-reset message. The gallery stayed available, and the owner’s original upload still returned **HTTP 206**. |
| Playback and seeking | All three demos returned **HTTP 206 Partial Content**. A grounded evidence button started playback at **66.0 s**, observed **1.17 s** after the click. |
| Restart cleanup | After an explicit Space restart, the normal startup scheduler removed a backdated synthetic visitor and video record plus representative upload, thumbnail, archive, index, and metadata files. It preserved fresh control records and all three demos. |

In a six-query positive comparison across speech, OCR, and a combined query, the updated release achieved **6/6 Recall@1**, **1.00 MRR**, and **0.716 mean best temporal IoU** at five results. Relevance used an IoU threshold of 0.30. Two absent spoken-mention cases went from returning matches to returning none. Those two cases informed the query rule. The small evaluation does not establish general retrieval accuracy.

## Security and data lifecycle

- Visitor tokens are hashed in PostgreSQL. Upload ownership gates metadata, search, Q&A, thumbnails, and ticket issuance. Cross-visitor requests were denied in live tests.
- Private playback and JPEG access require owner authorization or a valid media ticket. The worker requires a shared secret on the server-to-server request. Worker configuration returned HTTP 401 without authentication.
- The public deployment uses a **two-hour** visitor and upload retention window and limits expensive indexing to **one active job**. The cleanup scheduler runs at startup and periodically, skipping active jobs, locked media, and demo assets. The worker separately expires temporary exports and cache files.
- Private media files live on ephemeral Space storage. A Space replacement can discard uploaded media even when its metadata survives in PostgreSQL.

## Repository layout

```text
app.py                  Website Space launcher and FastAPI startup integration
backend/                Website API, retrieval, authorization, and cleanup
frontend/               Public interface, styles, and browser playback
worker/app.py           ZeroGPU entry point and worker authentication
worker/backend/         Worker-side feature extraction
worker/gpu_export.py    Portable index archive writer
worker/README.md        Worker Space settings
deploy/website/         Website Space settings
docs/architecture.mmd   Editable architecture diagram
```

## Run locally

Use Python 3.12, PostgreSQL, and FFmpeg with `ffprobe` on your `PATH`. Create an empty PostgreSQL database first. The setup below demonstrates the API with your own video files.

```bash
git clone https://github.com/Nidhi-Sahare/VideoMoment.git
cd VideoMoment
python -m venv .venv
source .venv/bin/activate                 # PowerShell uses .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a **local, untracked** `.env` file in the repository root. Set `DATABASE_URL` to your own PostgreSQL connection URL using the `postgresql+psycopg` driver (for example, `postgresql+psycopg://USER:PASSWORD@localhost:5432/videomoment` with your own credentials). For local indexing, set `DEPLOY_MODE=local`, `VIDEOMOMENT_INDEXING_PROVIDER=local`, and `LLM_PROVIDER=ollama`. Set `FRONTEND_ORIGINS=http://127.0.0.1:8000` if needed. Keep `.env` and any API keys out of Git; production credentials belong in the hosting provider's secrets manager. Place the official Ultralytics `yolo11n.pt` weights at the repository root for local indexing. The other model files are acquired when used. For local Q&A, run Ollama with `llama3.2:3b`, or set `LLM_PROVIDER=groq` and supply your own `GROQ_API_KEY`. Search works independently of the answer provider.

```bash
python backend/models.py
python -m uvicorn main:app --app-dir backend --env-file .env --host 127.0.0.1 --port 8000
```

Open [the local app](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Local mode can compute indexes on the available hardware and may be slow on a CPU. The GitHub checkout ships without the live demo videos, thumbnails, or precomputed indexes. Those assets, and their sample records, are configured separately in production.

```bash
python -m unittest discover -s backend -p test_video_lifecycle.py
python backend/query_router.py
python backend/temporal_localization.py --self-test
node --check frontend/script.js
node frontend/test_playback.js
python -m unittest discover -s backend -p test_retrieval_regression.py
```

## Cloud deployment

- **Website Space** — Deploy `app.py`, `backend/`, `frontend/`, and `requirements.txt` at the Space root. Use the Space metadata in `deploy/website/README.md` as its `README.md`. Preserve the existing demo media, sample records, thumbnail archives, and index assets. Configure `VIDEOMOMENT_GPU_SPACE`, `LLM_PROVIDER=groq`, and the desired anonymous-processing setting. Keep `DATABASE_URL`, `GROQ_API_KEY`, and `WORKER_API_KEY` in Space secrets.
- **Worker Space** — Deploy the contents of `worker/` at the root of a Gradio ZeroGPU Space. Supply the corresponding YOLO11n weights and FFmpeg/FFprobe on the worker. Set the same `WORKER_API_KEY` in the worker’s Space secrets. The website also requires FFmpeg/FFprobe for validation and thumbnails.

Verified code references on Hugging Face are [website `f72a3eb`](https://huggingface.co/spaces/nidhisahare/VideoMoment-CPU/tree/f72a3eb37b06354137ec4be712ecaafca68d338a) and [worker `f6b717c`](https://huggingface.co/spaces/nidhisahare/VideoMoment/tree/f6b717cd7d6e0d889eec1410d5c92c92307ca27c). The source mirror excludes runtime media, generated assets, model weights, and unused duplicate worker code.

If the website reports `Cannot find empty port in range: 7860-7860`, inspect the website Space's runtime logs. The website launcher now allows up to 90 seconds for server startup rather than treating a slow startup as a port conflict. Restart the Space from its settings if needed. Verify the direct application URL and a demo search after restart. Do not change the advertised serving port without coordinating the host configuration. GitHub changes do not automatically redeploy the Spaces.

## Known limitations

- ZeroGPU queues, cold starts, and free usage quotas affect indexing. A clip within the five-minute upload limit can still request more GPU time than is currently available.
- Public YouTube import is intentionally unavailable. Upload an MP4 or WebM you own or have permission to use.
- The 25 December live tests reproduced a sample playback error after an upload and a subsecond timestamp display issue. The fixes and regression checks are on GitHub; the website Space must be redeployed to apply them. Secondary search matches can still be irrelevant, so inspect the evidence.
- Video encoding, speech quality, small text, and ambiguous descriptions affect evidence quality. Answers depend on the transcript and OCR retrieved for the question.
- Quotas, playback tickets, and active job coordination are process-local. The deployed website uses a single process.
