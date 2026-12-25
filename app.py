import os
import sys
import json
import logging
import shutil
import tempfile
from pathlib import Path

import gradio as gr
import spaces
import torch

ROOT = Path(__file__).resolve().parent


class RedactMediaQuery(logging.Filter):
    def filter(self, record):
        if isinstance(record.args, tuple) and len(record.args) == 5:
            client, method, path, protocol, status = record.args
            if isinstance(path, str) and path.startswith("/videos/"):
                record.args = (client, method, path.partition("?")[0], protocol, status)
        return True


logging.getLogger("uvicorn.access").addFilter(RedactMediaQuery())

os.environ["DEPLOY_MODE"] = "public"
os.environ.setdefault("ANONYMOUS_PROCESSING_ENABLED", "false")
os.environ["VIDEOMOMENT_INDEXING_PROVIDER"] = "cloud"

sys.path.insert(0, str(ROOT / "backend"))

VIDEOS = {
    "NASA Artemis II": "ad9071be01d54bb5870bafc7d20d725d",
    "Anthony Bourdain": "79eb5f85032e47269f866853c6b89d27",
    "Citizen Science": "233894d678624f4390cbddd1426ad09a"
}

FUSION_METHODS = [
    "fixed",
    "query_aware",
    "reliability_aware"
]

def configure_models():
    import video_frames
    import audio_frame

    video_frames.device = torch.device("cpu")
    audio_frame.DEVICE = torch.device("cpu")
    audio_frame.WHISPER_FP16 = False
    import ocr_detection, yolo_detection
    ocr_detection.DEVICE = "cpu"
    yolo_detection.DEVICE = "cpu"

def validate_search(query, top_k, fusion_method):
    if not query or not query.strip():
        raise gr.Error("Enter a search query.")

    if len(query) > 2000:
        raise gr.Error("Query is too long.")

    if not 1 <= int(top_k) <= 20:
        raise gr.Error("Results must be between 1 and 20.")

    if fusion_method not in FUSION_METHODS:
        raise gr.Error("Invalid fusion method.")

def search_uploaded(
    video, archive, query,
    top_k=3,
    fusion_method="reliability_aware"
):
    validate_search(query, top_k, fusion_method)

    if not video or not archive:
        raise gr.Error("Video and index archive are required.")

    if Path(video).stat().st_size > 250 * 1024 * 1024:
        raise gr.Error("Video exceeds 250 MB.")

    if Path(archive).stat().st_size > 100 * 1024 * 1024:
        raise gr.Error("Index archive is too large.")

    configure_models()

    from gpu_import import import_gpu_index
    from retrieval_service import search_video
    from video_index import get_video_id, CACHE_DIR

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "video.mp4"
        shutil.copy2(video, target)

        cache_id = get_video_id(target)

        try:
            import_gpu_index(archive, target)

            result = search_video(
                str(target),
                query,
                top_k=int(top_k),
                fusion_method=fusion_method
            )

            return json.loads(
                json.dumps(result, default=str)
            )

        finally:
            for file in CACHE_DIR.glob(f"{cache_id}_*"):
                if file.is_file():
                    file.unlink(missing_ok=True)

def search(
    sample, query,
    top_k=3,
    fusion_method="reliability_aware"
):
    validate_search(query, top_k, fusion_method)

    if sample not in VIDEOS:
        raise gr.Error("Invalid sample video.")

    configure_models()

    from retrieval_service import search_video

    path = ROOT / "uploads" / (VIDEOS[sample] + ".mp4")

    result = search_video(
        str(path),
        query,
        top_k=int(top_k),
        fusion_method=fusion_method
    )

    return json.loads(json.dumps(result, default=str))

with gr.Blocks(title="VideoMoment Retrieval") as demo:

    with gr.Tab("Sample videos"):
        sample = gr.Dropdown(
            list(VIDEOS),
            value="NASA Artemis II"
        )

        query = gr.Textbox(label="Search query")

        sample_top_k = gr.Slider(
            1, 20, value=3, step=1,
            label="Number of results"
        )

        sample_fusion = gr.Dropdown(
            FUSION_METHODS,
            value="reliability_aware",
            label="Fusion method"
        )

        output = gr.JSON()

        gr.Button("Search").click(
            search,
            inputs=[
                sample, query,
                sample_top_k, sample_fusion
            ],
            outputs=output,
            api_name="search",
            concurrency_id="retrieval",
            concurrency_limit=1
        )

    with gr.Tab("Uploaded videos"):
        video = gr.File(
            label="Original video",
            file_types=[".mp4"],
            type="filepath"
        )

        archive = gr.File(
            label="Portable index ZIP",
            file_types=[".zip"],
            type="filepath"
        )

        uploaded_query = gr.Textbox(
            label="Search query"
        )

        uploaded_top_k = gr.Slider(
            1, 20, value=3, step=1,
            label="Number of results"
        )

        uploaded_fusion = gr.Dropdown(
            FUSION_METHODS,
            value="reliability_aware",
            label="Fusion method"
        )

        uploaded_output = gr.JSON()

        gr.Button("Search uploaded video").click(
            search_uploaded,
            inputs=[
                video, archive, uploaded_query,
                uploaded_top_k, uploaded_fusion
            ],
            outputs=uploaded_output,
            api_name="search_uploaded",
            concurrency_id="retrieval",
            concurrency_limit=1
        )


from main import app as fastapi_app
from gradio.routes import App
from contextlib import asynccontextmanager

@asynccontextmanager
async def website_lifespan(app):
    async with fastapi_app.router.lifespan_context(fastapi_app):
        yield

native_app = App()

native_app.router.routes.extend(fastapi_app.router.routes)

def authenticate_worker(request):
    import hmac

    expected = os.environ.get("WORKER_API_KEY", "")
    provided = request.headers.get("X-Worker-Key", "")

    if expected and hmac.compare_digest(provided, expected):
        return "videomoment-backend"

    return None

from gradio.http_server import Server
from threading import Thread
from time import monotonic, sleep

def run_in_thread_with_startup_timeout(self):
    self.thread = Thread(target=self.run, daemon=True)
    if getattr(self, "reloader", None):
        self.watch_thread = Thread(target=self.watch, daemon=True)
        self.watch_thread.start()
    self.thread.start()
    deadline = monotonic() + 90
    while not self.started:
        if not self.thread.is_alive():
            raise RuntimeError("VideoMoment server exited during startup; inspect preceding logs.")
        if monotonic() >= deadline:
            self.should_exit = True
            raise RuntimeError("VideoMoment startup exceeded 90 seconds; inspect database connectivity.")
        sleep(0.01)

Server.run_in_thread = run_in_thread_with_startup_timeout

demo.queue(default_concurrency_limit=1).launch(
    _app=native_app,
    app_kwargs={"lifespan": website_lifespan},
    auth_dependency=authenticate_worker,
    ssr_mode=False
)
