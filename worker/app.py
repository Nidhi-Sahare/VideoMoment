import os
import sys
import json
import time
import shutil
import tempfile
import threading
from pathlib import Path

import gradio as gr
import spaces
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))
os.environ["DEPLOY_MODE"] = "local"

EXPORT_DIR = ROOT / "exports"
CACHE_DIR = ROOT / "video_cache"


def clean_worker_files():
    while True:
        cutoff = time.time() - 3600
        for entry in EXPORT_DIR.glob("*"):
            try:
                if entry.is_dir() and not entry.is_symlink() and entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry)
            except OSError:
                continue
        for entry in CACHE_DIR.glob("*"):
            try:
                if entry.is_file() and not entry.is_symlink() and entry.stat().st_mtime < cutoff:
                    entry.unlink()
            except OSError:
                continue
        time.sleep(600)


def estimate_gpu_duration(video_path):
    import subprocess
    import math

    seconds = float(subprocess.check_output([
        "ffprobe", "-v", "error",
        "-protocol_whitelist", "file",
        "-format_whitelist", "mov,matroska,webm,avi",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ], text=True, timeout=20).strip())

    return min(300, max(30, math.ceil(seconds * 1.5 + 20)))


@spaces.GPU(duration=estimate_gpu_duration)
def index_on_gpu(video_path):
    if not torch.cuda.is_available():
        raise RuntimeError("Cloud GPU unavailable")

    import video_frames
    import audio_frame
    import yolo_detection
    import ocr_detection

    video_frames.device = torch.device("cuda")
    video_frames.DEFAULT_BATCH_SIZE = 16

    audio_frame.DEVICE = torch.device("cuda")
    audio_frame.WHISPER_FP16 = True

    yolo_detection.DEVICE = "cuda:0"
    yolo_detection.DEFAULT_BATCH_SIZE = 16

    ocr_detection.DEVICE = "cuda"

    from video_index import index_video

    started = time.perf_counter()

    result = index_video(video_path)

    result["gpu"] = torch.cuda.get_device_name(0)
    result["total_seconds"] = round(
        time.perf_counter() - started, 2
    )

    return result


def process_video(video_path, request: gr.Request):
    import hmac

    expected = os.environ.get("WORKER_API_KEY", "")
    provided = request.headers.get("X-Worker-Key", "")

    if not expected or not hmac.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8")
    ):
        raise gr.Error("Unauthorized worker request.")


    if not video_path:
        raise gr.Error("Please upload a video.")

    import subprocess

    path = Path(video_path)

    if path.stat().st_size > 250 * 1024 * 1024:
        raise gr.Error("Upload limit: 250 MB.")

    try:
        media = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error",
            "-protocol_whitelist", "file",
            "-format_whitelist", "mov,matroska,webm,avi",
            "-select_streams", "V:0", "-show_entries", "format=duration:stream=index",
            "-of", "json", str(path),
        ], text=True, timeout=20, stderr=subprocess.DEVNULL))
        duration = float(media["format"]["duration"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        raise gr.Error("Upload a valid video file.") from error
    if not media.get("streams"):
        raise gr.Error("A video track is required.")

    if not 0 < duration <= 300:
        raise gr.Error("Maximum video duration is 5 minutes.")

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "test.mp4"
        shutil.copy2(path, target)

        result = index_on_gpu(str(target))

        from gpu_export import export_index
        import uuid

        export_dir = EXPORT_DIR / uuid.uuid4().hex
        archive = export_index(result, target, export_dir)

        return json.dumps(result, indent=2), archive


demo = gr.Interface(
    fn=process_video,
    inputs=gr.Video(label="Upload short test video"),
    outputs=[
        gr.Textbox(label="Indexing results", lines=20),
        gr.File(label="Portable video index")
    ],
    title="VideoMoment Cloud Indexing Engine",
    description="GPU indexing compatibility test.",
    delete_cache=(600, 3600),
)

def authenticate_worker(request):
    import hmac

    expected = os.environ.get("WORKER_API_KEY", "")
    provided = request.headers.get("X-Worker-Key", "")

    if expected and hmac.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8")
    ):
        return "videomoment-backend"

    return None


threading.Thread(target=clean_worker_files, name="worker-cleanup", daemon=True).start()
demo.queue(default_concurrency_limit=1).launch(
    auth_dependency=authenticate_worker,
    ssr_mode=False
)
