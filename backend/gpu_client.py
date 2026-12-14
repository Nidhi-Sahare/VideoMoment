import json
import logging
import os
import time
from pathlib import Path

import httpx
from gradio_client import Client, handle_file

from deployment_config import PUBLIC_MAX_PROCESSING_SECONDS

GPU_SPACE = os.getenv("VIDEOMOMENT_GPU_SPACE", "nidhisahare/VideoMoment")
GPU_ENDPOINT = "/process_video"
logger = logging.getLogger(__name__)


class CloudIndexingError(RuntimeError):
    pass


def worker_headers():
    key = os.getenv("WORKER_API_KEY")
    if not key:
        raise CloudIndexingError("Cloud indexing is temporarily unavailable.")
    return {"X-Worker-Key": key}


def request_gpu_index(video_path, output_dir, progress_callback=None):
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not video_path.is_file():
        raise FileNotFoundError("The original video is unavailable.")
    output_dir.mkdir(parents=True, exist_ok=True)
    headers = worker_headers()
    started = time.monotonic()
    for attempt in range(5):
        try:
            client = Client(
                GPU_SPACE, headers=headers, download_files=output_dir,
                verbose=False, analytics_enabled=False,
            )
            break
        except (ValueError, httpx.HTTPError) as error:
            if attempt == 4:
                raise CloudIndexingError(
                    "The cloud GPU is taking longer than usual to start. Retry indexing shortly."
                ) from error
            time.sleep(4 + attempt * 2)

    try:
        if progress_callback:
            progress_callback()
        job = client.submit(handle_file(str(video_path)), api_name=GPU_ENDPOINT)
        try:
            result, archive = job.result(
                timeout=max(1, PUBLIC_MAX_PROCESSING_SECONDS - (time.monotonic() - started))
            )
        except TimeoutError as error:
            job.cancel()
            raise CloudIndexingError("Cloud indexing timed out. Try a shorter video.") from error
        except Exception as error:
            message = str(error).casefold()
            response = getattr(error, "response", None)
            logger.warning("GPU job failed (%s, upstream status %s).",
                           type(error).__name__, getattr(response, "status_code", None))
            if any(word in message for word in ("quota", "usage limit", "exceeded your free gpu")):
                raise CloudIndexingError(
                    "The free cloud GPU quota is exhausted. Retry after the quota resets."
                ) from error
            raise CloudIndexingError(
                "The cloud GPU could not process this video. Retry shortly."
            ) from error
        summary = json.loads(result)
        archive = Path(archive).resolve()
        if summary.get("status") != "indexed" or not archive.is_relative_to(output_dir) or not archive.is_file():
            raise CloudIndexingError("The cloud GPU did not return a complete index.")
        return summary, archive
    finally:
        client.close()
