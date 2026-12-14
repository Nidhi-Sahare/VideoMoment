import tempfile
import shutil
import time
from pathlib import Path

from gpu_client import request_gpu_index
from gpu_import import import_gpu_index


def index_video_cloud(video_path, progress_callback=None):
    video_path = Path(video_path).resolve()

    def report(progress, stage, message):
        if progress_callback:
            progress_callback({
                "progress": progress,
                "stage": stage,
                "message": message
            })

    report(
        5,
        "cloud_upload",
        "Connecting to cloud GPU and uploading video."
    )

    with tempfile.TemporaryDirectory(
        prefix="videomoment-cloud-"
    ) as folder:

        started = time.monotonic()
        remote_summary, archive = request_gpu_index(
            video_path,
            folder,
            lambda: report(15, "cloud_indexing", "Uploading to the GPU and processing video.")
        )
        transfer_and_gpu_seconds = round(time.monotonic() - started, 3)

        report(
            85,
            "cloud_import",
            "Importing cloud-generated feature indexes."
        )

        started = time.monotonic()
        summary = import_gpu_index(
            archive,
            video_path
        )

        archive_path = video_path.with_suffix(
            video_path.suffix + ".index.zip"
        )
        shutil.copy2(archive, archive_path)

        summary["indexing_provider"] = "huggingface_zerogpu"
        summary["indexing_device"] = "remote_gpu"
        summary["cloud_round_trip_seconds"] = transfer_and_gpu_seconds
        summary["index_import_seconds"] = round(time.monotonic() - started, 3)

        report(
            95,
            "finalizing",
            "Finalizing video index."
        )

        return summary
