import hashlib
import json
import re
import zipfile
import tempfile
import os
from pathlib import Path

MAX_PACKAGE_BYTES = 100 * 1024 * 1024

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_gpu_index(zip_path, video_path):
    from video_index import get_video_id, get_cache_path
    from video_index import CACHE_DIR
    from video_frames import get_cache_path as visual_cache_path
    from audio_frame import get_audio_cache_paths

    video_path = Path(video_path).resolve()
    zip_path = Path(zip_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError("Original video is missing")

    if zip_path.stat().st_size > MAX_PACKAGE_BYTES:
        raise ValueError("Index package exceeds size limit")

    with zipfile.ZipFile(zip_path, "r") as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]

        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive entries")

        if len(entries) > 7:
            raise ValueError("Unexpected archive contents")

        if sum(e.file_size for e in entries) > MAX_PACKAGE_BYTES:
            raise ValueError("Expanded package exceeds size limit")

        manifest = json.loads(archive.read("manifest.json"))

        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported package version")

        if sha256_file(video_path) != manifest["video_sha256"]:
            raise ValueError("Package belongs to a different video")

        summary = manifest["summary"]

        if summary.get("status") != "indexed":
            raise ValueError("Incomplete index")

        if summary.get("index_version") != 1:
            raise ValueError("Unsupported index version")

        settings = summary["settings"]

        if settings != {
            "visual_interval": 0.5,
            "ocr_interval": 3.0,
            "object_interval": 1.0,
            "confidence_threshold": 0.4
        }:
            raise ValueError("Unsupported indexing settings")

        source_id = manifest["source_cache_id"]

        if not re.fullmatch(r"[a-f0-9]{16}", source_id):
            raise ValueError("Invalid source cache ID")

        if summary["video_cache_id"] != source_id:
            raise ValueError("Source cache ID mismatch")

        target_id = get_video_id(video_path)
        transcript, embeddings = get_audio_cache_paths(video_path)

        targets = {
            "siglip": visual_cache_path(video_path, 0.5),
            "whisper": transcript,
            "audio_embeddings": embeddings,
            "yolo": get_cache_path(
                video_path, "yolo11n", {
                    "sample_interval": 1.0,
                    "confidence_threshold": 0.4
                }
            ),
            "ocr": get_cache_path(
                video_path, "easyocr", {
                    "sample_interval": 3.0
                }
            ),
            "index_manifest":
                CACHE_DIR / f"{target_id}_index_manifest.json"
        }

        required = set(targets)

        if summary["features"]["transcript_segments"] == 0:
            required.remove("audio_embeddings")

        files = manifest["files"]
        checksums = manifest["sha256"]

        if set(files) != required or set(checksums) != required:
            raise ValueError("Missing or unexpected cache files")

        if set(names) != set(files.values()) | {"manifest.json"}:
            raise ValueError("Unexpected archive entries")

        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=CACHE_DIR) as folder:
            staged = {}

            for name in required:
                filename = files[name]

                if not re.fullmatch(
                    re.escape(source_id) + r"_[a-zA-Z0-9_]+\.(json|npz)",
                    filename
                ):
                    raise ValueError("Invalid cache filename")

                data = archive.read(filename)

                if hashlib.sha256(data).hexdigest() != checksums[name]:
                    raise ValueError(f"Checksum mismatch: {name}")

                temporary = Path(folder) / targets[name].name

                if name == "index_manifest":
                    summary["video_cache_id"] = target_id
                    summary["video_path"] = str(video_path)
                    data = json.dumps(summary, indent=2).encode("utf-8")

                temporary.write_bytes(data)
                staged[name] = temporary

            for name in staged:
                if name != "index_manifest":
                    os.replace(staged[name], targets[name])

            os.replace(
                staged["index_manifest"],
                targets["index_manifest"]
            )

    return summary
