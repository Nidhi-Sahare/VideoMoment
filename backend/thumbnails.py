import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_ROOT = ROOT / "sample_thumbnails"
PRIVATE_ROOT = ROOT / "video_cache" / "thumbnails-v1"
INTERVAL = 2
FRAME_NAME = re.compile(r"\d{5}\.jpg")


def generate_thumbnails(video_path: Path, destination: Path) -> None:
    if destination.is_dir():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        frames = Path(temporary) / "frames"
        frames.mkdir()
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1",
                "-filter_threads", "1", "-protocol_whitelist", "file",
                "-i", str(video_path), "-map", "0:V:0", "-an", "-sn", "-dn",
                "-vf", f"fps=1/{INTERVAL}:start_time=0:round=up,scale=240:-2",
                "-frames:v", "150", "-threads", "1", "-q:v", "6",
                "-start_number", "0", str(frames / "%05d.jpg"),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=True, timeout=120,
        )
        if not (frames / "00000.jpg").is_file():
            raise ValueError("Could not extract video thumbnails.")
        frames.rename(destination)


def sample_thumbnail(video_id: str, seconds: int) -> bytes | None:
    archive = SAMPLE_ROOT / f"{video_id}.zip"
    if not archive.is_file():
        return None
    with ZipFile(archive) as frames:
        last = len(frames.infolist()) - 1
        if last >= 0:
            return frames.read(f"{min(seconds // INTERVAL, last):05d}.jpg")
    return None


def thumbnail_path(video_id: str, seconds: int) -> Path | None:
    directory = PRIVATE_ROOT / video_id
    frame = directory / f"{seconds // INTERVAL:05d}.jpg"
    if frame.is_file():
        return frame
    return max(
        (path for path in directory.glob("*.jpg") if FRAME_NAME.fullmatch(path.name)),
        default=None,
    )
