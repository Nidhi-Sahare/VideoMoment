from pathlib import Path
from deployment_config import SAMPLE_VIDEO_IDS

ROOT = Path(__file__).resolve().parent.parent

def get_sample_video_id(video_path):
    requested = Path(video_path).resolve()

    if not requested.is_file():
        raise FileNotFoundError(requested)

    for video_id in SAMPLE_VIDEO_IDS:
        expected = (ROOT / "uploads" / f"{video_id}.mp4").resolve()

        if requested == expected:
            return video_id

    raise PermissionError("Not a registered sample video.")
