import os
from deployment_config import IS_DEMO, IS_PUBLIC


def cache_only_enabled():
    provider = os.getenv(
        "VIDEOMOMENT_INDEXING_PROVIDER",
        "cloud" if IS_PUBLIC else "local"
    ).strip().lower()

    return IS_DEMO or IS_PUBLIC or provider == "cloud"


def require_cache(cache_path, modality):
    if cache_only_enabled():
        raise FileNotFoundError(
            f"{modality} index is missing or invalid. "
            "Please re-index the video using the cloud GPU."
        )
