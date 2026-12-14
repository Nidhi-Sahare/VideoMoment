
"""
VideoMoment temporary visitor-video cleanup.

Safety:
- Public mode only
- Dry-run by default
- Protects permanent sample videos
- Protects legacy videos without visitor ownership
- Skips active indexing jobs
- Skips videos with active lifecycle locks
- Restricts deletion to approved directories
- Keeps database records if video-file deletion fails

Requires one API worker and shared lifecycle locks.
"""

import json
import logging
import re
import shutil
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from database import SessionLocal
from models import Video, VisitorSession
from deployment_config import (
    IS_PUBLIC,
    SAMPLE_VIDEO_IDS,
    SESSION_EXPIRY_SECONDS,
)
from video_lifecycle import (
    try_acquire_video_lock,
    release_video_lock,
)
from thumbnails import PRIVATE_ROOT

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

UPLOAD_DIR = (PROJECT_ROOT / "uploads").resolve()
CACHE_DIR = (PROJECT_ROOT / "video_cache").resolve()
METADATA_DIR = (PROJECT_ROOT / "video_metadata").resolve()

CACHE_ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")
UPLOAD_FILENAME_PATTERN = re.compile(
    r"^[0-9a-f]{32}\.(mp4|webm|avi|mkv)$",
    re.IGNORECASE,
)
ACTIVE_STATUSES = {"queued", "indexing"}
_cleanup_thread = None
_cleanup_stop = threading.Event()


def utc_now():
    return datetime.now(timezone.utc)


def normalize_datetime(value):
    if value is None:
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def is_inside_directory(path, directory):
    try:
        Path(path).resolve().relative_to(directory)
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def safe_unlink(path, directory, dry_run=True):
    path = Path(path)

    if path.is_symlink():
        logger.warning("Refusing symlink: %s", path)
        return False

    if not is_inside_directory(path, directory):
        logger.warning(
            "Refusing deletion outside %s: %s",
            directory,
            path,
        )
        return False

    if not path.is_file():
        return False

    if dry_run:
        logger.info("[DRY RUN] Would delete %s", path)
        return True

    try:
        path.unlink()
        logger.info("Deleted %s", path)
        return True
    except OSError:
        logger.exception("Failed deleting %s", path)
        return False


def get_cache_id(video):
    summary = video.indexing_summary

    if isinstance(summary, dict):
        cache_id = summary.get("video_cache_id")

        if (
            isinstance(cache_id, str)
            and CACHE_ID_PATTERN.fullmatch(cache_id)
        ):
            return cache_id

    video_path = Path(video.file_path)

    if (
        video_path.is_symlink()
        or not video_path.is_file()
        or not is_inside_directory(video_path, UPLOAD_DIR)
    ):
        return None

    try:
        from video_index import get_video_id

        cache_id = get_video_id(str(video_path))

        if CACHE_ID_PATTERN.fullmatch(cache_id):
            return cache_id

    except (OSError, ValueError):
        logger.exception(
            "Cannot determine cache ID: %s",
            video.id,
        )

    return None


def get_cache_files(cache_id):
    if (
        not isinstance(cache_id, str)
        or not CACHE_ID_PATTERN.fullmatch(cache_id)
    ):
        return []

    return [
        path
        for path in CACHE_DIR.glob(f"{cache_id}_*")
        if path.is_file()
        and not path.is_symlink()
        and is_inside_directory(path, CACHE_DIR)
    ]


def get_active_video_ids():
    """
    Read active jobs from the running API process.

    If state is unavailable, cleanup fails closed.
    """
    try:
        import main

        with main.metadata_lock:
            return set(main.active_index_jobs)

    except (ImportError, AttributeError):
        logger.warning(
            "Active indexing state unavailable."
        )
        return None


def cleanup_expired_videos(
    dry_run=True,
    active_video_ids=None,
):
    summary = {
        "dry_run": dry_run,
        "examined": 0,
        "expired_candidates": 0,
        "skipped_samples": 0,
        "skipped_legacy": 0,
        "skipped_active": 0,
        "skipped_locked": 0,
        "skipped_unsafe": 0,
        "deleted_records": 0,
        "deleted_files": 0,
        "errors": 0,
    }

    if not IS_PUBLIC:
        summary["skipped_mode"] = True
        return summary

    if active_video_ids is None:
        active_video_ids = get_active_video_ids()

    if active_video_ids is None:
        summary["skipped_active_state_unknown"] = True
        return summary

    cutoff = utc_now() - timedelta(
        seconds=SESSION_EXPIRY_SECONDS
    )

    with SessionLocal() as db:
        videos = db.scalars(select(Video)).all()
        summary["examined"] = len(videos)

        protected_cache_ids = set()
        candidates = []

        for video in videos:
            cache_id = get_cache_id(video)

            if video.id in SAMPLE_VIDEO_IDS:
                summary["skipped_samples"] += 1

            elif video.visitor_id is None:
                summary["skipped_legacy"] += 1

            elif (
                video.id in active_video_ids
                or video.status in ACTIVE_STATUSES
            ):
                summary["skipped_active"] += 1

            elif (
                normalize_datetime(video.uploaded_at) is None
                or normalize_datetime(video.uploaded_at) > cutoff
            ):
                pass

            else:
                video_path = Path(video.file_path)

                if (
                    video_path.is_symlink()
                    or not is_inside_directory(
                        video_path, UPLOAD_DIR
                    )
                ):
                    summary["skipped_unsafe"] += 1
                else:
                    candidates.append(video.id)
                    continue

            if cache_id:
                protected_cache_ids.add(cache_id)

        summary["expired_candidates"] = len(candidates)

        for video_id in candidates:
            lock = try_acquire_video_lock(video_id)

            if lock is None:
                summary["skipped_locked"] += 1
                continue

            try:
                # Refresh the record while holding the lock.
                db.expire_all()
                video = db.get(Video, video_id)

                if video is None:
                    continue

                if video.id in SAMPLE_VIDEO_IDS:
                    summary["skipped_samples"] += 1
                    continue

                if video.visitor_id is None:
                    summary["skipped_legacy"] += 1
                    continue

                if (
                    video.id in active_video_ids
                    or video.status in ACTIVE_STATUSES
                ):
                    summary["skipped_active"] += 1
                    continue

                uploaded_at = normalize_datetime(
                    video.uploaded_at
                )

                if (
                    uploaded_at is None
                    or uploaded_at > cutoff
                ):
                    continue

                video_path = Path(video.file_path)

                if (
                    video_path.is_symlink()
                    or not is_inside_directory(
                        video_path, UPLOAD_DIR
                    )
                ):
                    summary["skipped_unsafe"] += 1
                    continue

                cache_id = get_cache_id(video)

                if dry_run:
                    logger.info(
                        "[DRY RUN] Would delete video %s",
                        video_id,
                    )
                    continue

                archive_path = video_path.with_suffix(
                    video_path.suffix + ".index.zip"
                )

                if archive_path.exists() or archive_path.is_symlink():
                    if not safe_unlink(
                        archive_path,
                        UPLOAD_DIR,
                        dry_run=False,
                    ):
                        summary["errors"] += 1
                        continue

                    summary["deleted_files"] += 1

                # Delete the primary file before removing
                # its database record. If deletion fails,
                # preserve the record for a later retry.
                if video_path.is_file():
                    if not safe_unlink(
                        video_path,
                        UPLOAD_DIR,
                        dry_run=False,
                    ):
                        summary["errors"] += 1
                        continue

                    summary["deleted_files"] += 1

                thumbnails = PRIVATE_ROOT / video_id
                if thumbnails.exists():
                    try:
                        if not is_inside_directory(thumbnails, PRIVATE_ROOT) or thumbnails.is_symlink():
                            summary["skipped_unsafe"] += 1
                            continue
                        shutil.rmtree(thumbnails)
                    except OSError:
                        summary["errors"] += 1
                        logger.exception("Could not clean thumbnails for %s.", video_id)
                        continue

                # Delete the database record and its
                # related indexing/search records.
                try:
                    db.delete(video)
                    db.commit()
                    summary["deleted_records"] += 1

                except Exception:
                    db.rollback()
                    summary["errors"] += 1
                    logger.exception(
                        "Database deletion failed: %s",
                        video_id,
                    )
                    continue

                metadata_path = (
                    METADATA_DIR / f"{video_id}.json"
                )

                if metadata_path.is_file():
                    if safe_unlink(
                        metadata_path,
                        METADATA_DIR,
                        dry_run=False,
                    ):
                        summary["deleted_files"] += 1
                    else:
                        summary["errors"] += 1

                if (
                    cache_id
                    and cache_id not in protected_cache_ids
                ):
                    for cache_file in get_cache_files(
                        cache_id
                    ):
                        if safe_unlink(
                            cache_file,
                            CACHE_DIR,
                            dry_run=False,
                        ):
                            summary["deleted_files"] += 1
                        else:
                            summary["errors"] += 1

            finally:
                release_video_lock(lock)

    if not dry_run:
        with SessionLocal() as db:
            expired_visitors = db.scalars(
                select(VisitorSession).where(
                    VisitorSession.expires_at <= utc_now()
                )
            ).all()
            for visitor in expired_visitors:
                has_videos = db.scalar(
                    select(Video.id)
                    .where(Video.visitor_id == visitor.id)
                    .limit(1)
                )
                if has_videos is None:
                    db.delete(visitor)
            db.commit()

            referenced = {
                str(Path(path).resolve())
                for path in db.scalars(select(Video.file_path)).all()
                if path
            }

        # A crash during upload may leave an app-named file without a row.
        # Preserve samples and every file still referenced by PostgreSQL.
        for path in UPLOAD_DIR.iterdir():
            if (
                not UPLOAD_FILENAME_PATTERN.fullmatch(path.name)
                or path.stem in SAMPLE_VIDEO_IDS
                or path.is_symlink()
                or not path.is_file()
                or str(path.resolve()) in referenced
            ):
                continue
            try:
                if path.stat().st_mtime <= cutoff.timestamp():
                    if safe_unlink(path, UPLOAD_DIR, dry_run=False):
                        summary["deleted_files"] += 1
            except OSError:
                summary["errors"] += 1
                logger.exception("Could not inspect orphan upload: %s", path)

        # Atomic cache writes use a .tmp suffix. A file older than the
        # visitor lifetime cannot belong to a supported processing job.
        for path in CACHE_DIR.glob("*.tmp"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                if path.stat().st_mtime <= cutoff.timestamp():
                    if safe_unlink(path, CACHE_DIR, dry_run=False):
                        summary["deleted_files"] += 1
            except OSError:
                summary["errors"] += 1
                logger.exception("Could not inspect temporary cache: %s", path)

    logger.info("Cleanup result: %s", summary)
    return summary


def _cleanup_loop():
    while not _cleanup_stop.is_set():
        try:
            cleanup_expired_videos(dry_run=False)
        except Exception:
            logger.exception("Scheduled visitor cleanup failed.")
        _cleanup_stop.wait(15 * 60)


def start_cleanup_scheduler():
    """Start one background expiry-cleanup loop in public mode."""
    global _cleanup_thread
    if _cleanup_thread is not None and _cleanup_thread.is_alive():
        return
    _cleanup_stop.clear()
    _cleanup_thread = threading.Thread(
        target=_cleanup_loop,
        name="visitor-cleanup",
        daemon=True,
    )
    _cleanup_thread.start()


if __name__ == "__main__":
    result = cleanup_expired_videos(
        dry_run=True
    )
    print(json.dumps(result, indent=2))
