
import json
import hashlib
import secrets
import time
import logging
import subprocess
import threading
from datetime import datetime,timezone
from pathlib import Path
from typing import Annotated,Literal
from uuid import UUID,uuid4

from fastapi import (
    FastAPI,File,HTTPException,UploadFile,
    Depends,Request
)
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field
from sqlalchemy import select,text
from starlette.concurrency import run_in_threadpool

from database import SessionLocal
from models import Video,IndexingJob,SearchHistory,VisitorSession
from sample_videos_api import list_sample_videos, router as sample_videos_router
from video_url_import import router as video_url_import_router

from deployment_config import (
    IS_DEMO,IS_PUBLIC,FRONTEND_ORIGINS,SAMPLE_VIDEO_IDS,
    PUBLIC_MAX_UPLOAD_MB,PUBLIC_MAX_VIDEO_SECONDS,
    PUBLIC_MAX_CONCURRENT_JOBS,PUBLIC_MAX_PROCESSING_SECONDS,
    require_local_mode,
    require_demo_video_access
)
from public_access import (
    require_processing_access,processing_slot,
    require_session_creation_limit,
)
from visitor_auth import (
    create_visitor_session, get_current_visitor, get_current_visitor_id, require_video_access
)
from video_lifecycle import (
    video_operation,
    begin_video_stream,
    end_video_stream,
)
from visitor_sessions import is_session_expired
from thumbnails import PRIVATE_ROOT, generate_thumbnails, sample_thumbnail, thumbnail_path

# Playback tickets are process-local; public hosting must use one worker.
PLAYBACK_TICKET_SECONDS = 900
_playback_tickets = {}
_playback_ticket_lock = threading.Lock()


def _issue_playback_ticket(video_id: str, lifetime: float) -> str:
    ticket = secrets.token_urlsafe(32)
    digest = hashlib.sha256(ticket.encode("ascii")).hexdigest()
    with _playback_ticket_lock:
        now = time.monotonic()
        for key, (_, expires) in list(_playback_tickets.items()):
            if expires <= now:
                del _playback_tickets[key]
        if len(_playback_tickets) >= 10000:
            raise HTTPException(status_code=503, detail="Playback tickets are temporarily unavailable.")
        _playback_tickets[digest] = (video_id, now + lifetime)
    return ticket


def _verify_playback_ticket(video_id: str, ticket: str | None) -> None:
    if not ticket or len(ticket) > 128:
        raise HTTPException(status_code=401, detail="Playback ticket required.")
    digest = hashlib.sha256(ticket.encode("utf-8")).hexdigest()
    with _playback_ticket_lock:
        entry = _playback_tickets.get(digest)
        if entry is None:
            raise HTTPException(status_code=401, detail="Invalid playback ticket.")
        owned_video_id, expires = entry
        if expires <= time.monotonic():
            del _playback_tickets[digest]
            raise HTTPException(status_code=401, detail="Playback ticket expired.")
        if not secrets.compare_digest(owned_video_id, video_id):
            raise HTTPException(status_code=404, detail="Video not found.")



BASE_DIR=Path(__file__).resolve().parent
PROJECT_ROOT=BASE_DIR.parent
UPLOAD_DIR=PROJECT_ROOT/"uploads"
METADATA_DIR=PROJECT_ROOT/"video_metadata"
CACHE_DIR=PROJECT_ROOT/"video_cache"

for directory in (UPLOAD_DIR,METADATA_DIR,CACHE_DIR):
    directory.mkdir(parents=True,exist_ok=True)

ALLOWED_EXTENSIONS={".mp4",".webm",".avi",".mkv"}
MAX_UPLOAD_BYTES=2*1024*1024*1024
CHUNK_SIZE=1024*1024

logger=logging.getLogger(__name__)
metadata_lock=threading.RLock()
indexing_lock=threading.Lock()
search_lock=threading.Lock()
active_index_jobs=set()

def utc_now():
    return datetime.now(timezone.utc)

def validate_video_id(video_id:str)->str:
    try:
        parsed=UUID(hex=video_id)
    except (ValueError,AttributeError,TypeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid video ID."
        )

    if parsed.hex!=video_id:
        raise HTTPException(
            status_code=400,
            detail="Invalid video ID format."
        )

    return video_id

def datetime_to_string(value):
    if value is None:
        return utc_now().isoformat()
    return value.isoformat()

def validate_public_video_duration(video_path:Path)->None:
    if not IS_PUBLIC:
        return

    try:
        result=subprocess.run(
            [
                "ffprobe","-v","error",
                "-protocol_whitelist","file",
                "-format_whitelist","mov,matroska,webm,avi",
                "-select_streams","V:0",
                "-show_entries","format=duration:stream=index",
                "-of","json",
                str(video_path)
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True
        )
        media=json.loads(result.stdout)
        duration=float(media["format"]["duration"])
        if not media.get("streams"):
            raise ValueError("Missing video track.")
    except (subprocess.SubprocessError,ValueError,OSError,KeyError) as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not determine video duration. "
                "Please upload a valid video file."
            )
        ) from error

    if not (0<duration<=PUBLIC_MAX_VIDEO_SECONDS):
        raise HTTPException(
            status_code=413,
            detail=(
                "Public videos must be no longer than "
                f"{PUBLIC_MAX_VIDEO_SECONDS} seconds."
            )
        )

def public_upload_limit_bytes()->int:
    if IS_PUBLIC:
        return PUBLIC_MAX_UPLOAD_MB*1024*1024
    return MAX_UPLOAD_BYTES

def recover_interrupted_indexing_jobs():
    logger.info("Checking for interrupted indexing jobs...")

    with SessionLocal() as db:
        interrupted_videos=db.scalars(
            select(Video).where(
                Video.status.in_(["queued","indexing"])
            )
        ).all()

        interrupted_jobs=db.scalars(
            select(IndexingJob).where(
                IndexingJob.status.in_(["queued","indexing"])
            )
        ).all()

        for video in interrupted_videos:
            video.status="interrupted"
            video.indexed=False
            video.stage="interrupted"
            video.message=(
                "Indexing was interrupted by a "
                "previous server shutdown. "
                "Start indexing again."
            )
            video.error=None

        for job in interrupted_jobs:
            job.status="interrupted"
            job.stage="interrupted"
            job.message="Indexing interrupted by server shutdown."
            job.completed_at=utc_now()

        db.commit()

    logger.info(
        "Recovered %d interrupted videos and "
        "%d interrupted indexing jobs.",
        len(interrupted_videos),
        len(interrupted_jobs)
    )

app=FastAPI(
    title="VideoMoment API",
    description=(
        "Multimodal video retrieval with "
        "PostgreSQL persistence."
    ),
    version="0.5.0"
)

FRONTEND_DIR=PROJECT_ROOT/"frontend"

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="frontend"
)

@app.get("/app",include_in_schema=False)
@app.get("/index.html",include_in_schema=False)
@app.get("/",include_in_schema=False)
def serve_frontend():
    catalog = list_sample_videos()
    data = catalog.model_dump_json().replace("<", "\\u003c")
    preloads = "\n".join(
        f'<link rel="preload" as="image" href="{sample.thumbnail_url}">'
        for sample in catalog.videos
    )
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace(
        "<!-- SAMPLE_LIBRARY -->",
        f'{preloads}\n<script id="sampleLibraryData" type="application/json">{data}</script>',
    ))

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

from video_query_api import router as video_query_router

app.include_router(
    video_query_router,
    dependencies=(
        [Depends(require_local_mode)]
        if IS_DEMO else []
    )
)

app.include_router(sample_videos_router)

app.include_router(
    video_url_import_router,
    dependencies=(
        [Depends(require_local_mode)]
        if IS_DEMO else []
    )
)

@app.on_event("startup")
def startup_recovery():
    recover_interrupted_indexing_jobs()
    if IS_PUBLIC:
        from session_cleanup import start_cleanup_scheduler
        start_cleanup_scheduler()

class HealthResponse(BaseModel):
    status:str
    service:str
    version:str

class VideoResponse(BaseModel):
    video_id:str
    filename:str
    status:str
    uploaded_at:str

class VideoStatusResponse(BaseModel):
    video_id:str
    filename:str
    status:str
    indexed:bool
    progress:int=0
    stage:str|None=None
    message:str|None=None
    error:str|None=None
    indexing_summary:dict|None=None

class IndexResponse(BaseModel):
    video_id:str
    status:str
    message:str

class SearchRequest(BaseModel):
    query:str=Field(min_length=1,max_length=1000)
    top_k:int=Field(default=5,ge=1,le=20)
    fusion_method:Literal[
        "fixed","query_aware","reliability_aware"
    ]="reliability_aware"

class SearchResponse(BaseModel):
    video_id:str
    query:str
    fusion_method:str
    total_results:int
    processing_time_seconds:float
    moments:list[dict]

def video_to_metadata(video:Video)->dict:
    path=Path(video.file_path)

    return {
        "video_id":video.id,
        "filename":video.filename,
        "extension":path.suffix.lower(),
        "size_bytes":video.file_size,
        "status":video.status,
        "indexed":video.indexed,
        "progress":video.progress,
        "stage":video.stage,
        "message":video.message,
        "error":video.error,
        "indexing_summary":video.indexing_summary,
        "uploaded_at":datetime_to_string(video.uploaded_at)
    }

def resolve_video_file(metadata:dict)->Path:
    video_id=validate_video_id(metadata["video_id"])
    extension=metadata.get("extension")

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=500,
            detail="Invalid stored video extension."
        )

    path=UPLOAD_DIR/f"{video_id}{extension}"

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded video file is missing."
        )

    return path

def import_legacy_video(video_id:str)->bool:
    validate_video_id(video_id)
    legacy_path=METADATA_DIR/f"{video_id}.json"

    if not legacy_path.is_file():
        return False

    with metadata_lock:
        with SessionLocal() as db:
            existing=db.get(Video,video_id)

            if existing is not None:
                return True

            try:
                with legacy_path.open("r",encoding="utf-8") as file:
                    metadata=json.load(file)
            except (OSError,json.JSONDecodeError):
                logger.exception(
                    "Failed reading legacy metadata: %s",
                    video_id
                )
                raise HTTPException(
                    status_code=500,
                    detail="Legacy metadata is invalid."
                )

            if metadata.get("video_id")!=video_id:
                raise HTTPException(
                    status_code=500,
                    detail="Legacy video ID mismatch."
                )

            extension=metadata.get("extension")

            if extension not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=500,
                    detail="Invalid legacy extension."
                )

            video_path=UPLOAD_DIR/f"{video_id}{extension}"

            if not video_path.is_file():
                raise HTTPException(
                    status_code=404,
                    detail="Legacy video file is missing."
                )

            uploaded_at=utc_now()

            try:
                if metadata.get("uploaded_at"):
                    uploaded_at=datetime.fromisoformat(
                        metadata["uploaded_at"]
                    )
            except (ValueError,TypeError):
                pass

            video=Video(
                id=video_id,
                filename=metadata.get(
                    "filename",video_path.name
                ),
                file_path=str(video_path),
                file_size=metadata.get(
                    "size_bytes",video_path.stat().st_size
                ),
                status=metadata.get("status","uploaded"),
                indexed=bool(metadata.get("indexed",False)),
                progress=int(metadata.get("progress",0)),
                stage=metadata.get("stage"),
                message=metadata.get("message"),
                error=metadata.get("error"),
                indexing_summary=metadata.get("indexing_summary"),
                uploaded_at=uploaded_at
            )

            if video.status in ("queued","indexing"):
                video.status="interrupted"
                video.indexed=False
                video.stage="interrupted"
                video.message=(
                    "Previous indexing was interrupted. "
                    "Start indexing again."
                )

            db.add(video)
            db.commit()
            logger.info("Imported legacy video %s",video_id)
            return True

def load_metadata(video_id:str)->dict:
    validate_video_id(video_id)

    with SessionLocal() as db:
        video=db.get(Video,video_id)

        if video is not None:
            return video_to_metadata(video)

    if not IS_PUBLIC and import_legacy_video(video_id):
        with SessionLocal() as db:
            video=db.get(Video,video_id)

            if video is not None:
                return video_to_metadata(video)

    raise HTTPException(
        status_code=404,
        detail="Video not found."
    )

def update_metadata(video_id:str,**changes)->dict:
    validate_video_id(video_id)

    allowed_fields={
        "status","indexed","progress","stage",
        "message","error","indexing_summary"
    }

    with metadata_lock:
        with SessionLocal() as db:
            video=db.get(Video,video_id)

            if video is None:
                raise HTTPException(
                    status_code=404,
                    detail="Video not found."
                )

            for key,value in changes.items():
                if key not in allowed_fields:
                    raise ValueError(
                        "Unsupported metadata field: "
                        f"{key}"
                    )

                setattr(video,key,value)

            db.commit()
            db.refresh(video)
            return video_to_metadata(video)

def get_latest_indexing_job(db,video_id:str):
    return db.scalars(
        select(IndexingJob)
        .where(IndexingJob.video_id==video_id)
        .order_by(IndexingJob.id.desc())
        .limit(1)
    ).first()

def update_indexing_job(video_id:str,**changes):
    with SessionLocal() as db:
        job=get_latest_indexing_job(db,video_id)

        if job is None:
            return

        allowed_fields={
            "status",
            "progress",
            "stage",
            "message",
            "error",
            "started_at",
            "completed_at"
        }

        for key,value in changes.items():
            if key not in allowed_fields:
                raise ValueError(
                    "Unsupported job field: "
                    f"{key}"
                )

            setattr(job,key,value)

        db.commit()

def get_existing_index_manifest(video_path:Path):
    from video_index import get_video_id

    cache_id=get_video_id(str(video_path))
    manifest_path=CACHE_DIR/f"{cache_id}_index_manifest.json"

    if not manifest_path.is_file():
        return None

    try:
        with manifest_path.open("r",encoding="utf-8") as file:
            manifest=json.load(file)

        if (
            manifest.get("status")=="indexed"
            and manifest.get("index_version")==1
            and manifest.get("video_cache_id")==cache_id
        ):
            return manifest

    except (OSError,json.JSONDecodeError):
        logger.exception(
            "Could not read index manifest."
        )

    return None

def sync_existing_index(video_id:str)->dict:
    metadata=load_metadata(video_id)

    if metadata.get("indexed"):
        return metadata

    if metadata.get("status") in ("queued","indexing"):
        return metadata

    video_path=resolve_video_file(metadata)
    manifest=get_existing_index_manifest(video_path)

    if manifest is None:
        return metadata

    return update_metadata(
        video_id,
        status="indexed",
        indexed=True,
        progress=100,
        stage="completed",
        message="Existing feature index found.",
        error=None,
        indexing_summary=manifest
    )

def run_indexing_job(video_id:str):
    with indexing_lock:
        try:
            processing_started=time.monotonic()

            def enforce_processing_deadline():
                if (
                    IS_PUBLIC
                    and time.monotonic()-processing_started
                    > PUBLIC_MAX_PROCESSING_SECONDS
                ):
                    raise TimeoutError(
                        "Indexing exceeded the configured processing-time limit."
                    )

            metadata=load_metadata(video_id)
            video_path=resolve_video_file(metadata)

            update_metadata(
                video_id,
                status="indexing",
                indexed=False,
                progress=0,
                stage="starting",
                message="Preparing video indexing.",
                error=None
            )

            update_indexing_job(
                video_id,
                status="indexing",
                progress=0,
                stage="starting",
                message="Preparing video indexing.",
                started_at=utc_now()
            )

            import os

            indexing_provider = os.getenv(
                "VIDEOMOMENT_INDEXING_PROVIDER",
                "cloud" if IS_PUBLIC else "local"
            ).strip().lower()

            if indexing_provider == "cloud":
                from cloud_indexing import index_video_cloud as index_video

            elif indexing_provider == "local" and not IS_PUBLIC:
                from video_index import index_video

            else:
                raise RuntimeError(
                    "Unsupported indexing provider for this deployment."
                )

            def progress_callback(event):
                enforce_processing_deadline()
                progress=int(event.get("progress",0))
                stage=event.get("stage","indexing")
                message=event.get("message","Indexing video.")

                update_metadata(
                    video_id,
                    status="indexing",
                    indexed=False,
                    progress=progress,
                    stage=stage,
                    message=message,
                    error=None
                )

                update_indexing_job(
                    video_id,
                    status="indexing",
                    progress=progress,
                    stage=stage,
                    message=message
                )

            with video_operation(video_id):
                with processing_slot():
                    summary=index_video(
                        str(video_path),
                        progress_callback=progress_callback
                    )
                    if video_id not in SAMPLE_VIDEO_IDS:
                        progress_callback({
                            "progress": 97,
                            "stage": "thumbnails",
                            "message": "Preparing timeline previews."
                        })
                        try:
                            generate_thumbnails(video_path, PRIVATE_ROOT / video_id)
                        except (OSError, ValueError, subprocess.SubprocessError):
                            logger.warning("Could not generate thumbnails for %s.", video_id)

            enforce_processing_deadline()

            update_metadata(
                video_id,
                status="indexed",
                indexed=True,
                progress=100,
                stage="completed",
                message="Video indexing completed.",
                error=None,
                indexing_summary=summary
            )

            update_indexing_job(
                video_id,
                status="indexed",
                progress=100,
                stage="completed",
                message="Video indexing completed.",
                error=None,
                completed_at=utc_now()
            )

            logger.info(
                "Indexing completed: %s",
                video_id
            )

        except Exception as error:
            from gpu_client import CloudIndexingError

            logger.error("Indexing failed for %s (%s).", video_id, type(error).__name__)
            detail = (
                str(error) if isinstance(error, CloudIndexingError)
                else "Indexing could not complete. Try again or use a shorter MP4."
            )

            try:
                update_metadata(
                    video_id,
                    status="failed",
                    indexed=False,
                    stage="failed",
                    message="Video indexing failed.",
                    error=detail
                )

                update_indexing_job(
                    video_id,
                    status="failed",
                    stage="failed",
                    message="Video indexing failed.",
                    error=detail,
                    completed_at=utc_now()
                )

            except Exception:
                logger.exception(
                    "Could not save indexing failure."
                )

        finally:
            with metadata_lock:
                active_index_jobs.discard(video_id)

def start_indexing_job(video_id:str):
    with metadata_lock:
        if video_id in active_index_jobs:
            return False

        if (
            IS_PUBLIC
            and len(active_index_jobs)>=PUBLIC_MAX_CONCURRENT_JOBS
        ):
            raise HTTPException(
                status_code=429,
                detail=(
                    "The indexing worker is busy. "
                    "Please try again later."
                ),
                headers={"Retry-After":"60"}
            )

        with SessionLocal() as db:
            video=db.get(Video,video_id)

            if video is None:
                raise HTTPException(
                    status_code=404,
                    detail="Video not found."
                )

            if video.status in ("queued","indexing"):
                return False

            job=IndexingJob(
                video_id=video_id,
                status="queued",
                progress=0,
                stage="queued",
                message="Waiting for indexing worker."
            )

            video.status="queued"
            video.indexed=False
            video.progress=0
            video.stage="queued"
            video.message="Waiting for indexing worker."
            video.error=None

            db.add(job)
            db.commit()

        active_index_jobs.add(video_id)

        try:
            worker=threading.Thread(
                target=run_indexing_job,
                args=(video_id,),
                daemon=True,
                name=f"index-{video_id[:8]}"
            )

            worker.start()
            return True

        except Exception as error:
            active_index_jobs.discard(video_id)

            update_metadata(
                video_id,
                status="failed",
                indexed=False,
                stage="failed",
                message="Could not start indexing.",
                error=str(error)
            )

            update_indexing_job(
                video_id,
                status="failed",
                stage="failed",
                error=str(error),
                completed_at=utc_now()
            )

            raise

@app.post("/visitors/session", tags=["Visitors"])
def new_visitor_session(request: Request):
    if not IS_PUBLIC:
        raise HTTPException(status_code=404, detail="Not available in local mode.")
    require_session_creation_limit(request)
    return create_visitor_session()

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"]
)
def health():
    return HealthResponse(
        status="ok",
        service="video-moment-retrieval",
        version=app.version
    )

@app.get("/runtime-config", tags=["System"])
def runtime_config():
    return {
        "public_mode": IS_PUBLIC,
        "youtube_import_enabled": not (IS_PUBLIC or IS_DEMO),
        "max_upload_mb": PUBLIC_MAX_UPLOAD_MB if IS_PUBLIC else None,
        "max_video_seconds": PUBLIC_MAX_VIDEO_SECONDS if IS_PUBLIC else None,
    }

@app.get("/health/ready", tags=["System"])
def readiness():
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
    except Exception as error:
        logger.exception("Readiness check failed.")
        raise HTTPException(
            status_code=503,
            detail="PostgreSQL is not reachable.",
        ) from error
    return {"status": "ready", "database": "connected"}

@app.post(
    "/videos/upload",
    response_model=VideoResponse,
    status_code=201,
    tags=["Videos"]
)
async def upload_video(
    file:Annotated[UploadFile,File()],
    request:Request
):
    require_local_mode()
    visitor_id = get_current_visitor_id(request) if IS_PUBLIC else None

    if IS_PUBLIC:
        with SessionLocal() as db:
            already_has_video=db.scalar(
                select(Video.id)
                .where(Video.visitor_id==visitor_id)
                .limit(1)
            )
        if already_has_video is not None:
            raise HTTPException(
                status_code=409,
                detail="This visitor session already has a video. Start a new session to upload another.",
            )

    require_processing_access(request)

    original_filename=Path(file.filename or "").name
    extension=Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    max_bytes=public_upload_limit_bytes()
    video_id=uuid4().hex
    destination=UPLOAD_DIR/f"{video_id}{extension}"
    total_bytes=0

    try:
        with destination.open("wb") as output:
            while True:
                chunk=await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_bytes+=len(chunk)

                if total_bytes>max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Video exceeds the configured "
                            "upload limit."
                        )
                    )

                output.write(chunk)

        if total_bytes==0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        await run_in_threadpool(
            validate_public_video_duration,
            destination
        )

        def save_video_record():
            with SessionLocal() as db:
                if IS_PUBLIC:
                    # Serialize uploads for a visitor so two concurrent
                    # requests cannot both consume the one-video allowance.
                    visitor=db.scalar(
                        select(VisitorSession)
                        .where(VisitorSession.id==visitor_id)
                        .with_for_update()
                    )
                    if visitor is None or is_session_expired(visitor.expires_at):
                        raise HTTPException(
                            status_code=401,
                            detail="Visitor session expired. Reload the page to start a new session.",
                        )

                    existing_video_id=db.scalar(
                        select(Video.id)
                        .where(Video.visitor_id==visitor_id)
                        .limit(1)
                    )
                    if existing_video_id is not None:
                        raise HTTPException(
                            status_code=409,
                            detail="This visitor session already has a video. Start a new session to upload another.",
                        )

                video=Video(
                    id=video_id,
                    visitor_id=visitor_id,
                    filename=original_filename,
                    file_path=str(destination),
                    file_size=total_bytes,
                    status="uploaded",
                    indexed=False,
                    progress=0,
                    stage="uploaded",
                    message="Video uploaded. Start indexing."
                )

                db.add(video)
                db.commit()
                db.refresh(video)

                return datetime_to_string(video.uploaded_at)

        uploaded_at=await run_in_threadpool(
            save_video_record
        )

        return VideoResponse(
            video_id=video_id,
            filename=original_filename,
            status="uploaded",
            uploaded_at=uploaded_at
        )

    except Exception:
        destination.unlink(missing_ok=True)
        raise

    finally:
        await file.close()

@app.post(
    "/videos/{video_id}/index",
    response_model=IndexResponse,
    status_code=202,
    tags=["Indexing"]
)
def index_video_endpoint(
    video_id:str,
    request:Request
):
    require_local_mode()
    require_video_access(video_id, request)
    require_processing_access(request, action="index")

    metadata=load_metadata(video_id)
    resolve_video_file(metadata)
    metadata=sync_existing_index(video_id)

    if metadata.get("indexed"):
        return IndexResponse(
            video_id=video_id,
            status="indexed",
            message="Video is already indexed."
        )

    with metadata_lock:
        metadata=load_metadata(video_id)

        if (
            video_id in active_index_jobs
            or metadata.get("status") in ("queued","indexing")
        ):
            return IndexResponse(
                video_id=video_id,
                status=metadata["status"],
                message="Indexing is already in progress."
            )

        started=start_indexing_job(video_id)

    return IndexResponse(
        video_id=video_id,
        status="queued" if started else "indexing",
        message="Background indexing started."
    )

@app.get(
    "/videos/{video_id}/status",
    response_model=VideoStatusResponse,
    tags=["Videos"]
)
def get_video_status(video_id:str, request:Request):
    require_demo_video_access(video_id)
    require_video_access(video_id, request)
    metadata=sync_existing_index(video_id)

    return VideoStatusResponse(
        video_id=metadata["video_id"],
        filename=metadata["filename"],
        status=metadata.get("status","uploaded"),
        indexed=metadata.get("indexed",False),
        progress=metadata.get("progress",0),
        stage=metadata.get("stage"),
        message=metadata.get("message"),
        error=metadata.get("error"),
        indexing_summary=metadata.get("indexing_summary")
    )

@app.post(
    "/videos/{video_id}/search",
    response_model=SearchResponse,
    tags=["Search"]
)
async def search_video_endpoint(
    video_id:str,
    request:SearchRequest,
    http_request:Request
):
    from public_access import require_query_limit
    require_query_limit(http_request, "search")
    require_demo_video_access(video_id)
    await run_in_threadpool(require_video_access, video_id, http_request)

    metadata=await run_in_threadpool(
        sync_existing_index,
        video_id
    )

    if not metadata.get("indexed",False):
        raise HTTPException(
            status_code=409,
            detail=(
                "Video is not indexed yet. "
                "Start indexing and wait until "
                "it completes."
            )
        )

    video_path=resolve_video_file(metadata)

    if not request.query.strip():
        raise HTTPException(
            status_code=422,
            detail="Query cannot be blank."
        )

    try:
        def perform_search():
            with video_operation(video_id):
                with search_lock:
                    import torch
                    import video_frames, audio_frame
                    import ocr_detection, yolo_detection

                    video_frames.device = torch.device("cpu")
                    audio_frame.DEVICE = torch.device("cpu")
                    audio_frame.WHISPER_FP16 = False
                    ocr_detection.DEVICE = "cpu"
                    yolo_detection.DEVICE = "cpu"

                    from retrieval_service import search_video

                    return search_video(
                        str(video_path),
                        request.query,
                        top_k=request.top_k,
                        fusion_method=request.fusion_method
                    )

        result=await run_in_threadpool(
            perform_search
        )

        if not IS_PUBLIC:
            def save_search_history():
                with SessionLocal() as db:
                    record=SearchHistory(
                        video_id=video_id,
                        query=result["query"],
                        fusion_method=result["fusion_method"],
                        top_k=request.top_k,
                        processing_time_seconds=result[
                            "processing_time_seconds"
                        ],
                        total_results=result["total_results"],
                        results=result["moments"]
                    )

                    db.add(record)
                    db.commit()

            await run_in_threadpool(
                save_search_history
            )

        return SearchResponse(
            video_id=video_id,
            query=result["query"],
            fusion_method=result["fusion_method"],
            total_results=result["total_results"],
            processing_time_seconds=result[
                "processing_time_seconds"
            ],
            moments=result["moments"]
        )

    except HTTPException:
        raise

    except (ValueError,FileNotFoundError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        logger.exception(
            "Video search failed: %s",
            video_id
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Video search failed. "
                "Check server logs."
            )
        ) from error

@app.post("/videos/{video_id}/playback-ticket", tags=["Videos"])
def create_playback_ticket(video_id: str, request: Request):
    validate_video_id(video_id)
    require_demo_video_access(video_id)
    if video_id in SAMPLE_VIDEO_IDS:
        if not (UPLOAD_DIR / f"{video_id}.mp4").is_file():
            raise HTTPException(status_code=404, detail="Video file not found.")
        return {"stream_url": f"/videos/{video_id}/stream", "expires_in": None}
    visitor = get_current_visitor(request) if IS_PUBLIC else None
    video = require_video_access(video_id, request, visitor=visitor)
    resolve_video_file(video_to_metadata(video))
    if not IS_PUBLIC:
        return {"stream_url": f"/videos/{video_id}/stream", "expires_in": None}
    expires = visitor.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    lifetime = min(PLAYBACK_TICKET_SECONDS, (expires - utc_now()).total_seconds())
    if lifetime <= 0:
        raise HTTPException(status_code=401, detail="Visitor session expired.")
    ticket = _issue_playback_ticket(video_id, lifetime)
    return {
        "stream_url": f"/videos/{video_id}/stream?ticket={ticket}",
        "expires_in": int(lifetime),
    }


@app.get("/videos/{video_id}/thumbnails/v1/{seconds}.jpg", tags=["Videos"])
def serve_thumbnail(video_id: str, seconds: int, request: Request, ticket: str | None = None):
    validate_video_id(video_id)
    require_demo_video_access(video_id)
    sample = video_id in SAMPLE_VIDEO_IDS
    if not sample:
        if IS_PUBLIC and ticket:
            _verify_playback_ticket(video_id, ticket)
        else:
            require_video_access(video_id, request)
    if not 0 <= seconds <= 3600:
        raise HTTPException(status_code=404, detail="Thumbnail not found.")

    headers = {"Cache-Control": "public, max-age=86400" if sample else "private, no-store"}
    if sample:
        image = sample_thumbnail(video_id, seconds)
        if image:
            return Response(image, media_type="image/jpeg", headers=headers)
    else:
        with video_operation(video_id):
            path = thumbnail_path(video_id, seconds)
            if path:
                begin_video_stream(video_id)
                return LifecycleFileResponse(
                    path, video_id=video_id, media_type="image/jpeg", headers=headers
                )
    raise HTTPException(status_code=404, detail="Thumbnail not found.")


class LifecycleFileResponse(FileResponse):
    """Release stream registration on completion, error, or disconnect."""

    def __init__(self, *args, video_id: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.video_id = video_id

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            end_video_stream(self.video_id)


@app.api_route("/videos/{video_id}/stream", methods=["GET", "HEAD"], tags=["Videos"])
def stream_video(video_id: str, request: Request, ticket: str | None = None):
    require_demo_video_access(video_id)
    if video_id in SAMPLE_VIDEO_IDS:
        path = UPLOAD_DIR / f"{video_id}.mp4"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Video file not found.")
        return FileResponse(path, media_type="video/mp4",
                            headers={"Cache-Control": "public, max-age=3600"})
    if IS_PUBLIC:
        _verify_playback_ticket(video_id, ticket)
    else:
        require_video_access(video_id, request)

    media_types = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }

    # The lifecycle lock closes the race with cleanup while the
    # file is resolved and the stream is registered.
    with video_operation(video_id):
        metadata = load_metadata(video_id)
        video_path = resolve_video_file(metadata)
        begin_video_stream(video_id)
        try:
            return LifecycleFileResponse(
                path=video_path,
                video_id=video_id,
                media_type=media_types[metadata["extension"]],
                filename=metadata["filename"],
                content_disposition_type="inline",
                headers={
                    "Cache-Control": "no-store",
                    "Referrer-Policy": "no-referrer",
                },
            )
        except BaseException:
            end_video_stream(video_id)
            raise


@app.get("/",tags=["System"])
def root():
    return {
        "message":"VideoMoment API",
        "version":app.version,
        "database":"PostgreSQL",
        "documentation":"/docs",
        "endpoints":[
            "/health",
            "/videos/upload",
            "/videos/{video_id}/index",
            "/videos/{video_id}/status",
            "/videos/{video_id}/search",
            "/videos/{video_id}/stream"
        ]
    }
