"""Settings from env vars (TS_ prefix)."""
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path                 # uploads, job files, sqlite db
    engine: str                    # whisper or mock (mock means no model, for tests)
    model_size: str                # tiny / base / small / medium / large-v3 Ref: https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/utils.py
    device: str                    # cpu / cuda
    compute_type: str              # int8 for cpu, float16 for gpu
    max_upload_mb: int             # above this -> 413
    chunk_seconds: float           # approx chunk length for long audio
    chunk_retries: int             # extra tries per chunk before failing the job
    retry_backoff_seconds: float   # wait = backoff * 2^attempt
    workers: int                   # jobs running in parallel
    allowed_extensions: frozenset

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.db"


def load_settings() -> Settings:
    return Settings(
        data_dir=Path(os.getenv("TS_DATA_DIR", "./data")),
        engine=os.getenv("TS_ENGINE", "whisper"),
        model_size=os.getenv("TS_MODEL_SIZE", "small"),
        device=os.getenv("TS_DEVICE", "cpu"),
        compute_type=os.getenv("TS_COMPUTE_TYPE", "int8"),
        max_upload_mb=int(os.getenv("TS_MAX_UPLOAD_MB", "200")),
        chunk_seconds=float(os.getenv("TS_CHUNK_SECONDS", "300")),
        chunk_retries=int(os.getenv("TS_CHUNK_RETRIES", "2")),
        retry_backoff_seconds=float(os.getenv("TS_RETRY_BACKOFF_SECONDS", "1")),
        workers=int(os.getenv("TS_WORKERS", "1")),
        allowed_extensions=frozenset(
            os.getenv("TS_ALLOWED_EXTENSIONS", "wav,mp3,m4a,aac,ogg,opus,flac,webm,mp4").split(",")
        ),
    )
