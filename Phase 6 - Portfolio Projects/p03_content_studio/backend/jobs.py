# backend/jobs.py
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    brief: ContentBrief
    model: str
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None


class JobManager:
    """In-memory async job manager. Replace with Redis/Celery
    for multi-server deployments."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def create_job(self, brief: ContentBrief, model: str) -> str:
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief, model=model)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    async def run_job(self, job_id: str) -> None:
        """Run a CrewAI crew in the background."""
        job = self._jobs.get(job_id)
        if not job:
            return

        job.status = JobStatus.RUNNING
        job.progress.append(f"[{self._ts()}] Starting content pipeline for:{job.brief.topic}")

        stages = ["Researcher", "Writer", "Editor", "SEO Specialist"]

        try:
            # Run in a thread pool to avoid blocking the event loop
            loop = asyncio.get_running_loop()
            crew = build_crew(job.brief, model=job.model)

            def report_stage(stage):
                def callback(_output):
                    message = f"[{self._ts()}] {stage} complete."
                    loop.call_soon_threadsafe(job.progress.append, message)

                return callback

            for stage, task in zip(stages, crew.tasks):
                task.callback = report_stage(stage)
            result = await asyncio.to_thread(crew.kickoff)
            job.status = JobStatus.COMPLETED
            job.result = str(result)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ✅ Content pipeline completed.")

        except Exception as e:
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] ❌ Failed:{e}")

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")
