import asyncio
import time
from uuid import uuid4
from dataclasses import dataclass, field
from enum import Enum
from backend.crew import ContentBrief, build_crew, STAGES
from backend.config import safe_error

class JobStatus(str, Enum):
    PENDING='pending'
    RUNNING='running'
    COMPLETED='completed'
    FAILED='failed'

@dataclass
class Job:
    id: str
    brief: ContentBrief
    model: str
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    completed_stages: list[str] = field(default_factory=list)
    active_stage: str | None = None
    result: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    ended_at: float | None = None

class JobManager:
    def __init__(self):
        self._jobs = {}
        self._lock = asyncio.Lock()  # single crew at a time for local use
    def create_job(self, brief, model):
        job_id = uuid4().hex
        self._jobs[job_id] = Job(job_id, brief, model)
        return job_id
    def get_job(self, job_id):
        return self._jobs.get(job_id)
    @staticmethod
    def log(job, message):
        job.progress.append(f'[{time.strftime("%H:%M:%S")}] {message}')
    async def run_job(self, job_id):
        job = self.get_job(job_id)
        if not job:
            return
        async with self._lock:
            job.status = JobStatus.RUNNING
            self.log(job, f'Starting content pipeline using {job.model}')
            loop = asyncio.get_running_loop()
            def complete(stage):
                if stage not in job.completed_stages:
                    job.completed_stages.append(stage)
                    self.log(job, f'{stage} complete')
                idx = STAGES.index(stage) + 1
                job.active_stage = STAGES[idx] if idx < len(STAGES) else None
            def run():
                return build_crew(job.brief, model=job.model,
                    on_complete=lambda stage: loop.call_soon_threadsafe(complete, stage)).kickoff()
            try:
                job.active_stage = STAGES[0]
                result = await asyncio.to_thread(run)
                job.result = str(getattr(result, 'raw', result))
                job.status = JobStatus.COMPLETED
                job.active_stage = None
                self.log(job, 'Content pipeline completed.')
            except Exception as exc:
                job.status = JobStatus.FAILED
                job.error = safe_error(exc)
                self.log(job, f'Failed: {job.error}')
            finally:
                job.ended_at = time.time()
