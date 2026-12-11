import asyncio
import json
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from backend.config import available_models, DEFAULT_MODEL, safe_error
from backend.crew import ContentBrief
from backend.jobs import JobManager, JobStatus

@asynccontextmanager
async def lifespan(app):
    app.state.jobs = JobManager()
    yield

app = FastAPI(title='Content Studio API', version='1.1.0', lifespan=lifespan)

class ContentRequest(BaseModel):
    topic: str = Field(min_length=3,max_length=200)
    audience: str = Field(default='software developers',max_length=100)
    tone: str = Field(default='professional',max_length=100)
    target_words: int = Field(default=800,ge=300,le=3000)
    primary_keyword: str = Field(min_length=2,max_length=100)
    model: str = Field(default=DEFAULT_MODEL,min_length=1,max_length=200)

@app.get('/models')
async def models():
    try:
        ids = await asyncio.to_thread(available_models)
    except Exception as exc:
        raise HTTPException(502, safe_error(exc)) from None
    return {'models':ids,'default':DEFAULT_MODEL if DEFAULT_MODEL in ids else (ids[0] if ids else None)}

@app.post('/jobs',status_code=202)
async def create_job(req: ContentRequest, background_tasks: BackgroundTasks):
    try:
        ids = await asyncio.to_thread(available_models)
    except Exception as exc:
        raise HTTPException(502,safe_error(exc)) from None
    if req.model not in ids:
        raise HTTPException(400,'Unknown model. Refresh /models and choose an available model.')
    brief = ContentBrief(req.topic,req.audience,req.tone,req.target_words,req.primary_keyword)
    job_id = app.state.jobs.create_job(brief,req.model)
    background_tasks.add_task(app.state.jobs.run_job,job_id)
    return {'job_id':job_id,'status':'pending','model':req.model}

def snapshot(job):
    return {'job_id':job.id,'model':job.model,'status':job.status.value,'progress':job.progress[:],
        'completed_stages':job.completed_stages[:],'active_stage':job.active_stage,
        'result':job.result,'error':job.error,'elapsed_s':round((job.ended_at or time.time())-job.created_at,1)}

def lookup(job_id):
    job=app.state.jobs.get_job(job_id)
    if not job:
        raise HTTPException(404,'Job not found')
    return job

@app.get('/jobs/{job_id}')
async def get_job(job_id: str):
    return snapshot(lookup(job_id))

@app.get('/jobs/{job_id}/stream')
async def stream_job(job_id: str):
    job = lookup(job_id)
    async def events():
        previous = None
        while True:
            state = snapshot(job)
            # Elapsed time changes every iteration and acts as a heartbeat.
            payload = json.dumps({'type':'state',**state},ensure_ascii=False)
            if payload != previous:
                yield f'data: {payload}\n\n'
                previous=payload
            if job.status in (JobStatus.COMPLETED,JobStatus.FAILED):
                break
            await asyncio.sleep(1)
    return StreamingResponse(events(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})

@app.get('/health')
async def health():
    return {'status':'ok','note':'Backend liveness only; use /models to test API access.'}
