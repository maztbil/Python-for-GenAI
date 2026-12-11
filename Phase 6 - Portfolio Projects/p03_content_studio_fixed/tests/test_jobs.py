"""Offline checks: replace CrewAI with a test double, not a live LLM."""
import sys
import types
import unittest
from unittest.mock import patch
from dataclasses import dataclass

fake = types.ModuleType('backend.crew')
fake.STAGES = ('Researcher','Writer','Editor','SEO')
@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str
fake.ContentBrief=ContentBrief
fake.build_crew=lambda *args,**kwargs: None

# Import tested modules with the fake crew, restoring other modules afterwards.
with patch.dict(sys.modules,{'backend.crew':fake}):
    from backend import jobs
    from backend import main
from fastapi.testclient import TestClient

class JobTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_and_progress(self):
        manager=jobs.JobManager()
        job_id=manager.create_job(ContentBrief('AI topic','developers','technical',400,'AI'),'claude-test')
        def build(brief,model,on_complete):
            self.assertEqual(model,'claude-test')
            def kickoff():
                for stage in fake.STAGES:
                    on_complete(stage)
                return types.SimpleNamespace(raw='# Article')
            return types.SimpleNamespace(kickoff=kickoff)
        with patch.object(jobs,'build_crew',build):
            await manager.run_job(job_id)
        job=manager.get_job(job_id)
        self.assertEqual(job.status,jobs.JobStatus.COMPLETED)
        self.assertEqual(job.completed_stages,list(fake.STAGES))
        self.assertEqual(job.result,'# Article')
    async def test_failure(self):
        manager=jobs.JobManager()
        job_id=manager.create_job(ContentBrief('AI topic','developers','technical',400,'AI'),'claude-test')
        with patch.object(jobs,'build_crew',side_effect=RuntimeError('Unknown model')):
            await manager.run_job(job_id)
        job=manager.get_job(job_id)
        self.assertEqual(job.status,jobs.JobStatus.FAILED)
        self.assertEqual(job.completed_stages,[])
        self.assertIn('Unknown model',job.error)

class ApiTests(unittest.TestCase):
    def test_endpoints_and_sse(self):
        body=dict(topic='AI topic',primary_keyword='AI',model='claude-test')
        def build(brief,model,on_complete):
            self.assertEqual(model,'claude-test')
            def kickoff():
                for stage in fake.STAGES:
                    on_complete(stage)
                return types.SimpleNamespace(raw='# Article')
            return types.SimpleNamespace(kickoff=kickoff)
        with patch.object(main,'available_models',return_value=['claude-test']), patch.object(jobs,'build_crew',build), TestClient(main.app) as client:
            self.assertEqual(client.get('/health').status_code,200)
            self.assertEqual(client.get('/models').json()['models'],['claude-test'])
            self.assertEqual(client.post('/jobs',json={**body,'model':'unknown'}).status_code,400)
            resp=client.post('/jobs',json=body)
            self.assertEqual(resp.status_code,202)
            jid=resp.json()['job_id']
            state=client.get(f'/jobs/{jid}').json()
            self.assertEqual(state['status'],'completed')
            self.assertEqual(state['completed_stages'],list(fake.STAGES))
            self.assertIn('data: ',client.get(f'/jobs/{jid}/stream').text)
            self.assertIn('completed',client.get(f'/jobs/{jid}/stream').text)
            self.assertEqual(client.get('/jobs/unknown').status_code,404)
