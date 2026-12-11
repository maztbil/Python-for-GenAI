import json
import os
from pathlib import Path
import requests
import streamlit as st
from dotenv import load_dotenv

st.set_page_config(page_title='Content Studio',page_icon='✍️',layout='wide')
for folder in Path(__file__).resolve().parents[1:]:
    if (folder / '.env').is_file():
        load_dotenv(folder / '.env',override=False)
BACKEND = os.getenv('CONTENT_BACKEND_URL','http://127.0.0.1:8003').rstrip('/')
STAGES = {'Researcher':'🔍','Writer':'✍️','Editor':'📝','SEO':'🎯'}
st.title('✍️ Multi-Agent Content Studio')
if 'articles' not in st.session_state:
    st.session_state.articles = []
if 'last_job' not in st.session_state:
    st.session_state.last_job = None

@st.cache_data(ttl=60,show_spinner=False)
def get_models(backend):
    response=requests.get(f'{backend}/models',timeout=30)
    response.raise_for_status()
    return response.json()

with st.sidebar:
    st.header('Content Brief')
    topic=st.text_input('Topic',placeholder='e.g. Building RAG Systems in Production',max_chars=200)
    keyword=st.text_input('Primary Keyword',placeholder='e.g. RAG pipeline',max_chars=100)
    audience=st.selectbox('Target Audience',['software developers','data scientists','product managers','business executives','technical beginners'])
    tone=st.selectbox('Tone',['professional','conversational','technical','educational'])
    words=st.slider('Target Word Count',400,2000,800,step=100)
    if st.button('Refresh model list'):
        get_models.clear()
    try:
        with st.spinner('Loading available models...'):
            info=get_models(BACKEND)
        models=info['models']
        preferred=info.get('default')
        model=st.selectbox('Model',models,index=models.index(preferred) if preferred in models else 0) if models else None
        if not models:
            st.warning('No chat model candidates returned by the provider.')
    except requests.RequestException:
        model=None
        st.error('Cannot load model list. Check backend /models and API configuration, then refresh.')
    except (KeyError,ValueError,TypeError):
        model=None
        st.error('Invalid model list from backend. Make sure the updated backend is running.')
    generate=st.button('🚀 Generate Article',disabled=not (len(topic.strip())>=3 and len(keyword.strip())>=2 and model),use_container_width=True)
    st.caption(f'Backend: {BACKEND}')
    st.caption('Research tool: mock planning only; no live web research.')
    if st.session_state.articles:
        st.divider()
        st.header('Past Articles')
        for article in reversed(st.session_state.articles):
            st.caption('📄 '+article['topic'][:60])

col_progress,col_article=st.columns([1,2])
with col_progress:
    st.subheader('Pipeline Progress')
    placeholders={stage:st.empty() for stage in STAGES}
    log_placeholder=st.empty()
with col_article:
    st.subheader('Generated Article')
    article_placeholder=st.empty()
    article_placeholder.info('Your article will appear here once generation is complete.')

def render(state):
    state=state or {}
    completed=state.get('completed_stages',[])
    active=state.get('active_stage')
    for name,icon in STAGES.items():
        if name in completed:
            placeholders[name].markdown(f'✅ **{name}** - complete')
        elif name==active:
            status='failed' if state.get('status')=='failed' else 'running (awaiting completion)'
            placeholders[name].markdown(f'{"❌" if status=="failed" else "🔄"} **{name}** - {status}')
        else:
            placeholders[name].markdown(f'{icon} **{name}** - waiting...')
    if state.get('progress'):
        log_placeholder.text('\n'.join(state['progress'][-8:]))
    if state.get('status')=='failed':
        article_placeholder.error('Pipeline failed: '+str(state.get('error','Unknown error')))
    elif state.get('status')=='completed':
        article_placeholder.markdown(state.get('result') or '')

render(st.session_state.last_job)

def follow_job(job_id):
    terminal=False
    with requests.get(f'{BACKEND}/jobs/{job_id}/stream',stream=True,timeout=(10,60)) as stream:
        stream.raise_for_status()
        stream.encoding='utf-8'
        for line in stream.iter_lines(decode_unicode=True):
            if not line or not line.startswith('data:'):
                continue
            state=json.loads(line[5:].strip())
            st.session_state.last_job=state
            render(state)
            if state.get('status') in ('completed','failed'):
                terminal=True
                break
    if not terminal:
        raise RuntimeError('Progress stream ended before a final job state. Use Resume status.')

if generate:
    try:
        resp=requests.post(f'{BACKEND}/jobs',json=dict(topic=topic.strip(),audience=audience,tone=tone,target_words=words,primary_keyword=keyword.strip(),model=model),timeout=35)
        if not resp.ok:
            try:
                st.error(f"Cannot start job (HTTP {resp.status_code}): {resp.json().get('detail','Request failed')}")
            except ValueError:
                st.error(f'Cannot start job (HTTP {resp.status_code}).')
        else:
            job_id=resp.json()['job_id']
            st.session_state.last_job={'job_id':job_id,'status':'pending','topic':topic}
            st.session_state.last_topic=topic
            follow_job(job_id)
    except (requests.RequestException,RuntimeError,ValueError) as exc:
        st.error(f'Backend connection or progress interrupted ({type(exc).__name__}). Use Resume status if a job exists.')

state=st.session_state.last_job or {}
if state.get('job_id') and state.get('status') not in ('completed','failed'):
    if st.button('Resume status'):
        try:
            follow_job(state['job_id'])
        except (requests.RequestException,RuntimeError,ValueError) as exc:
            st.error(f'Unable to resume ({type(exc).__name__}). Check backend; restarting it removes in-memory jobs.')
state=st.session_state.last_job or {}
if state.get('status')=='completed':
    result=state.get('result') or ''
    if not any(a['id']==state['job_id'] for a in st.session_state.articles):
        st.session_state.articles.append(dict(id=state['job_id'],topic=st.session_state.get('last_topic','Article'),content=result))
    with col_article:
        st.download_button('⬇️ Download Article (.md)',data=result,file_name='generated_article.md',mime='text/markdown')
