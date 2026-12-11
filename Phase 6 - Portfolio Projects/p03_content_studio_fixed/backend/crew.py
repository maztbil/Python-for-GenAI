from dataclasses import dataclass
from typing import Callable
from crewai import Agent, Task, Crew, Process, LLM
from backend.config import BASE_URL, DEFAULT_MODEL, api_key
from backend.tools import WordCountTool, SEOAnalyserTool, ResearchSummaryTool

STAGES = ('Researcher', 'Writer', 'Editor', 'SEO')

@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str


def build_crew(brief: ContentBrief, model: str = DEFAULT_MODEL, on_complete: Callable[[str], None] | None = None) -> Crew:
    # Prefix selects the OpenAI-compatible adapter; model id remains that from /v1/models.
    llm = LLM(model=f'openai/{model}', api_key=api_key(), base_url=BASE_URL,
              temperature=0.7, timeout=120, max_tokens=8192)
    wc, seo, research = WordCountTool(), SEOAnalyserTool(), ResearchSummaryTool()
    common = dict(llm=llm, verbose=False, allow_delegation=False)
    researcher = Agent(role='Senior Content Researcher', goal=f'Research {brief.topic} for {brief.audience}',
        backstory='You produce careful outlines, distinguish knowledge from evidence, and never invent sources.', tools=[research], max_iter=4, **common)
    writer = Agent(role='Expert Content Writer', goal=f'Write {brief.target_words} words in a {brief.tone} tone',
        backstory='You write structured practical articles with clear examples.', tools=[wc], max_iter=5, **common)
    editor = Agent(role='Senior Content Editor', goal='Improve clarity, accuracy, flow and audience fit',
        backstory='You preserve voice and remove unsupported claims or flag them for verification.', tools=[wc], max_iter=4, **common)
    specialist = Agent(role='SEO Content Specialist', goal=f'Optimise for {brief.primary_keyword} without keyword stuffing',
        backstory='You optimise headings and readability without compromising factual integrity.', tools=[seo,wc], max_iter=4, **common)
    def cb(stage):
        def callback(output):
            if on_complete:
                on_complete(stage)
        return callback
    r = Task(agent=researcher, description=f'''Prepare a research brief about {brief.topic} for {brief.audience}. Keyword: {brief.primary_keyword}.
Use the Research Topic Summariser for planning. It is a MOCK tool, not live research. Do not present unsupported statistics or citations. Include definitions, misconceptions, practical angles, verification needs and a 4–6 H2 outline.''', expected_output='Markdown research brief with summary, concepts, outline and verification notes.', callback=cb('Researcher'))
    w = Task(agent=writer, context=[r], description=f'''Write an article on {brief.topic} for {brief.audience}, tone {brief.tone}, about {brief.target_words} words (±10%). Keyword: {brief.primary_keyword}.
Use H1, H2/H3, compelling introduction, two illustrative practical examples and a conclusion/call to action. Verify word count with the tool. Do not invent research citations or statistics. Match the language of the topic.''', expected_output='Complete article in Markdown.', callback=cb('Writer'))
    e = Task(agent=editor, context=[w], description=f'''Edit for hook, flow, clarity, accuracy, conciseness and consistency. Use readability tool. Remove or qualify unsupported facts; preserve {brief.tone} tone, language and approximately {brief.target_words} words.''', expected_output='Polished Markdown article and brief editor notes.', callback=cb('Editor'))
    s = Task(agent=specialist, context=[e], description=f'''Finalise the article for SEO. Keyword: {brief.primary_keyword}. Include it naturally in H1 and first 100 words, 2–3 variations, key takeaways, descriptive headings. Use SEO and word count tools on the final article. Keep approximately {brief.target_words} words (±10%), excluding reports. Preserve language, tone and accuracy. Do not invent citations.''', expected_output='Final Markdown article followed by suggested meta description (150–160 characters), heuristic SEO report and remaining suggestions.', callback=cb('SEO'))
    return Crew(agents=[researcher,writer,editor,specialist], tasks=[r,w,e,s], process=Process.sequential, verbose=False, memory=False)
