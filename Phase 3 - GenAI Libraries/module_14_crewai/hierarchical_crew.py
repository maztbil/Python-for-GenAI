import os

from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise SystemExit("Set OPENAI_API_KEY in .env before running this example.")

if api_key.startswith("sk-cs4-"):
    llm = LLM(
        model="claude-sonnet-5",
        api_key=api_key,
        base_url="https://api.llmsrelay.com/v1",
        custom_openai=True,
    )
else:
    llm = LLM(
        model="openai/gpt-4o",
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL"),
    )

# Manager - coordinates other agents
manager = Agent(
    role="AI Content Production Manager",
    goal="Coordinate a team to produce high-quality AI content efficiently.",
    backstory="""You are an experienced content production manager who excels at
    breaking down projects, assigning work to the right specialist, and ensuring
    quality standards are met before publication.""",
    llm=llm,
    allow_delegation=True,
    verbose=False,
)

# Workers
researcher = Agent(
    role="AI Research Analyst",
    goal="Research AI topics thoroughly.",
    backstory="Senior researcher specialising in LLM systems and RAG.",
    llm=llm,
    verbose=False,
)

writer = Agent(
    role="Technical Writer",
    goal="Write developer-focused technical content.",
    backstory="Technical writer with Python and ML experience.",
    llm=llm,
    verbose=False,
)

main_task = Task(
    description="""Produce a complete technical brief on 'Vector Databases for RAG in Production'.
    Include: what they are, how to choose one, and three implementation best practices.""",
    expected_output="A structured technical brief in Markdown, 400-500 words.",
)

crew = Crew(
    agents=[researcher, writer],
    tasks=[main_task],
    process=Process.hierarchical,
    manager_agent=manager,
    verbose=False,
)

result = crew.kickoff()
print(result)
