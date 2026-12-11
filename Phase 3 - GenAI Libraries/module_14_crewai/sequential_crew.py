import os

from crewai import LLM, Agent, Crew, Process
from dotenv import load_dotenv
from tasks import make_tasks
from tools import context_tool, cost_tool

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

# Recreate agents with tools
researcher = Agent(
    role="AI Research Analyst",
    goal="Find accurate information on AI topics.",
    backstory="Senior AI research analyst with expertise in LLM systems.",
    llm=llm,
    tools=[context_tool],  # can look up context windows
    verbose=False,
    max_iter=5,
)

writer = Agent(
    role="Technical Content Writer",
    goal="Write clear technical content for developers.",
    backstory="Technical writer with a software engineering background.",
    llm=llm,
    tools=[cost_tool],  # can look up costs for examples
    verbose=False,
    max_iter=5,
)

reviewer = Agent(
    role="Content Quality Reviewer",
    goal="Ensure content is accurate and publication-ready.",
    backstory="Meticulous editor who reviews technical AI content.",
    llm=llm,
    verbose=False,
    max_iter=5,
)

research_task, writing_task, review_task = make_tasks(researcher, writer, reviewer)

crew = Crew(
    agents=[researcher, writer, reviewer],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,  # tasks run in order; use Process.hierarchical for manager-led
    verbose=False,
    memory=False,  # set True to enable cross-task memory (requires embeddings)
)

# Kick off the crew
result = crew.kickoff()
print("=== CREW OUTPUT ===")
print(result)

# Access individual task outputs
print("\n=== TASK OUTPUTS ===")
for task in crew.tasks:
    print(f"\n---{task.agent.role} ---")
    if task.output:
        print(str(task.output)[:200], "...")
