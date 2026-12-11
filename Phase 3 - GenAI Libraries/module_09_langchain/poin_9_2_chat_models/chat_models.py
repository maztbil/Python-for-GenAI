import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

# OpenAI model
llm_oai = ChatOpenAI(
    model="gpt-4o",
    temperature=0.7,
    max_tokens=1024,
    api_key=os.environ["OPENAI_API_KEY"],
)

# Anthropic model - same interface
llm_ant = ChatAnthropic(
    model="claude-opus-5",
    max_tokens=1024,
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)

# Both accept the same message types
messages = [
    SystemMessage(content="You are a concise technical assistant."),
    HumanMessage(content="What is LangChain Expression Language?"),
]

# Invoke (blocking)
response = llm_ant.invoke(messages)
print(response.content)

# Stream
for chunk in llm_ant.stream(messages):
    print(chunk.content, end="", flush=True)
print()

# Batch - run multiple inputs in parallel
responses = llm_ant.batch(
    [
        [HumanMessage(content="What is RAG?")],
        [HumanMessage(content="What is a vector database?")],
    ]
)
for r in responses:
    print(r.content[:80])
