import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()

llm = ChatAnthropic(
    model="claude-opus-5",
    max_tokens=1024,
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)
parser = StrOutputParser()

code_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a Python expert. Provide a complete, working code example."),
        ("human", "{input}"),
    ]
)

prose_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a clear technical writer. Explain conceptually."),
        ("human", "{input}"),
    ]
)

code_chain = code_prompt | llm | parser
prose_chain = prose_prompt | llm | parser


def route(input_dict: dict) -> str:
    """Route to code or prose chain based on the question."""
    q = input_dict["input"].lower()
    if any(w in q for w in ["write", "code", "implement", "example", "function"]):
        return "code"
    return "prose"


def run_routed(input_dict: dict) -> str:
    choice = route(input_dict)
    if choice == "code":
        return code_chain.invoke(input_dict)
    return prose_chain.invoke(input_dict)


router_chain = RunnableLambda(run_routed)

print(router_chain.invoke({"input": "Write a function to chunk text with overlap."}))
print(router_chain.invoke({"input": "What is attention in transformers?"}))
