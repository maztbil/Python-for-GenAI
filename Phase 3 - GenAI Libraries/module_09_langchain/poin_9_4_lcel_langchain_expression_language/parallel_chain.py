import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel

load_dotenv()

llm = ChatAnthropic(
    model="claude-opus-5",
    max_tokens=1024,
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)

# Run two chains in parallel and combine results
summarise_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Summarise this in one sentence."),
        ("human", "{text}"),
    ]
)

keywords_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Extract 3 keywords from this text. Return them comma-separated."),
        ("human", "{text}"),
    ]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel(
    summary=summarise_prompt | llm | parser,
    keywords=keywords_prompt | llm | parser,
)

result = parallel_chain.invoke(
    {
        "text": "Retrieval-Augmented Generation (RAG) improves LLM answers by fetching relevant documents at inference time."
    }
)

print("Summary: ", result["summary"])
print("Keywords:", result["keywords"])
