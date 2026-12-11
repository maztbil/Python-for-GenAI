import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatAnthropic(
    model="claude-opus-5",
    max_tokens=1024,
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)

# Basic chain: prompt | model | parser
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Summarise the following text in exactly {sentences} sentences."),
        ("human", "{text}"),
    ]
)

chain = prompt | llm | StrOutputParser()
result = chain.invoke(
    {
        "sentences": 2,
        "text": """LangChain is a framework for developing applications powered by large language models.
    It provides abstractions for prompts, models, memory, and retrieval so developers can
    compose complex AI workflows from simple building blocks without writing boilerplate.""",
    }
)
print(result)
