import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

load_dotenv()

llm = ChatAnthropic(
    model="claude-opus-5",
    max_tokens=1024,
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful AI tutor. Be concise."),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

chain = prompt | llm


def reply(state: MessagesState):
    response = chain.invoke({"messages": state["messages"]})
    return {"messages": [response]}


# The checkpointer stores each conversation under its thread ID.
builder = StateGraph(MessagesState)
builder.add_node("reply", reply)
builder.add_edge(START, "reply")
builder.add_edge("reply", END)
conversation = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "user-123"}}

# Turn 1
r1 = conversation.invoke({"messages": [("human", "What is RAG?")]}, config=config)
print("Turn 1:", r1["messages"][-1].text[:100])

# Turn 2 - model remembers turn 1
r2 = conversation.invoke(
    {"messages": [("human", "What are the main components I just asked about?")]},
    config=config,
)
print("Turn 2:", r2["messages"][-1].text[:100])

# Inspect stored history
history = conversation.get_state(config).values["messages"]
print(f"Messages in history: {len(history)}")
