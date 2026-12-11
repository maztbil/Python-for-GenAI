import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv()


class MiniLMEmbeddings(Embeddings):
    def __init__(self) -> None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except OSError:
            self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


# 1. Documents
docs = [
    Document(
        page_content="RAG stands for Retrieval-Augmented Generation. It connects LLMs to external knowledge bases."
    ),
    Document(
        page_content="The retrieval step uses embeddings and vector search to find relevant documents for a given query."
    ),
    Document(
        page_content="The generation step takes the retrieved context and the user question to produce a grounded answer."
    ),
    Document(
        page_content="Vector databases like ChromaDB, Pinecone, and Weaviate store embeddings for fast similarity search."
    ),
    Document(
        page_content="Fine-tuning bakes knowledge into model weights. RAG retrieves knowledge at inference time. Both have trade-offs."
    ),
]

# 2. Split
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(docs)

# 3. Embed and store in Chroma (in-memory)
embeddings = MiniLMEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. RAG prompt
rag_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a helpful assistant. Answer the question using ONLY the provided context.
If the context does not contain the answer, say "I don't have that information."

Context:
{context}""",
        ),
        ("human", "{question}"),
    ]
)

# 5. Chain
llm = ChatAnthropic(
    model="claude-opus-5",
    max_tokens=1024,
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.llmsrelay.com",
)
parser = StrOutputParser()


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | parser
)

# 6. Ask questions
questions = [
    "What does RAG stand for?",
    "How is RAG different from fine-tuning?",
    "What is the capital of France?",  # Not in context - should say so
]

for q in questions:
    print(f"Q:{q}")
    print(f"A:{rag_chain.invoke(q)}\n")
