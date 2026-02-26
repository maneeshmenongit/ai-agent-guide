"""
Week 1: RAG (Retrieval Augmented Generation) Agent

This module demonstrates a document Q&A system with:
- Document loading and chunking
- Vector embeddings and FAISS storage
- Conversational memory with persistence
- Modern LangChain Expression Language (LCEL)

RAG Flow:
1. Load documents -> Split into chunks -> Create embeddings -> Store in vector DB
2. User asks question -> Embed question -> Find similar chunks -> Send to LLM with context
"""

import json
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

# -----------------------------------------------------------------------------
# LEGACY APPROACH (LangChain < 0.2) - Kept for reference
# -----------------------------------------------------------------------------
# from langchain.memory import ConversationBufferMemory
# from langchain.chains import ConversationalRetrievalChain
#
# memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)
# qa_chain = ConversationalRetrievalChain.from_llm(
#     llm=llm,
#     retriever=vector_store.as_retriever(),
#     memory=memory,
#     verbose=True
# )
# answer = qa_chain.invoke({"question": q})
# -----------------------------------------------------------------------------


class MemoryStore:
    """Handles conversation history with disk persistence."""

    def __init__(self, path: Path):
        self.path = path
        self.messages: list[HumanMessage | AIMessage] = []
        self._load()

    def _load(self) -> None:
        """Load existing memory from disk if available."""
        if self.path.exists():
            with open(self.path, "r") as f:
                data = json.load(f)
            self.messages = [
                HumanMessage(content=m["content"]) if m["type"] == "human"
                else AIMessage(content=m["content"])
                for m in data
            ]
            print(f"Loaded {len(self.messages)} messages from {self.path}")
        else:
            print(f"No previous memory found at {self.path}, starting fresh")

    def save(self) -> None:
        """Persist current memory to disk."""
        data = [
            {"type": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
            for m in self.messages
        ]
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def add(self, human_msg: str, ai_msg: str) -> None:
        """Add a conversation turn to memory."""
        self.messages.append(HumanMessage(content=human_msg))
        self.messages.append(AIMessage(content=ai_msg))
        self.save()

    def get_history(self) -> list[HumanMessage | AIMessage]:
        """Return conversation history for the prompt."""
        return self.messages


def create_vector_store(data_dir: Path) -> FAISS:
    """
    Load documents, split into chunks, and create vector store.

    This is the "indexing" phase of RAG - done once per document set.
    """
    # Load all .txt files from directory
    # Use TextLoader for plain text files (avoids 'unstructured' dependency)
    loader = DirectoryLoader(str(data_dir), glob="**/*.txt", loader_cls=TextLoader)
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")

    # Split into chunks - smaller chunks = more precise retrieval
    # chunk_overlap ensures context isn't lost at boundaries
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150
    )
    splits = splitter.split_documents(docs)
    print(f"Split into {len(splits)} chunks")

    # Create embeddings and vector store
    # text-embedding-3-small is cost-effective for most use cases
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(splits, embeddings)

    return vector_store


def create_rag_chain(vector_store: FAISS, memory: MemoryStore):
    """
    Create a RAG chain using modern LCEL (LangChain Expression Language).

    LCEL uses the pipe operator (|) to chain components:
    input -> retriever -> prompt -> llm -> output parser
    """
    llm = ChatOpenAI(model="gpt-4o-mini")
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Prompt template with placeholders for context, history, and question
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided context.
Use the following context to answer the question. If you cannot find the answer in the context, say so.

Context:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

    def format_docs(docs):
        """Join retrieved documents into a single string."""
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL chain: retrieve docs -> format -> combine with question -> LLM -> parse output
    chain = (
        {
            "context": retriever | format_docs,
            "chat_history": lambda _: memory.get_history(),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def run_queries(chain, memory: MemoryStore, queries: list[str]) -> None:
    """Run a list of queries through the RAG chain."""
    for i, question in enumerate(queries, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}: {question}")
        print("="*60)

        answer = chain.invoke(question)
        print(f"Answer: {answer}")

        # Store in memory for context in future questions
        memory.add(question, answer)


def main():
    """Entry point - sets up RAG pipeline and runs example queries."""
    # Use Path for cross-platform compatibility
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"
    memory_path = base_dir / "memory_store.json"

    # Initialize components
    memory = MemoryStore(memory_path)
    vector_store = create_vector_store(data_dir)
    chain = create_rag_chain(vector_store, memory)

    # Example queries about the movie dataset
    queries = [
        "What dataset does the file describe?",
        "Who produced Toy Story?",
        "List the top three genres mentioned.",
    ]

    run_queries(chain, memory, queries)

    print("\n" + "="*60)
    print("Conversation History:")
    print("="*60)
    for msg in memory.get_history():
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        print(f"\n{role}: {msg.content}")


if __name__ == "__main__":
    main()
