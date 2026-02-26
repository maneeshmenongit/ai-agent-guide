"""
Week 2: Memory-Enhanced RAG Agent

This module demonstrates an agent with:
1. Persistent memory - Chat history saved to disk across sessions
2. Persistent vector store - Document embeddings saved to disk
3. Intent classification - Routes queries to memory or document retrieval

Intent Classification:
- "memory" queries: "What did we discuss?", "Remind me..."
- "retrieval" queries: "Who produced Toy Story?", "What genres..."

This builds on Week 1's RAG agent by adding:
- Persistence (both memory and vector store survive restarts)
- Smart routing (not all questions need document search)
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
# from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory
# from langchain.chains import ConversationalRetrievalChain
#
# # Window memory keeps only last K messages (Day 3 approach)
# memory = ConversationBufferWindowMemory(k=3, memory_key="chat_history", return_messages=True)
#
# # Full buffer memory keeps everything (Day 4 approach)
# memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
#
# qa_chain = ConversationalRetrievalChain.from_llm(
#     llm=llm, retriever=retriever, memory=memory, verbose=True
# )
# -----------------------------------------------------------------------------


class MemoryStore:
    """
    Persistent conversation memory.

    Saves chat history to disk so conversations survive across sessions.
    """

    def __init__(self, path: Path, max_messages: int | None = None):
        """
        Args:
            path: File path for persistence
            max_messages: If set, keeps only the last N messages (window memory)
        """
        self.path = path
        self.max_messages = max_messages
        self.messages: list[HumanMessage | AIMessage] = []
        self._load()

    def _load(self) -> None:
        """Load existing memory from disk."""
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
        """Persist memory to disk."""
        data = [
            {"type": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
            for m in self.messages
        ]
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def add(self, human_msg: str, ai_msg: str) -> None:
        """Add a conversation turn and save."""
        self.messages.append(HumanMessage(content=human_msg))
        self.messages.append(AIMessage(content=ai_msg))

        # Apply window limit if set
        if self.max_messages and len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

        self.save()

    def get_history(self) -> list[HumanMessage | AIMessage]:
        """Return conversation history."""
        return self.messages

    def get_history_text(self) -> str:
        """Return history as formatted text (for LLM context)."""
        lines = []
        for msg in self.messages:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear all memory."""
        self.messages = []
        self.save()


class VectorStoreManager:
    """
    Persistent vector store manager.

    Creates embeddings once and saves to disk. On subsequent runs,
    loads from disk instead of re-computing (saves time and API costs).
    """

    def __init__(self, store_path: Path, data_path: Path):
        self.store_path = store_path
        self.data_path = data_path
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vector_store = self._load_or_create()

    def _load_or_create(self) -> FAISS:
        """Load existing vector store or create new one."""
        if self.store_path.exists():
            print(f"Loading existing vector store from {self.store_path}")
            return FAISS.load_local(
                str(self.store_path),
                self.embeddings,
                allow_dangerous_deserialization=True  # Required for loading pickled data
            )

        print(f"Creating new vector store from {self.data_path}")
        loader = DirectoryLoader(str(self.data_path), glob="**/*.txt", loader_cls=TextLoader)
        docs = loader.load()
        print(f"Loaded {len(docs)} documents")

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)
        splits = splitter.split_documents(docs)
        print(f"Split into {len(splits)} chunks")

        vector_store = FAISS.from_documents(splits, self.embeddings)
        vector_store.save_local(str(self.store_path))
        print(f"Vector store saved to {self.store_path}")

        return vector_store

    def get_retriever(self, k: int = 3):
        """Get a retriever for similarity search."""
        return self.vector_store.as_retriever(search_kwargs={"k": k})


class IntentClassifier:
    """
    Classifies user queries to route them appropriately.

    Intent types:
    - "memory": Questions about past conversation
    - "retrieval": Questions requiring document lookup
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def classify(self, question: str) -> str:
        """Classify the intent of a question."""
        prompt = f"""Classify this user query into one of two categories:
- "memory": if it asks about the conversation history, what was discussed, or previous answers
- "retrieval": if it asks for factual information that would be in documents

Examples:
- "What did we talk about?" -> memory
- "Remind me what you said earlier" -> memory
- "Who produced Toy Story?" -> retrieval
- "What genres are mentioned?" -> retrieval

Query: "{question}"

Respond with only one word: memory or retrieval"""

        result = self.llm.invoke(prompt).content.strip().lower()
        # Default to retrieval if classification is unclear
        return result if result in ["memory", "retrieval"] else "retrieval"


class MemoryRAGAgent:
    """
    Agent that combines persistent memory with RAG retrieval.

    Routes queries based on intent:
    - Memory queries: Answered from conversation history
    - Retrieval queries: Answered using document context
    """

    def __init__(self, memory: MemoryStore, vector_manager: VectorStoreManager):
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.memory = memory
        self.retriever = vector_manager.get_retriever()
        self.classifier = IntentClassifier(self.llm)

        # RAG chain for document-based questions
        self.rag_chain = self._create_rag_chain()

    def _create_rag_chain(self):
        """Create the RAG chain for document retrieval questions."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant. Answer questions based on the provided context.
If the context doesn't contain the answer, say so.

Context:
{context}"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}")
        ])

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        chain = (
            {
                "context": self.retriever | format_docs,
                "chat_history": lambda _: self.memory.get_history(),
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        return chain

    def _answer_from_memory(self, question: str) -> str:
        """Answer a question using conversation history."""
        history = self.memory.get_history_text()

        if not history:
            return "We haven't discussed anything yet. What would you like to know?"

        prompt = f"""Based on our conversation history, answer the user's question.

Conversation History:
{history}

Question: {question}

Answer:"""
        return self.llm.invoke(prompt).content

    def ask(self, question: str) -> str:
        """
        Process a question - routes to memory or retrieval based on intent.
        """
        intent = self.classifier.classify(question)
        print(f"Intent: {intent}")

        if intent == "memory":
            answer = self._answer_from_memory(question)
        else:
            answer = self.rag_chain.invoke(question)

        # Store the conversation turn
        self.memory.add(question, answer)

        return answer


def main():
    """Entry point - demonstrates the memory-enhanced RAG agent."""
    # Setup paths relative to this file
    base_dir = Path(__file__).parent
    data_dir = base_dir.parent / "week_1_agent_basics" / "data"  # Reuse Week 1 data
    vector_store_path = base_dir / "vector_store"
    memory_path = base_dir / "chat_memory.json"

    # Initialize components
    # Using max_messages=10 for window memory (keeps last 10 messages)
    # Remove max_messages for unlimited history
    memory = MemoryStore(memory_path, max_messages=10)
    vector_manager = VectorStoreManager(vector_store_path, data_dir)
    agent = MemoryRAGAgent(memory, vector_manager)

    # Example queries mixing retrieval and memory questions
    queries = [
        "Who produced Toy Story?",
        "What are the top three genres mentioned?",
        "What did we just discuss?",  # Memory query
        "Tell me about movies before Toy Story",
        "Remind me what you said about genres",  # Memory query
    ]

    for i, question in enumerate(queries, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}: {question}")
        print("="*60)

        answer = agent.ask(question)
        print(f"Answer: {answer}")

    # Show final conversation history
    print(f"\n{'='*60}")
    print("Final Conversation History:")
    print("="*60)
    print(memory.get_history_text())


if __name__ == "__main__":
    main()
