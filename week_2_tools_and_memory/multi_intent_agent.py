"""
Week 2: Multi-Intent Agent (Capstone)

This module combines all Week 2 concepts into a unified agent that can:
1. Use tools for reasoning/calculations
2. Answer from conversation history (memory)
3. Retrieve information from documents (RAG)

The agent uses intent classification to route queries appropriately:
- "reasoning": Mathematical or logical problems requiring tools
- "memory": Questions about previous conversation
- "retrieval": Factual questions requiring document lookup

This represents a complete conversational AI system that can:
- Remember past interactions
- Look up information from a knowledge base
- Perform calculations and reasoning
"""

import json
import math
from pathlib import Path
from typing import Callable

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage


# =============================================================================
# MEMORY STORE
# =============================================================================

class MemoryStore:
    """Persistent conversation memory with optional window limit."""

    def __init__(self, path: Path, max_messages: int | None = None):
        self.path = path
        self.max_messages = max_messages
        self.messages: list[HumanMessage | AIMessage] = []
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with open(self.path, "r") as f:
                data = json.load(f)
            self.messages = [
                HumanMessage(content=m["content"]) if m["type"] == "human"
                else AIMessage(content=m["content"])
                for m in data
            ]
            print(f"Loaded {len(self.messages)} messages from memory")

    def save(self) -> None:
        data = [
            {"type": "human" if isinstance(m, HumanMessage) else "ai", "content": m.content}
            for m in self.messages
        ]
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def add(self, human_msg: str, ai_msg: str) -> None:
        self.messages.append(HumanMessage(content=human_msg))
        self.messages.append(AIMessage(content=ai_msg))
        if self.max_messages and len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
        self.save()

    def get_history(self) -> list[HumanMessage | AIMessage]:
        return self.messages

    def get_history_text(self) -> str:
        lines = []
        for msg in self.messages:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.messages = []
        if self.path.exists():
            self.path.unlink()


# =============================================================================
# VECTOR STORE MANAGER
# =============================================================================

class VectorStoreManager:
    """Persistent vector store for document retrieval."""

    def __init__(self, store_path: Path, data_path: Path):
        self.store_path = store_path
        self.data_path = data_path
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vector_store = self._load_or_create()

    def _load_or_create(self) -> FAISS:
        if self.store_path.exists():
            print(f"Loading vector store from {self.store_path}")
            return FAISS.load_local(
                str(self.store_path),
                self.embeddings,
                allow_dangerous_deserialization=True
            )

        print(f"Creating vector store from {self.data_path}")
        loader = DirectoryLoader(str(self.data_path), glob="**/*.txt", loader_cls=TextLoader)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)
        splits = splitter.split_documents(docs)
        print(f"Indexed {len(splits)} chunks from {len(docs)} documents")

        vector_store = FAISS.from_documents(splits, self.embeddings)
        vector_store.save_local(str(self.store_path))
        return vector_store

    def get_retriever(self, k: int = 3):
        return self.vector_store.as_retriever(search_kwargs={"k": k})


# =============================================================================
# REASONING TOOLS
# =============================================================================

TOOLS: dict[str, Callable] = {
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b if b != 0 else "Error: Division by zero",
    "square_root": lambda x: math.sqrt(x) if x >= 0 else "Error: Negative input",
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "power": lambda base, exp: base ** exp,
}


def execute_tool(tool_name: str, args: list[float]) -> str:
    """Execute a tool with given arguments."""
    if tool_name not in TOOLS:
        return f"Error: Unknown tool '{tool_name}'"
    try:
        result = TOOLS[tool_name](*args)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


# =============================================================================
# MULTI-INTENT AGENT
# =============================================================================

class MultiIntentAgent:
    """
    Agent that routes queries to the appropriate handler based on intent.

    Intent types:
    - reasoning: Use tools for calculations/logic
    - memory: Answer from conversation history
    - retrieval: Answer from document knowledge base
    """

    def __init__(self, memory: MemoryStore, vector_manager: VectorStoreManager):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.memory = memory
        self.retriever = vector_manager.get_retriever()
        self.rag_chain = self._create_rag_chain()

    def _create_rag_chain(self):
        """Create RAG chain for document-based questions."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Answer the question based on the provided context.
If the context doesn't contain the answer, say so.

Context:
{context}"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}")
        ])

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        return (
            {
                "context": self.retriever | format_docs,
                "chat_history": lambda _: self.memory.get_history(),
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def classify_intent(self, question: str) -> str:
        """
        Classify the intent of a user query.

        Returns: "reasoning", "memory", or "retrieval"
        """
        prompt = f"""Classify this query into exactly one category:

- "reasoning": Requires calculations, math, logic, or using tools (multiply, divide, square_root, add, subtract, power)
  Examples: "What is 5 times 3?", "If x squared is 49, what is x?", "Calculate the area..."

- "memory": Asks about our previous conversation or what was discussed
  Examples: "What did we talk about?", "Remind me...", "What was the answer to...", "Summarize our chat"

- "retrieval": Asks for factual information that would be in documents
  Examples: "Who produced Toy Story?", "What genres are mentioned?", "Tell me about..."

Query: "{question}"

Respond with exactly one word: reasoning, memory, or retrieval"""

        result = self.llm.invoke(prompt).content.strip().lower()
        if result not in ["reasoning", "memory", "retrieval"]:
            return "retrieval"  # Default fallback
        return result

    def _handle_reasoning(self, question: str) -> str:
        """
        Handle reasoning queries using a simple tool-calling loop.

        The LLM reasons about the problem and specifies tool calls.
        """
        system_prompt = f"""You are a reasoning agent with these math tools: {list(TOOLS.keys())}

To use a tool, write: TOOL: tool_name(arg1, arg2)
After seeing the result, continue reasoning.
When done, write: FINAL ANSWER: <your answer>

Always show your reasoning step by step."""

        context = f"{system_prompt}\n\nQuestion: {question}\n"

        for step in range(5):  # Max 5 reasoning steps
            response = self.llm.invoke(context).content

            # Check for final answer
            if "FINAL ANSWER:" in response:
                answer = response.split("FINAL ANSWER:")[-1].strip()
                return answer

            # Check for tool call
            if "TOOL:" in response:
                try:
                    tool_line = response.split("TOOL:")[-1].strip().split("\n")[0]
                    # Parse: "multiply(3, 4)" -> ("multiply", [3.0, 4.0])
                    import re
                    match = re.match(r"(\w+)\(([^)]*)\)", tool_line)
                    if match:
                        tool_name = match.group(1)
                        args = [float(a.strip()) for a in match.group(2).split(",") if a.strip()]
                        result = execute_tool(tool_name, args)
                        context += f"\n{response}\nResult: {result}\n"
                        continue
                except Exception as e:
                    context += f"\n{response}\nError parsing tool call: {e}\n"
                    continue

            # No tool call and no final answer - ask to continue
            context += f"\n{response}\nContinue reasoning or provide FINAL ANSWER.\n"

        return "Could not determine answer within step limit"

    def _handle_memory(self, question: str) -> str:
        """Handle memory queries using conversation history."""
        history = self.memory.get_history_text()

        if not history:
            return "We haven't discussed anything yet. What would you like to know?"

        prompt = f"""Based on our conversation history, answer the user's question.
Be helpful and summarize relevant information.

Conversation History:
{history}

Question: {question}

Answer:"""
        return self.llm.invoke(prompt).content

    def _handle_retrieval(self, question: str) -> str:
        """Handle retrieval queries using RAG."""
        return self.rag_chain.invoke(question)

    def ask(self, question: str) -> str:
        """
        Process a user question through intent classification and routing.
        """
        intent = self.classify_intent(question)
        print(f"[Intent: {intent}]")

        if intent == "reasoning":
            answer = self._handle_reasoning(question)
        elif intent == "memory":
            answer = self._handle_memory(question)
        else:  # retrieval
            answer = self._handle_retrieval(question)

        # Always store the conversation
        self.memory.add(question, answer)

        return answer


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Demonstrate the multi-intent agent."""
    base_dir = Path(__file__).parent
    data_dir = base_dir.parent / "week_1_agent_basics" / "data"
    vector_store_path = base_dir / "multi_agent_vectors"
    memory_path = base_dir / "multi_agent_memory.json"

    # Clear previous state for demo (remove these lines to persist)
    if memory_path.exists():
        memory_path.unlink()

    # Initialize components
    memory = MemoryStore(memory_path, max_messages=20)
    vector_manager = VectorStoreManager(vector_store_path, data_dir)
    agent = MultiIntentAgent(memory, vector_manager)

    # Test queries covering all three intents
    queries = [
        # Retrieval queries
        "Who produced Toy Story?",
        "What are the top genres mentioned in the documents?",

        # Reasoning queries
        "What is 15 multiplied by 8?",
        "If the product of two equal numbers is 81, what is one of the numbers?",

        # Memory queries
        "What have we discussed so far?",
        "Remind me what you said about Toy Story",

        # More retrieval
        "Tell me about Pixar's short films before Toy Story",

        # Final summary (memory)
        "Can you summarize everything we've talked about?",
    ]

    for i, question in enumerate(queries, 1):
        print(f"\n{'='*60}")
        print(f"Q{i}: {question}")
        print("="*60)
        answer = agent.ask(question)
        print(f"A: {answer}")

    print(f"\n{'='*60}")
    print("SESSION COMPLETE")
    print("="*60)
    print(f"Total interactions: {len(memory.get_history()) // 2}")


if __name__ == "__main__":
    main()
