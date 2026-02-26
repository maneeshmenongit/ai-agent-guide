"""
Week 4: Hierarchical Agent System

This module demonstrates a production-grade 3-tier agent hierarchy:
- Supervisor: Decomposes tasks and coordinates managers
- Managers: Domain-specific (data, math, reasoning) with validation and retry
- Workers: Execute individual subtasks using tools or LLM

Key Features:
1. Manager Registry - Dynamically spawn managers by name
2. Per-Manager Vector Store - Each manager has its own FAISS memory
3. Global Memory Hub - Central index aggregating all manager memories
4. Coordination Graph - DAG enforcing execution order (data → math → reasoning)
5. Validation & Retry - Schema validation with automatic retry on failure

Architecture:
┌─────────────────────────────────────────────────────────────────┐
│                        SUPERVISOR                               │
│  - Decomposes task into subtasks                                │
│  - Routes subtasks to managers                                  │
│  - Merges final results                                         │
└──────────────┬──────────────────┬──────────────────┬────────────┘
               │                  │                  │
    ┌──────────▼──────┐ ┌────────▼────────┐ ┌───────▼──────────┐
    │  DATA MANAGER   │ │  MATH MANAGER   │ │ REASONING MANAGER│
    │  (APIs, tools)  │→│  (calculations) │→│  (explanations)  │
    │  + vector store │ │  + vector store │ │  + vector store  │
    └─────────────────┘ └─────────────────┘ └──────────────────┘
               │                  │                  │
    ┌──────────▼──────────────────▼──────────────────▼──────────┐
    │              GLOBAL MEMORY HUB (FAISS)                    │
    │    Central index + per-manager filtered search             │
    └───────────────────────────────────────────────────────────┘
"""

import asyncio
import json
import random
import re
from pathlib import Path
from typing import Any, Callable

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# =============================================================================
# MOCK API TOOLS (replace with real APIs in production)
# =============================================================================

def fetch_weather(city: str) -> dict[str, Any]:
    """Fetch weather data for a city. Mock implementation."""
    data = {
        "San Francisco": {"temperature_c": 19, "condition": "Partly Cloudy"},
        "New York": {"temperature_c": 14, "condition": "Sunny"},
        "London": {"temperature_c": 10, "condition": "Rainy"},
    }
    return data.get(city, {"temperature_c": random.randint(8, 32), "condition": "Unknown"})


def fetch_crypto(symbol: str) -> dict[str, Any]:
    """Fetch crypto price. Mock implementation."""
    prices = {
        "BTC": 64500 + random.randint(-400, 400),
        "ETH": 3200 + random.randint(-50, 50),
    }
    return {"symbol": symbol.upper(), "price_usd": prices.get(symbol.upper())}


# =============================================================================
# HELPERS
# =============================================================================

def extract_json(text: str) -> dict:
    """Extract JSON from LLM response."""
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON found in response")
    return json.loads(match.group(0))


# =============================================================================
# PER-MANAGER VECTOR STORE
# =============================================================================

class ManagerVectorStore:
    """
    FAISS vector store scoped to a single manager.

    Each manager stores its outputs as embeddings for future retrieval.
    Metadata always includes the manager name for filtering.
    """

    def __init__(self, name: str, embeddings: OpenAIEmbeddings):
        self.name = name
        self.embeddings = embeddings
        self.store: FAISS | None = None

    def add_texts(self, texts: list[str], metadatas: list[dict] | None = None) -> None:
        if not texts:
            return
        if metadatas is None:
            metadatas = [{"manager": self.name} for _ in texts]
        else:
            for m in metadatas:
                m.setdefault("manager", self.name)

        if self.store is None:
            self.store = FAISS.from_texts(texts, embedding=self.embeddings, metadatas=metadatas)
        else:
            self.store.add_texts(texts, metadatas=metadatas)

    def search(self, query: str, k: int = 4) -> list:
        if self.store is None:
            return []
        return self.store.similarity_search(query, k=k)


# =============================================================================
# GLOBAL MEMORY HUB
# =============================================================================

class GlobalMemoryHub:
    """
    Central memory aggregating all managers' embeddings.

    Writes go to both the global index AND the per-manager store.
    Reads can be global or filtered by manager name.
    Supports persistence (save/load to disk).
    """

    def __init__(self, save_dir: Path, embeddings: OpenAIEmbeddings):
        self.save_dir = save_dir
        self.embeddings = embeddings
        self.global_store: FAISS | None = None
        self.manager_stores: dict[str, ManagerVectorStore] = {}

    def register_manager(self, name: str, store: ManagerVectorStore) -> None:
        """Register a manager's vector store."""
        self.manager_stores[name] = store

    def add(self, manager: str, texts: list[str], metadatas: list[dict] | None = None) -> None:
        """Add texts to both global and per-manager stores."""
        if metadatas is None:
            metadatas = [{"manager": manager} for _ in texts]
        else:
            for m in metadatas:
                m.setdefault("manager", manager)

        # Write to global index
        if self.global_store is None:
            self.global_store = FAISS.from_texts(texts, embedding=self.embeddings, metadatas=metadatas)
        else:
            self.global_store.add_texts(texts, metadatas=metadatas)

        # Write to per-manager store
        if manager in self.manager_stores:
            self.manager_stores[manager].add_texts(texts, metadatas=metadatas)

    def search(self, query: str, k: int = 5, filter_manager: str | None = None) -> list:
        """Search global memory, optionally filtered by manager."""
        if self.global_store is None:
            return []
        hits = self.global_store.similarity_search(query, k=k)
        if filter_manager:
            hits = [h for h in hits if h.metadata.get("manager") == filter_manager]
        return hits

    def save(self) -> None:
        """Persist global index to disk."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.save_dir / "faiss_index"
        if self.global_store is not None:
            self.global_store.save_local(str(index_path))

    def load(self) -> None:
        """Load global index from disk."""
        index_path = self.save_dir / "faiss_index"
        if index_path.exists():
            try:
                self.global_store = FAISS.load_local(
                    str(index_path), self.embeddings, allow_dangerous_deserialization=True
                )
                print(f"Loaded global memory from {index_path}")
            except Exception as e:
                print(f"Could not load global memory: {e}")


# =============================================================================
# COORDINATION GRAPH
# =============================================================================

class CoordinationGraph:
    """
    DAG enforcing manager execution order.

    Default order: data → math → reasoning
    This ensures reasoning managers can access data/math outputs.
    Managers in the same layer run in parallel.
    """
    DEFAULT_ORDER = ["data", "math", "reasoning"]

    def __init__(self, present_managers: list[str]):
        # Build DAG from default order, only including active managers
        self.nodes = [m for m in self.DEFAULT_ORDER if m in present_managers]
        self.edges: dict[str, list[str]] = {m: [] for m in self.nodes}
        for i in range(len(self.nodes) - 1):
            self.edges[self.nodes[i]].append(self.nodes[i + 1])

    def get_execution_layers(self) -> list[list[str]]:
        """
        Return managers grouped into layers for execution.

        Each layer can run in parallel; layers execute sequentially.
        Uses topological sort.
        """
        in_degree = {n: 0 for n in self.nodes}
        for u in self.edges:
            for v in self.edges[u]:
                in_degree[v] += 1

        layers = []
        current = [n for n in self.nodes if in_degree[n] == 0]

        while current:
            layers.append(current)
            next_layer = []
            for u in current:
                for v in self.edges[u]:
                    in_degree[v] -= 1
                    if in_degree[v] == 0:
                        next_layer.append(v)
            current = next_layer

        return layers


# =============================================================================
# BASE MANAGER
# =============================================================================

class BaseManager:
    """
    Base class for all managers.

    Provides:
    - Tool routing (select_tool)
    - Schema validation
    - Retry with backoff
    - Memory storage (via GlobalMemoryHub)
    """

    TOOL_MAP: dict[str, Callable] = {}

    def __init__(self, name: str, llm: ChatOpenAI, hub: GlobalMemoryHub):
        self.name = name
        self.llm = llm
        self.hub = hub
        self.vs = ManagerVectorStore(name=name, embeddings=hub.embeddings)
        hub.register_manager(name, self.vs)
        self.max_retries = 2

    def select_tool(self, subtask: str) -> Callable | None:
        """Match a subtask to a tool. Override in subclasses."""
        s = subtask.lower()
        for keyword, fn in self.TOOL_MAP.items():
            if keyword in s:
                return fn
        return None

    def validate(self, result: Any, schema: dict) -> bool:
        """Validate result against a simple schema."""
        try:
            for key in schema.get("required", []):
                if key not in result:
                    return False
            return True
        except Exception:
            return False

    async def recover(self, tool_fn: Callable, args: tuple, schema: dict | None = None) -> Any:
        """Execute tool with retry logic."""
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = tool_fn(*args)
                if schema and not self.validate(result, schema):
                    raise ValueError("Schema validation failed")
                return result
            except Exception as e:
                last_error = e
                await asyncio.sleep(0.5 * attempt)
        return {"error": f"Failed after {self.max_retries} retries: {last_error}"}

    def store_result(self, text: str, metadata: dict | None = None) -> None:
        """Store result in both global and per-manager memory."""
        meta = {"manager": self.name}
        if metadata:
            meta.update(metadata)
        self.hub.add(self.name, [text], metadatas=[meta])

    def _parse_tool_args(self, subtask: str, tool_fn: Callable) -> tuple[tuple, dict | None]:
        """Parse tool arguments from subtask text. Override for custom parsing."""
        if tool_fn.__name__ == "fetch_weather":
            city = subtask.split(" in ", 1)[-1].strip().rstrip(".?")
            schema = {"required": ["temperature_c", "condition"]}
            return (city,), schema

        if tool_fn.__name__ == "fetch_crypto":
            for token in subtask.split():
                if token.isalpha() and len(token) in (3, 4):
                    schema = {"required": ["symbol", "price_usd"]}
                    return (token.upper(),), schema
            return (), None

        return (), None

    async def run(self, subtasks: list[str]) -> dict[str, Any]:
        """Execute all subtasks and return summary."""
        results = {}

        for subtask in subtasks:
            tool_fn = self.select_tool(subtask)

            if tool_fn is None:
                # LLM reasoning fallback
                response = (await self.llm.ainvoke(f"Answer concisely:\n{subtask}")).content.strip()
                results[subtask] = response
                self.store_result(f"[reasoning] {response}", {"subtask": subtask})
            else:
                # Tool execution with retry
                args, schema = self._parse_tool_args(subtask, tool_fn)
                if args:
                    output = await self.recover(tool_fn, args, schema)
                    results[subtask] = output
                    self.store_result(f"[api:{tool_fn.__name__}] {json.dumps(output)}", {"subtask": subtask})
                else:
                    response = (await self.llm.ainvoke(f"Answer concisely:\n{subtask}")).content.strip()
                    results[subtask] = response
                    self.store_result(f"[reasoning] {response}", {"subtask": subtask})

        # Manager summary
        summary = (await self.llm.ainvoke(
            f"You are the {self.name} manager. Summarize in 2-3 sentences:\n{json.dumps(results, default=str)}"
        )).content.strip()

        return {"manager": self.name, "results": results, "summary": summary}


# =============================================================================
# CONCRETE MANAGERS
# =============================================================================

class DataManager(BaseManager):
    """Handles API/data retrieval tasks (weather, crypto, etc.)."""
    TOOL_MAP = {
        "weather": fetch_weather,
        "temperature": fetch_weather,
        "crypto": fetch_crypto,
        "btc": fetch_crypto,
        "eth": fetch_crypto,
    }


class MathManager(BaseManager):
    """Handles mathematical computations."""
    pass  # Can add math tools as needed


class ReasoningManager(BaseManager):
    """
    Handles explanatory/analytical tasks.

    Special behavior: Pulls context from the global memory hub
    so it can reference data/math outputs from other managers.
    """

    async def run(self, subtasks: list[str]) -> dict[str, Any]:
        """Override to pull cross-manager context."""
        results = {}

        for subtask in subtasks:
            # Search global memory for relevant context from other managers
            hits = self.hub.search(subtask, k=6)
            context_lines = []
            for hit in hits:
                manager = hit.metadata.get("manager", "?")
                snippet = hit.page_content[:160].replace("\n", " ")
                context_lines.append(f"[{manager}] {snippet}")

            context = "\n".join(context_lines) if context_lines else "No prior context available."

            prompt = f"""You are the reasoning manager.
Task: "{subtask}"
Context from other managers:
{context}

Provide a concise synthesis (under 80 words) integrating relevant facts."""

            response = (await self.llm.ainvoke(prompt)).content.strip()
            results[subtask] = response
            self.store_result(f"[reasoning] {response}", {"subtask": subtask})

        summary = (await self.llm.ainvoke(
            f"Summarize these reasoning results in 2-3 sentences:\n{json.dumps(results)}"
        )).content.strip()

        return {"manager": self.name, "results": results, "summary": summary}


# =============================================================================
# MANAGER REGISTRY
# =============================================================================

MANAGER_REGISTRY: dict[str, type[BaseManager]] = {
    "data": DataManager,
    "math": MathManager,
    "reasoning": ReasoningManager,
}


def spawn_manager(name: str, llm: ChatOpenAI, hub: GlobalMemoryHub) -> BaseManager:
    """Create a manager by name from the registry."""
    cls = MANAGER_REGISTRY.get(name, ReasoningManager)
    return cls(name=name, llm=llm, hub=hub)


# =============================================================================
# SUPERVISOR
# =============================================================================

class Supervisor:
    """
    Top-level coordinator that:
    1. Decomposes tasks into subtasks per manager domain
    2. Uses CoordinationGraph for execution ordering
    3. Runs managers layer-by-layer (parallel within layers)
    4. Merges final results
    """

    def __init__(self, hub: GlobalMemoryHub):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.hub = hub

    async def decompose_task(self, task: str) -> dict[str, list[str]]:
        """Use LLM to break task into manager-specific subtasks."""
        prompt = f"""Break this task into subtasks for these managers:
- "data": API/data retrieval (weather, crypto, etc.)
- "math": arithmetic or numeric evaluation
- "reasoning": explanations or insights

Task: "{task}"

Respond with ONLY valid JSON:
{{"data": ["subtask1", ...], "math": ["subtask1", ...], "reasoning": ["subtask1", ...]}}"""

        response = self.llm.invoke(prompt).content
        try:
            plan = extract_json(response)
        except Exception:
            plan = {"data": [], "math": [], "reasoning": [task]}

        # Normalize: ensure all keys exist, all values are string lists
        for key in ("data", "math", "reasoning"):
            plan.setdefault(key, [])
            plan[key] = [
                x.get("task") if isinstance(x, dict) else str(x)
                for x in plan[key]
            ]

        return plan

    async def run(self, task: str, verbose: bool = True) -> str:
        """Execute the full hierarchical pipeline."""
        if verbose:
            print(f"\nTask: {task}")
            print("=" * 60)

        # Step 1: Decompose
        plan = await self.decompose_task(task)
        active_managers = {name: subs for name, subs in plan.items() if subs}

        if verbose:
            print("\n[SUPERVISOR] Routing plan:")
            for name, subs in active_managers.items():
                print(f"  {name}: {subs}")

        # Step 2: Build coordination graph
        graph = CoordinationGraph(list(active_managers.keys()))
        layers = graph.get_execution_layers()

        if verbose:
            print(f"\n[COORDINATION] Execution layers: {layers}")

        # Step 3: Execute layer by layer
        all_outputs = []

        for layer in layers:
            managers = []
            coroutines = []
            for manager_name in layer:
                if manager_name in active_managers:
                    mgr = spawn_manager(manager_name, self.llm, self.hub)
                    managers.append(mgr)
                    coroutines.append(mgr.run(active_managers[manager_name]))

            if coroutines:
                layer_results = await asyncio.gather(*coroutines)
                all_outputs.extend(layer_results)

                if verbose:
                    for result in layer_results:
                        print(f"\n  [{result['manager'].upper()}] {result['summary']}")

        # Step 4: Merge results
        final_response = (await self.llm.ainvoke(
            f"""You are the supervisor. Merge these manager outputs into one clear answer.
Be concise, cite specific data (temperatures, prices) when available.
Results: {json.dumps(all_outputs, default=str)}"""
        )).content.strip()

        # Persist memory
        self.hub.save()

        if verbose:
            print(f"\n{'='*60}")
            print(f"FINAL ANSWER: {final_response}")

        return final_response


# =============================================================================
# MAIN
# =============================================================================

async def main():
    """Demonstrate the hierarchical agent system."""
    base_dir = Path(__file__).parent
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    hub = GlobalMemoryHub(save_dir=base_dir / "global_memory", embeddings=embeddings)
    hub.load()

    supervisor = Supervisor(hub)

    tasks = [
        "Fetch the current temperature in San Francisco and BTC price, then explain how weather and market sentiment affect productivity.",
        "Fetch the temperature in New York and ETH price, then reason about how mood and spending behavior are connected.",
    ]

    for task in tasks:
        await supervisor.run(task)
        print("\n" + "-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
