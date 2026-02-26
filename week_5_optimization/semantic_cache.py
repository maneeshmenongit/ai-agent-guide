"""
Week 5: Semantic Cache & Subtask Traceability

This module demonstrates two optimization techniques for multi-agent systems:

1. SemanticCache  - Embedding-based cache that matches semantically similar queries
                    to existing cache entries, avoiding redundant API/LLM calls.
                    e.g., "Fetch BTC price" and "Get the current Bitcoin price"
                    hit the SAME cache entry.

2. SubtaskTracer  - Maps LLM-generated subtasks back to the original user text,
                    providing traceability for debugging and explainability.

These build on top of the Week 4 monitoring system (monitoring.py).

How Semantic Cache differs from SmartCache (Week 4):
┌──────────────────────────────────────────────────────────────┐
│ Week 4 SmartCache (exact string matching):                   │
│   "Fetch BTC price"  → cache key: "data:fetch btc price"    │
│   "Get BTC price"    → cache key: "data:get btc price"      │
│   Result: CACHE MISS (different strings → different keys)    │
│                                                              │
│ Week 5 SemanticCache (embedding cosine similarity):          │
│   "Fetch BTC price"  → embed → compare → new entry          │
│   "Get BTC price"    → embed → cosine=0.96 → CACHE HIT!     │
│   Result: REUSE existing entry (semantically equivalent)     │
└──────────────────────────────────────────────────────────────┘
"""

import difflib
import json
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from langchain_openai import OpenAIEmbeddings


# =============================================================================
# SEMANTIC CACHE
# =============================================================================

class SemanticCache:
    """
    Embedding-based cache with TTL expiration and semantic deduplication.

    Instead of matching cache keys by exact string, this cache:
    1. Embeds the subtask text into a vector (1536-d for text-embedding-3-small)
    2. Compares against all existing entries for the same manager using cosine similarity
    3. If cosine >= threshold (default 0.92), reuses the existing entry
    4. Otherwise, creates a new entry with a hash-based key

    This means semantically similar queries share a single cache entry:
    - "Fetch BTC price" → new entry
    - "Get the current BTC price" → cosine=0.96 → reuse!
    - "What is Bitcoin trading at?" → cosine=0.93 → reuse!
    - "What's the weather in London?" → cosine=0.42 → new entry (different topic)

    The similarity threshold is tunable:
    - 0.95+  : Very strict — only near-identical queries match
    - 0.90   : Good default — catches paraphrases
    - 0.85   : Loose — may cause false positives across different queries
    """

    def __init__(
        self,
        embeddings: OpenAIEmbeddings,
        cache_file: Path | None = None,
        similarity_threshold: float = 0.92,
    ):
        self.embeddings = embeddings
        self.cache_file = cache_file
        self.similarity_threshold = similarity_threshold
        self.cache: dict[str, dict] = {}
        if cache_file:
            self._load()

    def _load(self) -> None:
        """Load cache from disk."""
        if self.cache_file and self.cache_file.exists():
            try:
                self.cache = json.loads(self.cache_file.read_text())
            except (json.JSONDecodeError, OSError):
                self.cache = {}

    def _save(self) -> None:
        """Persist cache to disk."""
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(json.dumps(self.cache, indent=2))

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        """
        Compute cosine similarity between two vectors.

        Returns value between -1 and 1:
        - 1.0  = identical direction (same meaning)
        - 0.0  = orthogonal (unrelated)
        - -1.0 = opposite direction (rare for text embeddings)
        """
        a_arr = np.array(a)
        b_arr = np.array(b)
        denominator = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
        if denominator == 0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / denominator)

    def fingerprint(self, manager: str, subtask: str) -> tuple[str, list[float]]:
        """
        Generate a semantic fingerprint for a subtask.

        Steps:
        1. Embed the subtask text
        2. Search existing cache entries for this manager
        3. If cosine similarity >= threshold → reuse existing key
        4. Otherwise → create new hash-based key

        Returns:
            (cache_key, embedding_vector)
        """
        vec = self.embeddings.embed_query(subtask)

        # Search existing entries for semantic match
        for key, entry in self.cache.items():
            if not key.startswith(f"{manager}:"):
                continue
            old_vec = entry.get("embedding")
            if old_vec is None:
                continue

            score = self.cosine_similarity(vec, old_vec)
            if score >= self.similarity_threshold:
                print(
                    f"  [SEMANTIC MATCH] '{subtask}' -> reuse key {key[:40]}... "
                    f"(cosine={score:.3f})"
                )
                return key, vec

        # No match found → create a new key from embedding hash
        # Round to 3 decimals for stable hashing
        rounded = [round(v, 3) for v in vec]
        vec_hash = sha256(json.dumps(rounded).encode()).hexdigest()[:16]
        new_key = f"{manager}:{vec_hash}"

        return new_key, vec

    def get(self, key: str) -> Any | None:
        """Get cached result if it exists and hasn't expired."""
        entry = self.cache.get(key)
        if not entry:
            return None
        if time.time() - entry["timestamp"] > entry["ttl"]:
            return None  # Expired
        return entry["result"]

    def set(
        self,
        key: str,
        result: Any,
        ttl: int = 3600,
        embedding: list[float] | None = None,
    ) -> None:
        """Store a result with TTL and embedding vector for future similarity matching."""
        self.cache[key] = {
            "result": result,
            "timestamp": time.time(),
            "ttl": ttl,
            "embedding": embedding,
        }
        self._save()


# =============================================================================
# SUBTASK TRACER
# =============================================================================

class SubtaskTracer:
    """
    Maps LLM-generated subtasks back to the original user text.

    When the supervisor decomposes "Get London weather and BTC price" into
    subtasks like "Fetch current temperature in London", this tracer finds
    which part of the user's original text it came from.

    Uses difflib.SequenceMatcher with a sliding window approach:
    - Try every possible span of the user's text
    - Score each span against the LLM subtask
    - Return the best-matching span

    This is useful for:
    - Debugging: "Why did the LLM create this subtask?"
    - Explainability: "This subtask came from '...weather in London...'"
    - Auditing: Verify the LLM didn't hallucinate subtasks
    """

    @staticmethod
    def trace(user_task: str, llm_subtask: str) -> dict[str, Any]:
        """
        Find the span of user text that best matches an LLM-generated subtask.

        Args:
            user_task: The original user input
            llm_subtask: The subtask generated by the LLM supervisor

        Returns:
            {
                "original_span": best matching text from user input,
                "similarity": how closely it matched (0.0-1.0),
                "llm_subtask": the LLM-generated subtask for reference,
            }
        """
        user_words = user_task.split()
        best_span = llm_subtask  # Fallback: return the LLM subtask itself
        best_ratio = 0.0

        # Sliding window: try every possible span of user text
        for i in range(len(user_words)):
            for j in range(i + 1, len(user_words) + 1):
                span = " ".join(user_words[i:j])
                ratio = difflib.SequenceMatcher(
                    None, span.lower(), llm_subtask.lower()
                ).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_span = span

        return {
            "original_span": best_span,
            "similarity": round(best_ratio, 3),
            "llm_subtask": llm_subtask,
        }

    @staticmethod
    def trace_all(
        user_task: str, subtasks: list[str]
    ) -> list[dict[str, Any]]:
        """Trace all subtasks back to user text."""
        return [SubtaskTracer.trace(user_task, st) for st in subtasks]


# =============================================================================
# DEMO: Show both features working together
# =============================================================================

def demo_semantic_cache():
    """Demonstrate semantic cache deduplication."""
    print("=" * 60)
    print("DEMO: Semantic Cache")
    print("=" * 60)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Using 0.85 threshold for demo (catches paraphrases like "Fetch BTC" / "Get Bitcoin")
    # In production, 0.92 is safer to avoid false positives
    cache = SemanticCache(embeddings=embeddings, similarity_threshold=0.85)

    # First query: creates new cache entry
    query1 = "Fetch the current BTC price"
    key1, vec1 = cache.fingerprint("data", query1)
    print(f"\nQuery 1: '{query1}'")
    print(f"  Key: {key1[:50]}...")

    # Store a result
    cache.set(key1, {"symbol": "BTC", "price_usd": 64500}, ttl=300, embedding=vec1)
    print(f"  Stored result: BTC = $64,500")

    # Second query: semantically similar → should reuse
    query2 = "Get the current Bitcoin price"
    key2, vec2 = cache.fingerprint("data", query2)
    print(f"\nQuery 2: '{query2}'")
    print(f"  Key: {key2[:50]}...")

    cached = cache.get(key2)
    if cached:
        print(f"  CACHE HIT! Result: {cached}")
    else:
        print(f"  Cache miss (threshold too strict or different meaning)")

    # Third query: different topic → new entry
    query3 = "What is the weather in London?"
    key3, vec3 = cache.fingerprint("data", query3)
    print(f"\nQuery 3: '{query3}'")
    print(f"  Key: {key3[:50]}...")

    cached3 = cache.get(key3)
    if cached3:
        print(f"  CACHE HIT! Result: {cached3}")
    else:
        print(f"  Cache miss (different topic, as expected)")


def demo_subtask_tracer():
    """Demonstrate subtask traceability."""
    print("\n" + "=" * 60)
    print("DEMO: Subtask Traceability")
    print("=" * 60)

    user_input = "Get the temperature in London and fetch the current BTC price then explain market trends"

    llm_subtasks = [
        "Fetch current temperature in London from weather API",
        "Fetch current BTC price from cryptocurrency API",
        "Explain how weather and crypto affect market trends",
    ]

    print(f"\nUser input: \"{user_input}\"")
    print(f"\nLLM decomposed into {len(llm_subtasks)} subtasks:")

    traces = SubtaskTracer.trace_all(user_input, llm_subtasks)
    for i, trace in enumerate(traces, 1):
        print(f"\n  Subtask {i}: \"{trace['llm_subtask']}\"")
        print(f"  Traced to: \"{trace['original_span']}\"")
        print(f"  Similarity: {trace['similarity']}")


if __name__ == "__main__":
    demo_semantic_cache()
    demo_subtask_tracer()
