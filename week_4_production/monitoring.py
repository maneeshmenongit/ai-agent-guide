"""
Week 4: Production Monitoring Layer

This module adds production-grade monitoring on top of the hierarchical agent
system from hierarchical_agents.py. It demonstrates how to make multi-agent
systems observable, resilient, and self-healing.

Key Features:
1. SmartCache       - TTL-based caching with fingerprinting (avoid redundant API calls)
2. AgentMetrics     - Track LLM calls, tool calls, cache hits/misses, timing
3. Result Envelopes - Standardized output format: {status, attempt, data, error}
4. ValidationManager- Rule-based validation per manager type (no LLM cost)
5. ConflictDetector - Cross-manager contradiction detection (rule-based, no LLM)
6. Auto-Recovery    - RAG-based repair for failed/invalid results
7. Safe Mode        - Graceful degradation when too many failures occur

Architecture (extends hierarchical_agents.py):
┌─────────────────────────────────────────────────────────────────┐
│                   MONITORED SUPERVISOR                          │
│  - Same decompose → route → merge pipeline                     │
│  + AgentMetrics tracking throughout                             │
│  + ConflictDetector after all managers finish                   │
│  + Safe Mode fallback when validation_errors > threshold        │
│  + Performance report at the end                                │
└──────────────┬──────────────────┬──────────────────┬────────────┘
               │                  │                  │
    ┌──────────▼──────┐ ┌────────▼────────┐ ┌───────▼──────────┐
    │ MONITORED       │ │ MONITORED       │ │ MONITORED        │
    │ DATA MANAGER    │ │ MATH MANAGER    │ │ REASONING MANAGER│
    │ + SmartCache    │ │ + SmartCache    │ │ + SmartCache     │
    │ + Envelopes     │ │ + Envelopes     │ │ + Envelopes      │
    │ + Timeout       │ │ + Timeout       │ │ + Timeout        │
    │ + Validation    │ │ + Validation    │ │ + Validation     │
    │ + Auto-Recovery │ │ + Auto-Recovery │ │ + Auto-Recovery  │
    └─────────────────┘ └─────────────────┘ └──────────────────┘

Legacy approach: Monitoring was bolted directly into each manager class.
Modern approach: Monitoring is a composable layer that wraps the base managers.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from hierarchical_agents import (
    BaseManager,
    CoordinationGraph,
    DataManager,
    GlobalMemoryHub,
    ManagerVectorStore,
    MathManager,
    ReasoningManager,
    Supervisor,
    extract_json,
    fetch_crypto,
    fetch_weather,
    spawn_manager,
)


# =============================================================================
# SMART CACHE (TTL-based)
# =============================================================================

class SmartCache:
    """
    TTL-based cache that prevents redundant API calls.

    How it works:
    - Each result is stored with a fingerprint key: "manager:subtask_text"
    - Each entry has a TTL (time-to-live) in seconds
    - Expired entries return None (treated as cache miss)
    - Persists to disk as JSON for cross-run caching

    TTL strategy (set per tool type):
    - Weather data: 30 min (changes slowly)
    - Crypto prices: 5 min (volatile)
    - LLM reasoning: 24 hours (stable unless prompt changes)
    - Default: 1 hour
    """

    def __init__(self, cache_file: Path | None = None):
        self.cache_file = cache_file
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
    def fingerprint(manager: str, subtask: str) -> str:
        """Create a unique cache key from manager name and subtask text."""
        return f"{manager}:{subtask.lower().strip()}"

    def get(self, key: str) -> Any | None:
        """Get cached result if it exists and hasn't expired."""
        entry = self.cache.get(key)
        if not entry:
            return None
        if time.time() - entry["timestamp"] > entry["ttl"]:
            return None  # Expired
        return entry["result"]

    def set(self, key: str, result: Any, ttl: int = 3600) -> None:
        """Store a result with TTL (seconds)."""
        self.cache[key] = {
            "result": result,
            "timestamp": time.time(),
            "ttl": ttl,
        }
        self._save()


# =============================================================================
# AGENT METRICS
# =============================================================================

@dataclass
class AgentMetrics:
    """
    Tracks operational metrics across the entire pipeline.

    Collected during execution, then printed as a performance report.
    Useful for identifying bottlenecks and monitoring system health.
    """
    llm_calls: int = 0
    tool_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    validation_errors: int = 0
    manager_times: dict[str, float] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)

    def record_manager_time(self, manager: str, duration: float) -> None:
        """Accumulate time spent in a manager."""
        self.manager_times[manager] = self.manager_times.get(manager, 0) + duration

    @property
    def total_time(self) -> float:
        return time.time() - self.start_time

    def report(self) -> str:
        """Generate a human-readable performance report."""
        lines = [
            "\n===== PERFORMANCE REPORT =====",
            f"Total Time:        {self.total_time:.2f}s",
            f"LLM Calls:         {self.llm_calls}",
            f"Tool Calls:        {self.tool_calls}",
            f"Cache Hits:        {self.cache_hits}",
            f"Cache Misses:      {self.cache_misses}",
            f"Validation Errors: {self.validation_errors}",
        ]

        if self.manager_times:
            lines.append("\nManager Time Breakdown:")
            for mgr, t in self.manager_times.items():
                lines.append(f"  {mgr}: {t:.2f}s")

        # Simple grading
        if self.validation_errors == 0:
            grade = "A"
        elif self.validation_errors <= 2:
            grade = "B"
        else:
            grade = "C"

        lines.append(f"\nOverall Grade: {grade}")
        lines.append("=" * 30)
        return "\n".join(lines)


# =============================================================================
# RESULT ENVELOPE
# =============================================================================

def make_envelope(
    status: str,
    data: Any,
    attempt: int = 1,
    error: str | None = None,
    validation_issues: list[str] | None = None,
) -> dict[str, Any]:
    """
    Create a standardized result envelope.

    Every result flowing through the monitored pipeline uses this format.
    This makes it easy to check status, detect failures, and trace retries.

    Statuses:
    - "success"   : Tool/LLM returned valid result
    - "failed"    : All retries exhausted
    - "recovered" : Auto-recovery repaired a failed result
    """
    return {
        "status": status,
        "attempt": attempt,
        "data": data,
        "error": error,
        "validation_issues": validation_issues or [],
    }


# =============================================================================
# VALIDATION MANAGER (rule-based, no LLM cost)
# =============================================================================

class ValidationManager:
    """
    Central validator for all manager outputs.

    Uses lightweight rule-based checks — no LLM calls.
    Each manager type has domain-specific validation rules.

    Legacy approach: Validation was mixed into manager.run()
    Modern approach: Separate validation layer, easy to extend or swap
    """

    CRYPTO_SYMBOLS = {"BTC", "ETH", "SOL", "ADA", "DOGE", "XRP"}

    def validate(self, manager_name: str, subtask: str, result: Any) -> dict[str, Any]:
        """
        Validate a result based on the manager type.

        Returns:
            {"result": <the result>, "issues": [list of problem strings]}
        """
        manager_name = manager_name.lower()
        validators = {
            "data": self._validate_data,
            "math": self._validate_math,
            "reasoning": self._validate_reasoning,
        }
        validator = validators.get(manager_name, self._validate_default)
        return validator(subtask, result)

    def _validate_data(self, subtask: str, result: Any) -> dict[str, Any]:
        issues = []
        if not isinstance(result, dict):
            issues.append("Result is not a dict.")
            return {"result": result, "issues": issues}

        # Weather validation
        if "temperature_c" in result or "condition" in result:
            if "temperature_c" not in result:
                issues.append("Missing 'temperature_c' in weather result.")
            elif not isinstance(result["temperature_c"], (int, float)):
                issues.append("temperature_c is not numeric.")
            if "condition" not in result:
                issues.append("Missing 'condition' in weather result.")

        # Crypto validation
        if "symbol" in result or "price_usd" in result:
            symbol = result.get("symbol")
            if not isinstance(symbol, str):
                issues.append("symbol is not a string.")
            elif symbol.upper() not in self.CRYPTO_SYMBOLS:
                issues.append(f"Unknown crypto symbol: {symbol}")

            price = result.get("price_usd")
            if price is None:
                issues.append("price_usd is None.")
            elif not isinstance(price, (int, float)):
                issues.append("price_usd is not numeric.")

        return {"result": result, "issues": issues}

    def _validate_math(self, subtask: str, result: Any) -> dict[str, Any]:
        issues = []
        if not isinstance(result, (int, float, str)):
            issues.append("Math result is not numeric or text.")
        return {"result": result, "issues": issues}

    def _validate_reasoning(self, subtask: str, result: Any) -> dict[str, Any]:
        issues = []
        if not isinstance(result, str):
            issues.append("Reasoning result is not text.")
        return {"result": result, "issues": issues}

    def _validate_default(self, subtask: str, result: Any) -> dict[str, Any]:
        return {"result": result, "issues": []}


# =============================================================================
# CONFLICT DETECTOR (rule-based, no LLM)
# =============================================================================

class ConflictDetector:
    """
    Scans cross-manager outputs for contradictions.

    Pure rule-based — does NOT call any LLM. Checks for:
    - Multiple different temperatures for same query
    - Multiple different crypto prices for same symbol
    - Math results that depend on missing data
    """

    def run(self, all_outputs: list[dict[str, Any]]) -> list[str]:
        """
        Check all manager outputs for conflicts.

        Args:
            all_outputs: List of manager result dicts from the pipeline.

        Returns:
            List of conflict description strings (empty = no conflicts).
        """
        weather_temps = []
        crypto_prices = []
        has_math = False
        has_weather = False
        has_crypto = False

        for output in all_outputs:
            results = output.get("results", {})
            manager = output.get("manager", "")

            for subtask, result in results.items():
                # Unwrap envelope if present
                data = result.get("data", result) if isinstance(result, dict) else result

                if isinstance(data, dict):
                    # Collect weather temperatures
                    if "temperature_c" in data:
                        has_weather = True
                        temp = data["temperature_c"]
                        if isinstance(temp, (int, float)):
                            weather_temps.append(temp)

                    # Collect crypto prices
                    if "price_usd" in data:
                        has_crypto = True
                        price = data["price_usd"]
                        if isinstance(price, (int, float)):
                            crypto_prices.append(price)

                if manager == "math":
                    has_math = True

        issues = []

        # Weather conflict: multiple different temperatures
        unique_temps = sorted(set(weather_temps))
        if len(unique_temps) > 1:
            issues.append(f"Multiple temperatures detected: {unique_temps}")

        # Crypto conflict: multiple different prices
        unique_prices = sorted(set(crypto_prices))
        if len(unique_prices) > 1:
            issues.append(f"Multiple crypto prices detected: {unique_prices}")

        # Math dependency check: math without upstream data
        if has_math and not has_weather:
            issues.append("Math result produced without weather data.")
        if has_math and not has_crypto:
            issues.append("Math result produced without crypto data.")

        return issues


# =============================================================================
# MONITORED MANAGER (extends BaseManager with monitoring features)
# =============================================================================

class MonitoredManager(BaseManager):
    """
    Wraps BaseManager with production monitoring capabilities:
    - SmartCache for deduplication
    - Result envelopes for standardized output
    - Timeout wrapper for tool calls
    - Validation after each result
    - Auto-recovery for failed results (RAG-based)
    - Metrics tracking

    This is the core pattern: take existing functionality and layer
    monitoring on top, without modifying the original class.
    """

    TOOL_TIMEOUT = 6  # seconds

    def __init__(
        self,
        name: str,
        llm: ChatOpenAI,
        hub: GlobalMemoryHub,
        cache: SmartCache,
        validator: ValidationManager,
        metrics: AgentMetrics,
    ):
        super().__init__(name=name, llm=llm, hub=hub)
        self.cache = cache
        self.validator = validator
        self.metrics = metrics

    # ---- TTL strategy per tool ----
    @staticmethod
    def _get_ttl(tool_fn) -> int:
        """Choose TTL based on how fast the data changes."""
        if tool_fn is None:
            return 86400  # LLM reasoning: 24 hours
        ttl_map = {
            "fetch_weather": 1800,   # 30 min
            "fetch_crypto": 300,     # 5 min
        }
        return ttl_map.get(tool_fn.__name__, 3600)

    # ---- Tool execution with timeout ----
    async def _execute_with_timeout(self, tool_fn, args: tuple, schema: dict | None) -> dict:
        """
        Execute a tool with timeout and retry, returning a result envelope.

        Timeout protects against hung API calls. If the tool doesn't respond
        within TOOL_TIMEOUT seconds, it's treated as a failure.
        """
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(tool_fn, *args),
                    timeout=self.TOOL_TIMEOUT,
                )
                if schema and not self.validate(result, schema):
                    raise ValueError("Schema validation failed")
                return make_envelope("success", result, attempt=attempt)
            except Exception as e:
                last_error = e
                await asyncio.sleep(0.5 * attempt)

        return make_envelope(
            "failed", None,
            attempt=self.max_retries,
            error=str(last_error),
            validation_issues=["All retries exhausted"],
        )

    # ---- Auto-recovery (RAG-based) ----
    async def auto_recover(self, subtask: str, envelope: dict) -> dict:
        """
        Attempt to repair a failed result using RAG context.

        Steps:
        1. Search local + global memory for relevant past results
        2. Ask LLM to produce a corrected answer grounded in that context
        3. Return a "recovered" envelope

        This is called only when validation finds issues — not on every result.
        """
        self.metrics.validation_errors += 1

        # Pull context from memory
        local_hits = self.vs.search(subtask, k=4)
        global_hits = self.hub.search(subtask, k=4)

        context_lines = []
        for hit in local_hits + global_hits:
            mgr = hit.metadata.get("manager", "?")
            snippet = hit.page_content[:160].replace("\n", " ")
            context_lines.append(f"[{mgr}] {snippet}")

        context = "\n".join(context_lines) if context_lines else "(no context available)"

        prompt = f"""You are the {self.name} manager performing AUTO-RECOVERY.

Subtask: {subtask}
Original output failed validation:
{json.dumps(envelope)}

Relevant historical context:
{context}

Rules:
- Produce a corrected or approximate result
- Do NOT invent specific numbers beyond what context supports
- If data is missing, say "data unavailable"

Return only a repaired answer."""

        repaired = (await self.llm.ainvoke(prompt)).content.strip()
        self.metrics.llm_calls += 1

        return make_envelope("recovered", repaired, attempt=envelope["attempt"] + 1, error="auto-recovered")

    # ---- Main run loop (overrides BaseManager.run) ----
    async def run(self, subtasks: list[str]) -> dict[str, Any]:
        """
        Execute subtasks with full monitoring pipeline:

        For each subtask:
        1. Check cache → hit? return cached result
        2. Execute tool/LLM → wrap in envelope
        3. Validate result
        4. If validation fails → auto-recover
        5. Store in cache + memory
        6. Track metrics throughout
        """
        start = time.time()
        results = {}

        for subtask in subtasks:
            cache_key = self.cache.fingerprint(self.name, subtask)

            # --- Step 1: Cache check ---
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.metrics.cache_hits += 1
                results[subtask] = cached
                continue
            self.metrics.cache_misses += 1

            # --- Step 2: Execute ---
            tool_fn = self.select_tool(subtask)

            if tool_fn is None:
                # LLM reasoning
                self.metrics.llm_calls += 1
                response = (await self.llm.ainvoke(f"Answer concisely:\n{subtask}")).content.strip()
                envelope = make_envelope("success", response)
            else:
                # Tool execution with timeout + retry
                self.metrics.tool_calls += 1
                args, schema = self._parse_tool_args(subtask, tool_fn)
                if args:
                    envelope = await self._execute_with_timeout(tool_fn, args, schema)
                else:
                    # Couldn't parse args, fall back to LLM
                    self.metrics.llm_calls += 1
                    response = (await self.llm.ainvoke(f"Answer concisely:\n{subtask}")).content.strip()
                    envelope = make_envelope("success", response)
                    tool_fn = None  # For TTL calculation

            # --- Step 3: Validate ---
            validated = self.validator.validate(self.name, subtask, envelope.get("data"))
            issues = validated["issues"]
            if issues:
                envelope["validation_issues"] = issues

            # --- Step 4: Auto-recover if needed ---
            if issues or envelope["status"] == "failed":
                envelope = await self.auto_recover(subtask, envelope)

            results[subtask] = envelope

            # --- Step 5: Cache + store ---
            ttl = self._get_ttl(tool_fn)
            self.cache.set(cache_key, envelope, ttl=ttl)
            self.store_result(
                f"[{self.name}] {json.dumps(envelope)}",
                {"subtask": subtask, "status": envelope["status"]},
            )

        # --- Timing ---
        self.metrics.record_manager_time(self.name, time.time() - start)

        # --- Manager summary ---
        self.metrics.llm_calls += 1
        summary = (await self.llm.ainvoke(
            f"You are the {self.name} manager. Summarize in 2-3 sentences:\n"
            f"{json.dumps(results, default=str)}"
        )).content.strip()

        return {"manager": self.name, "results": results, "summary": summary}


# =============================================================================
# MONITORED CONCRETE MANAGERS
# =============================================================================

class MonitoredDataManager(MonitoredManager):
    """Data manager with full monitoring."""
    TOOL_MAP = {
        "weather": fetch_weather,
        "temperature": fetch_weather,
        "forecast": fetch_weather,
        "crypto": fetch_crypto,
        "btc": fetch_crypto,
        "eth": fetch_crypto,
    }


class MonitoredMathManager(MonitoredManager):
    """Math manager with full monitoring."""
    pass


class MonitoredReasoningManager(MonitoredManager):
    """
    Reasoning manager with monitoring + cross-manager context.

    Overrides run() to pull context from global memory before reasoning,
    same as ReasoningManager but with the monitoring pipeline added.
    """

    async def run(self, subtasks: list[str]) -> dict[str, Any]:
        start = time.time()
        results = {}

        for subtask in subtasks:
            cache_key = self.cache.fingerprint(self.name, subtask)

            cached = self.cache.get(cache_key)
            if cached is not None:
                self.metrics.cache_hits += 1
                results[subtask] = cached
                continue
            self.metrics.cache_misses += 1

            # Pull cross-manager context from global hub
            hits = self.hub.search(subtask, k=6)
            context_lines = []
            for hit in hits:
                mgr = hit.metadata.get("manager", "?")
                snippet = hit.page_content[:160].replace("\n", " ")
                context_lines.append(f"[{mgr}] {snippet}")

            context = "\n".join(context_lines) if context_lines else "No prior context."

            prompt = f"""You are the reasoning manager.
Task: "{subtask}"
Context from other managers:
{context}

Provide a concise synthesis (under 80 words) integrating relevant facts."""

            self.metrics.llm_calls += 1
            response = (await self.llm.ainvoke(prompt)).content.strip()
            envelope = make_envelope("success", response)

            # Validate
            validated = self.validator.validate(self.name, subtask, response)
            if validated["issues"]:
                envelope["validation_issues"] = validated["issues"]
                envelope = await self.auto_recover(subtask, envelope)

            results[subtask] = envelope
            self.cache.set(cache_key, envelope, ttl=86400)
            self.store_result(
                f"[reasoning] {response}",
                {"subtask": subtask, "status": envelope["status"]},
            )

        self.metrics.record_manager_time(self.name, time.time() - start)

        self.metrics.llm_calls += 1
        summary = (await self.llm.ainvoke(
            f"Summarize these reasoning results in 2-3 sentences:\n{json.dumps(results, default=str)}"
        )).content.strip()

        return {"manager": self.name, "results": results, "summary": summary}


# =============================================================================
# MONITORED MANAGER REGISTRY
# =============================================================================

MONITORED_REGISTRY: dict[str, type[MonitoredManager]] = {
    "data": MonitoredDataManager,
    "math": MonitoredMathManager,
    "reasoning": MonitoredReasoningManager,
}


def spawn_monitored_manager(
    name: str,
    llm: ChatOpenAI,
    hub: GlobalMemoryHub,
    cache: SmartCache,
    validator: ValidationManager,
    metrics: AgentMetrics,
) -> MonitoredManager:
    """Create a monitored manager from the registry."""
    cls = MONITORED_REGISTRY.get(name, MonitoredReasoningManager)
    return cls(
        name=name, llm=llm, hub=hub,
        cache=cache, validator=validator, metrics=metrics,
    )


# =============================================================================
# SAFE MODE RESPONSE
# =============================================================================

async def safe_mode_response(
    task: str,
    results: list[dict],
    hub: GlobalMemoryHub,
    llm: ChatOpenAI,
) -> str:
    """
    Produce a minimal, strictly factual response when the pipeline is failing.

    Triggered when:
    - validation_errors > 3
    - Required subtasks are missing
    - Auto-recovery couldn't fix major failures

    Uses only cached data and global memory — strict anti-hallucination prompt.
    """
    # Search memory for any stable signals
    hits = hub.search(task, k=6)
    context_lines = []
    for hit in hits:
        mgr = hit.metadata.get("manager", "?")
        snippet = hit.page_content[:160].replace("\n", " ")
        context_lines.append(f"[{mgr}] {snippet}")

    context = "\n".join(context_lines) if context_lines else "(No stable memory available)"

    prompt = f"""You are running in SAFE MODE.

The normal execution pipeline encountered errors.
Produce a minimal, strictly factual response.

Rules:
- Use ONLY concrete facts from the memory context below
- Do NOT generate new numbers
- Do NOT hallucinate missing data
- If information is missing, say: "Information unavailable."

Task: "{task}"

Stable Memory Context:
{context}

Produce a safe, brief answer (under 120 words)."""

    return (await llm.ainvoke(prompt)).content.strip()


# =============================================================================
# MONITORED SUPERVISOR
# =============================================================================

class MonitoredSupervisor(Supervisor):
    """
    Extends Supervisor with full monitoring pipeline:
    - AgentMetrics tracking
    - SmartCache for all managers
    - ValidationManager for all results
    - ConflictDetector after all managers finish
    - Safe Mode fallback
    - Performance report
    """

    def __init__(self, hub: GlobalMemoryHub, cache: SmartCache | None = None):
        super().__init__(hub)
        self.cache = cache or SmartCache()
        self.validator = ValidationManager()
        self.conflict_detector = ConflictDetector()
        self.metrics = AgentMetrics()

    async def run(self, task: str, verbose: bool = True) -> str:
        """Execute the full monitored hierarchical pipeline."""
        self.metrics = AgentMetrics()  # Fresh metrics per run

        if verbose:
            print(f"\nTask: {task}")
            print("=" * 60)

        # Step 1: Decompose (same as base Supervisor)
        plan = await self.decompose_task(task)
        self.metrics.llm_calls += 1
        active_managers = {name: subs for name, subs in plan.items() if subs}

        if verbose:
            print("\n[SUPERVISOR] Routing plan:")
            for name, subs in active_managers.items():
                print(f"  {name}: {subs}")

        # Step 2: Coordination graph
        graph = CoordinationGraph(list(active_managers.keys()))
        layers = graph.get_execution_layers()

        if verbose:
            print(f"\n[COORDINATION] Execution layers: {layers}")

        # Step 3: Execute with monitored managers
        all_outputs = []

        for layer in layers:
            coroutines = []
            for manager_name in layer:
                if manager_name in active_managers:
                    mgr = spawn_monitored_manager(
                        manager_name, self.llm, self.hub,
                        self.cache, self.validator, self.metrics,
                    )
                    coroutines.append(mgr.run(active_managers[manager_name]))

            if coroutines:
                layer_results = await asyncio.gather(*coroutines)
                all_outputs.extend(layer_results)

                if verbose:
                    for result in layer_results:
                        print(f"\n  [{result['manager'].upper()}] {result['summary']}")

        # Step 4: Conflict detection
        conflicts = self.conflict_detector.run(all_outputs)

        if verbose:
            if conflicts:
                print("\n[CONFLICTS DETECTED]")
                for c in conflicts:
                    print(f"  - {c}")
            else:
                print("\n[NO CONFLICTS DETECTED]")

        # Step 5: Check if Safe Mode is needed
        safe_mode = False
        if self.metrics.validation_errors > 3:
            safe_mode = True
        # Check for outright failures
        for output in all_outputs:
            for subtask, result in output.get("results", {}).items():
                if isinstance(result, dict) and result.get("status") == "failed":
                    safe_mode = True

        # Step 6: Final synthesis
        if safe_mode:
            if verbose:
                print("\n[ENTERING SAFE MODE]")
            final = await safe_mode_response(task, all_outputs, self.hub, self.llm)
            self.metrics.llm_calls += 1
        else:
            self.metrics.llm_calls += 1
            final = (await self.llm.ainvoke(
                f"""You are the supervisor. Merge these manager outputs into one clear answer.

Detected conflicts (may be empty): {json.dumps(conflicts)}

Manager outputs: {json.dumps(all_outputs, default=str)}

Rules:
1. If upstream data failed, acknowledge it — don't pretend it exists
2. If conflicts exist, explicitly mention them — don't pick a random value
3. Never hallucinate numbers not in the results
4. Be concise and cite specific data when available"""
            )).content.strip()

        # Persist memory
        self.hub.save()

        if verbose:
            print(f"\n{'='*60}")
            print(f"FINAL ANSWER: {final}")
            print(self.metrics.report())

        return final


# =============================================================================
# MAIN
# =============================================================================

async def main():
    """Demonstrate the monitored hierarchical agent system."""
    base_dir = Path(__file__).parent
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Initialize shared infrastructure
    hub = GlobalMemoryHub(save_dir=base_dir / "global_memory", embeddings=embeddings)
    hub.load()
    cache = SmartCache(cache_file=base_dir / "smart_cache.json")

    supervisor = MonitoredSupervisor(hub, cache=cache)

    tasks = [
        "Fetch the current temperature in London and BTC price, then explain how weather and crypto affect market sentiment.",
    ]

    for task in tasks:
        await supervisor.run(task)
        print("\n" + "-" * 60)

    # Run the same task again to demonstrate cache hits
    print("\n\n=== SECOND RUN (should see cache hits) ===\n")
    supervisor2 = MonitoredSupervisor(hub, cache=cache)
    await supervisor2.run(tasks[0])


if __name__ == "__main__":
    asyncio.run(main())
