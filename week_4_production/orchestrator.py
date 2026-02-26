"""
Week 4: Multi-Task Orchestrator with DAG and Knowledge Graph

This module demonstrates production-grade task orchestration:
1. DAG (Directed Acyclic Graph) - Tasks declare dependencies, independent tasks run in parallel
2. Knowledge Graph - Shared fact store across all agents and tasks
3. Route Classification - LLM classifies tasks as math/reasoning/mixed
4. Planner → Worker → Reviewer pipeline per task

Architecture:
┌──────────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR                            │
│                                                              │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │              KNOWLEDGE GRAPH (shared)                   │ │
│  │   All agents read/write facts and relations             │ │
│  └─────────────────────────────────────────────────────────┘ │
│                                                              │
│  Task DAG:                                                   │
│  T1 (multiply 4*5) ──┐                                      │
│                       ├──▶ T3 (sqrt of T1+T2) ──▶ T4 (explain)│
│  T2 (add 6+7)  ──────┘                                      │
│  (parallel)           (waits for T1,T2)    (waits for T3)    │
│                                                              │
│  Route Classification:                                       │
│  math → Planner → Worker(tools) → Reviewer                  │
│  reasoning → Reasoner(LLM only)                              │
│  mixed → Planner → Worker(tools+LLM) → Reviewer             │
└──────────────────────────────────────────────────────────────┘
"""

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_openai import ChatOpenAI


# =============================================================================
# TOOLS
# =============================================================================

TOOLS: dict[str, callable] = {
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b if b != 0 else "Error: Division by zero",
    "square_root": lambda x: math.sqrt(x) if x >= 0 else "Error: Negative input",
    "add": lambda *args: sum(args),
    "subtract": lambda a, b: a - b,
    "power": lambda base, exp: base ** exp,
}


# =============================================================================
# KNOWLEDGE GRAPH
# =============================================================================

@dataclass
class KnowledgeGraph:
    """
    Shared knowledge store across all agents and tasks.

    Facts: Individual observations from agents (e.g., "Worker computed 4*5=20")
    Relations: Dependencies between tasks (e.g., T3 depends on T1)
    """
    facts: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)

    def add_fact(self, agent: str, task_id: str, entry: str) -> None:
        """Record a fact from an agent."""
        self.facts.append({"agent": agent, "task_id": task_id, "entry": entry})

    def add_relation(self, from_task: str, to_task: str) -> None:
        """Record a dependency relation."""
        self.relations.append({"from": from_task, "to": to_task})

    def get_task_facts(self, task_id: str) -> list[dict]:
        """Get all facts related to a specific task."""
        return [f for f in self.facts if f["task_id"] == task_id]

    def get_recent_context(self, limit: int = 5) -> str:
        """Get recent facts as formatted string for LLM context."""
        recent = self.facts[-limit:]
        return "\n".join(f"[{f['agent']}] {f['entry']}" for f in recent)

    def summary(self) -> str:
        """Print full knowledge graph."""
        lines = ["FACTS:"]
        for f in self.facts:
            lines.append(f"  [{f['agent']}] {f['task_id']}: {f['entry'][:100]}")
        lines.append("\nRELATIONS:")
        for r in self.relations:
            lines.append(f"  {r['to']} depends on {r['from']}")
        return "\n".join(lines)


# =============================================================================
# HELPERS
# =============================================================================

def extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling code fences."""
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in response")
    return json.loads(match.group(0))


# =============================================================================
# ROUTE CLASSIFIER
# =============================================================================

class RouteClassifier:
    """Classifies tasks to determine execution pipeline."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    async def classify(self, task: str) -> str:
        """
        Classify a task as 'math', 'reasoning', or 'mixed'.

        - math: Primarily numerical calculation
        - reasoning: Conceptual explanation or analysis
        - mixed: Both calculation and explanation needed
        """
        prompt = f"""Classify this task into one category:
- "math": requires numerical calculation
- "reasoning": requires conceptual explanation or analysis
- "mixed": requires both calculation and explanation

Task: "{task}"

Respond with one word: math, reasoning, or mixed"""

        response = (await self.llm.ainvoke(prompt)).content.strip().lower()
        return response if response in ["math", "reasoning", "mixed"] else "reasoning"


# =============================================================================
# AGENTS
# =============================================================================

class PlannerAgent:
    """Plans task execution with structured JSON output."""

    def __init__(self, llm: ChatOpenAI, knowledge: KnowledgeGraph):
        self.llm = llm
        self.knowledge = knowledge

    async def plan(self, task: str, task_id: str) -> dict:
        context = self.knowledge.get_recent_context()
        prompt = f"""You are a planning agent.

Recent knowledge:
{context}

Available tools: {list(TOOLS.keys())}

Task: "{task}"

Break into logical steps. For each step specify:
- step (integer)
- description (string)
- tool (tool name or "null" for LLM reasoning)
- input (list of numbers for tool, or null)

Respond with ONLY valid JSON:
{{
  "steps": [
    {{"step": 1, "description": "...", "tool": "tool_name or null", "input": [args] or null}}
  ]
}}"""

        response = (await self.llm.ainvoke(prompt)).content
        plan = extract_json(response)
        self.knowledge.add_fact("Planner", task_id, f"Planned: {len(plan.get('steps', []))} steps")
        return plan


class WorkerAgent:
    """Executes plan steps using tools or LLM reasoning."""

    def __init__(self, llm: ChatOpenAI, knowledge: KnowledgeGraph):
        self.llm = llm
        self.knowledge = knowledge

    async def execute(self, plan: dict, task_id: str) -> list[dict]:
        results = []
        step_outputs = {}

        for step in plan.get("steps", []):
            step_num = step.get("step", "?")
            description = step.get("description", "")
            tool_name = str(step.get("tool", "null")).lower()
            input_val = step.get("input")

            result = {"step": step_num, "description": description, "status": "pending", "output": None}

            if tool_name in TOOLS and tool_name != "null":
                try:
                    if isinstance(input_val, list):
                        args = [float(x) for x in input_val]
                    elif input_val is not None and str(input_val).lower() not in ("null", "none"):
                        args = [float(input_val)]
                    else:
                        raise ValueError("No input for tool")

                    output = TOOLS[tool_name](*args)
                    result["status"] = "success"
                    result["output"] = output
                    step_outputs[step_num] = output
                except Exception as e:
                    result["status"] = "error"
                    result["output"] = str(e)
            else:
                context = f"\nPrevious results: {step_outputs}" if step_outputs else ""
                llm_response = (await self.llm.ainvoke(f"{description}{context}\nProvide a concise response.")).content
                result["status"] = "success"
                result["output"] = llm_response
                step_outputs[step_num] = llm_response

            results.append(result)

        self.knowledge.add_fact("Worker", task_id, f"Executed: {[r['output'] for r in results[:2]]}")
        return results


class ReviewerAgent:
    """Validates execution results."""

    def __init__(self, llm: ChatOpenAI, knowledge: KnowledgeGraph):
        self.llm = llm
        self.knowledge = knowledge

    async def review(self, task: str, results: list[dict], task_id: str) -> dict:
        prompt = f"""Review these execution results.

Task: "{task}"
Results: {json.dumps(results, indent=2)}

Respond with JSON:
{{
  "verdict": "PASSED" or "NEEDS_REVISION",
  "summary": "Brief summary"
}}"""

        response = (await self.llm.ainvoke(prompt)).content
        review = extract_json(response)
        self.knowledge.add_fact("Reviewer", task_id, review.get("summary", "Reviewed"))
        return review


class ReasonerAgent:
    """Handles reasoning-only tasks (no tools needed)."""

    def __init__(self, llm: ChatOpenAI, knowledge: KnowledgeGraph):
        self.llm = llm
        self.knowledge = knowledge

    async def reason(self, task: str, task_id: str) -> str:
        context = self.knowledge.get_recent_context()
        prompt = f"""Use the following context to answer:
{context}

Task: {task}

Provide a clear, concise answer."""

        response = (await self.llm.ainvoke(prompt)).content
        self.knowledge.add_fact("Reasoner", task_id, response[:100])
        return response


# =============================================================================
# DAG ORCHESTRATOR
# =============================================================================

@dataclass
class Task:
    """A task in the DAG with optional dependencies."""
    id: str
    description: str
    depends_on: list[str] = field(default_factory=list)


class DAGOrchestrator:
    """
    Orchestrates tasks in DAG order:
    1. Independent tasks run in parallel
    2. Dependent tasks wait for their dependencies
    3. Results flow from parent tasks to dependent tasks
    """

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.knowledge = KnowledgeGraph()
        self.classifier = RouteClassifier(self.llm)
        self.planner = PlannerAgent(self.llm, self.knowledge)
        self.worker = WorkerAgent(self.llm, self.knowledge)
        self.reviewer = ReviewerAgent(self.llm, self.knowledge)
        self.reasoner = ReasonerAgent(self.llm, self.knowledge)
        self.task_results: dict[str, Any] = {}

    async def _execute_task(self, task: Task) -> None:
        """Execute a single task through the appropriate pipeline."""
        # Wait for dependencies
        if task.depends_on:
            for dep_id in task.depends_on:
                while dep_id not in self.task_results:
                    await asyncio.sleep(0.1)
                self.knowledge.add_relation(dep_id, task.id)

            # Inject dependency results into task description
            dep_values = [str(self.task_results[d]) for d in task.depends_on]
            dep_context = ", ".join(dep_values)
            task_description = f"{task.description} (using previous results: {dep_context})"
        else:
            task_description = task.description

        # Classify and route
        route = await self.classifier.classify(task_description)
        print(f"  [{task.id}] Route: {route.upper()}")

        if route == "reasoning":
            result = await self.reasoner.reason(task_description, task.id)
            self.task_results[task.id] = result
            print(f"  [{task.id}] Answer: {result[:80]}...")

        else:  # math or mixed
            plan = await self.planner.plan(task_description, task.id)
            results = await self.worker.execute(plan, task.id)
            review = await self.reviewer.review(task_description, results, task.id)

            # Store the last successful result
            last_output = None
            for r in reversed(results):
                if r["status"] == "success":
                    last_output = r["output"]
                    break
            self.task_results[task.id] = last_output

            print(f"  [{task.id}] Result: {last_output}")
            print(f"  [{task.id}] Review: {review.get('verdict', 'N/A')}")

    async def run(self, tasks: list[Task], verbose: bool = True) -> dict:
        """
        Execute tasks in DAG order.

        Independent tasks (no dependencies) run in parallel.
        Dependent tasks run after their dependencies complete.
        """
        if verbose:
            print("=" * 60)
            print("DAG ORCHESTRATOR")
            print("=" * 60)

        # Separate independent and dependent tasks
        independent = [t for t in tasks if not t.depends_on]
        dependent = [t for t in tasks if t.depends_on]

        # Run independent tasks in parallel
        if independent:
            if verbose:
                print(f"\nParallel execution: {[t.id for t in independent]}")
            await asyncio.gather(*(self._execute_task(t) for t in independent))

        # Run dependent tasks (they internally wait for their deps)
        for task in dependent:
            if verbose:
                print(f"\nSequential execution: {task.id} (depends on: {task.depends_on})")
            await self._execute_task(task)

        if verbose:
            print(f"\n{'='*60}")
            print("KNOWLEDGE GRAPH")
            print("=" * 60)
            print(self.knowledge.summary())

        return {
            "results": self.task_results,
            "knowledge": self.knowledge,
        }


# =============================================================================
# MAIN
# =============================================================================

async def main():
    """Demonstrate the DAG orchestrator with dependent tasks."""
    orchestrator = DAGOrchestrator()

    # Define task DAG:
    # T1 and T2 are independent (run in parallel)
    # T3 depends on T1 and T2
    # T4 depends on T3
    tasks = [
        Task(id="T1", description="Multiply 4 and 5"),
        Task(id="T2", description="Add 6 and 7"),
        Task(id="T3", description="Find the square root of the sum of T1 and T2 results", depends_on=["T1", "T2"]),
        Task(id="T4", description="Explain how the result could be applied in geometry", depends_on=["T3"]),
    ]

    result = await orchestrator.run(tasks)

    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print("=" * 60)
    for task_id, output in result["results"].items():
        output_str = str(output)[:80]
        print(f"  {task_id}: {output_str}")


if __name__ == "__main__":
    asyncio.run(main())
