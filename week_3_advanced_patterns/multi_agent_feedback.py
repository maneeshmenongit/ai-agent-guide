"""
Week 3: Multi-Agent Systems - Feedback Loop Pattern

This module extends the basic multi-agent pattern with:
1. Shared Memory - All agents read/write to a common context
2. Feedback Loop - Reviewer can reject results, triggering re-planning

Why Shared Memory?
- Agents can see what other agents have done
- Context accumulates across iterations
- Enables collaborative problem-solving

Why Feedback Loop?
- Catch and fix errors automatically
- Handle edge cases through iteration
- Improve quality without human intervention

Architecture:
                    ┌─────────────────────────┐
                    │     SHARED MEMORY       │
                    │  (all agents read/write)│
                    └───────────┬─────────────┘
                                │
     ┌──────────────────────────┼──────────────────────────┐
     │                          │                          │
     ▼                          ▼                          ▼
┌─────────┐              ┌─────────┐               ┌──────────┐
│ Planner │─────────────▶│ Worker  │──────────────▶│ Reviewer │
└─────────┘              └─────────┘               └────┬─────┘
     ▲                                                  │
     │                    PASSED?                       │
     │                    ┌───┴───┐                     │
     │                 NO │       │ YES                 │
     │◀────────────────────       └────────────────────▶│ DONE
     │
     └──────────── RETRY with feedback ─────────────────┘
"""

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
    "add": lambda *args: sum(args),  # Accepts variable number of arguments
    "subtract": lambda a, b: a - b,
    "power": lambda base, exp: base ** exp,
}


# =============================================================================
# SHARED MEMORY
# =============================================================================

@dataclass
class SharedMemory:
    """
    Shared memory that all agents can read and write to.

    This enables:
    - Context sharing between agents
    - Audit trail of all agent actions
    - Feedback from reviewer to planner
    """
    entries: list[dict] = field(default_factory=list)

    def write(self, agent: str, content: Any) -> None:
        """Add an entry to shared memory."""
        self.entries.append({
            "agent": agent,
            "content": content
        })

    def read(self) -> str:
        """Get all entries as formatted string for LLM context."""
        if not self.entries:
            return "(empty)"

        lines = []
        for entry in self.entries:
            agent = entry["agent"]
            content = entry["content"]
            if isinstance(content, dict):
                content = json.dumps(content, indent=2)
            lines.append(f"[{agent}]:\n{content}")
        return "\n\n".join(lines)

    def get_last_by_agent(self, agent: str) -> Any | None:
        """Get the most recent entry from a specific agent."""
        for entry in reversed(self.entries):
            if entry["agent"] == agent:
                return entry["content"]
        return None

    def clear(self) -> None:
        """Clear all entries."""
        self.entries = []


# =============================================================================
# JSON HELPER
# =============================================================================

def extract_json(text: str) -> dict:
    """Extract JSON from LLM response, handling code fences."""
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in: {text[:200]}...")
    return json.loads(match.group(0))


# =============================================================================
# PLANNER AGENT
# =============================================================================

class PlannerAgent:
    """
    Plans task execution, reading from shared memory to see:
    - Previous attempts (if any)
    - Reviewer feedback (if revision requested)
    """

    def __init__(self, llm: ChatOpenAI, memory: SharedMemory):
        self.llm = llm
        self.memory = memory

    def plan(self, task: str, is_revision: bool = False) -> dict:
        """Generate a plan, incorporating feedback if this is a revision."""
        mode = "REVISION" if is_revision else "INITIAL"

        prompt = f"""You are a {mode} planning agent working with Worker and Reviewer agents.

IMPORTANT: First read the shared memory to see previous work and feedback.

Shared Memory:
{self.memory.read()}

Available tools: {list(TOOLS.keys())}

Task: "{task}"

{"REVISION INSTRUCTIONS: Address the issues raised by the Reviewer. Fix any errors or missing steps." if is_revision else ""}

Rules:
- Use tools for ALL calculations (never calculate in your head)
- Use "null" for tool when LLM reasoning is needed
- Include step dependencies with "from_steps" when a step uses previous results
- Keep explanations concise

Respond with ONLY valid JSON:
{{
  "steps": [
    {{
      "step": 1,
      "description": "Clear description of what to do",
      "tool": "tool_name or null",
      "input": [arg1, arg2] or value or null,
      "from_steps": [list of step numbers this depends on] or null
    }}
  ]
}}"""

        response = self.llm.invoke(prompt).content
        plan = extract_json(response)
        self.memory.write("Planner", plan)
        return plan


# =============================================================================
# WORKER AGENT
# =============================================================================

class WorkerAgent:
    """
    Executes plan steps, writing results to shared memory.
    Handles step dependencies through from_steps.
    """

    def __init__(self, llm: ChatOpenAI, memory: SharedMemory):
        self.llm = llm
        self.memory = memory

    def execute(self, plan: dict) -> list[dict]:
        """Execute all steps, respecting dependencies."""
        results = []
        step_outputs = {}  # step_num -> output

        for step in plan.get("steps", []):
            step_num = step.get("step", "?")
            description = step.get("description", "")
            tool_name = str(step.get("tool", "null")).lower()
            input_val = step.get("input")
            dependencies = step.get("from_steps", []) or []

            result = {
                "step": step_num,
                "description": description,
                "status": "pending",
                "output": None
            }

            # Gather outputs from dependent steps
            dep_outputs = []
            for dep in dependencies:
                if dep in step_outputs:
                    dep_outputs.append(step_outputs[dep])

            # Execute with tool
            if tool_name in TOOLS and tool_name != "null":
                try:
                    args = []

                    # Start with dependency outputs (use these as tool inputs)
                    if dep_outputs:
                        args.extend([float(x) for x in dep_outputs])

                    # Add explicit inputs only if no dependencies AND input is valid
                    # (avoid adding "null" or None values)
                    if not dep_outputs:
                        if isinstance(input_val, list):
                            args.extend([float(x) for x in input_val])
                        elif input_val is not None and str(input_val).lower() not in ("null", "none"):
                            args.append(float(input_val))
                    else:
                        # If we have deps AND explicit numeric input, add the explicit input too
                        if isinstance(input_val, (int, float)):
                            args.append(float(input_val))
                        elif isinstance(input_val, list):
                            args.extend([float(x) for x in input_val])

                    if not args:
                        raise ValueError("No input provided for tool")

                    output = TOOLS[tool_name](*args)
                    result["status"] = "success"
                    result["output"] = output
                    step_outputs[step_num] = output
                except Exception as e:
                    result["status"] = "error"
                    result["output"] = str(e)

            # Execute with LLM
            else:
                context = ""
                if dep_outputs:
                    context = f"\n\nPrevious results to use: {dep_outputs}"
                if step_outputs:
                    context += f"\n\nAll results so far: {step_outputs}"

                llm_prompt = f"{description}{context}\n\nProvide a concise response."
                llm_response = self.llm.invoke(llm_prompt).content
                result["status"] = "success"
                result["output"] = llm_response
                step_outputs[step_num] = llm_response

            results.append(result)

        self.memory.write("Worker", {"results": results, "outputs": step_outputs})
        return results


# =============================================================================
# REVIEWER AGENT
# =============================================================================

class ReviewerAgent:
    """
    Reviews execution by reading shared memory.
    Can request revision with specific feedback.
    """

    def __init__(self, llm: ChatOpenAI, memory: SharedMemory):
        self.llm = llm
        self.memory = memory

    def review(self, task: str) -> dict:
        """Review all work in shared memory."""
        prompt = f"""You are a Reviewer agent. Evaluate the work done by Planner and Worker.

Read the shared memory carefully:
{self.memory.read()}

Original Task: "{task}"

Check:
1. Were all calculations performed correctly using tools?
2. Did the Worker properly use tool results in subsequent steps?
3. Is the task fully answered?

If there are issues, be SPECIFIC about what needs fixing.

Respond with JSON:
{{
  "summary": "What was accomplished",
  "issues": ["Specific issue 1", "Specific issue 2"] or [],
  "verdict": "PASSED" or "NEEDS_REVISION",
  "final_answer": "Complete answer to the original task (compile all results)"
}}"""

        response = self.llm.invoke(prompt).content
        review = extract_json(response)
        self.memory.write("Reviewer", review)
        return review


# =============================================================================
# FEEDBACK LOOP COORDINATOR
# =============================================================================

class FeedbackLoopCoordinator:
    """
    Coordinates agents with automatic retry on failure.

    If Reviewer returns NEEDS_REVISION:
    1. Planner reads the feedback from shared memory
    2. Creates a new plan addressing the issues
    3. Worker executes the new plan
    4. Reviewer evaluates again

    Max attempts prevent infinite loops.
    """

    def __init__(self, max_attempts: int = 3):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.memory = SharedMemory()
        self.planner = PlannerAgent(self.llm, self.memory)
        self.worker = WorkerAgent(self.llm, self.memory)
        self.reviewer = ReviewerAgent(self.llm, self.memory)
        self.max_attempts = max_attempts

    def run(self, task: str, verbose: bool = True) -> dict:
        """
        Run the feedback loop until success or max attempts.
        """
        self.memory.clear()

        if verbose:
            print(f"\nTask: {task}")
            print("=" * 60)

        for attempt in range(1, self.max_attempts + 1):
            is_revision = attempt > 1

            if verbose:
                print(f"\n--- Attempt {attempt}/{self.max_attempts} {'(REVISION)' if is_revision else ''} ---")

            # Plan
            if verbose:
                print("\n[PLANNER]")
            plan = self.planner.plan(task, is_revision=is_revision)
            if verbose:
                for step in plan.get("steps", []):
                    print(f"  Step {step.get('step')}: {step.get('description')[:60]}...")

            # Execute
            if verbose:
                print("\n[WORKER]")
            results = self.worker.execute(plan)
            if verbose:
                for r in results:
                    status = "OK" if r["status"] == "success" else "FAIL"
                    output = str(r["output"])[:50]
                    print(f"  Step {r['step']}: [{status}] {output}...")

            # Review
            if verbose:
                print("\n[REVIEWER]")
            review = self.reviewer.review(task)
            verdict = review.get("verdict", "UNKNOWN")
            if verbose:
                print(f"  Verdict: {verdict}")
                if review.get("issues"):
                    for issue in review["issues"]:
                        print(f"  Issue: {issue}")

            # Check if passed
            if verdict == "PASSED":
                if verbose:
                    print(f"\n{'='*60}")
                    print("SUCCESS!")
                    print(f"Final Answer: {review.get('final_answer', 'N/A')}")
                return {
                    "task": task,
                    "attempts": attempt,
                    "success": True,
                    "final_answer": review.get("final_answer"),
                    "memory": self.memory.entries
                }

            # If not passed, loop continues (planner will read feedback)
            if verbose and attempt < self.max_attempts:
                print("\n  -> Revision requested, retrying...")

        # Max attempts reached
        if verbose:
            print(f"\n{'='*60}")
            print(f"MAX ATTEMPTS REACHED ({self.max_attempts})")

        return {
            "task": task,
            "attempts": self.max_attempts,
            "success": False,
            "final_answer": review.get("final_answer"),
            "memory": self.memory.entries
        }


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Demonstrate the feedback loop multi-agent system."""
    coordinator = FeedbackLoopCoordinator(max_attempts=3)

    tasks = [
        "Find the square root of 81, 49, and 100. Then calculate their sum.",
        "Calculate 2 to the power of 10, then find its square root.",
        "Calculate 5 * 6, then add 20 to the result.",
    ]

    for task in tasks:
        print("\n" + "=" * 60)
        result = coordinator.run(task)
        print(f"\nCompleted in {result['attempts']} attempt(s)")
        print("-" * 60)


if __name__ == "__main__":
    main()
