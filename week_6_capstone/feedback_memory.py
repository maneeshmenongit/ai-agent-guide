"""
Week 6 Capstone: Persistent Feedback Loop with Iteration Memory

This module extends the Week 3 feedback loop (Planner → Worker → Reviewer)
with production-grade persistence and self-improvement capabilities.

New features beyond Week 3:
1. Persistent Memory   - Iteration history saved to disk (JSON), survives restarts
2. Schema Normalization - Memory file auto-repaired if corrupted or schema changes
3. Strictness Adaptation - Reviewer gets stricter after rejections, softer on first pass
4. Iteration Audit Log  - Full snapshot of every plan/work/review cycle
5. Memory Analytics      - Success rate, iteration count, performance summary

Architecture (extends Week 3 feedback loop):

Week 3:                              Week 6 (this file):
┌─────────┐                          ┌─────────┐
│ Planner │◄──── feedback ────┐      │ Planner │◄──── feedback + history ────┐
└────┬────┘                   │      └────┬────┘                             │
     ▼                        │           ▼                                  │
┌─────────┐                   │      ┌─────────┐                             │
│ Worker  │                   │      │ Worker  │ reads prior reviewer notes   │
└────┬────┘                   │      └────┬────┘                             │
     ▼                        │           ▼                                  │
┌──────────┐                  │      ┌──────────┐                            │
│ Reviewer │──── verdict ─────┘      │ Reviewer │──── verdict + strictness ──┘
└──────────┘                         └────┬─────┘
                                          │
  In-memory only (lost on restart)        ▼  Persisted to disk
                                     ┌───────────────────┐
                                     │  iteration_log.json│
                                     │  - every attempt   │
                                     │  - plan + results  │
                                     │  - reviewer notes  │
                                     │  - strictness level│
                                     │  - analytics       │
                                     └───────────────────┘

Legacy approach: pickle-based memory, mutable global state, no schema handling
Modern approach: JSON persistence, immutable iteration snapshots, auto-normalization
"""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI


# =============================================================================
# TOOLS (same as Week 3)
# =============================================================================

TOOLS: dict[str, callable] = {
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b if b != 0 else "Error: Division by zero",
    "square_root": lambda x: math.sqrt(x) if x >= 0 else "Error: Negative input",
    "add": lambda *args: sum(args),
    "subtract": lambda a, b: a - b,
    "power": lambda base, exp: base ** exp,
    "percentage": lambda part, whole: (part / whole) * 100 if whole != 0 else "Error: Division by zero",
}


# =============================================================================
# PERSISTENT ITERATION MEMORY
# =============================================================================

@dataclass
class IterationSnapshot:
    """
    Immutable record of one plan→work→review cycle.

    Every iteration gets its own snapshot. These accumulate in the log
    and are never modified — only appended. This creates a full audit trail.
    """
    iteration: int
    task: str
    plan: dict
    worker_results: list[dict]
    reviewer_feedback: str
    verdict: str  # "PASSED" or "NEEDS_REVISION"
    strictness: str  # "medium" or "high"

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "task": self.task,
            "plan": self.plan,
            "worker_results": self.worker_results,
            "reviewer_feedback": self.reviewer_feedback,
            "verdict": self.verdict,
            "strictness": self.strictness,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "IterationSnapshot":
        return cls(
            iteration=data.get("iteration", 0),
            task=data.get("task", ""),
            plan=data.get("plan", {}),
            worker_results=data.get("worker_results", []),
            reviewer_feedback=data.get("reviewer_feedback", ""),
            verdict=data.get("verdict", "UNKNOWN"),
            strictness=data.get("strictness", "medium"),
        )


class IterationMemory:
    """
    Persistent iteration log stored as JSON.

    Handles:
    - Save/load to disk
    - Schema normalization (auto-repairs corrupted files)
    - Analytics queries (success rate, total iterations, etc.)

    Why JSON over pickle?
    - Human readable — you can inspect the file directly
    - Safe — no arbitrary code execution on load
    - Portable — works across Python versions
    """

    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.iterations: list[IterationSnapshot] = []
        self._load()

    def _load(self) -> None:
        """Load and normalize iteration history from disk."""
        if not self.filepath.exists():
            self.iterations = []
            return

        try:
            raw = json.loads(self.filepath.read_text())
        except (json.JSONDecodeError, OSError):
            print(f"  [MEMORY] Could not parse {self.filepath}, starting fresh")
            self.iterations = []
            return

        # Normalize: expect a list of dicts
        if not isinstance(raw, list):
            raw = []

        self.iterations = []
        for entry in raw:
            if isinstance(entry, dict):
                self.iterations.append(IterationSnapshot.from_dict(entry))

    def save(self) -> None:
        """Persist iteration history to disk."""
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        data = [snap.to_dict() for snap in self.iterations]
        self.filepath.write_text(json.dumps(data, indent=2, default=str))

    def append(self, snapshot: IterationSnapshot) -> None:
        """Add a new iteration snapshot and persist."""
        self.iterations.append(snapshot)
        self.save()

    def get_last_feedback(self) -> str | None:
        """Get reviewer feedback from the most recent iteration."""
        if not self.iterations:
            return None
        return self.iterations[-1].reviewer_feedback

    def get_last_verdict(self) -> str | None:
        """Get verdict from the most recent iteration."""
        if not self.iterations:
            return None
        return self.iterations[-1].verdict

    # ---- Analytics ----

    @property
    def total_iterations(self) -> int:
        return len(self.iterations)

    @property
    def success_count(self) -> int:
        return sum(1 for snap in self.iterations if snap.verdict == "PASSED")

    @property
    def success_rate(self) -> float:
        if not self.iterations:
            return 0.0
        return self.success_count / len(self.iterations)

    def report(self) -> str:
        """Generate a human-readable memory analytics report."""
        lines = [
            "\n===== ITERATION MEMORY REPORT =====",
            f"Total Iterations: {self.total_iterations}",
            f"Successful:       {self.success_count}",
            f"Success Rate:     {self.success_rate:.0%}",
        ]

        if self.iterations:
            last = self.iterations[-1]
            lines.append(f"\nLast Iteration (#{last.iteration}):")
            lines.append(f"  Task:       {last.task[:80]}...")
            lines.append(f"  Verdict:    {last.verdict}")
            lines.append(f"  Strictness: {last.strictness}")
            lines.append(f"  Feedback:   {last.reviewer_feedback[:120]}...")

        lines.append("=" * 35)
        return "\n".join(lines)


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
# PLANNER AGENT (feedback-aware)
# =============================================================================

class PlannerAgent:
    """
    Plans task execution, incorporating reviewer feedback from prior iterations.

    Week 3: Reads feedback from in-memory SharedMemory
    Week 6: Reads feedback from persistent IterationMemory (survives restarts)
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def plan(self, task: str, prior_feedback: str | None = None) -> dict:
        """Generate a plan. If prior_feedback is provided, address it."""
        mode = "REVISION" if prior_feedback else "INITIAL"

        feedback_section = ""
        if prior_feedback:
            feedback_section = f"""
REVISION INSTRUCTIONS:
The reviewer provided this feedback on your last plan:
{prior_feedback}

Address ALL issues raised. Fix errors, add missing steps, improve clarity."""

        prompt = f"""You are a {mode} planning agent for a math assistant.

Available tools: {list(TOOLS.keys())}
{feedback_section}

Task: "{task}"

Rules:
- Use tools for ALL calculations (never calculate in your head)
- Use "null" for tool when LLM reasoning is needed
- Include "from_steps" when a step uses results from previous steps
- IMPORTANT: If a tool needs 2 args and only 1 comes from a previous step,
  provide the other arg explicitly in "input". Example: multiply result of
  step 1 by 2 → "from_steps": [1], "input": 2
- Keep explanations concise (under 60 words)

Respond with ONLY valid JSON:
{{
  "steps": [
    {{
      "step": 1,
      "description": "What to do",
      "tool": "tool_name or null",
      "input": [arg1, arg2] or null,
      "from_steps": [step numbers this depends on] or null
    }}
  ]
}}"""

        response = self.llm.invoke(prompt).content
        return extract_json(response)


# =============================================================================
# WORKER AGENT (feedback-aware)
# =============================================================================

class WorkerAgent:
    """
    Executes plan steps using tools or LLM reasoning.

    Week 6 addition: Worker reads prior reviewer feedback and adapts explanations.
    If reviewer said "too verbose" → worker aims for brevity.
    If reviewer said "unclear" → worker adds more detail.
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def execute(self, plan: dict, prior_feedback: str | None = None) -> list[dict]:
        """Execute all steps, adapting based on prior feedback."""
        results = []
        step_outputs: dict[int, Any] = {}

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
                "output": None,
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

                    if dep_outputs:
                        # Dependencies provide the primary inputs.
                        # When the LLM specifies from_steps, the explicit "input"
                        # often just echoes the same values — so we skip list inputs
                        # to avoid doubling args (e.g., [9,7,10] + [9,7,10] = 52 not 26).
                        # But if input is a single scalar, it's likely a second operand
                        # (e.g., "multiply step1 result by 2" → dep=[27], input=2)
                        args.extend([float(x) for x in dep_outputs])
                        # Add any explicit numeric inputs that aren't null
                        # (e.g., LLM says "input": [null, 2] meaning "dep result, then 2")
                        if isinstance(input_val, (int, float)):
                            args.append(float(input_val))
                        elif isinstance(input_val, list):
                            for v in input_val:
                                if isinstance(v, (int, float)):
                                    args.append(float(v))
                    else:
                        # No dependencies — use explicit inputs
                        if isinstance(input_val, list):
                            args.extend([float(x) for x in input_val])
                        elif input_val is not None and str(input_val).lower() not in ("null", "none"):
                            args.append(float(input_val))

                    if not args:
                        raise ValueError("No input provided for tool")

                    output = TOOLS[tool_name](*args)
                    result["status"] = "success"
                    result["output"] = output
                    step_outputs[step_num] = output

                except Exception as e:
                    result["status"] = "error"
                    result["output"] = str(e)

            # Execute with LLM reasoning
            else:
                context = ""
                if dep_outputs:
                    context = f"\nPrevious results to use: {dep_outputs}"
                if step_outputs:
                    context += f"\nAll results so far: {step_outputs}"

                # Incorporate reviewer feedback into reasoning
                feedback_note = ""
                if prior_feedback:
                    feedback_note = f"""
Apply these notes from the reviewer to improve your response:
"{prior_feedback}"
Do NOT acknowledge the feedback — just produce the improved answer."""

                llm_prompt = f"""{description}{context}
{feedback_note}
Provide a concise response (under 60 words)."""

                llm_response = self.llm.invoke(llm_prompt).content.strip()
                result["status"] = "success"
                result["output"] = llm_response
                step_outputs[step_num] = llm_response

            results.append(result)

        return results


# =============================================================================
# REVIEWER AGENT (strictness adaptation)
# =============================================================================

class ReviewerAgent:
    """
    Reviews execution quality with adaptive strictness.

    Key Week 6 addition — strictness adaptation:
    - First attempt: "medium" strictness (focus on correctness)
    - After a rejection: "high" strictness (also check brevity, clarity)
    - This prevents infinite loops where the reviewer keeps finding new issues

    This mimics how a human code reviewer works:
    first pass catches big bugs, second pass catches style issues.
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def determine_strictness(self, prior_feedback: str | None) -> str:
        """Adapt strictness based on prior review history."""
        if prior_feedback and "NEEDS_REVISION" in prior_feedback.upper():
            return "high"
        return "medium"

    def review(
        self,
        task: str,
        plan: dict,
        results: list[dict],
        prior_feedback: str | None = None,
    ) -> dict:
        """Review work with adaptive strictness."""
        strictness = self.determine_strictness(prior_feedback)

        strictness_instructions = {
            "medium": """Strictness: MEDIUM
- Focus on factual correctness and completeness
- Allow reasonable verbosity in explanations
- Only flag clear errors or missing steps""",
            "high": """Strictness: HIGH
- Check correctness, completeness, AND clarity
- Flag verbosity that adds no educational value
- Ensure prior feedback was actually addressed""",
        }

        prompt = f"""You are a Reviewer agent evaluating Planner + Worker output.

{strictness_instructions[strictness]}

Original Task: "{task}"

Plan:
{json.dumps(plan, indent=2)}

Worker Results:
{json.dumps(results, indent=2, default=str)}

{"Prior Feedback (check if addressed): " + prior_feedback if prior_feedback else ""}

Check:
1. Were all calculations performed correctly using tools?
2. Did the Worker properly chain dependent step results?
3. Is the task fully answered?
4. Are explanations clear and concise?

Respond with JSON:
{{
  "summary": "What was accomplished",
  "issues": ["Specific issue 1", ...] or [],
  "verdict": "PASSED" or "NEEDS_REVISION",
  "final_answer": "Complete answer to the original task"
}}"""

        response = self.llm.invoke(prompt).content
        review = extract_json(response)
        return review, strictness


# =============================================================================
# PERSISTENT FEEDBACK LOOP COORDINATOR
# =============================================================================

class PersistentFeedbackLoop:
    """
    Coordinates agents with persistent iteration memory.

    Extends Week 3's FeedbackLoopCoordinator with:
    - Iteration snapshots saved to disk after every cycle
    - Reviewer feedback persists across restarts
    - Strictness adaptation based on history
    - Analytics report at the end

    Run it multiple times — it learns from past failures:
    - First run: might take 2-3 attempts
    - Subsequent runs with same task: planner sees prior feedback immediately
    """

    def __init__(self, memory_dir: Path, max_attempts: int = 3):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.planner = PlannerAgent(self.llm)
        self.worker = WorkerAgent(self.llm)
        self.reviewer = ReviewerAgent(self.llm)
        self.max_attempts = max_attempts
        self.memory = IterationMemory(memory_dir / "iteration_log.json")

    def run(self, task: str, verbose: bool = True) -> dict:
        """Run the feedback loop with persistent memory."""
        if verbose:
            print(f"\nTask: {task}")
            print("=" * 60)
            if self.memory.total_iterations > 0:
                print(f"[MEMORY] Found {self.memory.total_iterations} prior iterations")
                last_verdict = self.memory.get_last_verdict()
                print(f"[MEMORY] Last verdict: {last_verdict}")

        # Get prior feedback (could be from a previous run/restart)
        prior_feedback = self.memory.get_last_feedback()

        for attempt in range(1, self.max_attempts + 1):
            is_revision = attempt > 1 or prior_feedback is not None

            if verbose:
                label = "(REVISION)" if is_revision else "(INITIAL)"
                print(f"\n--- Attempt {attempt}/{self.max_attempts} {label} ---")

            # Plan (uses prior feedback if available)
            if verbose:
                print("\n[PLANNER]")
            plan = self.planner.plan(task, prior_feedback=prior_feedback if is_revision else None)
            if verbose:
                for step in plan.get("steps", []):
                    tool = step.get("tool", "null")
                    desc = step.get("description", "")[:55]
                    print(f"  Step {step.get('step')}: [{tool}] {desc}...")

            # Execute (worker also sees feedback)
            if verbose:
                print("\n[WORKER]")
            results = self.worker.execute(plan, prior_feedback=prior_feedback if is_revision else None)
            if verbose:
                for r in results:
                    status = "OK" if r["status"] == "success" else "FAIL"
                    output = str(r["output"])[:50]
                    print(f"  Step {r['step']}: [{status}] {output}...")

            # Review (with strictness adaptation)
            if verbose:
                print("\n[REVIEWER]")
            review, strictness = self.reviewer.review(
                task, plan, results, prior_feedback=prior_feedback
            )
            verdict = review.get("verdict", "UNKNOWN")
            if verbose:
                print(f"  Strictness: {strictness}")
                print(f"  Verdict: {verdict}")
                if review.get("issues"):
                    for issue in review["issues"]:
                        print(f"  Issue: {issue}")

            # Save iteration snapshot
            snapshot = IterationSnapshot(
                iteration=self.memory.total_iterations + 1,
                task=task,
                plan=plan,
                worker_results=results,
                reviewer_feedback=review.get("summary", "") + "\n" + "\n".join(review.get("issues", [])),
                verdict=verdict,
                strictness=strictness,
            )
            self.memory.append(snapshot)

            # Update prior_feedback for next iteration
            prior_feedback = snapshot.reviewer_feedback

            # Check if passed
            if verdict == "PASSED":
                if verbose:
                    print(f"\n{'='*60}")
                    print("SUCCESS!")
                    print(f"Final Answer: {review.get('final_answer', 'N/A')}")
                    print(self.memory.report())
                return {
                    "task": task,
                    "attempts": attempt,
                    "success": True,
                    "final_answer": review.get("final_answer"),
                }

            if verbose and attempt < self.max_attempts:
                print("\n  -> Revision requested, retrying...")

        # Max attempts reached
        if verbose:
            print(f"\n{'='*60}")
            print(f"MAX ATTEMPTS REACHED ({self.max_attempts})")
            print(self.memory.report())

        return {
            "task": task,
            "attempts": self.max_attempts,
            "success": False,
            "final_answer": review.get("final_answer"),
        }


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Demonstrate persistent feedback loop."""
    base_dir = Path(__file__).parent

    coordinator = PersistentFeedbackLoop(
        memory_dir=base_dir / "iteration_memory",
        max_attempts=3,
    )

    tasks = [
        "Calculate 3^3 * 2 + 5, then find the square root of the result, and explain why operator precedence matters.",
        "Find the square root of 81, 49, and 100, then calculate their sum.",
    ]

    for task in tasks:
        print("\n" + "=" * 60)
        coordinator.run(task)
        print("-" * 60)

    # Show final memory state
    print(coordinator.memory.report())


if __name__ == "__main__":
    main()
