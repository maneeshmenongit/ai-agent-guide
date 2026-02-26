"""
Week 3: Multi-Agent Systems - Basic Pattern

This module demonstrates the fundamental multi-agent architecture:
- Planner Agent: Breaks down tasks into structured steps
- Worker Agent: Executes each step (using tools or LLM)
- Reviewer Agent: Validates results for correctness

Multi-Agent Benefits:
1. Separation of concerns - each agent has a focused role
2. Structured output - Planner produces JSON that Worker can parse
3. Quality control - Reviewer catches errors and validates logic

Architecture:
┌─────────┐     ┌─────────┐     ┌──────────┐
│ Planner │────▶│ Worker  │────▶│ Reviewer │
│  (plan) │     │(execute)│     │(validate)│
└─────────┘     └─────────┘     └──────────┘
     │               │               │
     └───────────────┴───────────────┘
              All use same LLM
"""

import json
import math
import re
from typing import Any

from langchain_openai import ChatOpenAI


# =============================================================================
# TOOLS
# =============================================================================

TOOLS: dict[str, callable] = {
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
# JSON EXTRACTION HELPER
# =============================================================================

def extract_json(text: str) -> dict:
    """
    Extract JSON from LLM response.

    Handles common issues:
    - Code fences (```json ... ```)
    - Extra text before/after JSON
    """
    if not isinstance(text, str):
        raise ValueError("Expected string input")

    # Remove code fences
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)

    # Find JSON object
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in: {text[:200]}...")

    return json.loads(match.group(0))


# =============================================================================
# PLANNER AGENT
# =============================================================================

class PlannerAgent:
    """
    Breaks down a task into structured, executable steps.

    Outputs JSON with steps, each containing:
    - description: What to do
    - tool: Which tool to use (or "null" for LLM reasoning)
    - input: Arguments for the tool
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def plan(self, task: str) -> dict:
        """Generate a structured plan for the given task."""
        prompt = f"""You are a planning agent. Break down this task into clear, logical steps.

Available tools: {list(TOOLS.keys())}

Rules:
- Use tools for calculations (multiply, divide, square_root, etc.)
- Use "null" for tool when the step requires LLM reasoning/explanation
- Keep the number of steps minimal but complete

Task: "{task}"

Respond with ONLY valid JSON (no code fences, no extra text):
{{
  "steps": [
    {{
      "step": 1,
      "description": "What to do in this step",
      "tool": "tool_name or null",
      "input": [arg1, arg2] or single_value or null
    }}
  ]
}}"""

        response = self.llm.invoke(prompt).content
        return extract_json(response)


# =============================================================================
# WORKER AGENT
# =============================================================================

class WorkerAgent:
    """
    Executes each step from the plan.

    For tool steps: Calls the appropriate tool with inputs
    For null/reasoning steps: Uses LLM to generate response
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def execute(self, plan: dict) -> list[dict]:
        """Execute all steps in the plan and return results."""
        results = []
        step_outputs = {}  # Store outputs for potential dependencies

        steps = plan.get("steps", [])

        for step in steps:
            step_num = step.get("step", "?")
            description = step.get("description", "")
            tool_name = str(step.get("tool", "null")).lower()
            input_val = step.get("input")

            result = {
                "step": step_num,
                "description": description,
                "tool": tool_name,
                "status": "pending",
                "output": None
            }

            # Execute with tool
            if tool_name in TOOLS and tool_name != "null":
                try:
                    if isinstance(input_val, list):
                        args = [float(x) for x in input_val]
                    else:
                        args = [float(input_val)]

                    output = TOOLS[tool_name](*args)
                    result["status"] = "success"
                    result["output"] = output
                    step_outputs[step_num] = output
                except Exception as e:
                    result["status"] = "error"
                    result["output"] = str(e)

            # Execute with LLM reasoning
            else:
                # Include previous results for context
                context = ""
                if step_outputs:
                    context = f"\n\nPrevious results: {step_outputs}"

                llm_prompt = f"{description}{context}\n\nProvide a concise response (under 100 words)."
                llm_response = self.llm.invoke(llm_prompt).content
                result["status"] = "success"
                result["output"] = llm_response
                step_outputs[step_num] = llm_response

            results.append(result)

        return results


# =============================================================================
# REVIEWER AGENT
# =============================================================================

class ReviewerAgent:
    """
    Validates the execution results for correctness and completeness.

    Checks:
    - Were all steps completed successfully?
    - Are the results logically consistent?
    - Does the final answer address the original task?
    """

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm

    def review(self, task: str, plan: dict, results: list[dict]) -> dict:
        """Review the execution results and provide verdict."""
        prompt = f"""You are a reviewer agent. Evaluate the execution of this task.

Original Task: "{task}"

Plan:
{json.dumps(plan, indent=2)}

Execution Results:
{json.dumps(results, indent=2)}

Evaluate:
1. Were all steps completed successfully?
2. Are the calculations correct?
3. Does the final output fully answer the original task?

Respond with JSON:
{{
  "summary": "Brief summary of what was done",
  "issues": ["List any issues found"] or [],
  "verdict": "PASSED" or "NEEDS_REVISION",
  "final_answer": "Compiled final answer to the original task"
}}"""

        response = self.llm.invoke(prompt).content
        return extract_json(response)


# =============================================================================
# MULTI-AGENT COORDINATOR
# =============================================================================

class MultiAgentCoordinator:
    """
    Coordinates the Planner → Worker → Reviewer pipeline.
    """

    def __init__(self):
        # Use temperature=0 for deterministic, structured output
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.planner = PlannerAgent(self.llm)
        self.worker = WorkerAgent(self.llm)
        self.reviewer = ReviewerAgent(self.llm)

    def run(self, task: str, verbose: bool = True) -> dict:
        """
        Run the full multi-agent pipeline on a task.

        Returns dict with plan, results, and review.
        """
        if verbose:
            print(f"\nTask: {task}")
            print("=" * 60)

        # Step 1: Plan
        if verbose:
            print("\n[PLANNER] Generating plan...")
        plan = self.planner.plan(task)
        if verbose:
            print(f"Plan: {len(plan.get('steps', []))} steps")
            for step in plan.get("steps", []):
                tool = step.get("tool", "null")
                print(f"  Step {step.get('step')}: {step.get('description')[:50]}... [tool: {tool}]")

        # Step 2: Execute
        if verbose:
            print("\n[WORKER] Executing plan...")
        results = self.worker.execute(plan)
        if verbose:
            for r in results:
                status = "OK" if r["status"] == "success" else "FAIL"
                output = str(r["output"])[:50] + "..." if len(str(r["output"])) > 50 else r["output"]
                print(f"  Step {r['step']}: [{status}] {output}")

        # Step 3: Review
        if verbose:
            print("\n[REVIEWER] Validating results...")
        review = self.reviewer.review(task, plan, results)
        if verbose:
            print(f"  Verdict: {review.get('verdict', 'UNKNOWN')}")
            if review.get("issues"):
                print(f"  Issues: {review.get('issues')}")
            print(f"\n  Final Answer: {review.get('final_answer', 'N/A')}")

        return {
            "task": task,
            "plan": plan,
            "results": results,
            "review": review
        }


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Demonstrate the multi-agent system."""
    coordinator = MultiAgentCoordinator()

    tasks = [
        "Calculate 15 * 8 and explain what multiplication means in simple terms.",
        "Find the square root of 144 and give one real-world example where square roots are used.",
        "If a rectangle has area 200 and width 8, find the length. Then calculate the perimeter.",
    ]

    for task in tasks:
        print("\n" + "=" * 60)
        result = coordinator.run(task)
        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()
