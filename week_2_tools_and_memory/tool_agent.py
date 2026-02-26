"""
Week 2: Tool-Using Agents

This module demonstrates two approaches to building agents that use tools:

1. LangChain ReAct Agent - Uses LangChain's built-in agent framework
2. Custom Reasoning Loop - Manual implementation showing what happens "under the hood"

ReAct Pattern (Reasoning + Acting):
- LLM thinks about what to do (Thought)
- LLM decides which tool to use (Action)
- Tool executes and returns result (Observation)
- LLM continues reasoning until it has a final answer
"""

import math
import re
from typing import Callable

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent  # Will move to langchain.agents in future

# -----------------------------------------------------------------------------
# LEGACY APPROACH (LangChain < 0.2) - Kept for reference
# -----------------------------------------------------------------------------
# from langchain.agents import initialize_agent, AgentType
#
# agent = initialize_agent(
#     tools=tools,
#     llm=llm,
#     agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
#     verbose=True
# )
# response = agent.invoke({"input": query})
# -----------------------------------------------------------------------------


# =============================================================================
# TOOLS
# =============================================================================
# Tools are functions that the agent can call. The docstring is important -
# it tells the LLM what the tool does and when to use it.

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together. Use this when you need to find a product."""
    return a * b


@tool
def divide(a: float, b: float) -> float:
    """Divide the first number by the second. Use this for division operations."""
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number. Use this when you need to find what number multiplied by itself gives x."""
    if x < 0:
        raise ValueError("Cannot calculate square root of negative number")
    return math.sqrt(x)


# =============================================================================
# APPROACH 1: LANGCHAIN REACT AGENT
# =============================================================================

def create_langchain_agent():
    """
    Create an agent using LangGraph's ReAct implementation.

    This is the modern approach (LangChain 0.3+) - LangGraph handles
    the tool calling, state management, and execution loop automatically.

    The agent uses the LLM's native tool-calling capability rather than
    parsing text output, making it more reliable.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = [multiply, divide, square_root]

    # LangGraph's create_react_agent handles the ReAct loop internally
    # It uses the LLM's tool-calling API (more reliable than text parsing)
    agent = create_react_agent(llm, tools)
    return agent


# =============================================================================
# APPROACH 2: CUSTOM REASONING LOOP
# =============================================================================
# This shows what LangChain does internally. Understanding this helps when
# you need to customize agent behavior beyond what LangChain provides.

# Plain Python functions for the custom loop (not LangChain tools)
CUSTOM_TOOLS: dict[str, Callable] = {
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b if b != 0 else "Error: Division by zero",
    "square_root": lambda x: math.sqrt(x) if x >= 0 else "Error: Negative input",
}


def parse_action(response: str) -> tuple[str, list[float]] | None:
    """
    Parse an action from the LLM response.

    Expected format: "Action: tool_name(arg1, arg2)"
    Returns: (tool_name, [args]) or None if no action found
    """
    if "Action:" not in response or "Final Answer:" in response:
        return None

    try:
        action_line = response.split("Action:")[-1].strip().split("\n")[0]
        # Extract tool name and parameters: "multiply(3, 4)" -> ("multiply", [3.0, 4.0])
        match = re.match(r"(\w+)\(([^)]*)\)", action_line)
        if not match:
            return None

        tool_name = match.group(1)
        params_str = match.group(2)
        params = [float(p.strip()) for p in params_str.split(",") if p.strip()]
        return tool_name, params
    except (ValueError, IndexError):
        return None


def custom_reasoning_agent(question: str, max_steps: int = 5) -> str:
    """
    A custom implementation of the ReAct reasoning loop.

    This demonstrates the core pattern:
    1. Send prompt to LLM
    2. Check if LLM wants to use a tool
    3. If yes: execute tool, add observation to context, repeat
    4. If no (Final Answer): return the answer

    Args:
        question: The question to answer
        max_steps: Maximum reasoning steps to prevent infinite loops
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    system_prompt = f"""You are a reasoning agent with access to these tools: {list(CUSTOM_TOOLS.keys())}

For calculations, you MUST use the tools. Think step by step.

Format your response as:
Thought: <your reasoning>
Action: tool_name(arg1, arg2)

After seeing the Observation, continue reasoning.
When you have the final answer, respond with:
Final Answer: <your answer>"""

    # Build conversation context
    context = f"{system_prompt}\n\nQuestion: {question}\n"

    for step in range(max_steps):
        response = llm.invoke(context).content
        print(f"\n--- Step {step + 1} ---")
        print(response)

        # Check for final answer
        if "Final Answer:" in response:
            answer = response.split("Final Answer:")[-1].strip()
            return answer

        # Try to parse and execute an action
        action = parse_action(response)
        if action:
            tool_name, params = action
            if tool_name in CUSTOM_TOOLS:
                try:
                    result = CUSTOM_TOOLS[tool_name](*params)
                    observation = f"Observation: {result}"
                except Exception as e:
                    observation = f"Observation: Error - {e}"
            else:
                observation = f"Observation: Unknown tool '{tool_name}'"

            print(observation)
            context += f"\n{response}\n{observation}\n"
        else:
            # No action and no final answer - prompt to continue
            context += f"\n{response}\nContinue reasoning or provide Final Answer.\n"

    return "Max steps reached without final answer"


# =============================================================================
# MAIN
# =============================================================================

def run_langchain_agent():
    """Demonstrate the LangGraph ReAct agent."""
    print("\n" + "=" * 60)
    print("LANGGRAPH REACT AGENT")
    print("=" * 60)

    agent = create_langchain_agent()

    queries = [
        "What is 15 multiplied by 7?",
        "If a rectangle has area 130 and length 10, what is the width?",
        "If the product of two equal numbers is 49, what is one of the numbers?",
    ]

    for query in queries:
        print(f"\nQuestion: {query}")
        print("-" * 40)
        # LangGraph agents use "messages" format
        result = agent.invoke({"messages": [("user", query)]})
        # Extract the final message content from the agent
        final_message = result["messages"][-1].content
        print(f"Final Answer: {final_message}")


def run_custom_agent():
    """Demonstrate the custom reasoning loop."""
    print("\n" + "=" * 60)
    print("CUSTOM REASONING LOOP")
    print("=" * 60)

    queries = [
        "What is 15 multiplied by 7?",
        "If the product of two equal numbers is 49, what is one of the numbers?",
        "If a rectangle has area 130 and length 10, what is the width?",
    ]

    for query in queries:
        print(f"\nQuestion: {query}")
        print("-" * 40)
        answer = custom_reasoning_agent(query)
        print(f"\nFinal Answer: {answer}")


def main():
    """Run both agent implementations."""
    run_langchain_agent()
    run_custom_agent()


if __name__ == "__main__":
    main()
