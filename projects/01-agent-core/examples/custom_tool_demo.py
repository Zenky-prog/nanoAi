"""Minimal example showing how to register a custom @tool with agent-core.

Run offline (no LLM server required):
    PYTHONPATH=src python3 examples/custom_tool_demo.py
"""

from __future__ import annotations

from pathlib import Path

from agent_core import (
    Agent,
    AgentConfig,
    LLMResponse,
    MockLLMClient,
    TokenUsage,
    ToolCall,
    ToolRegistry,
    tool,
)


@tool(description="Convert a temperature from Celsius to Fahrenheit.")
def celsius_to_fahrenheit(celsius: float) -> float:
    return round((celsius * 9.0 / 5.0) + 32.0, 2)


def main() -> None:
    registry = ToolRegistry()
    registry.register(celsius_to_fahrenheit)

    mock_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="Let me convert 25°C to Fahrenheit.",
                tool_calls=[
                    ToolCall(
                        id="call_temp",
                        name="celsius_to_fahrenheit",
                        arguments={"celsius": 25.0},
                    )
                ],
                usage=TokenUsage(prompt_tokens=60, completion_tokens=18, total_tokens=78),
            ),
            LLMResponse(
                content="25°C is 77.0°F.",
                usage=TokenUsage(prompt_tokens=95, completion_tokens=10, total_tokens=105),
            ),
        ]
    )

    agent = Agent(
        llm=mock_llm,
        tools=registry,
        config=AgentConfig(workspace_dir=Path.cwd(), trace_dir=None),
    )
    result = agent.run("Convert 25 degrees Celsius to Fahrenheit.")
    print("Final answer:", result.final_answer)
    print("Steps taken:", len(result.steps))


if __name__ == "__main__":
    main()
