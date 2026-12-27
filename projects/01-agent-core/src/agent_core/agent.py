from __future__ import annotations

import uuid
from collections.abc import Callable

from agent_core.config import AgentConfig
from agent_core.llm import LLMClient
from agent_core.models import (
    AgentResult,
    AgentStep,
    Message,
    TokenUsage,
    ToolExecutionResult,
)
from agent_core.tools import ToolRegistry
from agent_core.trace import TraceLogger


class Agent:
    """Minimal ReAct / tool-calling agent with conversation memory and tracing."""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.config = config or AgentConfig()
        self.history: list[Message] = [Message(role="system", content=self.config.system_prompt)]

    def reset(self) -> None:
        """Clear conversation history while keeping the system prompt."""
        self.history = [Message(role="system", content=self.config.system_prompt)]

    def run(
        self,
        prompt: str,
        *,
        reset_history: bool = False,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> AgentResult:
        """Execute the tool-calling loop until the model answers or hits max_steps."""
        if reset_history:
            self.reset()

        run_id = uuid.uuid4().hex[:12]
        tracer = (
            TraceLogger(self.config.trace_dir, run_id)
            if self.config.trace_dir is not None
            else None
        )
        if tracer is not None:
            tracer.log(
                "run_start",
                {
                    "prompt": prompt,
                    "model": self.config.llm.model,
                    "max_steps": self.config.max_steps,
                    "tools": [spec.name for spec in self.tools.list_tools()],
                },
            )

        self.history.append(Message(role="user", content=prompt))
        tool_schemas = self.tools.openai_schemas()
        steps: list[AgentStep] = []
        total_usage = TokenUsage()

        for step_num in range(1, self.config.max_steps + 1):
            response = self.llm.chat(self.history, tools=tool_schemas or None)
            total_usage = total_usage.add(response.usage)

            assistant_msg = Message(
                role="assistant",
                content=response.content,
                tool_calls=response.tool_calls,
            )
            self.history.append(assistant_msg)

            if tracer is not None:
                tracer.log(
                    "llm_response",
                    {
                        "step": step_num,
                        "content": response.content,
                        "tool_calls": [tc.model_dump() for tc in response.tool_calls],
                        "usage": response.usage.model_dump(),
                        "latency_ms": response.latency_ms,
                    },
                )

            tool_results: list[ToolExecutionResult] = []
            for tc in response.tool_calls:
                result = self.tools.execute(tc)
                tool_results.append(result)
                self.history.append(
                    Message(
                        role="tool",
                        content=result.output,
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )
                if tracer is not None:
                    tracer.log("tool_result", result.model_dump())

            step = AgentStep(
                step_number=step_num,
                assistant_content=response.content,
                tool_calls=response.tool_calls,
                tool_results=tool_results,
                latency_ms=response.latency_ms,
            )
            steps.append(step)
            if on_step is not None:
                on_step(step)

            if not response.tool_calls:
                final_result = AgentResult(
                    run_id=run_id,
                    final_answer=response.content,
                    steps=steps,
                    total_usage=total_usage,
                    stopped_reason="completed",
                    trace_path=tracer.path if tracer is not None else None,
                )
                if tracer is not None:
                    tracer.log(
                        "run_end",
                        {
                            "stopped_reason": "completed",
                            "steps": len(steps),
                            "total_usage": total_usage.model_dump(),
                        },
                    )
                return final_result

        fallback_answer = (
            steps[-1].assistant_content
            if steps and steps[-1].assistant_content
            else f"Stopped after reaching max_steps ({self.config.max_steps})."
        )
        max_step_result = AgentResult(
            run_id=run_id,
            final_answer=fallback_answer,
            steps=steps,
            total_usage=total_usage,
            stopped_reason="max_steps",
            trace_path=tracer.path if tracer is not None else None,
        )
        if tracer is not None:
            tracer.log(
                "run_end",
                {
                    "stopped_reason": "max_steps",
                    "steps": len(steps),
                    "total_usage": total_usage.model_dump(),
                },
            )
        return max_step_result
