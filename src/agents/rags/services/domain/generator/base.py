from langchain.tools import StructuredTool
from langchain_core.runnables import Runnable
from langchain_core.messages import BaseMessage
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.messages import ToolMessage
from src.agents.rags.utils.logger import get_logger
import json
import re
import asyncio
from langfuse.langchain import CallbackHandler
from langfuse import get_client
from abc import ABC, abstractmethod

logger = get_logger(__name__)

class BaseGeneratorService(ABC):
    """Base class for REST API and SSE"""

    def __init__(
        self,
        llm_with_tools: Runnable[LanguageModelInput, BaseMessage],
        tools: dict[str, StructuredTool],
        langfuse_handler: CallbackHandler,
    ):
        self.llm_with_tools = llm_with_tools
        self.tools = tools
        self.langfuse = get_client()
        self.prompt_userinput = self.langfuse.get_prompt(
            "userinput_service",
            label="production",
            type="text",
        )
        self.prompt_rag = self.langfuse.get_prompt(
            "rag_service",
            label="production",
            type="text",
        )
        self.clear_think = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
        self.langfuse_handler = langfuse_handler

    def _update_trace_context(
        self, session_id: str | None = None, user_id: str | None = None
    ):
        """Helper method để update trace context và handler"""
        if session_id:
            self.langfuse.update_current_trace(session_id=session_id)
        if user_id:
            self.langfuse.update_current_trace(user_id=user_id)

    @abstractmethod
    async def _initial_llm_call(
        self,
        question: str,
        chat_history: list[dict],
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        pass

    @abstractmethod
    async def _create_message(
        self,
        question: str,
        chat_history: list[dict],
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        pass

    async def _execute_single_tool(self, tool_call: dict) -> ToolMessage:
        name = tool_call["function"]["name"].lower()
        if name not in self.tools:
            logger.error(f"Unknown tool: {name}")
            return ToolMessage(content=f"Error: Unknown tool {name}", tool_call_id=tool_call.get("id"))

        tool_inst = self.tools[name]
        try:
            payload = json.loads(tool_call["function"]["arguments"])
            
            with self.langfuse.start_as_current_span(
                name=f"tool_{name}", input=payload, metadata={"tool_name": name}
            ) as span:

                if "tool_calls" in payload:
                    outputs = []
                    for call_args in payload["tool_calls"]:
                        with self.langfuse.start_as_current_span(
                            name=f"tool_{name}_call", input=call_args
                        ) as sub_span:
                            # Use run_in_executor if tool_inst.invoke is blocking, 
                            # assuming invoke is synchronous based on previous code
                            output = await asyncio.to_thread(tool_inst.invoke, call_args)
                            sub_span.update(output=output)
                            outputs.append(output)
                    final_output = "\n".join(outputs)
                    span.update(output=final_output)
                    return ToolMessage(content=final_output, tool_call_id=tool_call.get("id"))
                else:
                    output = await asyncio.to_thread(tool_inst.invoke, payload)
                    span.update(output=output)
                    return ToolMessage(content=output, tool_call_id=tool_call.get("id"))
        except Exception as e:
            logger.error(f"Error executing tool {name}: {e}", exc_info=True)
            return ToolMessage(content=f"Error executing tool: {str(e)}", tool_call_id=tool_call.get("id"))

    async def _execute_tools(
        self,
        tool_calls: list,
        messages: list,
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        self._update_trace_context(session_id, user_id)
        
        # Execute tools in parallel
        tool_tasks = [self._execute_single_tool(tool_call) for tool_call in tool_calls]
        tool_messages = await asyncio.gather(*tool_tasks)
        
        messages.extend(tool_messages)
        return messages

    @abstractmethod
    async def _rag_generation(
        self,
        messages: list,
        question: str,
        chat_history: list[dict],
        session_id: str | None = None,
        user_id: str | None = None,
    ):
        pass
