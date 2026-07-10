#!/usr/bin/env python3
"""Agent with ACE-powered iterative self-improvement."""

from __future__ import annotations

import json
import operator
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
from typing import List, Dict, Any, TypedDict, Annotated, Optional

# Add ACE project root to path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.graph import StateGraph, END
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage, AIMessage, HumanMessage
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

# ACE imports
from ace import (
    Curator,
    Generator,
    Reflector,
    Playbook,
    Sample,
    OllamaLLMClient
)
from ace.delta import DeltaBatch

_ = load_dotenv()




def patch_message(msg):
    """Ensure all messages have valid content strings."""
    if getattr(msg, "content", None) is None or not isinstance(msg.content, str) or msg.content == "":
        if isinstance(msg, AIMessage):
            return AIMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        elif isinstance(msg, HumanMessage):
            return HumanMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        elif isinstance(msg, ToolMessage):
            return ToolMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        else:
            return msg
    return msg


class ToolCallLog(TypedDict):
    """Log entry for a tool call."""
    timestamp: str
    tool_call_id: str
    name: str
    args: Any
    content: str


class AgentState(TypedDict):
    """State of the agent during execution."""
    messages: Annotated[List[AnyMessage], operator.add]
    query_id: Optional[Any]
    batch_log_path: Optional[Path]
    original_query: Optional[str]
    log_accumulator: Optional[list]


class Agent:
    """
    Agent with LangGraph workflow and ACE-powered self-improvement.
    
    Combines tool execution, reflection, and iterative context curation
    using the ACE (Agentic Context Engineering) framework.
    """

    def __init__(
        self,
        model: BaseLanguageModel,
        tools: List[BaseTool],
        checkpointer: Any = None,
        system_prompt: str = "",
        log_tools: bool = True,
        log_dir: Optional[str] = "logs",
    ):
        """
        Initialize the Agent with ACE components.

        Args:
            model: LangChain language model for tool-calling workflow.
            tools: List of available tools.
            llm_client: ACE LLM client (for Generator/Reflector/Curator).
            checkpointer: State persistence manager (optional).
            system_prompt: Initial system instructions.
            log_tools: Whether to log tool calls.
            log_dir: Directory to save logs.
        """
        self.system_prompt = system_prompt
        self.log_tools = log_tools

        if self.log_tools:
            self.log_path = Path(log_dir or "logs")
            self.log_path.mkdir(exist_ok=True)

        # LangGraph workflow
        workflow = StateGraph(AgentState)
        workflow.add_node("process", self.process_request)
        workflow.add_node("execute", self.execute_tools)
        workflow.add_conditional_edges(
            "process", self.has_tool_calls, {True: "execute", False: END}
        )
        workflow.add_edge("execute", "process")
        workflow.set_entry_point("process")

        self.workflow = workflow.compile(checkpointer=checkpointer)
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

        # ACE components
        llm_client = OllamaLLMClient(self.model)   # Wraps it!
        self.playbook = Playbook()
        self.generator = Generator(llm_client)
        self.reflector = Reflector(llm_client)
        self.curator = Curator(llm_client)

    def process_request(self, state: AgentState) -> Dict[str, List[AnyMessage]]:
        """Process the request using the language model."""
        messages = state["messages"]
        messages = [patch_message(m) for m in messages]

        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages
        
        response = self.model.invoke(messages)
        return {"messages": [response]}

    def has_tool_calls(self, state: AgentState) -> bool:
        """Check if the response contains any tool calls."""
        response = state["messages"][-1]
        return len(response.tool_calls) > 0

    def execute_tools(self, state: AgentState) -> Dict[str, List[AnyMessage]]:
        """Execute tool calls from the model's response."""
        tool_calls = getattr(state["messages"][-1], "tool_calls", [])
        results = []

        for call in tool_calls:
            tool_name = call.get("name", "")
            tool_id = call.get("id", None)
            tool_args = call.get("args", {})

            if tool_name not in self.tools:
                print(f"[WARNING] Invalid tool requested: '{tool_name}'")
                results.append(
                    AIMessage(
                        content=f"Tool \"{tool_name}\" is not available to this assistant."
                    )
                )
            else:
                try:
                    result = self.tools[tool_name].invoke(tool_args)
                except Exception as e:
                    print(f"[ERROR] Tool '{tool_name}' execution failed:", str(e))
                    result = f"Tool execution error: {str(e)}"
                if result is None:
                    result = "No result returned by tool."

                results.append(
                    ToolMessage(
                        tool_call_id=tool_id,
                        name=tool_name,
                        args=tool_args,
                        content=str(result),
                    )
                )

        self._save_tool_calls(
            [msg for msg in results if isinstance(msg, ToolMessage)],
            query_id=state.get("query_id"),
            batch_log_path=state.get("batch_log_path"),
            original_query=state.get("original_query"),
            log_accumulator=state.get("log_accumulator"),
        )
        return {"messages": results}

    def _save_tool_calls(
        self, 
        tool_calls: List[ToolMessage], 
        query_id: Any = None, 
        batch_log_path: Optional[Path] = None, 
        original_query: Optional[str] = None, 
        log_accumulator: Optional[list] = None
    ) -> None:
        """Save tool calls to logs."""
        if not self.log_tools:
            return

        logs: List[ToolCallLog] = []
        for call in tool_calls:
            log_entry = {
                "query_id": query_id,
                "query": original_query,
                "tool_call_id": call.tool_call_id,
                "name": call.name,
                "args": call.args,
                "content": call.content,
                "timestamp": datetime.now().isoformat(),
            }
            logs.append(log_entry)

        if log_accumulator is not None:
            log_accumulator.extend(logs)
        else:
            if batch_log_path and query_id:
                filename = batch_log_path / f"tool_calls_{query_id}.json"
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = self.log_path / f"tool_calls_{timestamp}.json"
            with open(filename, "w") as f:
                json.dump(logs, f, indent=4)

    def run(
        self, 
        queries: List[tuple], 
        model_name: str, 
        num_iterations: int = 1
    ) -> List[dict]:
        """
        Process queries with iterative ACE reflection and curation.

        Args:
            queries: List of (query, query_id, function_call_name) tuples.
            model_name: Model name for logging.
            num_iterations: Number of inference+reflection cycles per query.

        Returns:
            List of result dicts with iteration history.
        """
        batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_log_path = self.log_path / batch_timestamp
        batch_log_path.mkdir(parents=True, exist_ok=True)

        results = []
        log_accumulator = []
        
        for idx, query_item in enumerate(queries):
            if isinstance(query_item, tuple):
                query, query_id, function_call_name = query_item
            else:
                query = query_item
                query_id = None
                function_call_name = None
                
            print(f"\n{'='*60}")
            print(f"Query ID: {query_id} | Query: {query}")
            print(f"Function Call: {function_call_name}")
            print(f"{'='*60}\n")
            
            iteration_history = []
            
            for iteration in range(num_iterations):
                print(f"\n--- Iteration {iteration + 1}/{num_iterations} ---")
                
                # Build prompt with playbook context
                playbook_context = self.playbook.as_prompt()
                prompt = (
                    f"System context:\n{playbook_context}\n\n"
                    f"Answer this question using chain of thought reasoning. "
                    f"Use tools to complement your reasoning.\n"
                    f"Query: {query}"
                )
                messages = [HumanMessage(content=prompt)]
                
                state = {
                    "messages": messages,
                    "query_id": f"{query_id}_iter{iteration}",
                    "batch_log_path": batch_log_path,
                    "original_query": query,
                    "log_accumulator": log_accumulator
                }
                
                max_recursion = 10
                
                # Run workflow
                while True:
                    try:
                        state = self.workflow.invoke(state, {"recursion_limit": max_recursion})
                    except GraphRecursionError:
                        print("Max recursion limit reached.")
                        break
                        
                    last_message = state["messages"][-1]
                    
                    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                        continue
                    break
                
                iteration_result = {
                    "iteration": iteration + 1,
                    "response": last_message.content,
                    "playbook_state": self.playbook.as_prompt(),
                    "timestamp": datetime.now().isoformat()
                }
                iteration_history.append(iteration_result)
                
                print(f"\n[Iteration {iteration + 1}] Response: {last_message.content[:200]}...")
                
                # ACE Reflection (skip after last iteration)
                if iteration < num_iterations - 1:
                    print(f"\n[Iteration {iteration + 1}] Running ACE reflection...")
                    
                    try:
                        # Create sample for ACE
                        sample = Sample(
                            question=query,
                            context=playbook_context,
                            ground_truth=None
                        )
                        
                        # Mock generator output
                        class MockGenOutput:
                            def __init__(self, content):
                                self.final_answer = content
                                self.reasoning = content
                                self.bullet_ids = []
                                self.raw = {}
                        
                        gen_output = MockGenOutput(last_message.content)
                        print("Query", query)
                        print("Gen Output", gen_output)
                        
                        # Reflect
                        reflection = self.reflector.reflect(
                            question=query,
                            generator_output=gen_output,
                            playbook=self.playbook,
                            ground_truth=None,
                            feedback=f"Iteration {iteration + 1} response"
                        )
                        
                        # Curate
                        curator_output = self.curator.curate(
                            reflection=reflection,
                            playbook=self.playbook,
                            question_context=query,
                            progress=f"Iteration {iteration + 1}/{num_iterations}"
                        )
                        
                        # Apply deltas
                        self.playbook.apply_delta(curator_output.delta)
                        
                        print(f"[Iteration {iteration + 1}] Playbook updated.")
                        print(f"  Stats: {self.playbook.stats()}")
                        
                    except Exception as e:
                        print(f"[ERROR] ACE reflection failed: {e}")
            
            results.append({
                "query_id": query_id,
                "query": query,
                "function_call_name": function_call_name,
                "response": iteration_history[-1]["response"],
                "iterations": iteration_history,
                "final_playbook": self.playbook.as_prompt()
            })
            
            if (idx + 1) % 50 == 0:
                partial_filename = batch_log_path / f"tool_calls_partial_{model_name}_{batch_timestamp}_{idx+1}.json"
                with open(partial_filename, "w") as f:
                    json.dump(log_accumulator, f, indent=4)
        
        if log_accumulator:
            batch_filename = batch_log_path / f"tool_calls_batch_{model_name}_{batch_timestamp}.json"
            with open(batch_filename, "w") as f:
                json.dump(log_accumulator, f, indent=4)
        
        playbook_filename = batch_log_path / f"final_playbook_{model_name}_{batch_timestamp}.txt"
        with open(playbook_filename, "w") as f:
            f.write(self.playbook.as_prompt() or "(empty playbook)")
        
        return results
