import json
import operator
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
from typing import List, Dict, Any, TypedDict, Annotated, Optional

from langgraph.graph import StateGraph, END
from langchain_core.messages import AnyMessage, SystemMessage, ToolMessage
from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

_ = load_dotenv()


from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage

def patch_message(msg):
    content = getattr(msg, "content", None)
    # Valid content is a non-empty string OR a non-empty list of content blocks
    # (multimodal messages: text + image_url). Only genuinely empty content
    # (None, "", or []) is replaced — e.g. AIMessages that carry only tool_calls.
    is_valid = (isinstance(content, str) and content != "") or (
        isinstance(content, list) and len(content) > 0
    )
    if not is_valid:
        # Recreate the message with content="Tool call."
        if isinstance(msg, AIMessage):
            return AIMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        elif isinstance(msg, HumanMessage):
            return HumanMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        elif isinstance(msg, ToolMessage):
            return ToolMessage(content="Tool call.", **{k: v for k, v in msg.__dict__.items() if k != "content"})
        else:
            return msg  # default fallback
    return msg

class ToolCallLog(TypedDict):
    """
    A TypedDict representing a log entry for a tool call.

    Attributes:
        timestamp (str): The timestamp of when the tool call was made.
        tool_call_id (str): The unique identifier for the tool call.
        name (str): The name of the tool that was called.
        args (Any): The arguments passed to the tool.
        content (str): The content or result of the tool call.
    """

    timestamp: str
    tool_call_id: str
    name: str
    args: Any
    content: str


class AgentState(TypedDict):
    """
    A TypedDict representing the state of an agent.

    Attributes:
        messages (Annotated[List[AnyMessage], operator.add]): A list of messages
            representing the conversation history. The operator.add annotation
            indicates that new messages should be appended to this list.
    """

    messages: Annotated[List[AnyMessage], operator.add]
    query_id: Optional[Any]
    batch_log_path: Optional[Path]
    original_query: Optional[str]
    log_accumulator: Optional[list] 


class Agent:
    """
    A class representing an agent that processes requests and executes tools based on
    language model responses.

    Attributes:
        model (BaseLanguageModel): The language model used for processing.
        tools (Dict[str, BaseTool]): A dictionary of available tools.
        checkpointer (Any): Manages and persists the agent's state.
        system_prompt (str): The system instructions for the agent.
        workflow (StateGraph): The compiled workflow for the agent's processing.
        log_tools (bool): Whether to log tool calls.
        log_path (Path): Path to save tool call logs.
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
        Initialize the Agent.

        Args:
            model (BaseLanguageModel): The language model to use.
            tools (List[BaseTool]): A list of available tools.
            checkpointer (Any, optional): State persistence manager. Defaults to None.
            system_prompt (str, optional): System instructions. Defaults to "".
            log_tools (bool, optional): Whether to log tool calls. Defaults to True.
            log_dir (str, optional): Directory to save logs. Defaults to 'logs'.
        """
        self.system_prompt = system_prompt
        self.log_tools = log_tools

        if self.log_tools:
            self.log_path = Path(log_dir or "logs")
            self.log_path.mkdir(exist_ok=True)

        # Define the agent workflow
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


        

    def process_request(self, state: AgentState) -> Dict[str, List[AnyMessage]]:
        """
        Process the request using the language model.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            Dict[str, List[AnyMessage]]: A dictionary containing the model's response.
        """
        messages = state["messages"]

        # Ensure all message contents are valid strings
        messages = [patch_message(m) for m in messages]

        if self.system_prompt:
            messages = [SystemMessage(content=self.system_prompt)] + messages
        
        response = self.model.invoke(messages)
        return {"messages": [response]}

    def has_tool_calls(self, state: AgentState) -> bool:
        """
        Check if the response contains any tool calls.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            bool: True if tool calls exist, False otherwise.
        """
        response = state["messages"][-1]
        return len(response.tool_calls) > 0

    def execute_tools(self, state: AgentState) -> Dict[str, List[AnyMessage]]:
        """
        Execute tool calls from the model's response, handling invalid tool calls gracefully.

        Args:
            state (AgentState): The current state of the agent.

        Returns:
            Dict[str, List[AnyMessage]]: A dictionary containing tool execution results.
        """
        tool_calls = getattr(state["messages"][-1], "tool_calls", [])
        results = []

        for call in tool_calls:
            tool_name = call.get("name", "")
            tool_id = call.get("id", None)
            tool_args = call.get("args", {})

            if tool_name not in self.tools:
                print(f"[WARNING] Invalid tool requested: '{tool_name}'")
                # Add an AIMessage (role: 'assistant') stating the error, not a ToolMessage
                results.append(
                    AIMessage(
                        content=f"Tool \"{tool_name}\" is not available to this assistant. Please check your tool name."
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

                # Only valid ToolMessage for valid calls
                results.append(
                    ToolMessage(
                        tool_call_id=tool_id,
                        name=tool_name,
                        args=tool_args,
                        content=str(result),
                    )
                )

        # Only valid ToolMessages are stored in logs (not AIMessage about invalid tool)
        self._save_tool_calls(
            [msg for msg in results if isinstance(msg, ToolMessage)],
            query_id=state.get("query_id"),
            batch_log_path=state.get("batch_log_path"),
            original_query=state.get("original_query"),
            log_accumulator=state.get("log_accumulator"),
        )
        print("Returning to model processing!")
        return {"messages": results}

    def _save_tool_calls(self, tool_calls: List[ToolMessage], query_id: Any = None, batch_log_path: Optional[Path] = None, original_query: Optional[str] = None, log_accumulator: Optional[list] = None) -> None:
        """
        Save tool calls to logs/<timestamp>/tool_calls_<query_id>.json

        Args:
            tool_calls (List[ToolMessage]): List of tool calls to save.
            query_id (Any, optional): Source row id for naming.
            batch_log_path (Path, optional): Path to batch log folder.
        """
        if not self.log_tools:
            return
        # print("batch:::", batch_log_path, query_id)
        if batch_log_path is not None and query_id is not None:
            filename = batch_log_path / f"tool_calls_{query_id}.json"
        else:
            # fallback to legacy style
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.log_path / f"tool_calls_{timestamp}.json"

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
            # if query_id is not None:
            #     log_entry["query_id"] = query_id
            logs.append(log_entry)

        if log_accumulator is not None:
            log_accumulator.extend(logs)
        else:
            with open(filename, "w") as f:
                json.dump(logs, f, indent=4)


    def run(self, queries: List[tuple], model_name: str) -> List[dict]:
        """
        Process a list of (query, query_id) tuples, execute agent loop on each,
        and return a list of results, one per input.

        Args:
            queries: List of tuples, [(query, query_id), ...]
        Returns:
            List of dicts: [{"query_id": ..., "query": ..., "response": ...}, ...]
        """
        from langchain_core.messages import HumanMessage

        # Batch timestamp folder
        batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_log_path = self.log_path / batch_timestamp
        batch_log_path.mkdir(parents=True, exist_ok=True)

        results = []
        log_accumulator = []
        for idx, query_item in enumerate(queries):
            # Unpack (query, query_id)
            if isinstance(query_item, tuple):
                query, query_id, function_call_name = query_item
            else:
                query = query_item
                query_id = None
            print(f"Query ID: {query_id} | Query: {query} | Function Call: {function_call_name}")
            prompt = (
                        "Answer this question correctly using chain of thought reasoning after carefully evaluating choices. "
                        "Rely on tools to improve your reasoning and provide a well-supported final answer whenever appropriate."
                        "Use tools to complement your reasoning."
                        f"Image Path: 'sample.png' Query: {query}"
                    )
            messages = [HumanMessage(content=prompt)]
            # prompt = (
            #     f"Answer this question correctly using chain of thought reasoning and "
            #     "carefully evaluating choices.\n"
            #     f"{question_data['question']}\n{figure_prompt}"
            # )

            state = {
                        "messages": messages,
                        "query_id": query_id,
                        "batch_log_path": batch_log_path,
                        "original_query": query_item,  # not query_item, only the query string, assuming tuple (query, query_id)
                        "log_accumulator": log_accumulator
                    }
            max_iterations = 10  # or other safe upper bound
            # iteration = 0
            while True:
                # print(state)
                try:
                    state = self.workflow.invoke(state, {"recursion_limit": max_iterations})
                except GraphRecursionError:
                    print("Max recursion limit reached in LangGraph invoke, breaking loop.")
                    break
                last_message = state["messages"][-1]
                if hasattr(last_message, "tool_calls") and last_message.tool_calls:
                    # Save tool calls with source row id
                    # print("debug:", query_id, batch_log_path)
                    self._save_tool_calls(last_message.tool_calls, query_id=query_id, batch_log_path=batch_log_path, original_query = query_item, log_accumulator=log_accumulator)
                    # iteration += 1
                    # if iteration >= max_iterations:
                    #     print("Warning: max recursion/iteration limit reached, breaking loop.")
                        # break
                    continue
                break
            
            results.append({
                "query_id": query_id,
                "query": query,
                "response": last_message.content,
            })
            # Save logs every 50 queries (do NOT reset log_accumulator)
            if (idx + 1) % 50 == 0:
                partial_filename = batch_log_path / f"tool_calls_partial_{model_name}_{batch_timestamp}_{idx+1}.json"
                with open(partial_filename, "w") as f:
                    json.dump(log_accumulator, f, indent=4)

        if log_accumulator:
            batch_filename = batch_log_path / f"tool_calls_batch_{model_name}_{batch_timestamp}.json"
            with open(batch_filename, "w") as f:
                json.dump(log_accumulator, f, indent=4)
            
        return results