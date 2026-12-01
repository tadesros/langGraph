from typing import TypedDict

from langgraph.graph import StateGraph
from langchain_core.prompts import PromptTemplate


class EchoState(TypedDict):
    """Shared state passed between nodes in the graph."""

    input: str  # The user's message
    output: str  # The formatted echo response


class EchoAgent:
    """A minimal LangGraph agent that echoes back the user's input."""

    def __init__(self):
        # Template used to build the echo response
        self.prompt = PromptTemplate.from_template("You said: {input}")
        # Compile the graph once at construction time
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build and compile a single-node graph: echo -> end."""
        builder = StateGraph(EchoState)
        builder.add_node("echo", self._echo_node)
        # The same node is both the start and the end of the graph
        builder.set_entry_point("echo")
        builder.set_finish_point("echo")
        return builder.compile()

    def _echo_node(self, state: EchoState) -> EchoState:
        """Format the input with the prompt template and store it as output."""
        message = self.prompt.format(input=state["input"])
        # Preserve existing state and overwrite only the output field
        return {**state, "output": message}

    def run(self, user_input: str) -> EchoState:
        """Run the agent on a user message and return the final state."""
        return self.graph.invoke({"input": user_input, "output": ""})
