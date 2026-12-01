from typing import TypedDict

from langgraph.graph import StateGraph
from langchain_core.prompts import PromptTemplate


class MiniAgentState(TypedDict):
    """Shared state passed between nodes in the graph."""

    input: str  # The user's original message
    modified: str  # The message after being uppercased
    output: str  # The final formatted response


class MiniAgent:
    """A small two-step LangGraph agent: uppercase the input, then wrap it."""

    def __init__(self):
        # Template used to wrap the uppercased text in the final output
        self.final_prompt = PromptTemplate.from_template(">>> {text} <<<")
        # Compile the graph once at construction time
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build and compile the graph: shoutify -> finalize."""
        builder = StateGraph(MiniAgentState)
        builder.add_node("shoutify", self._shoutify)
        builder.add_node("finalize", self._finalize)
        # Execution starts at "shoutify", then flows into "finalize"
        builder.set_entry_point("shoutify")
        builder.add_edge("shoutify", "finalize")
        builder.set_finish_point("finalize")
        return builder.compile()

    def _shoutify(self, state: MiniAgentState) -> MiniAgentState:
        """Uppercase the input and store it in the 'modified' field."""
        return {**state, "modified": state["input"].upper()}

    def _finalize(self, state: MiniAgentState) -> MiniAgentState:
        """Wrap the modified text with the template and store it as output."""
        output = self.final_prompt.format(text=state["modified"])
        return {**state, "output": output}

    def run(self, user_input: str) -> MiniAgentState:
        """Run the agent on a user message and return the final state."""
        return self.graph.invoke(
            {"input": user_input, "modified": "", "output": ""}
        )
