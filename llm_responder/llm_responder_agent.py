from typing import TypedDict

from langgraph.graph import StateGraph
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate


class LLMResponderState(TypedDict):
    """Shared state passed between nodes in the graph."""

    input: str  # The user's question
    llm_response: str  # The model's reply


class LLMResponderAgent:
    """A single-node LangGraph agent that answers a query using a local Ollama LLM."""

    def __init__(self):
        # Local Ollama chat model (requires Ollama running with llama3 pulled)
        self.llm = ChatOllama(model="llama3:8b")
        # Template that wraps the user's query with instructions for the model
        self.prompt = PromptTemplate.from_template(
            "You are a helpful assistant. Respond concisely to: {query}"
        )
        # Compile the graph once at construction time
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build and compile a single-node graph: respond -> end."""
        builder = StateGraph(LLMResponderState)
        builder.add_node("respond", self._respond_with_llm)
        # The same node is both the start and the end of the graph
        builder.set_entry_point("respond")
        builder.set_finish_point("respond")
        return builder.compile()

    def _respond_with_llm(self, state: LLMResponderState) -> LLMResponderState:
        """Send the formatted prompt to the LLM and store its reply."""
        prompt_text = self.prompt.format(query=state["input"])
        # .content extracts the plain text from the model's message object
        response = self.llm.invoke(prompt_text).content
        return {**state, "llm_response": response}

    def run(self, user_input: str) -> LLMResponderState:
        """Run the agent on a user message and return the final state."""
        return self.graph.invoke({"input": user_input, "llm_response": ""})
