from llm_responder_agent import LLMResponderAgent

# Create the agent (builds the graph and connects to the local Ollama model)
agent = LLMResponderAgent()

# Simple interactive loop: read a question, get the LLM's answer, repeat until exit
while True:
    user_input = input("Ask something (or 'exit'): ")

    # Typing "exit" (any case) ends the session
    if user_input.lower() == "exit":
        break

    # Run the graph and print the model's response
    result = agent.run(user_input)
    print("\nLLMResponder Output:")
    print(result["llm_response"])
