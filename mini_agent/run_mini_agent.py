from mini_agent import MiniAgent

# Create the agent (builds and compiles the graph)
agent = MiniAgent()

# Simple interactive loop: read input, run the agent, repeat until the user exits
while True:
    user_input = input("Say something (or 'exit'): ")

    # Typing "exit" (any case) ends the session
    if user_input.lower() == "exit":
        break

    # Run the graph (uppercase, then wrap) and print the final output
    result = agent.run(user_input)
    print("MiniAgent Output:", result["output"])
