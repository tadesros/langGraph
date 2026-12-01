from echo_agent import EchoAgent

# Create the agent (builds and compiles the graph)
agent = EchoAgent()

# Simple interactive loop: read input, echo it back, repeat until the user exits
while True:
    user_input = input("Say something (or 'exit'): ")

    # Typing "exit" (any case) ends the session
    if user_input.lower() == "exit":
        break

    # Run the graph and print the echoed response
    result = agent.run(user_input)
    print("EchoAgent:", result["output"])
