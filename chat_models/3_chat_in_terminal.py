from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

messages: list[BaseMessage] = [
    SystemMessage(
        "You are a helpful assistant that helps me solve common problems in my daily life."
    ),
]

gemini_model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

print("Welcome to the AI Assistant. Type 'exit' to quit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Exiting the AI Assistant. Goodbye!")
        break

    messages.append(HumanMessage(user_input))
    response = gemini_model.invoke(messages)
    print(f"AI: {response.content}")
    messages.append(
        AIMessage(response.content)
    )  # Append AI response to the conversation history
