from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from google.cloud import firestore
from langchain_google_firestore import FirestoreChatMessageHistory

load_dotenv()

print(os.getenv("FIREBASE_PROJECT_ID"))

db = firestore.Client(project=os.getenv("FIREBASE_PROJECT_ID"))


session_id = input("Enter session ID: ")
if not session_id:
    session_id = "default_session"

chat = FirestoreChatMessageHistory(
    session_id=session_id,
    collection="sessions",
    client=db,
)

gemini_model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
if not chat.messages:
    chat.add_message(
        SystemMessage(
            "You are a helpful assistant that helps me solve common problems in my daily life."
        ),
    )

print("Welcome to the AI Assistant. Type 'exit' to quit.")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Exiting the AI Assistant. Goodbye!")
        break

    chat.add_user_message(HumanMessage(user_input))
    response = gemini_model.invoke(chat.messages)
    print(f"AI: {response.content}")

    chat.add_ai_message(AIMessage(response.content))
