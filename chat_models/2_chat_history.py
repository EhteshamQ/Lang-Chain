from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

messages = [
    SystemMessage("You are an AI Expert in Resume Writing."),
    HumanMessage("I need help writing a resume for a software engineering position."),
]

gemini_model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

response = gemini_model.invoke(messages)
print(response.content)
