from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

gemini_model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

messages = [
    (
        "system",
        "You are a helpful assistant that helps translate text from English to Hyderbadi.",
    ),
    ("human", "I love programming."),
]


response = gemini_model.invoke(messages)

print(response.content)
