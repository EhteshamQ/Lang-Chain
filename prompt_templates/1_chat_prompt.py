from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

gemini_model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

template = 'Write a {tone} {language} poem about "{topic}".'

chat_prompt = ChatPromptTemplate.from_template(template)

promt = chat_prompt.invoke({"tone": "funny", "language": "English", "topic": "cats"})

response = gemini_model.invoke(promt)

print(response.content)

messages = [
    ("system", "You are a expert in {language}."),
    ("human", 'Write a poem about {topic} in {language}".'),
]

chat_prompt = ChatPromptTemplate.from_messages(messages)
promt = chat_prompt.invoke({"language": "Urdu", "topic": "cats"})

response = gemini_model.invoke(promt)
print(response.content)
