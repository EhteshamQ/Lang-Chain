from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

messages = [
    (
        "system",
        "You are a wonderful assistant that helps me find subject related information.",
    ),
    ("human", "What is the best way to learn {topic}?"),
]

prompt = ChatPromptTemplate.from_messages(messages)


# LCEL - Langchain Expression Language
chain = prompt | llm | StrOutputParser()

res = chain.invoke({"topic": "Occipital Neuralgia", "subject": "Health"})

print(res)
