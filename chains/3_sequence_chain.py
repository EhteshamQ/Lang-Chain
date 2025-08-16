from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

messages = [
    (
        "system",
        "You are the poet of the century, known for your creativity and humor and his love for short poems",
    ),
    ("human", 'Write a poem about {topic}".'),
]

chat_prompt = ChatPromptTemplate.from_messages(messages)

messages = [
    ("human", "Convert this {poem} to a {tone} tone."),
    ("human", "Make it {language}"),
]


def parse_llm_output(response: str):
    return {
        "poem": response,
        "tone": "Funny",  # Assuming the tone is the last word
        "language": "Urdu",  # Assuming the language is the last word
    }


runnable_parse_output = RunnableLambda(parse_llm_output)
tone_prompt = ChatPromptTemplate.from_messages(messages)

chain = (
    chat_prompt
    | llm
    | StrOutputParser()
    | runnable_parse_output
    | tone_prompt
    | llm
    | StrOutputParser()
)

response = chain.invoke({"topic": "cats"})
print(response)
