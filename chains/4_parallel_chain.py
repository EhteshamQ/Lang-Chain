from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

messages = [
    (
        "system",
        "You are a wonderful assistant that helps me find {subject} related information.",
    ),
    ("human", "Give a detailed summary of {topic}"),
]

prompt = ChatPromptTemplate.from_messages(messages)


def combine_responses(response: dict):
    return f"Pros: {response['branches']['pros']}\nCons: {response['branches']['cons']}"


chain = (
    prompt
    | llm
    | StrOutputParser()
    | RunnableParallel(
        branches={
            "pros": RunnableLambda(
                lambda response: f"Process all the Pros from the below response: {response}"
            )
            | llm
            | StrOutputParser(),
            "cons": RunnableLambda(
                lambda response: f"Process all the Cons from the below Response: {response}"
            )
            | llm
            | StrOutputParser(),
        }
    )
    | RunnableLambda(combine_responses)
    | RunnableLambda(
        lambda response: f"From the below summary, Let me know if this is a good thing or bad:\n{response}"
    )
    | llm
    | StrOutputParser()
)

response = chain.invoke({"topic": "Aritificial Intelligence", "subject": "Technology"})

print(response)
