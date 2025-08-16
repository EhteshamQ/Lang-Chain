from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableLambda, RunnableSequence
from langchain_core.messages import BaseMessage


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

messages = [
    (
        "system",
        "You are a wonderful assistant that helps me find {subject} related information.",
    ),
    ("human", "What is the best way to learn {topic}?"),
]

prompt = ChatPromptTemplate.from_messages(messages)


def runnable_prompt(topic: dict):
    return prompt.format_prompt(**topic)


def runnable_llm(prompt: ChatPromptValue):
    print("Invoking LLM...")
    return llm.invoke(prompt.to_messages())


def get_output(response: BaseMessage):
    print("Parsing output...")
    return response.content


format_prompt = RunnableLambda(runnable_prompt)
llm_runnable = RunnableLambda(runnable_llm)
output_parser = RunnableLambda(get_output)

chain = RunnableSequence(first=format_prompt, middle=[llm_runnable], last=output_parser)

print(chain)

response = chain.invoke({"topic": "Occipital Neuralgia", "subject": "Health"})

print(response)
