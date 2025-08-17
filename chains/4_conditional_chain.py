from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableBranch


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

# Usecase: Given a Dish name, Find the kind of cuisine and find a similar dish from that cuisine.


messages = [
    (
        "system",
        "You are a helpful assistnat that helps me find information about {dish} and its cuisine.",
    ),
    ("human", "What is this dish : {dish}"),
]

chat_template = ChatPromptTemplate.from_messages(messages)


def make_function_cuisine_in_response(cuisine: str):
    def cusine_in_response(response: str):
        return cuisine in response.lower()

    return cusine_in_response


french_runnable = RunnableLambda(
    lambda response: f"from the french cuisine, find a similar dish related to the dish in this summary: {response}"
)

mughlai_runnable = RunnableLambda(
    lambda response: f"from the mughlai cuisine, find a similar dish related to the dish in this summary: {response}"
)

indian_runnable = RunnableLambda(
    lambda response: f"from the indian cuisine, find a similar dish related to the dish in this summary: {response}"
)

default_runnable = RunnableLambda(
    lambda response: f"find a similar dish related to the dish in this summary: {response}"
)


runnable_branch = RunnableBranch(
    (make_function_cuisine_in_response("french"), french_runnable),
    (make_function_cuisine_in_response("mughlai"), mughlai_runnable),
    (make_function_cuisine_in_response("indian"), indian_runnable),
    default_runnable,
)

chain = (
    chat_template | llm | StrOutputParser() | runnable_branch | llm | StrOutputParser()
)
# response = chain.invoke({"dish": "Chicken Tikka Masala"})
response = chain.invoke({"dish": "Custard"})
print(response)
