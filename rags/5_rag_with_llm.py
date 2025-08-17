from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import os


load_dotenv()
current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_dir = os.path.join(current_dir, "db", "all_chroma_db")

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
db = Chroma(persist_directory=persistent_dir, embedding_function=embeddings)


query = "What happened to Dracula's beloved??"

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 10, "score_threshold": 0.6},
)
relevant_docs = retriever.invoke(query)

llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

messages = [
    ("system", "You are a helpful assistant."),
    (
        "human",
        "Here are some of the relevant documents that might be helpful for the question "
        + query
        + "Documents \n"
        + "\n".join([doc.page_content for doc in relevant_docs])
        + "\n\n"
        + "Answer the question based on the documents provided. If you don't know the answer, just respond that you don't know, without making up an answer.",
    ),
]


response = llm.invoke(messages)

print("Response from LLM:")
print(response.content)
