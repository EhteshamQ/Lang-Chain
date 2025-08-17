from dotenv import load_dotenv
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import os


load_dotenv()
current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_dir = os.path.join(current_dir, "db", "all_chroma_db")

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
db = Chroma(persist_directory=persistent_dir, embedding_function=embeddings)


query = "Where does the story of the dracula take place?"

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 10, "score_threshold": 0.6},
)
relevant_docs = retriever.invoke(query)

print("Relevant Documents:")
for doc in relevant_docs:
    print(
        f"Document: {doc.page_content}... \n"
    )  # Print first 100 characters of each document
    if doc.metadata:
        print("source : " + doc.metadata.get("source", "No source metadata") + "\n")
