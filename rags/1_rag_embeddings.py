from dotenv import load_dotenv
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
import os
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "docs", "Dracula.txt")
persistent_dir = os.path.join(current_dir, "db", "chroma_db")
print(f"File Path: {file_path}")
print(f"Persistent Directory: {persistent_dir}")

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found: {file_path}")

if not os.path.exists(persistent_dir):
    print("Initializing Vector Store Directory")

    # Load the document
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=75)
    docs = text_splitter.split_documents(documents)

    strs = [doc.page_content for doc in docs]

    print("------------ Chunk Informations --------")
    print(f"Number of chunks: {len(docs)}")
    print(f"Sample Chunk: {docs[0].page_content[:100]}")

    print("----- Creating Vector Embeddings -----")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

    print("------ Created Vector Embeddings ------")

    db = Chroma.from_texts(strs, embeddings, persist_directory=persistent_dir)

    print("------ Created Vector Store ------")
else:
    print("Using Existing Vector Store Directory")
    db = Chroma(persist_directory=persistent_dir)
