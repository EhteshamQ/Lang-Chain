from langchain_chroma import Chroma
from langchain_google_genai.embeddings import GoogleGenerativeAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()


current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_dir = os.path.join(current_dir, "db", "all_chroma_db")
books_dir = os.path.join(current_dir, "docs")
db_dir = os.path.join(current_dir, "db")

if not os.path.exists(books_dir):
    raise FileNotFoundError(f"Books directory not found: {books_dir}")

if not os.path.exists(persistent_dir):
    print("Initializing Vector Store Directory")

    # Load and add documents to the vector store
    files = [f for f in os.listdir(books_dir) if f.endswith(".txt")]

    print("Vector Store Initialized and Documents Added")

    documents = []
    for file in files:
        print(f"Loading file: {file}")
        file_path = os.path.join(books_dir, file)
        loader = TextLoader(file_path=file_path, encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata = {"source": file}
            documents.append(doc)

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=75)
    docs = text_splitter.split_documents(documents)

    print("Documents Split and Created")
    print(f"Number of chunks: {len(docs)}")
    print(f"Sample Chunk: {docs[0].page_content[:100]}")

    # Creating Embeddings & Vector Store
    print("Creating Vector Embeddings")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    db = Chroma.from_documents(docs, embeddings, persist_directory=persistent_dir)
    print("Vector Store Created and Persisted")
else:
    print("Using Existing Vector Store Directory")
