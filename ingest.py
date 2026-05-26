import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from pypdf import PdfReader

load_dotenv()

DATA_DIR = Path("data/raw")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "campus_knowledge"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def read_txt(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def load_documents():
    documents = []

    for file_path in DATA_DIR.glob("*"):
        if file_path.suffix.lower() == ".txt":
            text = read_txt(file_path)
        elif file_path.suffix.lower() == ".pdf":
            text = read_pdf(file_path)
        else:
            continue

        documents.append({
            "filename": file_path.name,
            "text": text
        })

    return documents


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk.strip())

        start += chunk_size - overlap

    return chunks


def get_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def main():
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    documents = load_documents()

    if not documents:
        print("No documents found in data/raw.")
        return

    ids = []
    texts = []
    embeddings = []
    metadatas = []

    for doc in documents:
        chunks = chunk_text(doc["text"])

        for index, chunk in enumerate(chunks):
            ids.append(str(uuid.uuid4()))
            texts.append(chunk)
            embeddings.append(get_embedding(chunk))
            metadatas.append({
                "source": doc["filename"],
                "chunk_index": index
            })

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Done. Added {len(texts)} chunks to ChromaDB.")


if __name__ == "__main__":
    main()