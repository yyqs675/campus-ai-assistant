import os
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "campus_knowledge"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def get_embedding(text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def retrieve_context(question: str, top_k: int = 4):
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    question_embedding = get_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    context_blocks = []
    sources = []

    for doc, meta in zip(documents, metadatas):
        source = meta.get("source", "unknown")
        context_blocks.append(f"Source: {source}\nContent: {doc}")
        sources.append(source)

    return "\n\n".join(context_blocks), list(set(sources))


def answer_question(question: str):
    context, sources = retrieve_context(question)

    system_prompt = """
You are a university campus AI assistant.

You must answer using only the provided context.
If the answer is not found in the context, say:
"I could not find confirmed information in the current university knowledge base."

Do not invent policies, deadlines, prices, phone numbers, email addresses, or procedures.

Answer clearly and practically.
At the end, include the sources used.
"""

    user_prompt = f"""
Question:
{question}

Context:
{context}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content

    return answer, sources