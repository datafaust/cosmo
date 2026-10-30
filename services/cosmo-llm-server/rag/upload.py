import json
import chromadb

with open("cosmo_embeddings.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="cosmo_knowledge"
)

collection.upsert(
    ids=[chunk["id"] for chunk in chunks],
    documents=[chunk["text"] for chunk in chunks],
    embeddings=[chunk["embedding"] for chunk in chunks],
    metadatas=[
        {
            "document_id": chunk["metadata"]["document_id"],
            "section": chunk["metadata"]["section"] or "Introduction"
        }
        for chunk in chunks
    ]
)

print("Stored chunks:", collection.count())