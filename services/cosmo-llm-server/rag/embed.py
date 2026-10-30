import json
import ollama

with open("cosmo_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [chunk["text"] for chunk in chunks]

response = ollama.embed(
    model="nomic-embed-text",
    input=texts
)

for chunk, vector in zip(chunks, response["embeddings"]):
    chunk["embedding"] = vector

with open("cosmo_embeddings.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f)