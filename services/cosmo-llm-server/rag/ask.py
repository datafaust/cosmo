"""Interactive command-line test of Cosmo retrieval augmented generation."""

import argparse

from rag import CosmoRAG


def main():
    parser = argparse.ArgumentParser(description="Ask questions about Cosmo's motor tests")
    parser.add_argument("--db", default="./chroma_db", help="Chroma database directory")
    parser.add_argument("--collection", default="cosmo_knowledge")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--chat-model", default="llama3.2:3b")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    try:
        rag = CosmoRAG(
            db_path=args.db,
            collection_name=args.collection,
            ollama_host=args.ollama_host,
            embedding_model=args.embed_model,
            chat_model=args.chat_model,
        )
    except Exception as exc:
        print(f"Could not open Chroma collection: {exc}")
        return

    print(f"Loaded {rag.collection.count()} chunks from {args.collection!r}.")
    print("Ask about Cosmo's motors. Enter 'quit' or 'exit' to stop.\n")

    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        try:
            answer, matches = rag.answer(question, top_k=args.top_k)
        except Exception as exc:
            print(f"Request failed: {exc}\n")
            continue

        print(f"\nAnswer:\n{answer}\n")
        print("Retrieved chunks (smaller distance = closer match):")
        for match in matches:
            section = match["metadata"].get("section") or "Introduction"
            print(f"  {match['id']} | {section} | distance={match['distance']:.4f}")
        print()


if __name__ == "__main__":
    main()
