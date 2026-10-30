import json
import tiktoken

encoder = tiktoken.get_encoding("cl100k_base")

with open("cosmo_extracted.json", "r", encoding="utf-8") as f:
    data = json.load(f)

total_tokens = 0

for item in data:
    text = item["text"]

    token_count = len(encoder.encode(text))

    item["metadata"]["token_count"] = token_count

    total_tokens += token_count

    print(
        f"Block {item['metadata']['block_index']:>2} | "
        f"{item['metadata']['type']:<10} | "
        f"{token_count:>4} tokens | "
        f"{text[:55]}"
    )

print(f"\nTotal content tokens: {total_tokens}")

counts = [
    item["metadata"]["token_count"]
    for item in data
]

print("Total tokens:", sum(counts))
print("Largest block:", max(counts))
print("Smallest block:", min(counts))
print("Average block:", round(sum(counts) / len(counts), 1))

from collections import defaultdict

section_tokens = defaultdict(int)

for item in data:
    section = item["metadata"]["section"] or "Document Introduction"

    section_tokens[section] += item["metadata"]["token_count"]

for section, count in section_tokens.items():
    print(f"{section}: {count} tokens")