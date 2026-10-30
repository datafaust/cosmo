import json

document_id = "cosmo_motor_tests"

# Load extracted document
with open("cosmo_extracted.json", "r", encoding="utf-8") as f:
    data = json.load(f)

chunks = []
current_section = None
current_blocks = []


def save_chunk():
    if not current_blocks:
        return

    chunks.append({
        "id": f"{document_id}_chunk_{len(chunks)}",
        "text": "\n\n".join(block["text"] for block in current_blocks),
        "metadata": {
            "document_id": document_id,
            "section": current_section,
            "source_block_ids": [
                block["id"] for block in current_blocks
            ]
        }
    })


# Group consecutive blocks by section
for block in data:
    section = block["metadata"]["section"]

    if section != current_section:
        save_chunk()
        current_blocks = []
        current_section = section

    current_blocks.append(block)

# Save the final section
save_chunk()

# Write chunked JSON
with open("cosmo_chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=2, ensure_ascii=False)

print(f"Created {len(chunks)} chunks")