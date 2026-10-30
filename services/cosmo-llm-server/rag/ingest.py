# the standard for now
# {
#   "id": "cosmo_motor_tests_chunk_004",
#   "content": "Motor Characterization > Results\n\n| PWM | Left RPM | Right RPM |\n|---|---|---|\n| 100 | 42 | 45 |",
#   "metadata": {
#     "document_id": "cosmo_motor_tests",
#     "source_file": "Cosmo_Motor_Tests.docx",
#     "section": "Motor Characterization > Results",
#     "content_type": "table",
#     "chunk_index": 4,
#     "table_id": "table_001",
#     "previous_chunk_id": "cosmo_motor_tests_chunk_003",
#     "next_chunk_id": "cosmo_motor_tests_chunk_005"
#   }
# }

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
import json

document_id = "cosmo_motor_tests"

doc = Document(
    "knowledge/Cosmo_v5_Encoder_Motor_Characterization_Summary_Oct2026 (1).docx"
)

data = []

for index, block in enumerate(doc.iter_inner_content()):

    if isinstance(block, Paragraph):

        data.append({
            "id": f"{document_id}_block_{index}",
            "text": block.text,
            "metadata": {
                "document_id": document_id,
                "block_index": index,
                "type": "paragraph",
                "style": block.style.name
            }
        })

    elif isinstance(block, Table):

        table_data = []

        for row in block.rows:
            row_data = [cell.text for cell in row.cells]
            table_data.append(row_data)

        data.append({
            "id": f"{document_id}_block_{index}",
            "text": "\n".join(
                " | ".join(row) for row in table_data
            ),
            "table": table_data,
            "metadata": {
                "document_id": document_id,
                "block_index": index,
                "type": "table"
            }
        })

current_section = None

for item in data:

    metadata = item["metadata"]

    if metadata.get("style") == "Heading 1":
        current_section = item["text"]

    metadata["section"] = current_section


source_file = (
    "Cosmo_v5_Encoder_Motor_Characterization_Summary_Oct2026 (1).docx"
)

def prepare_for_chunking(data, source_file):
    cleaned = []

    for item in data:

        # Ignore empty blocks
        if not item["text"].strip():
            continue

        # Add source information
        item["metadata"]["source_file"] = source_file

        # Validate basic structure
        assert item["metadata"]["type"] in ("paragraph", "table")

        cleaned.append(item)

    return cleaned

data = prepare_for_chunking(data, "Cosmo_v5_Encoder_Motor_Characterization_Summary_Oct2026 (1).docx")

with open("cosmo_extracted.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)