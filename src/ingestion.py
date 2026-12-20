
import hashlib
from pathlib import Path

import pymupdf


def extract_pdf(pdf_paths: list) -> list[list[dict]]:
    
    if not isinstance(pdf_paths, list) or not pdf_paths:
        raise ValueError("pdf_paths must be a non-empty list.")

    file_records = []
    seen_documents = set()

    for doc_path in pdf_paths:

        if not isinstance(doc_path, (str, Path)):
            raise ValueError("Invalid PDF path.")

        if not str(doc_path).strip():
            raise ValueError("PDF path cannot be empty.")


        path = Path(doc_path).expanduser().resolve()

        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected PDF file: {path}")

        document_id = hashlib.sha256(
            str(path).encode("utf-8")
        ).hexdigest()[:24]

        if document_id in seen_documents:
            raise ValueError("Duplicate document in input.")

        seen_documents.add(document_id)

        document_records = []

        with pymupdf.open(str(path)) as doc:
            for page_num, page in enumerate(doc, start=1):

                text = page.get_text(
                    "text",
                    sort=True
                ).strip()

                if not text:
                    continue

                document_records.append({
                    "document_id": document_id,
                    "filename": path.name,
                    "page": page_num,
                    "text": text,
                })

        file_records.append(document_records)

    return file_records


def chunk_by_tokens(
    records: list[list[dict]],
    tokenizer,
    max_tokens: int = 128,
    overlap: int = 20
) -> list[list[dict]]:

    if (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens <= 0
    ):
        raise ValueError("max_tokens must be a positive integer.")

    if (
        not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or not (0 <= overlap < max_tokens)
    ):
        raise ValueError(
            "overlap must satisfy 0 <= overlap < max_tokens."
        )

    if not isinstance(records, list):
        raise ValueError("records must be a list.")

    if tokenizer is None or not callable(
        getattr(tokenizer, "encode", None)
    ):
        raise ValueError("A valid tokenizer is required.")

    chunks = []
    step = max_tokens - overlap

    for document_records in records:

        if not isinstance(document_records, list):
            raise ValueError(
                "Each document must contain a list of pages."
            )

        chunk_by_file = []


        for page in document_records:

            if not isinstance(page, dict):
                raise ValueError("Invalid page record.")

            required_fields = {
                "document_id", "filename", "page", "text"
            }

            if not required_fields.issubset(page):
                raise ValueError("Missing page metadata.")

            document_id = page["document_id"]
            filename = page["filename"]
            page_number = page["page"]
            text = page["text"]

            if (
                not isinstance(document_id, str)
                or not document_id.strip()
                or not isinstance(filename, str)
                or not filename.strip()
            ):
                raise ValueError("Invalid document metadata.")

            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number < 1
            ):
                raise ValueError("Invalid page number.")

            if not isinstance(text, str):
                raise ValueError("Page text must be a string.")

            if not text.strip():
                continue


            token_ids = tokenizer.encode(
                text,
                add_special_tokens=False
            )

            num_tokens = len(token_ids)

            if num_tokens == 0:
                continue


            for chunk_index, start in enumerate(
                range(0, num_tokens, step)
            ):

                end = min(
                    start + max_tokens,
                    num_tokens
                )

                token_window = token_ids[start:end]

                chunk_text = tokenizer.decode(
                    token_window,
                    skip_special_tokens=True
                )

                chunk_id = (
                    f"{document_id}"
                    f"_p{page_number}"
                    f"_c{chunk_index}"
                )


                chunk_by_file.append({
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "filename": filename,
                    "page": page_number,
                    "text": chunk_text,
                    "token_ids": token_window,
                    "token_count": len(token_window),
                    "start_token": start,
                    "end_token": end,
                })

                if end >= num_tokens:
                    break

        chunks.append(chunk_by_file)

    return chunks
