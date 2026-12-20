
import re


SOURCE_ID_PATTERN = re.compile(r"S[1-9]\d*")
CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


def validate_rag_citations(
    answer_data: dict,
    context_data: dict
) -> dict:
    """
    Validate citations in a generated RAG answer.

    Returns:
        {
            "valid": bool,
            "cited_source_ids": list[str],
            "invalid_source_ids": list[str],
            "verified_sources": list[dict],
            "has_citations": bool,
            "issues": list[str]
        }
    """

    # 1. Validate input dictionaries
    if not isinstance(answer_data, dict):
        raise ValueError("answer_data must be a dictionary.")

    if not isinstance(context_data, dict):
        raise ValueError("context_data must be a dictionary.")

    if not isinstance(answer_data.get("answer"), str):
        raise ValueError("answer must be a string.")

    if not isinstance(answer_data.get("abstained"), bool):
        raise ValueError("abstained must be a boolean.")

    if not isinstance(context_data.get("context"), str):
        raise ValueError("context must be a string.")

    if not isinstance(context_data.get("sources"), list):
        raise ValueError("sources must be a list.")

    answer = answer_data["answer"].strip()
    abstained = answer_data["abstained"]
    context_text = context_data["context"]

    # 2. Build and validate source registry
    source_registry = {}

    required_fields = {
        "source_id",
        "chunk_id",
        "document_id",
        "filename",
        "page"
    }

    for src in context_data["sources"]:

        if not isinstance(src, dict):
            raise ValueError("Each source must be a dictionary.")

        if not required_fields.issubset(src.keys()):
            raise ValueError("Missing source metadata.")

        sid = src["source_id"]

        if (
            not isinstance(sid, str)
            or not SOURCE_ID_PATTERN.fullmatch(sid)
        ):
            raise ValueError(f"Invalid source ID: {sid!r}")

        if sid in source_registry:
            raise ValueError(f"Duplicate source ID: {sid}")

        for field in ("chunk_id", "document_id", "filename"):
            value = src[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Invalid source metadata: {field}"
                )

        page = src["page"]

        if (
            not isinstance(page, int)
            or isinstance(page, bool)
            or page <= 0
        ):
            raise ValueError("Page must be a positive integer.")

        source_registry[sid] = dict(src)

    # 3. Extract and deduplicate citations
    raw_citations = CITATION_PATTERN.findall(answer)

    cited_source_ids = list(dict.fromkeys(raw_citations))

    has_citations = len(cited_source_ids) > 0

    # 4. Validate citation references
    verified_sources = []
    invalid_source_ids = []
    issues = []

    for cid in cited_source_ids:

        # Reject S0, S01, etc.
        if not SOURCE_ID_PATTERN.fullmatch(cid):
            invalid_source_ids.append(cid)
            issues.append(f"Invalid citation identifier: [{cid}]")
            continue

        # Verify source exists in registry
        if cid not in source_registry:
            invalid_source_ids.append(cid)
            issues.append(f"Unknown citation: [{cid}]")
            continue

        # Verify the source appears as an evidence header
        # with the matching filename and page.
        source = source_registry[cid]

        header_pattern = (
            rf"(?m)^\[{re.escape(cid)}\]"
            rf"[ \t]+filename={re.escape(source['filename'])}"
            rf"[ \t]*\|[ \t]*page={source['page']}"
            rf"(?=[ \t]*\||[ \t]*$)"
        )

        if not re.search(header_pattern, context_text):
            invalid_source_ids.append(cid)
            issues.append(
                f"Citation [{cid}] does not match "
                "an evidence block in the context."
            )
            continue

        verified_sources.append(dict(source))

    # 5. Handle empty answers and abstention
    if not answer:
        issues.append("Generated answer is empty.")

    elif abstained:
        if has_citations:
            issues.append(
                "Abstained answers must not contain citations."
            )

    else:
        if not context_text.strip() or not source_registry:
            issues.append(
                "Non-abstained answer has no supporting context."
            )

        if not has_citations:
            issues.append(
                "Non-abstained answer has no citations."
            )

    # 6. Return structured validation report
    return {
        "valid": len(issues) == 0,
        "cited_source_ids": cited_source_ids,
        "invalid_source_ids": invalid_source_ids,
        "verified_sources": verified_sources,
        "has_citations": has_citations,
        "issues": issues
    }
