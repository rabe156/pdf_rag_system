
def evaluate_retrieval_case(
    retrieved_chunks: list[dict],
    relevant_pages: list[tuple[str, int]],
    k: int
) -> dict:
    """
    Evaluate retrieval quality for one question.

    Returns:
        {
            "precision_at_k": float,
            "recall_at_k": float | None,
            "matched_pages": list[tuple[str, int]],
            "retrieved_count": int
        }
    """

    # 1. Validate inputs
    if not isinstance(retrieved_chunks, list):
        raise ValueError("retrieved_chunks must be a list.")

    if not isinstance(relevant_pages, list):
        raise ValueError("relevant_pages must be a list.")

    if (
        not isinstance(k, int)
        or isinstance(k, bool)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer.")

    # 2. Validate ground-truth pages
    relevant_set = set()

    for item in relevant_pages:

        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(
                "Each relevant page must be a "
                "(document_id, page) tuple."
            )

        document_id, page = item

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise ValueError("Invalid document ID.")

        if (
            not isinstance(page, int)
            or isinstance(page, bool)
            or page <= 0
        ):
            raise ValueError("Invalid page number.")

        relevant_set.add((document_id, page))

    # 3. Select top-k retrieval results
    top_k_chunks = retrieved_chunks[:k]
    retrieved_count = len(top_k_chunks)

    # 4. Initialize tracking structures
    matched_pages = []
    seen_pages = set()

    # 5. Identify unique relevant pages
    for chunk in top_k_chunks:

        if not isinstance(chunk, dict):
            raise ValueError("Each chunk must be a dictionary.")

        if (
            "document_id" not in chunk
            or "page" not in chunk
        ):
            raise ValueError("Missing chunk metadata.")

        document_id = chunk["document_id"]
        page = chunk["page"]

        if (
            not isinstance(document_id, str)
            or not document_id.strip()
        ):
            raise ValueError("Invalid chunk document ID.")

        if (
            not isinstance(page, int)
            or isinstance(page, bool)
            or page <= 0
        ):
            raise ValueError("Invalid chunk page number.")

        page_id = (document_id, page)

        if (
            page_id in relevant_set
            and page_id not in seen_pages
        ):
            matched_pages.append(page_id)
            seen_pages.add(page_id)

    # 6. Calculate Precision@k
    unique_hits = len(matched_pages)

    precision_at_k = float(unique_hits / k)

    # 7. Calculate Recall@k
    if not relevant_set:
        recall_at_k = None
    else:
        recall_at_k = float(
            unique_hits / len(relevant_set)
        )

    # 8. Return evaluation results
    return {
        "precision_at_k": precision_at_k,
        "recall_at_k": recall_at_k,
        "matched_pages": matched_pages,
        "retrieved_count": retrieved_count
    }
