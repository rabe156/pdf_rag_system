
import numpy as np


def search_pdf_chunks(
    collection,
    question: str,
    model,
    k: int = 3,
    document_id: str | None = None,
    filename: str | None = None,
    page: int | None = None
) -> list[dict]:

    if collection is None:
        raise ValueError("collection cannot be None.")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("query must be a non-empty string.")
    if model is None:
        raise ValueError("model cannot be None.")
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")
    if document_id is not None and (not isinstance(document_id, str) or not document_id.strip()):
        raise ValueError
    if filename is not None and (not isinstance(filename, str) or not filename.strip()):
        raise ValueError("filename filter must be a non-empty string if provided.")
    if page is not None and (not isinstance(page, int) or isinstance(page, bool) or page <= 0):
        raise ValueError("page filter must be a positive integer (>= 1) if provided.")

    total_records=collection.count()
    if total_records==0 :
        return []


    if hasattr(model , "encode_query") :
        embedding=model.encode_query(question , convert_to_numpy=True)
    else : 
        embedding=model.encode(question , convert_to_numpy=True)

    query_em=np.asarray(embedding , dtype=np.float32)

    if query_em.ndim == 2 and query_em.shape[0]==1 :
        query_em=query_em[0]
    if query_em.ndim != 1 or query_em.size == 0 :
        raise ValueError
    if not np.all(np.isfinite(query_em)):
        raise ValueError
    where_filter=None
    condition=[]
    if document_id is not None :
        condition.append({"document_id" : document_id})
    if filename is not None :
        condition.append({"filename" : filename})
    if page is not None :
        condition.append({"page" : page})

    if len(condition) == 1 :
        where_filter=condition[0]
    elif len(condition) >0 :
        where_filter={"$and" : condition}
        
    query_matrix = query_em.reshape(1, -1)
    num_results=min(k,total_records)
    query_kwargs={
        "query_embeddings" : query_matrix.tolist(),
        "n_results" : num_results,
        "include" : ["documents" , "metadatas" , "distances"]
    }
    if where_filter is not None :
        query_kwargs["where"]=where_filter
    results=collection.query(
        **query_kwargs
    )
    ids = results.get("ids") or []
    if not ids or not ids[0] :
        return[]
    chunk_ids =ids[0]
    texts=(results.get("documents") or [[]])[0]
    metadatas=(results.get("metadatas") or [[]])[0]
    distances=(results.get("distances") or [[]])[0]
    results=[]
    for i in range(len(chunk_ids)) :
        meta=metadatas[i]
        dist=distances[i]
        score=1-dist
        results.append({
        "chunk_id": str(chunk_ids[i]),
        "document_id": str(meta.get("document_id", "")),
        "filename": str(meta.get("filename", "")),
        "page": int(meta.get("page", 0)),
        "text": str(texts[i]),
        "distance": dist,
        "score": score,
        })       

    results.sort(key=lambda item:item["distance"] )
    return results
    