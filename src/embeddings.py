import chromadb
from pathlib import Path
import numpy as np 
from sentence_transformers import SentenceTransformer
def create_vector_collection(db_path  :str , collection_name : str ="pdf_rag" , MODEL_ID= "sentence-transformers/all-MiniLM-L6-v2"):
    if not isinstance(db_path ,(str,Path)) or not str(db_path).strip():
        raise ValueError
    if not isinstance(collection_name, str) or not collection_name.strip() :
        raise ValueError
    if not isinstance(MODEL_ID , str) or not MODEL_ID.strip():
        raise ValueError
    
    storage_path=Path(db_path)
    if storage_path.exists() and not storage_path.is_dir() :
        raise ValueError

    client=chromadb.PersistentClient(path=str(storage_path))
    collection_metadata={
        "embedding_model" :MODEL_ID,
        "purpose" : "pdf_rag"
    }
    collection=client.get_or_create_collection(
        name=collection_name,
        metadata=collection_metadata,
        configuration={"hnsw" : {"space" :"cosine"}},
        embedding_function = None
    )

    current_model=collection.metadata.get("embedding_model")
    if current_model is None or current_model!=MODEL_ID :
        raise ValueError
    return client , collection


def sync_document_chunks(
    collection,
    document_id: str,
    document_chunks: list[dict],
    model,
    batch_size: int = 32
) -> dict:

    if collection is None :
        raise ValueError
    if not isinstance(document_id , str) or not document_id.strip() :
        raise ValueError
    if not isinstance(document_chunks , list) :
        raise ValueError
    if model is None :
        raise ValueError
    if batch_size <= 0 or not isinstance(batch_size , int) :
        raise ValueError
    document_id=document_id.strip()
    incoming=set()
    required_fields={      
    "chunk_id",
      "document_id",
      "filename",
      "page",
      "text",
      "token_count",}
    for chunk in document_chunks :
        if not isinstance(chunk , dict) or chunk is None :
            raise ValueError
        missing=required_fields-chunk.keys() 
        if missing : raise ValueError
        if str(chunk["document_id"]).strip() != document_id :
            raise ValueError
        if str(chunk["chunk_id"]).strip() in incoming :
            raise ValueError
        incoming.add( str(chunk["chunk_id"]))

    existing=collection.get(
        where={"document_id" : document_id }, include=[]
    )
    stored=set(existing.get("ids") or [])
    upserted_count=0
    for start in range(0,len(document_chunks) , batch_size) :
        batch=document_chunks[start : min(start+batch_size , len(document_chunks))]
        ids=[str(item["chunk_id"]) for item in batch]
        texts=[str(item["text"]) for item in batch]
        metadatas=[
            {"document_id" : document_id,
            "filename" :str(item['filename']),
            "page":int(item["page"]),
            "token_count":int(item["token_count"])
            }
            for item in batch
        ]
        if hasattr(model , "encode_document") :
            embeddings=model.encode_document(texts , convert_to_numpy=True)
        else : embeddings=model.encode(texts , convert_to_numpy=True)
        embeddings=np.asarray(embeddings , dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(batch) :
            raise ValueError
        collection.upsert(
            ids=ids ,
            embeddings=embeddings ,
            documents=texts,
            metadatas=metadatas
        )
        upserted_count+=len(batch)
    obsolete=list(stored-incoming)
    deleted_count=0
    if obsolete :
            collection.delete(ids=obsolete)
            deleted_count+=len(obsolete)

    return {
            "upserted_count": upserted_count,
            "deleted_count": deleted_count,
            "collection_count": collection.count(),
        }
