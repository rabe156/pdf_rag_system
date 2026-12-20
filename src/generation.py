
def build_generation_context(
    retrieved_chunks: list[dict],
    max_chars: int = 4000
) -> dict:

    if not isinstance(retrieved_chunks , list) : 
        raise ValueError
    if not isinstance(max_chars , int) or max_chars <= 0 or isinstance(max_chars, bool) :
        raise ValueError
    if len(retrieved_chunks) == 0 :
        return {"context" :"" ,"sources" : [] }

    context_blocks=[]
    sources=[]
    current_length=0
    sid=1
    seen=set()
    required_fields={"chunk_id" ,"document_id", "text" , "filename" , "page"}
    for chunk in retrieved_chunks :
        if not isinstance(chunk , dict ) or chunk is None : 
            raise ValueError
        missing=required_fields-chunk.keys() 
        if missing :
            raise ValueError
        chunk_id=str(chunk["chunk_id"]).strip()
        text=str(chunk["text"]).strip()

        if not chunk_id or chunk_id in seen :
            continue
        if not text :
            continue
        
        
        sequential=f"S{sid}"
        filename=str(chunk["filename"]).strip()
        page=chunk["page"]
        if not filename or not page :
            raise ValueError
        if not isinstance(page , int) or isinstance(page , bool) or page<=0 :
            raise ValueError
        block=f"[{sequential}] filename={filename}| page={page} | chunk_id={chunk_id}\n{text}"
        sep_length=2 if context_blocks else 0
        added_len=len(block)+sep_length

        if current_length+added_len > max_chars :
            continue
        seen.add(chunk_id)
        sid=sid+1
        current_length+=added_len
        context_blocks.append(block)
        sources.append({
            "source_id": sequential,
            "chunk_id": chunk_id,
            "document_id" : str(chunk["document_id"]).strip(),
            "filename": filename,
            "page": page,
        })

    context="\n\n".join(context_blocks)
    return {
        "context" : context,
        "sources" : sources
    }

