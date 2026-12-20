
from src.retrieval import search_pdf_chunks
from src.generation import build_generation_context , generate_grounded_answer 
def answer_pdf_question(
    question: str,
    collection,
    embedding_model,
    generator,
    k: int = 3,
    max_chars: int = 4000,
    max_new_tokens: int = 256
) -> dict:

    results=search_pdf_chunks(collection=collection,question=question,k=k,model=embedding_model)
    context=build_generation_context(results , max_chars=max_chars)
    answer=generate_grounded_answer(question , context , generator ,max_new_tokens)

    return answer
