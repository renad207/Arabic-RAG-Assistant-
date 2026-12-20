from src.retrieval import retrieve
from src.generation import answer_with_sources
from src.verified_cache import get_cached_answer


def answer_question(question):
    """
    Process a question using verified cache first,
    then the normal RAG pipeline if no cache entry exists.
    """

    if not isinstance(question, str):
        question = ""

    question = question.strip()

    if not question:
        return {
            "answer": "من فضلك اكتبي سؤالًا أولًا.",
            "sources": []
        }

    # Step 1: Check verified answer cache
    cached_result = get_cached_answer(question)

    if cached_result is not None:
        return cached_result

    # Step 2: Retrieve relevant passages
    retrieved_passages = retrieve(question, top_k=3)

    # Step 3: Generate the answer and identify cited sources
    result = answer_with_sources(
        question,
        retrieved_passages,
        top_k=3
    )

    # Step 4: Return the answer and its cited sources
    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }
