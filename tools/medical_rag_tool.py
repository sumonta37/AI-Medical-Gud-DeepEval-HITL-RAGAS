from rag_service import retrieve_medical_context


def search_medical_documents(question: str) -> str:
    """
    Search the indexed medical documents.

    Use this tool for questions about diseases,
    symptoms, medical conditions, guidelines,
    treatments, and other information contained
    in the medical knowledge base.
    """

    if not question or not question.strip():
        return "No medical question was provided."

    result = retrieve_medical_context(question)

    if not result["contexts"]:
        return (
            "No relevant information was found "
            "in the medical documents."
        )

    output = []

    for i, context in enumerate(result["contexts"], start=1):
        output.append(
            f"""
Source {i}
Document: {context['file_name']}

{context['text']}
"""
        )

    return "\n".join(output)