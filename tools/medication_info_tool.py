from rag_service import retrieve_medical_context


def search_medication_information(query: str) -> str:
    """
    Search approved medical documents for medication information.

    Use this tool when the user asks about a medication,
    its documented purpose, or medication information
    associated with a condition.

    This tool does not prescribe medication.
    """

    if not query or not query.strip():
        return "No medication query was provided."

    search_query = (
        "Medication information, treatment and medicines: "
        + query
    )

    result = retrieve_medical_context(search_query)

    if not result["contexts"]:
        return (
            "I could not find medication information "
            "in the provided medical documents."
        )

    output = [
        "Medication information retrieved from "
        "the approved medical documents:\n"
    ]

    for i, context in enumerate(result["contexts"], start=1):

        output.append(
            f"""
Source {i}
Document: {context['file_name']}

{context['text']}
"""
        )

    output.append(
        "\nDo not interpret this retrieved information "
        "as an individualized prescription."
    )

    return "\n".join(output)