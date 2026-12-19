"""Grounded answer generation with optional Gemini integration."""
import os


def generate_answer(question, retrieved_chunks):
    if not retrieved_chunks:
        return "I couldn't find relevant information in the supplied report."

    context = "\n\n".join(
        f"[Page {item['page']} | Chunk {item['chunk_id']}]\n{item['text']}"
        for item in retrieved_chunks
    )
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return (
            "No GEMINI_API_KEY was found, so here are the most relevant passages "
            "retrieved from the report. Add a Gemini key in your .env file to enable "
            "a synthesized answer.\n\n" + context
        )

    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        prompt = f"""You are an assistant answering questions only from the context below.
If the answer is not in the context, say that the report does not provide it.
Do not invent facts. Cite page numbers in your answer, such as (Page 2).

CONTEXT:
{context}

QUESTION:
{question}

Answer clearly and concisely:"""
        response = client.models.generate_content(model=model, contents=prompt)
        return response.text or "The model did not return an answer."
    except Exception as exc:
        return (
            "Answer generation failed. Showing retrieved report passages instead.\n"
            f"Technical detail: {exc}\n\n{context}"
        )
