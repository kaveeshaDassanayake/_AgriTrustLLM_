import os
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "llama-3.3-70b-versatile"


def get_baseline_answer(query: str) -> dict:
    system_prompt = (
        "You are an agricultural advisory assistant. "
        "Answer the user's question about crop management, diseases, pests, "
        "fertilizers, or farming practices. Be concise and factual. "
        "If you are unsure, say so clearly rather than guessing."
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            max_tokens=400,
            temperature=0.3
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Error generating response: {str(e)}"

    return {
        "mode": "BASELINE",
        "query": query,
        "answer": answer
    }