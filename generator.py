import ollama

def generate_answer(context, question):
    prompt = f"""
Answer only using the provided context.

Context:
{context}

Question:
{question}
"""

    response = ollama.chat(
        model="tinyllama",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]