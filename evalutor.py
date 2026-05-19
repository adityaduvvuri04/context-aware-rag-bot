import os
from dotenv import load_dotenv
from groq import Groq

# Groq API Key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Create client
client = Groq(api_key=GROQ_API_KEY)

# =========================
# INPUTS
# =========================

question = """
What is the grievance redressal mechanism?
"""

context = """
Foreign Higher Educational Institutions shall have a mechanism to address students’ grievances.
Students may appeal to the Commission if grievances are unresolved.
"""

answer = """
Foreign institutions must provide grievance handling mechanisms,
and students can appeal to the Commission.
"""

# =========================
# EVALUATION PROMPT
# =========================

prompt = f"""
You are an AI evaluator.

Evaluate the following answer based ONLY on the provided context.

Question:
{question}

Context:
{context}

Answer:
{answer}

Evaluate:
1. Is the answer relevant?
2. Is it grounded in context?
3. Is there hallucination?
4. Give score out of 10.

Return format:

Relevance:
Grounded:
Hallucination:
Score:
Feedback:
"""

# =========================
# LLM RESPONSE
# =========================

response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# Print evaluation
print(response.choices[0].message.content)