import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone


# ============================================================
# 1. Load environment variables
# ============================================================

load_dotenv()


# ============================================================
# 2. Get API keys
# ============================================================

gemini_api_key = os.getenv("GEMINI_API_KEY")
pinecone_api_key = os.getenv("PINECONE_API_KEY")


if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set in .env file")


if not pinecone_api_key:
    raise ValueError("PINECONE_API_KEY is not set in .env file")


# ============================================================
# 3. Create Gemini Client
# ============================================================

client = genai.Client(
    api_key=gemini_api_key
)


# ============================================================
# 4. Create Pinecone Client
# ============================================================

pc = Pinecone(
    api_key=pinecone_api_key
)


# ============================================================
# 5. Connect to Pinecone Index
# ============================================================

index_name = "employee-policy"

index = pc.Index(index_name)


# ============================================================
# 6. Ask Question
# ============================================================

def ask_question(question):

    # --------------------------------------------------------
    # Generate embedding for user's question
    # --------------------------------------------------------

    response = client.models.embed_content(

        model="gemini-embedding-001",

        contents=question,

        config=types.EmbedContentConfig(
            output_dimensionality=1536
        )
    )


    # --------------------------------------------------------
    # Get query embedding
    # --------------------------------------------------------

    query_embedding = response.embeddings[0].values


    print(
        f"Query embedding dimension: "
        f"{len(query_embedding)}"
    )


    # --------------------------------------------------------
    # Search Pinecone
    # --------------------------------------------------------

    search_results = index.query(

        vector=query_embedding,

        top_k=5,

        include_metadata=True
    )


    # --------------------------------------------------------
    # Extract relevant chunks
    # --------------------------------------------------------

    context = ""


    for match in search_results["matches"]:

        score = match["score"]

        text = match["metadata"].get(
            "text",
            ""
        )

        context += (
            f"\n\nRelevance Score: {score}\n"
            f"{text}"
        )


    # --------------------------------------------------------
    # Create prompt for Gemini
    # --------------------------------------------------------

    prompt = f"""
You are an employee policy assistant.

Answer the user's question using the employee
policy information provided below.

EMPLOYEE POLICY INFORMATION:
{context}

USER QUESTION:
{question}

Instructions:

1. Answer using the provided employee policy information.
2. Do not invent information.
3. Give a clear and concise answer.
4. If the information is not available in the
   retrieved policy information, say:

"The information is not available in the
provided employee policy document."

Answer:
"""


    # --------------------------------------------------------
    # Generate final answer using Gemini
    # --------------------------------------------------------

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text


# ============================================================
# 7. Main Program
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nAsk a question: "
    )


    answer = ask_question(
        question
    )


    print("\n========================================")

    print("ANSWER")

    print("========================================")

    print(answer)

    print("========================================")
