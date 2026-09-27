import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone, ServerlessSpec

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
# 5. Pinecone Index Configuration
# ============================================================

index_name = "employee-policy"
dimension = 1536

# ============================================================
# 6. Create Pinecone Index if it doesn't exist
# ============================================================

if not pc.has_index(index_name):

    print(f"Creating Pinecone index: {index_name}")

    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

else:
    print(f"Pinecone index already exists: {index_name}")


# ============================================================
# 7. Connect to Pinecone Index
# ============================================================

index = pc.Index(index_name)


# ============================================================
# 8. Read Employee Policy Document
# ============================================================

file_path = "employee_policy.txt"

with open(
    file_path,
    "r",
    encoding="utf-8"
) as file:

    document = file.read()


print("\nDocument loaded successfully.")


# ============================================================
# 9. Split Document into Chunks
# ============================================================

raw_chunks = document.split("\n\n")


# Remove empty chunks
chunks = [
    chunk.strip()
    for chunk in raw_chunks
    if chunk.strip()
]


print(f"Number of chunks: {len(chunks)}")


# ============================================================
# 10. Generate Embeddings
# ============================================================

vectors = []


for index_number, chunk in enumerate(chunks):

    print(
        f"\nCreating embedding for chunk "
        f"{index_number + 1}/{len(chunks)}..."
    )

    # --------------------------------------------------------
    # Generate Gemini embedding
    # --------------------------------------------------------

    response = client.models.embed_content(

        model="gemini-embedding-001",

        contents=chunk,

        config=types.EmbedContentConfig(
            output_dimensionality=1536
        )
    )


    # --------------------------------------------------------
    # Get embedding values
    # --------------------------------------------------------

    embedding = response.embeddings[0].values


    print(
        f"Embedding dimension: {len(embedding)}"
    )


    # --------------------------------------------------------
    # IMPORTANT:
    # Create a UNIQUE ID for every chunk
    # --------------------------------------------------------

    vector_id = f"chunk-{index_number}"


    # --------------------------------------------------------
    # Create Pinecone vector
    # --------------------------------------------------------

    vectors.append({

        "id": vector_id,

        "values": embedding,

        "metadata": {
            "text": chunk,
            "chunk_id": index_number
        }
    })


# ============================================================
# 11. Upload ALL vectors to Pinecone
# ============================================================

print(
    f"\nUploading {len(vectors)} vectors to Pinecone..."
)


index.upsert(
    vectors=vectors
)


# ============================================================
# 12. Verify Pinecone Record Count
# ============================================================

stats = index.describe_index_stats()


print("\n========================================")
print("PINECONE INGESTION COMPLETED")
print("========================================")

print(
    f"Chunks created     : {len(chunks)}"
)

print(
    f"Vectors uploaded   : {len(vectors)}"
)

print(
    f"Pinecone total     : {stats.total_vector_count}"
)

print(
    "========================================"
)