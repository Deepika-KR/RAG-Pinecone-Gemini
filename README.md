# 🏢 Company RAG Chatbot: Pinecone + Gemini

A simple, beginner-friendly **Retrieval-Augmented Generation (RAG)** chatbot that answers employee questions from a **company policy document**. It's built with the official **Google Gen AI SDK** and the **Pinecone SDK** directly, **without LangChain**, so every step of RAG is easy to see and understand.

> 💬 *"How many paid leaves do I get?"* → the policy text is searched in Pinecone → Gemini answers: *"Employees receive 18 paid leaves per year."*

---

## ✨ Features

- 📄 **Answers from your own documents**: uses `employee_policy.txt` as the knowledge base
- 🧠 **Gemini embeddings**: `gemini-embedding-001` with 1536-dimensional vectors
- 🌲 **Pinecone vector database**: creates a serverless index automatically if one doesn't exist
- 🔍 **Semantic search**: finds the top 5 most relevant policy sections for each question
- 🛡️ **No made-up answers**: replies *"The information is not available in the provided employee policy document."* when the policy doesn't cover the question
- 🌐 **Two ways to use it**: a Streamlit web app or the command line
- 🧩 **No framework**: plain Python with the Gemini and Pinecone SDKs, great for learning how RAG works

---

## 🏗️ How It Works

### 1️⃣ Ingestion (`ingest.py`, run once)

```
employee_policy.txt ──► Split by paragraph ──► Gemini embeddings ──► Upload to Pinecone
                         (blank lines)          (1536 dimensions)      (index: employee-policy)
```

Each paragraph becomes one chunk and is stored with its original text as metadata.

### 2️⃣ Question Answering (`rag.py` / `app.py`)

```
User question
      │
      ▼
Gemini embedding of the question
      │
      ▼
Pinecone query ──► Top 5 matching chunks (with relevance scores)
      │
      ▼
Prompt = policy context + question
      │
      ▼
Gemini LLM ──► Clear, concise answer
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Python](https://www.python.org/) | Programming language |
| [Google Gen AI SDK](https://pypi.org/project/google-genai/) | Gemini embeddings and answer generation |
| [Pinecone](https://www.pinecone.io/) | Vector database |
| [Streamlit](https://streamlit.io/) | Web interface |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | Loads API keys from `.env` |

---

## 📁 Project Structure

```
RAG-Pinecone-Gemini/
├── app.py                 # Streamlit web interface
├── rag.py                 # Question answering: embed → search → generate (also runs in the terminal)
├── ingest.py              # Creates the Pinecone index and uploads the policy chunks
├── employee_policy.txt    # Knowledge base (company leave policy)
├── requirements.txt       # Python dependencies
├── .gitignore             # Keeps .env and IDE files out of Git
└── .env                   # Your API keys (create this yourself, never commit it!)
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- A [Google Gemini API key](https://aistudio.google.com/app/apikey)
- A [Pinecone account and API key](https://app.pinecone.io/) (the free tier works)

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/RAG-Pinecone-Gemini.git
cd RAG-Pinecone-Gemini
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create a `.env` file

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

### 5. Ingest the policy into Pinecone (run once)

```bash
python ingest.py
```

This creates the `employee-policy` index (1536 dimensions, cosine similarity, AWS `us-east-1`) if it doesn't exist, then uploads the chunks. You'll see a summary like:

```
========================================
PINECONE INGESTION COMPLETED
========================================
Chunks created     : 7
Vectors uploaded   : 7
Pinecone total     : 7
========================================
```

### 6. Ask questions

**🌐 Web app**

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**.

**💻 Command line**

```bash
python rag.py
```

---

## 💡 Example Questions

| Question | Expected answer (from the policy) |
|----------|-----------------------------------|
| How many paid leaves do I get per year? | 18 paid leaves |
| Do I need a medical certificate for sick leave? | Yes, for more than 2 consecutive days |
| How early should I apply for planned leave? | At least 5 working days in advance |
| How many days can I work from home? | Up to 2 days per week, with manager approval |
| How many hours must I work per day? | At least 8 hours |
| What is the company's travel reimbursement policy? | *Not available in the policy document* |

---

## 📚 Using Your Own Document

1. Replace the text in `employee_policy.txt` with your own content. Separate sections with a **blank line**, because each paragraph becomes one chunk.
2. Run `python ingest.py` again.

> ℹ️ Chunks are saved with fixed IDs (`chunk-0`, `chunk-1`, ...), so re-running ingestion **overwrites** existing chunks instead of duplicating them. If your new document has **fewer** paragraphs than before, the extra old chunks stay in the index. In that case, delete the index in the Pinecone console and run ingestion again.

To use a different index name, change `index_name` in **both** `ingest.py` and `rag.py`.

---

## ⚙️ Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Index name | `ingest.py`, `rag.py` | `employee-policy` |
| Embedding model | `ingest.py`, `rag.py` | `gemini-embedding-001` |
| Embedding dimension | `ingest.py`, `rag.py` | `1536` (must match the index) |
| Retrieved chunks (`top_k`) | `rag.py` | `5` |
| LLM model | `rag.py` | `gemini-3.8-flash` |

---

## 🔮 Ideas for Improvement

- Support PDF and DOCX policy documents
- Show the source paragraphs and relevance scores in the UI
- Add a relevance-score threshold to filter out weak matches
- Add chat history for follow-up questions
- Use Pinecone namespaces to handle several policy documents

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to fork the repo and open a pull request.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

⭐ If this project helped you understand RAG, give it a star!
