<div align="center">

# 🛍️ E-Commerce Chatbot
### Product discovery and review-based answers with Retrieval-Augmented Generation

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI" />
  <img src="https://img.shields.io/badge/ChromaDB-5B4BDB?style=for-the-badge" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/RAG-Context_Aware_Chat-0B8F75?style=for-the-badge" alt="RAG" />
</p>

**Ask product-related questions and get answers grounded in product reviews using semantic search and a language model.**

[Explore the architecture](#-how-it-works) · [Set up the app](#-getting-started) · [Understand RAG](#-retrieval-augmented-generation-rag)

</div>

---

## ✨ Project at a Glance

| 📦 Product data | 🧮 Embeddings | 🔎 Retrieval | 💬 Answer |
|:---:|:---:|:---:|:---:|
| Flipkart review CSV | OpenAI embeddings | Chroma vector store | LangChain + OpenAI |

This project is a web-based **e-commerce product-review chatbot**. It reads product titles and customer reviews from a CSV file, converts the reviews into searchable documents, indexes them in Chroma, and retrieves relevant review context when a user asks a question. A LangChain retrieval-and-generation chain passes that context to an OpenAI chat model to produce a concise answer. The interface is served by Flask.

## 🧭 Table of Contents

- [How It Works](#-how-it-works)
- [Retrieval-Augmented Generation (RAG)](#-retrieval-augmented-generation-rag)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [Run the Chatbot](#-run-the-chatbot)
- [Example Questions](#-example-questions)
- [Important Implementation Notes](#-important-implementation-notes)
- [Possible Improvements](#-possible-improvements)

## 🏗️ How It Works

```mermaid
flowchart TD
    A[📄 Flipkart Product Review CSV] --> B[🐼 Pandas Data Converter]
    B --> C[📚 LangChain Documents<br/>Review + Product Metadata]
    C --> D[🧮 OpenAI Embeddings]
    D --> E[(🗃️ Chroma Vector Store)]

    U[🧑 User question in browser] --> F[🌐 Flask Web App]
    F --> G[🔎 Chroma Retriever<br/>Top 3 relevant documents]
    E --> G
    G --> H[🧩 Prompt + Retrieved Context]
    U --> H
    H --> I[🤖 OpenAI Chat Model]
    I --> J[💬 Answer in Chat UI]
    J --> F

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef vector fill:#ede9fe,stroke:#7c3aed,color:#4c1d95,stroke-width:2px
    classDef app fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px
    classDef llm fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px

    class A,B,C data
    class D,E,G vector
    class U,F,J app
    class H,I llm
```

### Pipeline walkthrough

<details open>
<summary><strong>1 · Load and convert product reviews</strong></summary>

The `data_converter.py` module reads the CSV with Pandas and selects two fields:

- `product_title`
- `review`

Each review becomes a LangChain `Document`. The review text is stored as `page_content`, while the product title is stored as document metadata.

</details>

<details>
<summary><strong>2 · Create embeddings and index documents</strong></summary>

The `ingest.py` module creates an `OpenAIEmbeddings` instance and builds a Chroma vector store from the documents. This makes review content searchable by semantic similarity rather than only by exact keyword matches.

</details>

<details>
<summary><strong>3 · Retrieve relevant review context</strong></summary>

The retrieval chain configures the vector store retriever with `k = 3`, so it requests the three most relevant documents for the user's question.

</details>

<details>
<summary><strong>4 · Generate a grounded response</strong></summary>

The `retrieval_generation.py` module passes the retrieved context and original question into a prompt. The prompt instructs the model to respond as an e-commerce product recommendation assistant, stay relevant to the product context, and keep answers concise.

</details>

<details>
<summary><strong>5 · Display the answer in the web chat</strong></summary>

The Flask application serves `templates/chat.html`. The browser sends the user's message to the `/get` endpoint using an AJAX POST request. Flask invokes the retrieval chain and returns the generated response to the chat interface.

</details>

## 🧠 Retrieval-Augmented Generation (RAG)

This project follows a simple RAG pattern:

| RAG stage | Implementation in this project |
|---|---|
| Source data | Product titles and reviews in a CSV |
| Document preparation | Pandas + LangChain `Document` |
| Embedding model | OpenAI Embeddings |
| Vector database | Chroma |
| Retriever | Similarity retrieval with `k = 3` |
| Generation | LangChain prompt + OpenAI chat model |
| User interface | Flask + HTML/CSS + Bootstrap + jQuery |

**Why RAG?** The model receives review text retrieved for the current question. This gives its answer relevant product-review context instead of relying only on its general training knowledge.

## 🧰 Technology Stack

| Technology | Role |
|---|---|
| Python | Application logic |
| Flask | Web server and chat endpoint |
| LangChain | Document, prompt, retriever, and chain orchestration |
| OpenAI Embeddings | Convert review text into vectors |
| OpenAI Chat Model | Generate natural-language responses |
| ChromaDB | Store and search review embeddings |
| Pandas | Read and transform CSV data |
| Bootstrap | Chat page layout |
| jQuery / AJAX | Send messages and update the chat dynamically |
| python-dotenv | Load environment variables |

## 🗂️ Project Structure

<details open>
<summary><strong>📁 Expand repository structure</strong></summary>

```text
demo-chatbot-for-webs/
│
├── app.py                         # Flask app and /get chat endpoint
├── requirements.txt               # Python dependencies
├── setup.py                       # Local package configuration
├── README.MD                      # Project documentation
│
├── data/
│   └── flipkart_product_review.csv # Product titles and customer reviews
│
├── ecommbot/
│   ├── __init__.py
│   ├── data_converter.py          # CSV rows to LangChain Documents
│   ├── ingest.py                  # Embeddings and Chroma indexing
│   └── retrieval_generation.py    # Retriever + prompt + LLM chain
│
├── templates/
│   └── chat.html                  # Chat interface and AJAX interaction
│
└── static/
    └── style.css                  # Chat UI styling
```

</details>

## 🚀 Getting Started

### Prerequisites

- Python 3.9+ (choose a version compatible with the installed LangChain and Chroma packages).
- An OpenAI API key with access to the embedding and chat models used by your installed LangChain integration.
- Internet connectivity for API calls and the externally hosted frontend assets.

### 1. Clone the repository

```bash
git clone https://github.com/bhaskar0402/demo-chatbot-for-webs.git
cd demo-chatbot-for-webs
```

### 2. Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 🔐 Configuration

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
```

Keep this key private. Do not commit `.env` or paste secret values into source code. Ensure `.env` is included in `.gitignore`.

### ⚠️ Check the CSV file path before running

The current `ecommbot/data_converter.py` points to an absolute path on the original developer's machine:

```python
pd.read_csv("/Users/bhaskaradhikari/E-Commerce-Chatbot/data/flipkart_product_review.csv")
```

That path will not exist on most other machines. Update it to a project-relative path, for example:

```python
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "data" / "flipkart_product_review.csv"

product_data = pd.read_csv(CSV_PATH)
```

This example makes the loader use the CSV included in this repository.

## ▶️ Run the Chatbot

After setting the API key and correcting the CSV path, start the Flask app:

```bash
python app.py
```

Open the local address printed by Flask in your browser (by default, `http://127.0.0.1:5000/`).

Type a product-related question into the chat box and submit it. The backend retrieves relevant review documents and returns a generated answer.

## 💬 Example Questions

Try questions such as:

- “Which products have good bass?”
- “Can you suggest budget-friendly earphones?”
- “What do customers say about the sound quality?”
- “Which product reviews mention battery life?”
- “What are common complaints about this product?”

Answers depend on the reviews available in the CSV and the context returned by the retriever.

## ⚠️ Important Implementation Notes

- The app builds the vector store when `app.py` starts by calling `ingestdata(None)`. This means the CSV is read and embeddings are generated during application startup.
- The current ingestion function uses `Chroma.from_documents` and does not configure a persistent storage directory. A new in-memory index is therefore built on each startup.
- The retriever requests three relevant documents (`k = 3`).
- The generation chain uses `ChatOpenAI()` without an explicit model name in this code, so the selected model depends on the installed LangChain integration's defaults and configuration.
- The code expects the CSV to contain `product_title` and `review` columns.
- The current Flask app runs with `debug=True`. This is suitable only for local development; use a production WSGI server and disable debug mode when deploying.
- The `/get` route reads a form field called `msg` and is designed for POST requests from the chat page.
- The current app has no explicit conversation-memory component; each question is handled through the retrieval chain without a stored chat history.

## 🚧 Possible Improvements

Ideas for a future version:

- Replace the hard-coded CSV path with a portable project-relative path.
- Persist the Chroma database so embeddings do not need to be recreated on every run.
- Add input validation, API error handling, and friendly loading/error states in the chat UI.
- Display source product names or review snippets alongside generated answers.
- Add chat history or conversational memory for follow-up questions.
- Add product filters, such as price range, category, or rating, if those fields become available in the dataset.
- Add a production deployment configuration and disable Flask debug mode outside development.
- Pin dependency versions and add tests for CSV loading, retrieval, and response generation.

---

<div align="center">

**Built with Python, Flask, LangChain, OpenAI, and ChromaDB.**

</div>
