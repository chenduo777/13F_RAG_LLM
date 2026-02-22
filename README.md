# 13F RAG Chatbot

An AI-powered institutional holdings analyzer. This system fetches the latest **13F-HR** SEC filings for major hedge funds, builds a dense vector embedding database, and deploys an **Agentic RAG** (Retrieval-Augmented Generation) pipeline so you can query portfolio positions, make mathematical percentage calculations, and ask complex financial questions using natural language.

---

## ⚡ Features
- **Live 13F Ingestion**: Pulls official quarterly holdings documents directly from the SEC EDGAR API (`edgartools`).
- **Agentic Routing (`langchain`)**: The underlying LLM intelligently routes prompts:
  - **Vector Search (ChromaDB)**: Extracts context on qualitative questions ("What new stocks did Berkshire buy?").
  - **Pandas Analytics Agent**: Excels at quantitative aggregation directly over the CSV dataframe ("What is the percentage of AAPL in their total portfolio?").
- **Lightning-fast LLM**: Powered by `gemini-2.5-flash` natively integrated via `langchain-google-genai`.
- **Sleek UI**: Minimalist, chatbot-style interface built on **Streamlit**. 

---

## 🛠️ Requirements & Setup

### 1. API Keys
You will need a free Google Gemini API key. Rename the template environment file and add your credentials:
```bash
cp .env.example .env
```
Open `.env` and fill in:
* `GOOGLE_API_KEY`: Your Gemini API string.
* `SEC_USER_EMAIL`: Any valid email address (required by the SEC API to conform to rate-limit policies).

### 2. Run with Docker (Recommended)
The easiest way to initialize the UI and DB is via Docker Compose:

```bash
docker-compose build
docker-compose up
```
The app will be live at: [http://localhost:8501](http://localhost:8501)

### 3. Run Locally (Virtual Environment)
Ensure you have Python 3.11+.

```powershell
# 1. Create and activate a Virtual Environment
python -m venv .venv
.\.venv\Scripts\activate

# 2. Install precise dependency bindings
pip install -r requirements.txt

# 3. Pull SEC Data & Build Chroma Vector Database (Takes ~1 minute)
python ingest.py

# 4. Launch Streamlit UI
streamlit run app.py
```

---

## 🧭 Example Queries 
Once the app boots, test the Agent's analytical bounds:
- **Vector Semantic**: *"Which target funds hold shares of MICROSOFT?"*
- **Mathematical / Pandas**: *"What percentage of BERKSHIRE HATHAWAY INC total value does APPLE INC represent?"*
- **Summary**: *"Tell me the top three holdings of BRIDGEWATER ASSOCIATES, LP."*

---

## 🎯 Target Tracking
Edit `data/target.md` with any desired `CIK, FUND NAME` syntax. Rerun `ingest.py` to ingest their SEC 13F metadata automatically!
