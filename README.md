# HL7 to FHIR Mapping Assistant

A small beginner-friendly RAG application that maps supported HL7 v2 PID fields to a FHIR R4 Patient JSON resource.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add an OpenAI API key to `.env`, then start the app:

```powershell
streamlit run app.py
```

The first run downloads the local embedding model and creates `chroma_db/`. The knowledge base intentionally supports only PID-3, PID-5, PID-7, and PID-8.