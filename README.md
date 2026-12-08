# AI Quote Draft API

FastAPI service using `google-genai` and structured outputs to turn messy customer inquiries into itemized quote drafts, clarifying questions, and reply drafts, plus a lightweight browser demo UI at `/`.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install fastapi uvicorn pydantic google-genai python-dotenv