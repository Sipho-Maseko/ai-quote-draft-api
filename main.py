import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from pydantic import BaseModel, Field

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY is not set.")

app = FastAPI(title="AI Quote Draft API", version="0.2.0")
client = genai.Client()

MODEL_ID = "gemini-3.5-flash-lite"


class QuoteRequest(BaseModel):
    raw_message: str = Field(..., min_length=5, description="Messy customer inquiry text")
    currency: str = Field(default="ZAR", description="Quote currency code, e.g. ZAR or USD")
    default_hourly_rate: float = Field(default=500.0, gt=0, description="Fallback hourly rate")


class LineItem(BaseModel):
    description: str
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    line_total: float = Field(..., ge=0)


class QuoteDraft(BaseModel):
    customer_name: str | None = Field(default=None, description="Extracted name if mentioned")
    contact_info: str | None = Field(default=None, description="Phone, email, or handle if mentioned")
    job_summary: str = Field(..., description="Short summary of what the customer needs")
    line_items: list[LineItem] = Field(..., description="Estimated items or labor blocks")
    estimated_subtotal: float = Field(..., ge=0)
    missing_details: list[str] = Field(
        default_factory=list,
        description="Key facts needed to finalize an accurate quote (e.g., measurements, date, location)",
    )
    reply_draft: str = Field(..., description="Polite draft message ready to send back to the customer")


def format_money(amount: float, currency: str) -> str:
    code = currency.upper().strip()
    if code == "ZAR":
        return f"R{amount:,.2f}"
    return f"{code} {amount:,.2f}"


def normalize_quote_totals(draft: QuoteDraft, currency: str) -> QuoteDraft:
    subtotal = 0.0
    for item in draft.line_items:
        item.quantity = round(float(item.quantity), 2)
        item.unit_price = round(float(item.unit_price), 2)
        item.line_total = round(item.quantity * item.unit_price, 2)
        subtotal += item.line_total
    draft.estimated_subtotal = round(subtotal, 2)
    return draft


HTML_DEMO_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Quick Quote Assistant — Demo</title>
  <style>
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #e2e8f0; padding: 24px; }
    .container { max-width: 820px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; color: #f8fafc; }
    p.sub { margin: 0 0 20px; color: #94a3b8; font-size: 0.95rem; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; margin-bottom: 18px; }
    label { display: block; font-size: 0.85rem; color: #cbd5e1; margin-bottom: 6px; font-weight: 600; }
    textarea, input, select {
      width: 100%; background: #0f172a; color: #f8fafc; border: 1px solid #475569;
      border-radius: 8px; padding: 10px 12px; font-size: 0.95rem;
    }
    textarea { min-height: 110px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
    button {
      margin-top: 14px; background: #2563eb; color: white; border: none; border-radius: 8px;
      padding: 11px 18px; font-size: 0.95rem; font-weight: 600; cursor: pointer;
    }
    button:hover { background: #1d4ed8; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .secondary { background: #334155; margin-top: 10px; padding: 8px 14px; font-size: 0.85rem; }
    .secondary:hover { background: #475569; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 8px; border-bottom: 1px solid #334155; font-size: 0.9rem; }
    .total { text-align: right; font-size: 1.1rem; font-weight: 700; color: #38bdf8; margin-top: 12px; }
    ul { margin: 8px 0 0; padding-left: 20px; color: #cbd5e1; }
    .reply-box { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px; white-space: pre-wrap; margin-top: 8px; }
    .error { color: #f87171; margin-top: 10px; }
    #result { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Instant Quote Draft Generator</h1>
    <p class="sub">Paste a messy WhatsApp or email inquiry to draft line items, missing questions, and a customer reply.</p>

    <div class="card">
      <label for="raw_message">Customer Inquiry</label>
      <textarea id="raw_message" placeholder="e.g. hi please help, geyser leaking on ceiling in main bathroom and two outside lights not working..."></textarea>

      <div class="row">
        <div>
          <label for="currency">Currency</label>
          <select id="currency">
            <option value="ZAR" selected>ZAR (R)</option>
            <option value="USD">USD ($)</option>
          </select>
        </div>
        <div>
          <label for="rate">Baseline Hourly Rate</label>
          <input id="rate" type="number" value="500" min="1" step="10" />
        </div>
      </div>

      <button id="submitBtn" onclick="generateQuote()">Generate Quote Draft</button>
      <div id="error" class="error"></div>
    </div>

    <div id="result" class="card">
      <h2 style="margin:0 0 8px; font-size:1.2rem;">Quote Draft</h2>
      <div id="meta" style="color:#94a3b8; font-size:0.9rem; margin-bottom:10px;"></div>
      <div id="summary" style="font-weight:600; margin-bottom:10px;"></div>

      <table>
        <thead>
          <tr><th>Item / Labor</th><th>Qty</th><th>Unit</th><th>Total</th></tr>
        </thead>
        <tbody id="itemsBody"></tbody>
      </table>
      <div id="subtotal" class="total"></div>

      <div style="margin-top:16px;">
        <strong>Questions to Confirm Before Final Quote:</strong>
        <ul id="missingList"></ul>
      </div>

      <div style="margin-top:16px;">
        <strong>Draft Reply:</strong>
        <div id="replyText" class="reply-box"></div>
        <button class="secondary" onclick="copyReply()">Copy Reply</button>
      </div>
    </div>
  </div>

  <script>
    function fmtMoney(val, curr) {
      const num = Number(val || 0).toLocaleString("en-ZA", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      return curr === "ZAR" ? `R${num}` : `${curr} ${num}`;
    }

    async function generateQuote() {
      const btn = document.getElementById("submitBtn");
      const errEl = document.getElementById("error");
      const resCard = document.getElementById("result");
      errEl.textContent = "";

      const raw_message = document.getElementById("raw_message").value.trim();
      const currency = document.getElementById("currency").value;
      const default_hourly_rate = parseFloat(document.getElementById("rate").value || "500");

      if (raw_message.length < 5) {
        errEl.textContent = "Please enter at least a short customer message.";
        return;
      }

      btn.disabled = true;
      btn.textContent = "Generating...";

      try {
        const resp = await fetch("/api/v1/quotes/draft", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw_message, currency, default_hourly_rate })
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Failed to generate quote.");
        }

        document.getElementById("meta").textContent =
          `Customer: ${data.customer_name || "Not provided"} • Contact: ${data.contact_info || "Not provided"}`;
        document.getElementById("summary").textContent = data.job_summary;

        const tbody = document.getElementById("itemsBody");
        tbody.innerHTML = "";
        for (const item of data.line_items) {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td>${item.description}</td>
            <td>${item.quantity}</td>
            <td>${fmtMoney(item.unit_price, currency)}</td>
            <td>${fmtMoney(item.line_total, currency)}</td>
          `;
          tbody.appendChild(tr);
        }

        document.getElementById("subtotal").textContent =
          `Estimated Subtotal: ${fmtMoney(data.estimated_subtotal, currency)}`;

        const missingUl = document.getElementById("missingList");
        missingUl.innerHTML = "";
        for (const q of (data.missing_details || [])) {
          const li = document.createElement("li");
          li.textContent = q;
          missingUl.appendChild(li);
        }

        document.getElementById("replyText").textContent = data.reply_draft;
        resCard.style.display = "block";
      } catch (e) {
        errEl.textContent = e.message;
      } finally {
        btn.disabled = false;
        btn.textContent = "Generate Quote Draft";
      }
    }

    function copyReply() {
      const text = document.getElementById("replyText").textContent;
      navigator.clipboard.writeText(text);
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def demo_ui() -> str:
    return HTML_DEMO_PAGE


@app.post("/api/v1/quotes/draft", response_model=QuoteDraft)
async def create_quote_draft(payload: QuoteRequest) -> QuoteDraft:
    currency_clean = payload.currency.upper().strip()
    sample_formatted_amount = format_money(1500.0, currency_clean)

    prompt = f"""
Extract job requirements from the customer's messy message and build a preliminary quote draft.
- Use currency code: {currency_clean}
- Format any monetary amounts inside reply_draft cleanly (for example, {sample_formatted_amount} for 1500).
- Use a baseline labor/service rate of {payload.default_hourly_rate} {currency_clean}/hr when estimating time-based work unless pricing is stated.
- Keep line_total consistent with quantity * unit_price.
- List any missing details needed before locking in a final price.
- Write a concise, helpful reply_draft the business owner can review and send.

Customer message:
\"\"\"{payload.raw_message}\"\"\"
"""
    try:
        interaction = client.interactions.create(
            model=MODEL_ID,
            system_instruction=(
                "You are a practical quoting assistant for small service businesses. "
                "Never invent guaranteed prices as final; frame estimates clearly and flag unknowns."
            ),
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": QuoteDraft.model_json_schema(),
            },
        )
        draft = QuoteDraft.model_validate_json(interaction.output_text)
        return normalize_quote_totals(draft, currency_clean)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to generate quote draft: {exc}") from exc