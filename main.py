import json
import os
import re
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from pydantic import BaseModel, Field

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY is not set.")

app = FastAPI(title="AI Quote Draft API", version="0.3.0")
client = genai.Client()

MODEL_ID = "gemini-3.5-flash-lite"
VAT_RATE = 0.15
RATE_CARD_PATH = Path(__file__).with_name("rate_card.json")

DEFAULT_RATE_CARD: dict = {
    "business_name": "QuickFix Home & Trade Services",
    "business_phone": "+27 11 000 0000",
    "default_hourly_rate": 500.0,
    "callout_fee": 350.0,
    "items": [
        {"code": "CALLOUT", "name": "Standard Call-Out / Inspection", "unit": "visit", "unit_price": 350.0},
        {"code": "LABOR_HR", "name": "General Technician Labor", "unit": "hour", "unit_price": 500.0},
        {"code": "GEYSER_CHK", "name": "Geyser Leak & Valve Assessment", "unit": "job", "unit_price": 650.0},
        {"code": "ELEC_FAULT", "name": "Electrical Circuit / Light Fault Finding", "unit": "job", "unit_price": 550.0},
        {"code": "PLUMB_MINOR", "name": "Minor Tap / Pipe / Drain Fix", "unit": "job", "unit_price": 450.0},
    ],
}


class RateCardItem(BaseModel):
    code: str = Field(..., min_length=1, max_length=30)
    name: str = Field(..., min_length=1, max_length=120)
    unit: str = Field(default="unit", min_length=1, max_length=30)
    unit_price: float = Field(..., ge=0)


class RateCard(BaseModel):
    business_name: str = Field(..., min_length=1, max_length=120)
    business_phone: str = Field(default="", max_length=40)
    default_hourly_rate: float = Field(..., gt=0)
    callout_fee: float = Field(default=0.0, ge=0)
    items: list[RateCardItem] = Field(default_factory=list)


def load_rate_card() -> RateCard:
    if not RATE_CARD_PATH.exists():
        RATE_CARD_PATH.write_text(json.dumps(DEFAULT_RATE_CARD, indent=2), encoding="utf-8")
        return RateCard.model_validate(DEFAULT_RATE_CARD)
    data = json.loads(RATE_CARD_PATH.read_text(encoding="utf-8"))
    return RateCard.model_validate(data)


def save_rate_card(card: RateCard) -> RateCard:
    RATE_CARD_PATH.write_text(json.dumps(card.model_dump(), indent=2), encoding="utf-8")
    return card


class QuoteRequest(BaseModel):
    raw_message: str = Field(..., min_length=5, description="Messy customer inquiry text")
    currency: str = Field(default="ZAR", description="Quote currency code, e.g. ZAR or USD")
    default_hourly_rate: float | None = Field(default=None, gt=0, description="Optional override hourly rate")
    include_vat: bool = Field(default=False, description="Apply 15% VAT")
    include_callout: bool = Field(default=True, description="Include standard call-out fee if not already included")


class LineItem(BaseModel):
    rate_code: str | None = Field(default=None, description="Matching rate card code if applicable")
    description: str
    quantity: float = Field(..., gt=0)
    unit_price: float = Field(..., ge=0)
    line_total: float = Field(..., ge=0)


class QuoteDraft(BaseModel):
    business_name: str
    customer_name: str | None = Field(default=None, description="Extracted name if mentioned")
    contact_info: str | None = Field(default=None, description="Phone, email, or handle if mentioned")
    whatsapp_phone: str | None = Field(default=None, description="Digits-only phone for WhatsApp, e.g. 27825550194")
    job_summary: str = Field(..., description="Short summary of what the customer needs")
    line_items: list[LineItem] = Field(..., description="Estimated items or labor blocks")
    subtotal: float = Field(..., ge=0)
    include_vat: bool = Field(default=False)
    vat_amount: float = Field(default=0.0, ge=0)
    total_with_vat: float = Field(default=0.0, ge=0)
    missing_details: list[str] = Field(
        default_factory=list,
        description="Key facts needed to finalize an accurate quote (e.g., measurements, date, location)",
    )
    reply_draft: str = Field(..., description="Polite draft message ready to send back to the customer")
    whatsapp_url: str | None = Field(default=None, description="Pre-filled wa.me link when a phone number is found")


def format_money(amount: float, currency: str) -> str:
    code = currency.upper().strip()
    if code == "ZAR":
        return f"R{amount:,.2f}"
    return f"{code} {amount:,.2f}"


def normalize_za_or_intl_phone(raw_contact: str | None, raw_message: str) -> str | None:
    candidates = [raw_contact or "", raw_message]
    for text in candidates:
        # Look for phone-like sequences with at least 9 digits
        for match in re.findall(r"(?:\+?\d[\d\s\-()]{8,}\d)", text):
            digits = re.sub(r"\D", "", match)
            if len(digits) == 10 and digits.startswith("0"):
                return "27" + digits[1:]
            if 10 <= len(digits) <= 15:
                return digits
    return None


def apply_rate_card_and_totals(
    draft: QuoteDraft,
    card: RateCard,
    hourly_rate: float,
    include_vat: bool,
    include_callout: bool,
    currency: str,
) -> QuoteDraft:
    rate_lookup = {item.code.upper(): item for item in card.items}
    normalized_items: list[LineItem] = []
    has_callout = False

    for item in draft.line_items:
        qty = round(float(item.quantity), 2)
        code = item.rate_code.upper().strip() if item.rate_code else None
        unit_price = float(item.unit_price)

        if code and code in rate_lookup:
            matched = rate_lookup[code]
            unit_price = float(matched.unit_price)
            if code == "CALLOUT":
                has_callout = True
        elif code == "LABOR_HR":
            unit_price = hourly_rate

        unit_price = round(unit_price, 2)
        line_total = round(qty * unit_price, 2)
        normalized_items.append(
            LineItem(
                rate_code=code,
                description=item.description,
                quantity=qty,
                unit_price=unit_price,
                line_total=line_total,
            )
        )

    if include_callout and not has_callout and card.callout_fee > 0:
        callout_price = round(float(card.callout_fee), 2)
        normalized_items.insert(
            0,
            LineItem(
                rate_code="CALLOUT",
                description="Standard Call-Out / Inspection Fee",
                quantity=1.0,
                unit_price=callout_price,
                line_total=callout_price,
            ),
        )

    subtotal = round(sum(i.line_total for i in normalized_items), 2)
    vat_amount = round(subtotal * VAT_RATE, 2) if include_vat else 0.0
    total_with_vat = round(subtotal + vat_amount, 2)

    draft.business_name = card.business_name
    draft.line_items = normalized_items
    draft.subtotal = subtotal
    draft.include_vat = include_vat
    draft.vat_amount = vat_amount
    draft.total_with_vat = total_with_vat

    if not draft.whatsapp_phone:
        draft.whatsapp_phone = normalize_za_or_intl_phone(draft.contact_info, draft.reply_draft)

    # Ensure total mentioned in reply_draft matches final calculated total
    final_display = format_money(total_with_vat, currency)
    if draft.whatsapp_phone:
        draft.whatsapp_url = f"https://wa.me/{draft.whatsapp_phone}?text={quote(draft.reply_draft)}"
    else:
        draft.whatsapp_url = f"https://wa.me/?text={quote(draft.reply_draft)}"

    # Keep reply clear if final_display isn't already included
    if final_display not in draft.reply_draft and currency.upper() == "ZAR":
        vat_note = " (incl. 15% VAT)" if include_vat else " (excl. VAT)"
        draft.reply_draft = f"{draft.reply_draft}\n\nEstimated total: {final_display}{vat_note}."
        draft.whatsapp_url = (
            f"https://wa.me/{draft.whatsapp_phone}?text={quote(draft.reply_draft)}"
            if draft.whatsapp_phone
            else f"https://wa.me/?text={quote(draft.reply_draft)}"
        )

    return draft


STATIC_DIR = Path(__file__).with_name("static")
INDEX_HTML_PATH = STATIC_DIR / "index.html"


@app.get("/", response_class=HTMLResponse)
async def demo_ui() -> str:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return INDEX_HTML_PATH.read_text(encoding="utf-8")

@app.get("/api/v1/rate-card", response_model=RateCard)
async def get_rate_card() -> RateCard:
    return load_rate_card()