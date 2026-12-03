import os
import re
import io
import base64
import unicodedata
from PIL import Image, ImageDraw
from langchain_core.messages import HumanMessage
import asyncio

from langchain_core.tools import tool

from .schemas import PersonalFinanceState


def clean_financial_text(raw_text: str) -> str:
    """
    Cleans raw text by normalizing unicode characters, removing unprintable control chars,
    and standardizing whitespace. Preserves all currency symbols (Sc) AND mathematical symbols (Sm) like %, +, -, =.
    """
    if not raw_text:
        return ""

    normalized = unicodedata.normalize("NFKC", raw_text)
    clean_chars = []
    for ch in normalized:
        cat = unicodedata.category(ch)
        if cat.startswith(("L", "N", "P", "Z")) or cat in ("Sc", "Sm") or ch in "\n\t":
            clean_chars.append(ch)

    text = "".join(clean_chars)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n", "\n", text)
    return text.strip()


def filter_financial_text(text: str) -> str:
    """
    Masks SSNs and payment cards spanning 13 to 19 digits across all formats:
    - 15-digit Amex (4-6-5 grouping: 3782 822463 10005)
    - 16 to 19-digit standard cards (spaced or hyphenated)
    - Continuous unspaced card numbers (13-19 digits)
    Preserves currency figures ($1,800.50, ₹85,000.00), percentages (+10%), and math signs.
    """
    if not text:
        return ""

    # 1. Mask US Social Security Numbers
    text = re.sub(
        r"(?i)\b(?:ssn[:\s]*)?\d{3}[-\s]\d{2}[-\s]\d{4}\b", "[REDACTED_SSN]", text
    )

    # 2. Explicit patterns covering all international payment card lengths & groupings
    card_patterns = [
        r"\b\d{4}[-\s]\d{6}[-\s]\d{5}\b",  # Amex 15-digit (4-6-5 format)
        r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{0,3}\b",  # 16 to 19-digit grouped cards
        r"\b\d{13,19}\b",  # Continuous unspaced 13-19 digits
    ]

    for pattern in card_patterns:
        text = re.sub(pattern, "[REDACTED_CARD_NUMBER]", text)

    return text


def clean_and_verify_image(image_path: str, max_dimensions=(2048, 2048)) -> Image.Image:
    """
    Performs deep validation (catches corrupt/truncated files), standardizes to 3-channel RGB,
    and preserves high resolution (up to 2048x2048) so small receipt text remains legible.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    try:
        with Image.open(image_path) as img_check:
            img_check.verify()

        img = Image.open(image_path)
        img.load()  # Force decode byte stream
    except Exception as e:
        raise ValueError(f"Corrupted or invalid image file: {e}")

    if img.mode != "RGB":
        img = img.convert("RGB")

    img.thumbnail(max_dimensions, Image.Resampling.LANCZOS)
    return img


def mask_visible_pii_and_strip_metadata(
    img: Image.Image, mask_footer_height: int = 50
) -> bytes:
    """
    Strips EXIF/GPS metadata by in-memory re-encoding and applies a designated mask
    over standard terminal receipt footer regions (masked account digits/barcodes).
    """
    sanitized_img = img.copy()
    w, h = sanitized_img.size

    if h > 200:
        draw = ImageDraw.Draw(sanitized_img)
        draw.rectangle([(0, h - mask_footer_height), (w, h)], fill=(0, 0, 0))

    buffer = io.BytesIO()
    sanitized_img.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def build_perception_tools(llm, receipt_path):
    structured_perception_model = llm.with_structured_output(PersonalFinanceState)

    def perceive_text(raw_text: str) -> PersonalFinanceState:
        """
        Perception Function 1: Cleans, filters PII, and extracts financial state from unstructured text.
        """
        cleaned = clean_financial_text(raw_text)
        sanitized = filter_financial_text(cleaned)

        prompt = f"""You are a precise personal finance perception engine.
    Extract all financial figures, income, goals, debt, and categorized expenses from the user statement.

    CRITICAL INSTRUCTIONS:
    1. Extract distinct expenses into the 'expenses' list. Use 'is_recurring=True' for bills and subscriptions.
    2. Do NOT fabricate, estimate, or guess numbers.
    3. If an income or goal figure is missing, ambiguous, or contradictory, record the field name in 'unclear_fields'.
    4. If an expense amount is a vague range or conflict (e.g., '$40 or $90'), DO NOT guess an amount. Add the expense to 'unclear_fields'.
    5. Detect currency symbols if specified.

    User Statement:
    \"\"\"
    {sanitized}
    \"\"\""""
        return structured_perception_model.invoke(prompt)

    def perceive_receipt_image(
        image_path: str, context_note: str = ""
    ) -> PersonalFinanceState:
        """
        Perception Function 2 (Non-trivial input format) -  Validates, strips metadata, masks footer PII, and extracts receipt line items and totals.
        """
        clean_img = clean_and_verify_image(image_path)
        filtered_bytes = mask_visible_pii_and_strip_metadata(clean_img)
        b64_img = base64.b64encode(filtered_bytes).decode("utf-8")

        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": f"""You are an expert OCR receipt auditing engine.
    Inspect this receipt image and map it to the structured schema.

    CRITICAL RULES:
    1. LINE ITEMS: Extract every individual purchased item into 'expenses' with category, amount, and item name.
    2. PREVENT DOUBLE COUNTING: Do NOT add 'Subtotal', 'Tax', or 'Total' into the 'expenses' list. Store them strictly in 'receipt_subtotal', 'receipt_tax', and 'receipt_total'.
    3. METADATA: Extract merchant_name and transaction_date if visible.
    4. UNREADABLE DATA: If any price or item is blurred, smudged, or cut off, append its note to 'unclear_fields'.

    Context: '{context_note}'""",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                },
            ]
        )
        return structured_perception_model.invoke([message])

    @tool
    async def perceive_financial_text(raw_text: str) -> dict:
        """Extract structured financial information from text."""
        state = await asyncio.to_thread(perceive_text, raw_text)
        return state.model_dump()

    @tool
    async def perceive_financial_receipt(context_note: str = "") -> dict:
        """Extract structured financial information from a local receipt image."""
        if receipt_path is None:
            raise ValueError(
                "Supply a receipt with --receipt to enable image extraction."
            )
        state = await asyncio.to_thread(
            perceive_receipt_image, receipt_path, context_note
        )
        return state.model_dump()

    return [perceive_financial_text, perceive_financial_receipt]
