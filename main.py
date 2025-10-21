from fastapi import FastAPI, File, UploadFile
import requests
import time
from starlette.middleware.cors import CORSMiddleware
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Azure credentials
AZURE_ENDPOINT = os.getenv('AZURE_ENDPOINT')
AZURE_KEY = os.getenv('AZURE_KEY')
INVOICE_MODEL = os.getenv('INVOICE_MODEL')

# Initialize sentence transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Pre-compute embeddings for document types
check_examples = [
    "Pay to the order of",
    "Check number routing number account number",
    "Dollars memo signature line",
    "Bank check payment order",
    "Check date payee amount dollars"
]

invoice_examples = [
    "Invoice number date due",
    "Bill to ship to customer",
    "Item description quantity price amount",
    "Subtotal tax total payment",
    "Invoice vendor customer line items"
]

check_embeddings = model.encode(check_examples)
invoice_embeddings = model.encode(invoice_examples)

# Storage for invoice data (in production, use a database)
INVOICE_DATA_FILE = "invoices_data.json"


def load_invoices():
    """Load existing invoice data from file"""
    try:
        with open(INVOICE_DATA_FILE, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def save_invoices(invoices):
    """Save invoice data to file"""
    with open(INVOICE_DATA_FILE, 'w') as f:
        json.dump(invoices, f, indent=2)


def is_check_document(result):
    """Use sentence transformers to determine if document is a check"""
    all_text = []
    for page in result.get("analyzeResult", {}).get("pages", []):
        for line in page.get("lines", []):
            all_text.append(line.get("content", ""))

    document_text = " ".join(all_text[:100])
    doc_embedding = model.encode([document_text])

    check_similarity = cosine_similarity(doc_embedding, check_embeddings).mean()
    invoice_similarity = cosine_similarity(doc_embedding, invoice_embeddings).mean()

    return check_similarity > invoice_similarity


def extract_check_data(result):
    """Extract check data from OCR results"""
    analyze_result = result.get("analyzeResult", {})

    check_data = {
        "DocumentType": "check",
        "CheckNumber": None,
        "Date": None,
        "PayeeName": None,
        "Amount": None,
        "AmountInWords": None,
        "Memo": None,
        "BankName": None,
        "RoutingNumber": None,
        "AccountNumber": None,
        "PayerName": None,
        "PayerAddress": None
    }

    all_lines = []
    for page in analyze_result.get("pages", []):
        for line in page.get("lines", []):
            all_lines.append(line.get("content", ""))

    for pair in analyze_result.get("keyValuePairs", []):
        key = pair.get("key", {}).get("content", "").lower()
        value = pair.get("value", {}).get("content", "")

        if "pay" in key and "order" in key:
            check_data["PayeeName"] = value
        elif "date" in key:
            check_data["Date"] = value
        elif "memo" in key:
            check_data["Memo"] = value

    for i, line in enumerate(all_lines):
        line_lower = line.lower()

        if i < 3 and line.isdigit() and len(line) <= 6:
            check_data["CheckNumber"] = line

        if "pay" in line_lower and "order" in line_lower and i + 1 < len(all_lines):
            next_line = all_lines[i + 1].strip()
            if next_line and not next_line.startswith("$"):
                check_data["PayeeName"] = next_line

        if "$" in line or "dollars" in line_lower:
            amount_match = re.search(r'\$?\s*(\d+[,.]?\d*\.?\d*)', line)
            if amount_match:
                check_data["Amount"] = amount_match.group(1).replace(",", "")
            if "dollars" in line_lower:
                check_data["AmountInWords"] = line.strip()

        if "memo" in line_lower and i + 1 < len(all_lines):
            check_data["Memo"] = all_lines[i + 1].strip()

        if re.search(r'[:|]?\s*\d{9,}', line):
            numbers = re.findall(r'\d{9,}', line)
            if numbers:
                if not check_data["RoutingNumber"] and len(numbers[0]) >= 9:
                    check_data["RoutingNumber"] = numbers[0]
                if len(numbers) > 1 and not check_data["AccountNumber"]:
                    check_data["AccountNumber"] = numbers[1]

        if i < 4 and not any(x in line_lower for x in ["pay", "order", "date", "check"]):
            if not check_data["PayerName"] and line.strip():
                check_data["PayerName"] = line.strip()
            elif check_data["PayerName"] and not check_data["PayerAddress"]:
                check_data["PayerAddress"] = line.strip()

    return check_data


def process_invoice(result):
    """Process invoice document"""
    documents = result.get("analyzeResult", {}).get("documents", [])
    if not documents:
        return {"error": "No invoice data found"}

    invoice = documents[0]
    fields = invoice.get("fields", {})

    extracted_data = {
        "DocumentType": "invoice",
        "InvoiceId": fields.get("InvoiceId", {}).get("content"),
        "InvoiceDate": fields.get("InvoiceDate", {}).get("content"),
        "DueDate": fields.get("DueDate", {}).get("content"),
        "VendorName": fields.get("VendorName", {}).get("content"),
        "CustomerName": fields.get("CustomerName", {}).get("content"),
        "CustomerAddress": fields.get("CustomerAddress", {}).get("content"),
        "InvoiceTotal": fields.get("InvoiceTotal", {}).get("content"),
        "Items": []
    }

    line_items = fields.get("Items", {}).get("valueArray", [])
    for item in line_items:
        item_fields = item.get("valueObject", {})
        extracted_data["Items"].append({
            "Description": item_fields.get("Description", {}).get("content"),
            "Quantity": item_fields.get("Quantity", {}).get("content"),
            "UnitPrice": item_fields.get("UnitPrice", {}).get("content"),
            "Amount": item_fields.get("Amount", {}).get("content"),
        })

    return extracted_data


@app.post("/upload-invoice/")
async def upload_document(file: UploadFile = File(...)):
    content_type = "application/pdf"
    if file.filename.lower().endswith((".jpg", ".jpeg")):
        content_type = "image/jpeg"
    elif file.filename.lower().endswith(".png"):
        content_type = "image/png"

    file_content = await file.read()

    url = f"{AZURE_ENDPOINT}formrecognizer/documentModels/{INVOICE_MODEL}:analyze?api-version=2023-07-31"
    headers = {
        "Ocp-Apim-Subscription-Key": AZURE_KEY,
        "Content-Type": content_type
    }

    response = requests.post(url, headers=headers, data=file_content)

    if response.status_code != 202:
        return {"error": f"Azure API error: {response.status_code}", "details": response.text}

    result_url = response.headers.get("operation-location")
    if not result_url:
        return {"error": "No operation location in response"}

    max_attempts = 30
    attempts = 0

    while attempts < max_attempts:
        result = requests.get(result_url, headers={"Ocp-Apim-Subscription-Key": AZURE_KEY}).json()
        status = result.get("status")

        if status in ["succeeded", "failed"]:
            break

        time.sleep(1)
        attempts += 1

    if status == "failed":
        return {"error": "Document processing failed", "details": result}

    if attempts >= max_attempts:
        return {"error": "Processing timeout"}

    try:
        if is_check_document(result):
            return extract_check_data(result)
        else:
            return process_invoice(result)
    except Exception as e:
        import traceback
        return {
            "error": f"Extraction failed: {str(e)}",
            "traceback": traceback.format_exc()
        }


# NEW ENDPOINTS FOR EXCEL INTEGRATION

@app.post("/add-invoice/")
async def add_invoice(invoice_data: dict):
    """Add invoice data to storage for Excel consumption"""
    try:
        # Extract only the required fields
        simplified_data = {
            "InvoiceID": invoice_data.get("InvoiceId"),
            "InvoiceDate": invoice_data.get("InvoiceDate"),
            "DueDate": invoice_data.get("DueDate") or "N/A",
            "VendorName": invoice_data.get("VendorName"),
            "CustomerName": invoice_data.get("CustomerName"),
            "CustomerAddress": invoice_data.get("CustomerAddress"),
            "InvoiceTotal": invoice_data.get("InvoiceTotal"),
            "Timestamp": datetime.now().isoformat()
        }

        # Load existing data
        invoices = load_invoices()

        # Add new invoice
        invoices.append(simplified_data)

        # Save back to file
        save_invoices(invoices)

        return {
            "success": True,
            "message": "Invoice added successfully",
            "total_invoices": len(invoices)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/invoices/")
async def get_invoices():
    """Get all invoices - Excel will connect to this endpoint"""
    invoices = load_invoices()
    return invoices


@app.delete("/invoices/clear")
async def clear_invoices():
    """Clear all invoice data (optional - for testing)"""
    save_invoices([])
    return {"success": True, "message": "All invoices cleared"}