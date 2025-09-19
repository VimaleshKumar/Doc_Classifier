from flask import Flask, render_template, request, redirect, url_for
import PyPDF2
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import torch

app = Flask(__name__)

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

MAX_TOKENS = 1024
CHUNK_SIZE = 1500  # max characters per chunk before tokenization

def chunk_text(text, max_chars=CHUNK_SIZE):
    start = 0
    while start < len(text):
        yield text[start:start + max_chars]
        start += max_chars

def safe_generate(prompt, max_new_tokens=250):
    inputs = tokenizer(prompt, return_tensors="pt", max_length=MAX_TOKENS, truncation=True)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                             max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def heuristic_document_type(text):
    text_lower = text.lower()
    invoice_keywords = ["invoice_number", "bill_to", "due_date", "tax", "amount"]
    contract_keywords = ["party_1", "party_2", "signature", "payment_terms", "contract"]

    invoice_score = sum(keyword in text_lower for keyword in invoice_keywords)
    contract_score = sum(keyword in text_lower for keyword in contract_keywords)

    if invoice_score > contract_score and invoice_score > 0:
        return "Invoice"
    elif contract_score > invoice_score and contract_score > 0:
        return "Contract"
    return None

def identify_document_type(text):
    heuristic_result = heuristic_document_type(text)
    if heuristic_result:
        return heuristic_result

    full_response = ""
    for chunk in chunk_text(text, max_chars=1000):
        prompt = f"""
        You are an AI model that classifies documents into one of three categories: Contract, Invoice, or Report.

        Document Text:
        {chunk}

        Please respond only with one word: Contract, Invoice, or Report.
        """

        response = safe_generate(prompt, max_new_tokens=5)
        full_response += response + " "

    lower_responses = full_response.lower()
    for label in ["contract", "invoice", "report"]:
        if label in lower_responses:
            return label.capitalize()
    return "Unknown"

def detect_missing_fields(text, doc_type):
    required_fields = {
        "Contract": ["party_1", "party_2", "signature", "date", "payment_terms"],
        "Invoice": ["invoice_number", "amount", "due_date", "tax", "bill_to", "bill_from"]
    }

    fields = required_fields.get(doc_type, [])
    if not fields:
        return "No required fields defined for this document type."

    fields_str = ", ".join(fields)
    prompt = f"""
    You are a document analyzer.

    The document is identified as a {doc_type}.

    Given the document text below, indicate which of the required fields are missing.
    Required fields: {fields_str}

    Document Text:
    {text}

    Please provide a JSON list of missing fields only.
    """

    # For long text, use chunking approach and accumulate missing fields
    missing_fields_set = set()

    for chunk in chunk_text(text):
        chunk_prompt = prompt.replace(text, chunk)
        response = safe_generate(chunk_prompt, max_new_tokens=100)
        # Try to parse fields from JSON-like response using crude parsing
        import re
        matches = re.findall(r'"([^"]+)"', response)
        for field in matches:
            if field in fields:
                missing_fields_set.add(field)
    if missing_fields_set:
        missing_list = list(missing_fields_set)
        return f"Missing fields: {', '.join(missing_list)}"
    else:
        return "No required fields missing."

def analyze_document(text):
    full_response = ""

    for chunk in chunk_text(text):
        prompt = f"""
        You are a document analyzer.
        Given the document text below, identify its type (contract, invoice, report)
        and list any missing required fields based on type.
        Provide the response in JSON format.

        Document Text:
        {chunk}
        """
        generated_text = safe_generate(prompt)
        full_response += generated_text + "\n"

    return full_response

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "pdf_file" not in request.files:
        return "No file part", 400
    file = request.files["pdf_file"]
    if file.filename == "":
        return "No selected file", 400

    extracted_text = ""
    if file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages:
            txt = page.extract_text()
            if txt:
                extracted_text += txt

        document_type = identify_document_type(extracted_text)
        missing_fields_report = detect_missing_fields(extracted_text, document_type)
        analysis_result = analyze_document(extracted_text)

        return render_template("results.html",
                               text=extracted_text,
                               document_type=document_type,
                               missing_fields=missing_fields_report,
                               analysis=analysis_result)
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
