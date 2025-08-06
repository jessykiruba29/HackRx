import PyPDF2
import pandas as pd
import io
import os
import re
import textwrap
import json
from dotenv import load_dotenv
from openai import OpenAI
import tiktoken

load_dotenv()
API_KEY = os.getenv("API_KEY")

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=API_KEY,
)

def clean(text):
    text = text.replace('\\', '')
    text = text.replace('*', '')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def sendRes(uploaded_text: str, message: str = "", full_prompt: str = None):
    encoded = tiktoken.encoding_for_model("gpt-3.5-turbo")  
    tokens = encoded.encode(uploaded_text)
    trimmed_tokens = tokens[:7000]
    trimmed_text = encoded.decode(trimmed_tokens)

    if full_prompt:
        prompt = full_prompt
    elif not trimmed_text:
        prompt = f"Answer the following question:\n\n{message}"
    else:
        prompt = (
            f"You are an insurance assistant. Based only on the given document, answer the question:\n\n"
            f"Question: {message}\n\n"
            f"Document:\n{trimmed_text}"
        )

    try:
        completion = client.chat.completions.create(
            model="meta-llama/Meta-Llama-3-8B-Instruct:novita",
            messages=[{"role": "user", "content": prompt}]
        )
    except Exception as e:
        return [f"Large Language Model failed. Error: {str(e)}"]

    response_text = completion.choices[0].message.content.strip()

    try:
        parsed = json.loads(response_text)
        if isinstance(parsed, dict) and "summary" in parsed:
            summary = parsed["summary"]
            if isinstance(summary, list):
                return [clean(item) for item in summary]
            elif isinstance(summary, str):
                return textwrap.wrap(clean(summary), width=1000)
    except Exception:
        pass

    # ✅ To plain text
    response_text = response_text.replace('\\', '')
    response_text = response_text.replace('*', '')
    response_text = re.sub(r'\s+', ' ', response_text)
    return textwrap.wrap(response_text.strip(), width=1000)

def extract_text_from_pdf(file_bytes):
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        try:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        except Exception:
            continue
    return text

def extract_text(filename, file_bytes):
    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    else:
        return "Error: Use PDF"
