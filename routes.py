from typing import List
from fastapi import APIRouter
from pydantic import BaseModel
import tiktoken
from helper import sendRes, extract_text
import httpx

router = APIRouter()
uploaded_text = ""

class Query(BaseModel):
    documents: str
    questions: List[str]

@router.post("/hackrx/run")
async def process_document_from_url(request: Query):
    global uploaded_text
    url = request.documents
    questions = request.questions

    answers = []

    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        if response.status_code != 200:
            return {"error": "Failed to download document."}
        filebytes = response.content

    filename = url.split("?")[0].split("/")[-1] or "document.pdf"
    uploaded_text = extract_text(filename, filebytes).strip()

    if not uploaded_text:
        return {"error": "Failed to get text from the document."}

    if questions:
        encoded = tiktoken.encoding_for_model("gpt-3.5-turbo")
        tokens = encoded.encode(uploaded_text)
        trimmed_tokens = tokens[:7000]
        trimmed_text = encoded.decode(trimmed_tokens)

        for question in questions:
            prompt = (
                "You are an insurance assistant. Read the given document "
                "and answer the question of the user using only the document's content.\n\n"
                f"Document:\n{trimmed_text}\n\n"
                f"Question: {question}\nAnswer:"
            )
            try:
                result = sendRes(
                    uploaded_text=uploaded_text,
                    message=question,
                    full_prompt=prompt
                )
                answers.append(result[0])
            except Exception as e:
                return {
                    "error": "Large Language Model failed.",
                    "details": str(e)
                }

        return {"answers": answers}

    return {"error": "Did not provide arguments"}