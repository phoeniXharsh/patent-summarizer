import json
import os
import time
import asyncio
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import Dict
import uvicorn

from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import LLMChain

# --- Configuration ---
# The API key should be set as an environment variable for security.
# You can set it in your terminal: `export API_KEY="your_api_key_here"` (for Linux/macOS)
# or `$env:API_KEY = "your_api_key_here"` (for PowerShell)
API_KEY = os.getenv("API_KEY")

if not API_KEY:
    raise ValueError("API_KEY environment variable not set.")

DATA_DIRECTORY = "patent_jsons"

# --- In-memory Data Storage ---
patent_claims_db: Dict[str, str] = {}

# --- Data Preprocessing and Loading ---
def load_patent_data():
    """Loads all patent claims from JSON files into an in-memory dictionary."""
    print(f"Loading patent data from '{DATA_DIRECTORY}'...")
    
    if not os.path.isdir(DATA_DIRECTORY):
        print(f"Error: The directory '{DATA_DIRECTORY}' does not exist.")
        return

    for filename in os.listdir(DATA_DIRECTORY):
        if filename.endswith('.json'):
            filepath = os.path.join(DATA_DIRECTORY, filename)
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    patent_number = data.get('patent_number')
                    
                    if patent_number:
                        all_claims_text = []
                        for claim_set in data.get('claims', []):
                            # Find the English claims
                            if claim_set.get('lang', '').lower() == 'en':
                                for claim in claim_set.get('claims', []):
                                    all_claims_text.append(claim.get('paragraph_markup', ''))
                                break
                        
                        patent_claims_db[patent_number] = "\n".join(all_claims_text)
                        print(f"  - Loaded claims for patent: {patent_number}")
            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Skipping file '{filename}' due to a data format error: {e}")
            except Exception as e:
                print(f"An unexpected error occurred with '{filename}': {e}")
    
    if not patent_claims_db:
        print(f"Warning: No patent data was loaded from '{DATA_DIRECTORY}'.")
    
    print("Patent data loading complete.")


# --- LLM API Call with Langchain ---
async def summarize_with_llm(claims_text: str) -> str:
    """Sends claims to the LLM for summarization using Langchain."""

    prompt_template = """You are a patent expert. Your task is to generate a concise, technical summary of the provided patent claims. 

**Instructions:**
1.  Read all the claims provided below.
2.  Identify the main invention described in the independent claim(s).
3.  Identify any key features or components introduced by the dependent claims.
4.  Synthesize this information into a single paragraph.
5.  The summary should be 2-3 sentences long.
6.  Start directly with the summary; do not use introductory phrases like "This invention describes..." or "The patent claims..."
7.  Focus on the technical aspects and function of the invention, not its legal implications.

**Patent Claims to Summarize:**
{claims_text}

**Concise Summary:**
"""

    prompt = PromptTemplate(template=prompt_template, input_variables=["claims_text"])
    
    # Initialize the Langchain LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-preview-05-20", 
        google_api_key=API_KEY, 
        temperature=0.3
    )
    
    # Create an LLMChain
    llm_chain = LLMChain(prompt=prompt, llm=llm, verbose=False)
    
    # The Langchain call itself handles retries and async behavior
    try:
        response = await llm_chain.arun(claims_text=claims_text)
        return response.strip()
    except Exception as e:
        print(f"Langchain LLM call failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to get a summary from the LLM.")


# --- FastAPI Application ---
app = FastAPI(
    title="Patent Summarizer API",
    description="A RESTful API to summarize patent claims using Langchain and a Large Language Model."
)

class SummaryResponse(BaseModel):
    ucid: str
    summary: str

@app.on_event("startup")
async def startup_event():
    load_patent_data()

@app.get("/summarize", response_model=SummaryResponse)
async def summarize_claims(ucid: str = Query(..., description="The Unique Claim Identifier")):
    """Accepts a UCID and returns a concise summary of the corresponding patent claims."""
    
    try:
        patent_number_prefix = ucid.split('-CLM-')[0]
    except IndexError:
        raise HTTPException(status_code=400, detail="Invalid UCID format. Expected format: 'US-1234567-A-CLM-00001'.")

    claims_text = patent_claims_db.get(patent_number_prefix)

    if not claims_text:
        raise HTTPException(status_code=404, detail=f"UCID with patent number '{patent_number_prefix}' not found.")

    summary = await summarize_with_llm(claims_text)
    
    return SummaryResponse(ucid=ucid, summary=summary)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)