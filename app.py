import csv
import io
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).parent
sys.path.append(str(ROOT / "src"))
from score import CARD, score

app = FastAPI(title="Credit Risk and Loan Decision Engine")
EARN, LOSE = 0.12, 0.60          # assumed: share of the loan earned if repaid, lost if not
MAX_ROWS, MAX_BYTES = 5000, 2_000_000

class Applicant(BaseModel):
    credit_score: float = Field(ge=660, le=850, examples=[700])
    income: float = Field(ge=5000, le=1_000_000, examples=[65000])
    loan_amount: float = Field(ge=1000, le=40_000, examples=[12000])
    dti: float = Field(ge=0, le=100, examples=[18])
    job_years: int | None = Field(default=None, ge=0, le=10, examples=[4])
    purpose: Literal[tuple(CARD["categories"]["purpose"]["weights"])] = "debt_consolidation"
    home: Literal[tuple(CARD["categories"]["home"]["weights"])] = "RENT"

def decide(applicant):
    result = score(applicant.model_dump())
    p = result["chance"]
    expected = applicant.loan_amount * (EARN * (1 - p) - LOSE * p)
    return {**result, "chance": round(100 * p, 1), "expected_profit": round(expected)}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(applicant: Applicant):
    return decide(applicant)

@app.post("/batch")
async def batch(request: Request):
    """Body is the text of a CSV file with one applicant per row."""
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(413, "The file is over 2 MB. Split it and try again.")
    try:
        rows = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
    except (UnicodeDecodeError, csv.Error):
        raise HTTPException(400, "This does not look like a CSV file.")
    if not rows:
        raise HTTPException(400, "The file has no applicants in it.")
    if len(rows) > MAX_ROWS:
        raise HTTPException(413, f"The file has more than {MAX_ROWS:,} applicants. Split it and try again.")
    missing = [c for c in Applicant.model_fields if c not in rows[0]]
    if missing:
        raise HTTPException(400, "Missing columns: " + ", ".join(missing))

    results, errors = [], []
    for line, row in enumerate(rows, start=2):
        try:
            applicant = Applicant(**{c: row[c] or None for c in Applicant.model_fields})
            results.append({"row": line, **applicant.model_dump(), **decide(applicant)})
        except ValidationError as e:
            first = e.errors()[0]
            errors.append({"row": line, "problem": f"{first['loc'][0]}: {first['msg']}"})
    return {"results": results, "errors": errors}

app.mount("/", StaticFiles(directory=ROOT / "static", html=True))
