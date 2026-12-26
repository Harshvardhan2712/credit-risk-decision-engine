import json
import math
from pathlib import Path

CARD = json.loads((Path(__file__).parent.parent / "models" / "scorecard.json").read_text())
FACTORS = {"credit_score": "Credit score", "dti": "Existing debt", "job_years": "Time in job",
           "purpose": "Loan purpose", "home": "Home ownership"}      # baaki sab: loan vs income

def to_chance(points):
    return 1 / (1 + math.exp(-(CARD["slope"] * points + CARD["shift"])))

def score(a):
    a = {**a, "loan_to_income": min(a["loan_amount"] / a["income"], 2)}
    parts, base = {}, CARD["intercept"]
    for col, n in CARD["numbers"].items():
        value = a[col]
        if value is None or math.isnan(value):
            value = n["median"]
        name = FACTORS.get(col, "Loan size vs income")
        parts[name] = parts.get(name, 0) + n["weight"] * (value - n["mean"]) / n["scale"]
    for col, c in CARD["categories"].items():
        parts[FACTORS[col]] = c["weights"][a[col]] - c["average"]
        base += c["average"]

    total = base + sum(parts.values())
    chance = to_chance(total)
    decision = "Approve" if chance < CARD["low"] else "Decline" if chance > CARD["high"] else "Manual review"

    # har wajah: agar ye cheez average hoti toh chance kitna badalta
    effects = {name: 100 * (chance - to_chance(total - p)) for name, p in parts.items()}
    order = {"Approve": lambda e: e, "Decline": lambda e: -e, "Manual review": lambda e: -abs(e)}[decision]
    top = sorted(effects.items(), key=lambda item: order(item[1]))[:3]
    return {"chance": chance, "decision": decision,
            "reasons": [{"factor": name, "points": round(e, 1)} for name, e in top]}
