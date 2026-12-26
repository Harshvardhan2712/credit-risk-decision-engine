import pandas as pd

PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
            "small_business", "medical", "car", "moving", "vacation", "house", "wedding",
            "renewable_energy", "educational"]
HOMES = ["MORTGAGE", "RENT", "OWN", "OTHER"]
YEARS = {"< 1 year": 0, "1 year": 1, "10+ years": 10, **{f"{n} years": n for n in range(2, 10)}}

def make_features(df):
    """Training aur API dono yahi function use karenge, taaki dono jagah same hisaab ho."""
    income = df["revenue"].clip(lower=1)
    return pd.DataFrame({
        "credit_score": df["fico_n"],
        "income": income,
        "dti": df["dti_n"].where(df["dti_n"].between(0, 100)),   # 999 jaisi value = pata nahi
        "loan_amount": df["loan_amnt"],
        "loan_to_income": (df["loan_amnt"] / income).clip(upper=2),
        "job_years": df["emp_length"].map(YEARS),                # "NI" = pata nahi
        "purpose": df["purpose"].map(PURPOSES.index),
        "home": df["home_ownership_n"].map(HOMES.index),
    }).astype(float)
