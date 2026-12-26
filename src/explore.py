import duckdb
import pandas as pd

# title, desc, state, zip aur id nahi padhenge: model me kaam nahi aayenge
cols = ["issue_d", "revenue", "dti_n", "loan_amnt", "fico_n", "experience_c",
        "emp_length", "purpose", "home_ownership_n", "Default"]
df = pd.read_csv("data/loans.csv", usecols=cols)

print("ROWS, COLUMNS:", df.shape)
print("\nPEHLI 3 ROWS\n", df.head(3).T)
print("\nKHAALI VALUES\n", df.isna().sum())
print("\nMIN / MAX\n", df[["revenue", "dti_n", "loan_amnt", "fico_n"]].describe().loc[["min", "50%", "max"]])

df["year"] = df["issue_d"].astype(str).str.extract(r"(\d{4})")[0].astype(int)

def default_rate(group):
    return duckdb.sql(f"""
        SELECT {group} AS grp, COUNT(*) AS loans,
               ROUND(100.0 * AVG("Default"), 1) AS default_pct
        FROM df GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False)

print("\nKUL DEFAULT %:", round(100 * df["Default"].mean(), 2))
print("\nSAAL\n", default_rate("year"))
print("\nCREDIT SCORE\n", default_rate("CAST(FLOOR(fico_n / 20) * 20 AS INT)"))
print("\nPURPOSE\n", default_rate("purpose"))

# chhoti aur tez file, aage har script yahi padhegi
duckdb.sql("COPY df TO 'data/loans.parquet' (FORMAT parquet)")
print("\nloans.parquet ban gayi")
