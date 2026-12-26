import duckdb

PROFIT, LOSS = 12_000, 60_000      # maane hue numbers, har 1 lakh ke loan pe
TRAIN_END, VALID, TEST = 2013, 2014, 2015

def load():
    df = duckdb.read_parquet("data/loans.parquet").df()
    train = df[df["year"] <= TRAIN_END]
    valid = df[df["year"] == VALID]
    test = df[df["year"] == TEST]
    return train, valid, test

def money(data, approve):
    """100 applicants pe kitne rupaye bache ya doobe."""
    bad = data["Default"] == 1
    total = PROFIT * (approve & ~bad).sum() - LOSS * (approve & bad).sum()
    return 100 * total / len(data)

def report(name, data, approve):
    print(f"{name:<28} approve {100 * approve.mean():5.1f}%   "
          f"doobe {100 * data.loc[approve, 'Default'].mean():5.1f}%   "
          f"100 applicants pe Rs {money(data, approve):>10,.0f}")

if __name__ == "__main__":
    print(duckdb.sql("""SELECT year, COUNT(*) AS loans, ROUND(100 * AVG("Default"), 1) AS doobe_pct
                        FROM 'data/loans.parquet' GROUP BY 1 ORDER BY 1""").df().to_string(index=False))

    train, valid, test = load()
    print(f"\ntrain {len(train):,}   valid {len(valid):,}   test {len(test):,}\n")

    # sabse achha credit score cutoff 2014 pe chuno, 2015 pe sirf check karo
    best = max(range(660, 851, 5), key=lambda c: money(valid, valid["fico_n"] >= c))

    report("Sabko loan do", test, test["fico_n"] > 0)
    report(f"Credit score {best} ya upar", test, test["fico_n"] >= best)
