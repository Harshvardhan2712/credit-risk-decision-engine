import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from baseline import LOSS, PROFIT, load, money, report
from features import HOMES, PURPOSES, make_features

CUTOFF = PROFIT / (PROFIT + LOSS)          # 12 / 72 = 6 me 1

train, valid, test = load()
X_train, X_valid, X_test = map(make_features, (train, valid, test))
y_train, y_valid, y_test = train["Default"], valid["Default"], test["Default"]

# Model 1: logistic regression, seedha aur samajhne me aasaan
cats = ["purpose", "home"]
nums = [c for c in X_train.columns if c not in cats]
logistic = make_pipeline(
    make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        (OneHotEncoder(handle_unknown="ignore"), cats)),
    LogisticRegression(max_iter=1000))
logistic.fit(X_train, y_train)

# Model 2: LightGBM. rules: +1 = badhe toh risk badhe, -1 = badhe toh risk ghate, 0 = khud seekhe
rules = {"credit_score": -1, "income": -1, "dti": 1, "loan_amount": 1, "loan_to_income": 1}
model = lgb.LGBMClassifier(
    n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=500,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
    monotone_constraints=[rules.get(c, 0) for c in X_train.columns])
model.fit(X_train, y_train, eval_X=X_valid, eval_y=y_valid, categorical_feature=cats,
          callbacks=[lgb.early_stopping(50, verbose=False)])

# Calibration: 2014 pe score ko sahi "chance" me badlo
raw_valid = model.predict(X_valid, raw_score=True).reshape(-1, 1)
fix = LogisticRegression().fit(raw_valid, y_valid)
raw_test = model.predict(X_test, raw_score=True).reshape(-1, 1)
chance = fix.predict_proba(raw_test)[:, 1]

print("AUC, test 2015 (0.5 = tukka, 1.0 = perfect)")
print(f"  sirf credit score    {roc_auc_score(y_test, -test['fico_n']):.3f}")
print(f"  logistic regression  {roc_auc_score(y_test, logistic.predict_proba(X_test)[:, 1]):.3f}")
print(f"  LightGBM             {roc_auc_score(y_test, chance):.3f}   ({model.best_iteration_} trees)")

print("\nCALIBRATION: model ne kaha vs sach me dooba")
for part in np.array_split(np.argsort(chance), 5):
    print(f"  {100 * chance[part].mean():5.1f}%   {100 * y_test.iloc[part].mean():5.1f}%")

print("\nPAISA, test 2015")
best = max(range(660, 851, 5), key=lambda c: money(valid, valid["fico_n"] >= c))
rule = test["fico_n"] >= best
report("Sabko loan do", test, test["fico_n"] > 0)
report(f"Credit score {best} ya upar", test, rule)
report("Model, chance 17% se kam", test, test["Default"].notna() & (chance < CUTOFF))
same = test["Default"].notna() & (chance <= np.quantile(chance, rule.mean()))
report("Model, utne hi approve", test, same)

Path("models").mkdir(exist_ok=True)
model.booster_.save_model("models/model.txt")
Path("models/calibration.json").write_text(json.dumps(
    {"slope": float(fix.coef_[0][0]), "intercept": float(fix.intercept_[0]), "cutoff": CUTOFF}))
print("\nmodels folder me model save ho gaya")

# ---------- Step 6: kya faisla bharose layak hai? ----------
raw_log_valid = logistic.decision_function(X_valid).reshape(-1, 1)
raw_log_test = logistic.decision_function(X_test).reshape(-1, 1)
fix_log = LogisticRegression().fit(raw_log_valid, y_valid)
chance_log = fix_log.predict_proba(raw_log_test)[:, 1]
print("\nDONO MODEL KA PAISA (100 applicants pe)")
print(f"  logistic Rs {money(test, chance_log < CUTOFF):,.0f}   LightGBM Rs {money(test, chance < CUTOFF):,.0f}")

def money_at(data, approve, profit, loss):
    bad = data["Default"] == 1
    return 100 * (profit * (approve & ~bad).sum() - loss * (approve & bad).sum()) / len(data)

print("\nAGAR KAMAI AUR NUKSAAN ALAG HOTE")
print("  kamai   nuksaan  cutoff   score rule       model")
for profit, loss in [(12000, 60000), (8000, 60000), (16000, 60000), (12000, 45000), (12000, 75000)]:
    cut = profit / (profit + loss)
    top = max(range(660, 851, 5), key=lambda c: money_at(valid, valid["fico_n"] >= c, profit, loss))
    print(f"  {profit:>6,} {loss:>8,}  {100 * cut:5.1f}%  Rs {money_at(test, test['fico_n'] >= top, profit, loss):>8,.0f}"
          f"  Rs {money_at(test, chance < cut, profit, loss):>8,.0f}")

print("\nTEEN FAISLE (17% ke aas paas 3 point wale insaan dekhega)")
low, high = CUTOFF - 0.03, CUTOFF + 0.03
for name, who in [("Approve", chance < low), ("Insaan dekhe", (chance >= low) & (chance <= high)), ("Decline", chance > high)]:
    print(f"  {name:<13} {100 * who.mean():5.1f}% log   sach me doobe {100 * y_test[who].mean():5.1f}%")

print("\nFAIRNESS: income ke 4 barabar group")
group = test["revenue"].rank(pct=True).mul(4).clip(upper=3.999).astype(int)
for g, name in enumerate(["Sabse kam", "Kam", "Zyada", "Sabse zyada"]):
    who = (group == g).to_numpy()
    yes = who & (chance < CUTOFF)
    good = who & (y_test == 0).to_numpy()
    print(f"  {name:<12} approve {100 * yes.sum() / who.sum():5.1f}%   approve me se doobe {100 * y_test[yes].mean():5.1f}%"
          f"   achhe logon me approve {100 * (yes & good).sum() / good.sum():5.1f}%")

# ---------- Step 7: logistic model ko chhoti JSON file me save karo ----------
numbers = logistic[0].named_transformers_["pipeline"]
onehot = logistic[0].named_transformers_["onehotencoder"]
weights = logistic[1].coef_[0]
card = {"intercept": logistic[1].intercept_[0], "slope": fix_log.coef_[0][0], "shift": fix_log.intercept_[0],
        "cutoff": CUTOFF, "low": low, "high": high, "numbers": {}, "categories": {}}
for i, col in enumerate(nums):
    card["numbers"][col] = {"median": numbers[0].statistics_[i], "mean": numbers[1].mean_[i],
                            "scale": numbers[1].scale_[i], "weight": weights[i]}
at = len(nums)
for col, names, seen in zip(cats, [PURPOSES, HOMES], onehot.categories_):
    w = dict(zip([names[int(s)] for s in seen], weights[at:at + len(seen)]))
    card["categories"][col] = {"weights": w, "average": float(X_train[col].map(lambda v: w[names[int(v)]]).mean())}
    at += len(seen)
Path("models/scorecard.json").write_text(json.dumps(card, indent=2, default=float))

from score import score
gap = 0
for i in range(300):
    row = X_test.iloc[i].to_dict()
    row["purpose"], row["home"] = PURPOSES[int(row["purpose"])], HOMES[int(row["home"])]
    gap = max(gap, abs(score(row)["chance"] - chance_log[i]))
print("\nWEIGHTS (+ matlab risk badhata hai)")
for col in nums:
    print(f"  {col:<15} {card['numbers'][col]['weight']:+.3f}")
print(f"\nDONO MODEL KA PAISA: logistic Rs {money(test, chance_log < CUTOFF):,.0f}   LightGBM Rs {money(test, chance < CUTOFF):,.0f}")
print(f"API aur training ka sabse bada fark: {gap:.6f}")

# ---------- Step 8: website ke liye report.json aur sample.csv ----------
is_bad = y_test.to_numpy() == 1
slot = np.minimum((chance_log * 1200).astype(int), 1199)          # chance ko 1200 chhote khaano me baanta
scores = list(range(660, 851, 5))
above = lambda data, bad: [int(((data["fico_n"] >= c) & (data["Default"] == bad)).sum()) for c in scores]
ok = chance_log < CUTOFF
top_same = chance_log <= np.quantile(chance_log, rule.mean())
auc = lambda s: round(float(roc_auc_score(y_test, s)), 3)
site = {
    "train_loans": len(train), "test_loans": len(test),
    "good": np.bincount(slot[~is_bad], minlength=1200).tolist(), "bad": np.bincount(slot[is_bad], minlength=1200).tolist(),
    "scores": scores, "valid_loans": len(valid),
    "valid_good": above(valid, 0), "valid_bad": above(valid, 1), "test_good": above(test, 0), "test_bad": above(test, 1),
    "auc": {"Credit score only": auc(-test["fico_n"]), "LightGBM": auc(chance), "Logistic regression": auc(chance_log)},
    "calibration": [[round(100 * float(chance_log[p].mean()), 1), round(100 * float(is_bad[p].mean()), 1)]
                    for p in np.array_split(np.argsort(chance_log), 10)],
    "same_approvals": {"rule": round(100 * float(is_bad[rule].mean()), 1), "model": round(100 * float(is_bad[top_same].mean()), 1)},
    "fairness": [{"group": name, "good_approved": round(100 * float(ok[(group == g) & ~is_bad].mean()), 1),
                  "failed": round(100 * float(is_bad[(group == g) & ok].mean()), 1)}
                 for g, name in enumerate(["Lowest income", "Lower middle", "Upper middle", "Highest income"])]}
# website ke "Borderline" button ke liye wo credit score jahan chance theek cutoff pe ho
person = {"income": 65000, "loan_amount": 11000, "dti": 18, "job_years": 5, "purpose": "debt_consolidation", "home": "MORTGAGE"}
site["borderline_score"] = min(range(660, 851), key=lambda c: abs(score({**person, "credit_score": c})["chance"] - CUTOFF))
Path("static").mkdir(exist_ok=True)
Path("static/report.json").write_text(json.dumps(site))

fits = test[test["revenue"].between(5000, 1e6) & test["dti_n"].between(0, 100) & test["fico_n"].between(660, 850)
            & test["loan_amnt"].between(1000, 40000)].sample(500, random_state=7)
sample = make_features(fits)[["credit_score", "income", "loan_amount", "dti", "job_years"]]
sample["job_years"] = sample["job_years"].astype("Int64")
sample["purpose"], sample["home"] = fits["purpose"], fits["home_ownership_n"]
sample.to_csv("static/sample.csv", index=False)
print("\nCUTOFF pe approve", f"{100 * ok.mean():.1f}%, doobe {100 * is_bad[ok].mean():.1f}%")
print("Utne hi approve pe doobe: score rule", site["same_approvals"]["rule"], " model", site["same_approvals"]["model"])
print("static/report.json aur static/sample.csv ban gayi")
