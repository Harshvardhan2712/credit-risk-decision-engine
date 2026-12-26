# Credit Risk and Loan Decision Engine

**With the same number of approvals, 23% fewer loans fail than with a simple credit score rule. At the break-even cutoff, the model makes 91% more profit.**

Live site: https://loan-decision-engine.onrender.com
(free hosting, so the first visit can take about a minute to wake up)

## The question

Which applicants should get a loan, so that the lender loses less money?

If a repaid $100 loan earns $12 and a failed one loses $60, one bad loan wipes out the profit of five good ones. So a loan is only worth giving when the chance of failure is below 12 / 72, about 17%. The model estimates that chance, and the decision follows from the money.

## Results

Trained on 230,702 loans from 2007 to 2013, tuned on 223,102 loans from 2014, and tested on 375,543 loans from 2015 that the model never saw.

| Rule | Approved | Approved loans that failed | Profit per $100 requested |
|---|---|---|---|
| Approve everyone | 100% | 20.2% | -$2.53 |
| Credit score 705 or above | 30.4% | 13.3% | $0.74 |
| **This model** | **46.4%** | **12.4%** | **$1.41** |

When the model approves the same share of people as the score rule (30.4%), 10.3% of its loans fail instead of 13.3%.

## What the site does

| Page | What you can do |
|---|---|
| Decide | Score one borrower and see the three things that pushed the risk most |
| Batch | Upload a CSV of up to 5,000 applicants and download every decision |
| Strategy | Change the profit, the loss and the cutoff, and see the result on the 2015 loans |
| Model report | Check the accuracy, the calibration, the fairness and the limits |

Loans within 3 points of the 17% line go to manual review instead of an automatic answer.

## Choices worth explaining

- **Split by time, not at random.** A lender only knows the past, so the model is tested on a later year.
- **2016 to 2018 are left out.** The data only has finished loans, so recent years are incomplete.
- **Logistic regression over LightGBM.** Their AUC was 0.658 and 0.657. LightGBM added nothing, so the simpler model went live.
- **No state or zip code.** They can stand in for a person's background.
- **Small server.** The trained model is exported to one JSON file, so the live API needs no machine learning libraries.

## Limits

- The data has no interest rates, so the $12 and $60 are assumptions. The Strategy page lets you test others.
- Only approved loans are in the data. Nobody knows if refused applicants would have repaid.
- The model is slightly optimistic in most risk groups. For example, where it said 27.4%, 30.7% failed.
- It is stricter on low incomes. Of the people who did repay, it would have approved 33% in the lowest income group and 72% in the highest.
- This is a learning project, not a tool for real lending decisions.

## Run it

The site:

```
pip install -r requirements.txt
uvicorn app:app
```

To train it again, download the [dataset](https://zenodo.org/records/11295916), save the CSV as `data/loans.csv`, then:

```
pip install -r requirements-train.txt
python src/explore.py
python src/train.py
```

## Files

| File | Job |
|---|---|
| `src/explore.py` | First look at the data, saves a smaller copy |
| `src/baseline.py` | Time split, profit calculation, simple rules |
| `src/features.py` | Turns loan details into model inputs |
| `src/train.py` | Trains, tests and exports the model |
| `src/score.py` | Risk, decision and reasons for one applicant |
| `app.py` | API and website |

Data: *Lending Club loan dataset for granting models*, Zenodo, CC BY 4.0.
