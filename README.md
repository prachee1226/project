# Credit Default API on Vercel

## Endpoints
- GET `/` – health check
- GET `/evaluate?model=Random%20Forest` – returns metrics
- POST `/predict` – JSON body with:
```json
{
  "model": "Random Forest",
  "LIMIT_BAL": 10000,
  "SEX": 1,
  "EDUCATION": 2,
  "MARRIAGE": 1,
  "AGE": 30,
  "PAY_0": 0,
  "PAY_2": 0,
  "PAY_3": 0,
  "PAY_4": 0,
  "PAY_5": 0
}
```

## Deploy on Vercel
1. Commit this repo to GitHub/GitLab.
2. Import into Vercel.
3. Framework preset: "Other".
4. Root directory: repository root.
5. No build command needed. Ensure `vercel.json` exists.
6. Deploy. The function lives at `/` with routes defined in `vercel.json`.

Notes:
- CSV file `UCI_Credit_Card.csv` must remain at repo root.
- Cold starts will retrain briefly; subsequent requests are cached per model.
