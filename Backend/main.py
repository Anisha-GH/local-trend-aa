from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from db import engine, insert_sales_batch
from sqlalchemy import text
from utils import fetch_google_trends, fetch_current_weather, detect_weather_signals
from models import prophet_forecast, lgb_forecast_multi, generate_recommendations
import os
from datetime import datetime

app = FastAPI(title="HyperLocal Trend Engine (Hackathon)")

# ---------- Pydantic models ----------
class SalesRow(BaseModel):
    date: str  # YYYY-MM-DD
    state: str
    city: str
    category: str
    units_sold: float
    price: float = None

class IngestSales(BaseModel):
    rows: list[SalesRow]

class ForecastRequest(BaseModel):
    city: str
    state: str | None = None
    category: str | None = None
    periods: int = 30

class TrendRequest(BaseModel):
    keywords: list[str]
    geo: str = "IN"
    timeframe: str = "today 12-m"

# ---------- Endpoints ----------
@app.post("/ingest/sales")
def ingest_sales(payload: IngestSales):
    rows = []
    for r in payload.rows:
        rows.append({
            "date": datetime.fromisoformat(r.date).date(),
            "state": r.state,
            "city": r.city,
            "category": r.category,
            "units_sold": r.units_sold,
            "price": r.price
        })
    df = pd.DataFrame(rows)
    insert_sales_batch(df)
    return {"status": "ok", "inserted": len(df)}

@app.get("/sales/sample")
def sales_sample(limit: int = 20):
    with engine.begin() as conn:
        res = conn.execute(text(f"SELECT * FROM sales ORDER BY date DESC LIMIT :l"), {"l": limit}).mappings().all()
    return {"rows": [dict(r) for r in res]}

@app.post("/trends/google")
def google_trends(req: TrendRequest):
    df = fetch_google_trends(req.keywords, geo=req.geo, timeframe=req.timeframe)
    # return last 30 days mean as convenience
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail="No trends found")
    summary = df.tail(30).mean().to_dict()
    return {"summary_last_30_days": summary, "raw_head": df.tail().to_dict(orient='index')}

@app.get("/weather/{city}")
def weather_city(city: str):
    w = fetch_current_weather(city)
    if "error" in w:
        raise HTTPException(status_code=404, detail=w["error"])
    flags = detect_weather_signals(w)
    return {"weather": w, "flags": flags}

@app.post("/forecast/lgb")
def forecast_lgb(periods: int = 30):
    # fetch all sales
    import pandas as pd
    with engine.begin() as conn:
        res = conn.execute(text("SELECT date,state,city,category,units_sold FROM sales")).mappings().all()
        df = pd.DataFrame([dict(r) for r in res])
    if df.empty:
        raise HTTPException(status_code=400, detail="No sales data ingested")
    preds = lgb_forecast_multi(df.rename(columns={'units_sold':'units_sold','date':'date'}), periods=periods)
    # baseline is historical df
    baseline = df.rename(columns={'date':'date','units_sold':'units_sold'})
    recs = generate_recommendations(preds, baseline)
    return {"predictions_count": len(preds), "recommendations": recs, "predictions_sample": preds.head(10).to_dict(orient='records')}

@app.post("/forecast/prophet")
def forecast_prophet(req: ForecastRequest):
    # fetch historical for requested city+category
    with engine.begin() as conn:
        q = text("SELECT date, units_sold FROM sales WHERE city=:city " + ("AND category=:cat" if req.category else ""))
        params = {"city": req.city}
        if req.category:
            params["cat"] = req.category
        res = conn.execute(q, params).mappings().all()
    df = pd.DataFrame([dict(r) for r in res])
    if df.empty or len(df) < 20:
        raise HTTPException(status_code=400, detail="Not enough data for Prophet forecast; need >=20 rows")
    series = df.rename(columns={'date':'ds','units_sold':'y'})
    series['ds'] = pd.to_datetime(series['ds'])
    forecast = prophet_forecast(series[['ds','y']], periods=req.periods)
    # return next N days
    future = forecast.tail(req.periods)
    # compute percent change vs last period mean
    last_hist_mean = series['y'].tail(30).mean()
    future_mean = future['yhat'].mean()
    pct = pretty_pct_change(last_hist_mean, future_mean)
    return {"city": req.city, "category": req.category, "forecast_sample": future.head(10).to_dict(orient='records'), "expected_change_vs_past_30days": pct}

@app.get("/")
def root():
    return {"ok": True, "msg": "HyperLocal Trend Engine running"}