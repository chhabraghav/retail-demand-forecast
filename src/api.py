from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.forecast import Forecaster

state = {}


@asynccontextmanager
async def lifespan(app):
    state["forecaster"] = Forecaster()  # load data and model once, at startup
    yield


app = FastAPI(title="Retail demand forecast", lifespan=lifespan)


def _rows(frame):
    return [
        {
            "date": str(r.Date.date()),
            "forecast": round(float(r.forecast), 2),
            "model": round(float(r.model), 2),
            "baseline": round(float(r.baseline), 2),
        }
        for r in frame.itertuples()
    ]


@app.get("/health")
def health():
    f = state["forecaster"]
    return {"status": "ok", "last_data_date": str(f.origin.date()), "series": int(f.table[["Store", "Dept"]].drop_duplicates().shape[0])}


@app.get("/forecast/{store}/{dept}")
def forecast_series(store: int, dept: int):
    frame = state["forecaster"].series(store, dept)
    if frame.empty:
        raise HTTPException(status_code=404, detail="No forecast for that store and department")
    return {"store": store, "dept": dept, "forecasts": _rows(frame)}


@app.get("/forecast/{store}/{dept}/{week}")
def forecast_week(store: int, dept: int, week: date):
    frame = state["forecaster"].one(store, dept, week)
    if frame.empty:
        raise HTTPException(status_code=404, detail="No forecast for that store, department and date")
    return {"store": store, "dept": dept, **_rows(frame)[0]}