from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, or_
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.exc import OperationalError
from routers import users_account
from routers import wdi 

app.include_router(users_account.router, prefix="/api", tags=["users_account"])
app.include_router(wdi.router, prefix="/api", tags=["wdi"])

# Reuse the validated connection URL from config (reads .env via pydantic-settings)
from config import SQLALCHEMY_DATABASE_URL, EconomicIndicator, CountryModel, IndicatorModel

BASE_DIR = Path(__file__).resolve().parent

engine       = create_engine(SQLALCHEMY_DATABASE_URL, pool_pre_ping=True)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

app = FastAPI(title="Economic Indicator API", version="1.0")

# Safety net so the page also works if index.html is opened as a local file
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ── Pydantic response schema ─────────────────────────────────────────────────
class IndicatorRow(BaseModel):
    country:        Optional[str]   = None
    economy_code:   str
    indicator_name: Optional[str]   = None
    indicator_code: str
    year:           int
    value:          Optional[float] = None

    model_config = {"from_attributes": True}  # read SQLAlchemy ORM objects


# ── DB dependency ────────────────────────────────────────────────────────────
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Frontend (serves the neo-brutalist page) ─────────────────────────────────
@app.get("/app", include_in_schema=False)
async def frontend():
    return FileResponse(BASE_DIR / "index.html")

# ── Root endpoint ────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Economic Indicator API",
        "docs_url": "/docs",
        "frontend_url": "/app",
        "search_endpoint": "/wdi/economic-data/search",
    }


# ── Search endpoint ──────────────────────────────────────────────────────────
@app.get("/wdi/economic-data/search", response_model=list[IndicatorRow])
def search_data(
    country:    Optional[str]       = None,
    year:       Optional[int]       = None,
    limit:      int                 = Query(100, ge=1, le=1000),
    offset:     int                 = Query(0, ge=0),
    # Query(...) is required: without it FastAPI treats list[str] as a request
    # body, so ?indicators=A&indicators=B would be silently ignored.
    indicators: Optional[list[str]] = Query(None),
    min_value:  Optional[float]     = None,
    max_value:  Optional[float]     = None,
    db:         Session             = Depends(get_db),
):
    try:
        query = (
            db.query(
                EconomicIndicator.economy_code,
                CountryModel.name.label("country"),
                EconomicIndicator.indicator_code,
                IndicatorModel.name.label("indicator_name"),
                EconomicIndicator.year,
                EconomicIndicator.value,
            )
            .outerjoin(CountryModel, EconomicIndicator.economy_code == CountryModel.iso3)
            .outerjoin(IndicatorModel, EconomicIndicator.indicator_code == IndicatorModel.code)
        )

        if country:
            country_clean = country.strip()
            query = query.filter(
                or_(
                    CountryModel.name.ilike(f"%{country_clean}%"),
                    EconomicIndicator.economy_code.ilike(f"%{country_clean}%"),
                )
            )

        if indicators:
            query = query.filter(
                or_(
                    EconomicIndicator.indicator_code.in_(indicators),
                    IndicatorModel.name.in_(indicators),
                )
            )

        if year:
            query = query.filter(EconomicIndicator.year == year)

        if min_value is not None:
            query = query.filter(EconomicIndicator.value >= min_value)

        if max_value is not None:
            query = query.filter(EconomicIndicator.value <= max_value)

        results = query.offset(offset).limit(limit).all()

    except OperationalError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Database connection failed: {e.orig}",
        )

    return results

