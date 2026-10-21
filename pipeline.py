import time
import urllib3
import warnings
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import requests
import sqlalchemy as sa
import wbgapi as wb
from pydantic import ValidationError
from sqlalchemy import CreateTable

# Force SSL off + retry on connection resets caused by VPN/proxy HTTPS interception
warnings.filterwarnings("ignore", category=urllib3.exceptions.InsecureRequestWarning)

_retry_strategy = Retry(
    total=6,
    backoff_factor=1.5,          # waits 0s, 1.5s, 3s, 4.5s, 6s, 7.5s between retries
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    raise_on_status=False,
)


class _NoVerifyAdapter(HTTPAdapter):
    """HTTPAdapter: disables SSL verification and retries on connection errors."""
    def __init__(self):
        super().__init__(max_retries=_retry_strategy)

    def send(self, request, **kwargs):
        kwargs["verify"] = False
        return super().send(request, **kwargs)


_wb_session = requests.Session()
_wb_session.mount("https://", _NoVerifyAdapter())
_wb_session.mount("http://", _NoVerifyAdapter())
wb.requests = _wb_session

from config import SQLALCHEMY_DATABASE_URL
from main import Country, Indicator, Observation

metadata = sa.MetaData()
engine = sa.create_engine(SQLALCHEMY_DATABASE_URL, pool_pre_ping=True)

wb_countries = sa.Table(
    "wb_countries", metadata,
    sa.Column("iso3", sa.String(3), primary_key=True),
    sa.Column("name", sa.String(255)),
    sa.Column("region", sa.String(255)),
    sa.Column("income_level", sa.String(50)),
)

wb_indicators = sa.Table(
    "wb_indicators", metadata,
    sa.Column("code", sa.String(50), primary_key=True),
    sa.Column("name", sa.String(500)),
)

wb_observations = sa.Table(
    "wb_observations", metadata,
    sa.Column("economy_code", sa.String(3)),
    sa.Column("indicator_code", sa.String(50)),
    sa.Column("year", sa.Integer),
    sa.Column("value", sa.Float),
    sa.PrimaryKeyConstraint("economy_code", "indicator_code", "year"),
)



def fetch_country(iso3: str, indicator_id: str, start: int = 2000, end: int = 2025) -> Country:
    """Fetch one country/indicator series and validate it with Pydantic."""
    obs = []
    for row in wb.data.fetch(indicator_id, iso3, time=range(start, end + 1)):
        year = int(row["time"].replace("YR", ""))
        try:
            obs.append(Observation(year=year, value=row["value"]))
        except ValidationError as e:
            print(f"Rejected {iso3} {year}: {e.errors()[0]['msg']}")

    return Country(
        iso3=iso3,
        country=wb.economy.get(iso3)["value"],
        indicator=Indicator(code=indicator_id, name=wb.series.get(indicator_id)["value"]),
        observations=obs,
    )


def save_country(country: Country) -> int:
    """Insert a validated Country (+ its observations) into MySQL. Returns rows inserted."""
    rows_saved = 0
    with engine.begin() as conn:
        # Upsert country
        conn.execute(
            wb_countries.insert().prefix_with("IGNORE"),
            {"iso3": country.iso3, "name": country.country, "region": None, "income_level": None},
        )
        # Upsert indicator
        conn.execute(
            wb_indicators.insert().prefix_with("IGNORE"),
            {"code": country.indicator.code, "name": country.indicator.name},
        )
        # Upsert observations
        for obs in country.observations:
            result = conn.execute(
                wb_observations.insert().prefix_with("IGNORE"),
                {
                    "economy_code": country.iso3,
                    "indicator_code": country.indicator.code,
                    "year": obs.year,
                    "value": obs.value,
                },
            )
            rows_saved += result.rowcount
    return rows_saved


if __name__ == "__main__":
    metadata.create_all(engine)
    INDICATOR_ID = "NY.GDP.PCAP.CD"

    # World Bank Sub-Saharan Africa country list (hardcoded to avoid VPN-blocked /region endpoint)
    SSA_COUNTRIES = [
        "AGO", "BEN", "BWA", "BFA", "BDI", "CPV", "CMR", "CAF", "TCD", "COM",
        "COD", "COG", "CIV", "DJI", "ERI", "SWZ", "ETH", "GAB", "GMB", "GHA",
        "GIN", "GNB", "GNQ", "KEN", "LSO", "LBR", "MDG", "MWI", "MLI", "MRT",
        "MUS", "MOZ", "NAM", "NER", "NGA", "RWA", "STP", "SEN", "SLE", "SOM",
        "ZAF", "SSD", "SDN", "TZA", "TGO", "UGA", "ZMB", "ZWE",
    ]

    total_saved = 0
    for i, country_code in enumerate(SSA_COUNTRIES, 1):
        try:
            country = fetch_country(country_code, INDICATOR_ID)
            saved = save_country(country)
            total_saved += saved
            print(f"[{i}/{len(SSA_COUNTRIES)}] {country.country}: {len(country.observations)} obs, {saved} saved")
        except Exception as exc:
            print(f"[{i}/{len(SSA_COUNTRIES)}] {country_code}: SKIPPED — {exc.__class__.__name__}: {exc}")
            time.sleep(2)
    print(f"\nDone. Total rows saved to MySQL: {total_saved}")