from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).resolve().parent / ".env"


class Indicator(BaseModel):
    code: str
    name: str


class Observation(BaseModel):
    year: int
    value: float | None = None

    @field_validator("year")
    @classmethod
    def year_in_range(cls, v):
        if not 1960 <= v <= 2026:
            raise ValueError("Year must be in range 1960-2026")
        return v

    @field_validator("value")
    @classmethod
    def value_not_negative(cls, v):
        if v is not None and v < 0:
            raise ValueError("Value must be non-negative")
        return v


class Country(BaseModel):
    iso3: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    country: str
    indicator: Indicator
    observations: list[Observation]

    @model_validator(mode="after")
    def no_duplicate_years(self):
        years = [o.year for o in self.observations]
        if len(years) != len(set(years)):
            raise ValueError(f"{self.iso3}: duplicate years found")
        return self


class Settings(BaseSettings):
    db_host: str = "localhost"
    db_port: int = 3306
    db_name: str
    db_user: str
    db_password: str

    model_config = SettingsConfigDict(
        env_file=ENV_PATH, env_file_encoding="utf-8", extra="ignore"
    )