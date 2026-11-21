from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base

ENV_PATH = Path(__file__).resolve().parent / ".env"


class Settings(BaseSettings):
    db_host: str = "localhost"
    db_port: int = 3306
    db_name: str
    db_user: str
    db_password: str

    model_config = SettingsConfigDict(
        env_file=ENV_PATH, env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()

SQLALCHEMY_DATABASE_URL = URL.create(
    drivername="mysql+pymysql",
    username=settings.db_user,
    password=settings.db_password,
    host=settings.db_host,
    port=settings.db_port,
    database=settings.db_name,
)
Base = declarative_base()


class EconomicIndicator(Base):
    __tablename__ = "wb_observations"

    economy_code   = Column(String(3), primary_key=True, index=True)
    indicator_code = Column(String(50), primary_key=True, index=True)
    year           = Column(Integer, primary_key=True, index=True)
    value          = Column(Float)


class CountryModel(Base):
    __tablename__ = "wb_countries"

    iso3         = Column(String(3), primary_key=True)
    name         = Column(String(255))
    region       = Column(String(255))
    income_level = Column(String(50))


class IndicatorModel(Base):
    __tablename__ = "wb_indicators"

    code = Column(String(50), primary_key=True)
    name = Column(String(255))


class User(Base):
    __tablename__ = "users"

    id       = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(255), unique=True, index=True)
    password = Column(String(255))