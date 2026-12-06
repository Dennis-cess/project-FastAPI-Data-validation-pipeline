from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base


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

class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000, description="The user's query")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of context chunks to retrieve")
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)


class SourceChunk(BaseModel):
    score: float = Field(..., description="Cosine similarity score")
    source: str = Field(..., description="Source document name")
    text: str = Field(..., description="Chunk content")
    child_id: str | None = Field(default=None, description="Child chunk identifier")
    parent_id: str | None = Field(default=None, description="Parent chunk identifier")


class LLMResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


class Rag_Settings(BaseSettings):
    gemini_api_key: str
    gemini_model: str = "gemini-3.8-flash"
    llm_model: str = "gemini-3.8-flash"
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # Matches QDRANT_HOST and QDRANT_PORT in docker-compose.yml
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "knowledge_base"
    
    # Matches your mounted volume /app/data
    data_dir: str = "/app/data"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Prevents errors if .env has extra variables
    )

settings = Settings()