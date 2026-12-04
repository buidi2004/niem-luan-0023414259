from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    PROJECT_NAME: str = "NLCNPM23CS-28 Tram Chim WebGIS API"
    DATABASE_URL: str = "postgresql+psycopg2://tramchim:tramchim_secret@postgres_postgis:5432/tramchim_db"
    REDIS_URL: str = "redis://redis:6379/0"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
