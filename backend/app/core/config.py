from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    PROJECT_NAME: str = "NLCNPM23CS-28 Tram Chim WebGIS API"
    DATABASE_URL: str = "postgresql+psycopg2://tramchim:tramchim_secret@postgres_postgis:5432/tramchim_db"
    REDIS_URL: str = "redis://redis:6379/0"
    DATA_DIR: str = "/app/data"
    MODEL_WEIGHTS_PATH: str = "/app/data/models/unet_resnet34.pt"
    GEE_PRIVATE_KEY_PATH: str = "/app/secrets/gee-key.json"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
