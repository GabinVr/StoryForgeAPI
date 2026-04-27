from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    APP_ENV: str = "dev"
    APP_BASE_URL: str = "http://localhost:8080"
    FRONTEND_BASE_URL: str = "http://localhost:3000"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://storyforge:storyforge@localhost:5432/storyforge"

    # Session
    SESSION_COOKIE_NAME: str = "session"
    SESSION_TTL_DAYS: int = 30

    # Storage
    STORAGE_ROOT: str = "./storage"

    # Spotify OAuth
    SPOTIFY_CLIENT_ID: str = ""
    SPOTIFY_CLIENT_SECRET: str = ""
    SPOTIFY_REDIRECT_URI: str = "http://localhost:8080/auth/spotify/callback"

    # Recommender weights
    RECOMMENDER_ALPHA: float = 0.6
    RECOMMENDER_BETA: float = 0.4
    RECOMMENDER_TREND_BONUS: float = 0.15
    RECOMMENDER_REPEAT_PENALTY: float = 0.1
    REFERENCE_PROFILE_LIMIT: int = 50

    # External APIs (inherited from existing .env)
    GOOGLE_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    CHROMADB_HOST: str = "localhost"
    CHROMADB_PORT: int = 8000
    CHROMADB_COLLECTION: str = "audio_tracks"


settings = Settings()
