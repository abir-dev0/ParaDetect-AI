from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List
import os

class Settings(BaseSettings):
    PROJECT_NAME: str = "ParaDetect AI+"
    PROJECT_DESCRIPTION: str = "Explainable, Source-Aware and Cross-Lingual Semantic Plagiarism Detection System"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api"
    
    # CORS Origins
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    
    # Database
    DATABASE_URL: str = "sqlite:///./paradetect.db"
    
    # Model checkpoints & cache paths
    MODEL_CACHE_DIR: str = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "trained_models")
    SBERT_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    CROSS_ENCODER_MODEL_NAME: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    
    # Configurable detection thresholds
    THRESHOLD_INDEPENDENT: float = 0.35
    THRESHOLD_UNCERTAIN_LOWER: float = 0.50
    THRESHOLD_UNCERTAIN_UPPER: float = 0.72
    THRESHOLD_SUSPICIOUS: float = 0.72
    
    # Document chunking parameters
    CHUNK_SENTENCES: int = 4
    CHUNK_OVERLAP: int = 1
    MAX_FILE_SIZE_MB: int = 25
    
    model_config = SettingsConfigDict(case_sensitive=True, env_file=".env")

settings = Settings()
