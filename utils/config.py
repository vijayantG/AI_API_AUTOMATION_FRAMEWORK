"""Configuration management for LLM API testing framework."""
import os
from dotenv import load_dotenv


class LLMConfig:
    """LLM API testing configuration."""

    def __init__(self):
        load_dotenv()
        # Hugging Face API configuration
        self.hf_api_url = "https://api-inference.huggingface.co/models/facebook/bart-large-mnli"
        self.hf_api_key = os.getenv("HF_API_KEY", "")

        # Framework configuration
        self.timeout = int(os.getenv("TIMEOUT", "30"))
        self.debug = os.getenv("DEBUG", "False").lower() == "true"
        self.log_level = os.getenv("LOG_LEVEL", "INFO")

        # Validation thresholds
        self.confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))
        self.response_time_threshold_ms = int(os.getenv("RESPONSE_TIME_THRESHOLD_MS", "5000"))

        # Allowed document types
        self.allowed_labels = ["Clinical", "Finance", "Legal", "Technical", "Marketing"]

    def to_dict(self):
        """Convert config to dictionary."""
        return {
            "hf_api_url": self.hf_api_url,
            "timeout": self.timeout,
            "debug": self.debug,
            "log_level": self.log_level,
            "confidence_threshold": self.confidence_threshold,
            "response_time_threshold_ms": self.response_time_threshold_ms,
            "allowed_labels": self.allowed_labels,
        }


def load_config():
    """Load and return LLM configuration."""
    return LLMConfig()
