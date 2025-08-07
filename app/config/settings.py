import os
import yaml
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Loads configuration from app/config/defaults.yaml by default, overridable via CONFIG_PATH env var.
    """
    config_path: str = os.getenv("CONFIG_PATH", "app/config/defaults.yaml")
    data: dict = {}

    def load(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.data = yaml.safe_load(f)

    def get(self) -> dict:
        if not self.data:
            self.load()
        return self.data
