import os
from typing import Any
from pydantic import BaseModel, Field, model_validator


class Config(BaseModel):
    model_name: str = Field(min_length=1)
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    fast_inference: bool = False

    @model_validator(mode="before")
    @classmethod
    def _load_env_vars(cls, data: Any) -> Any:
        if isinstance(data, dict):
            env_data = {
                field_name: os.environ[field_name.upper()]
                for field_name in cls.model_fields
                if field_name.upper() in os.environ and field_name not in data
            }
            return {**env_data, **data}
        return data

    @classmethod
    def from_env(cls) -> "Config":
        return cls()
