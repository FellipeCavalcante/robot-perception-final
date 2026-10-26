from pydantic import BaseModel, Field


class TrainingRequest(BaseModel):
    epochs: int = Field(default=10, ge=1, le=100)
    batch_size: int = Field(default=16, ge=1, le=64)
    learning_rate: float = Field(default=0.001, ge=0.000001, le=0.1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
