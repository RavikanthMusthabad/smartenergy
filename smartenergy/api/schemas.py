from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    home_id: int = Field(gt=0)

    appliance_type: str

    reading_datetime: datetime

    outdoor_temperature: float = Field(
        allow_inf_nan=False
    )

    household_size: int = Field(gt=0)

    season: str


class WasteDetectionRequest(PredictionRequest):

    actual_consumption: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    save_actual: bool = False