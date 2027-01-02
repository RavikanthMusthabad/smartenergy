from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Query

from smartenergy.api.schemas import (
    PredictionRequest,
    WasteDetectionRequest
)

from smartenergy.pipeline.prediction_pipeline import (
    PredictionPipeline
)

from smartenergy.components.feature_engineering import (
    PredictionInput,
    ALLOWED_APPLIANCES,
    normalize_datetime,
    validate_prediction_input,
    get_prediction_feature_config
)

from smartenergy.components.waste_detection import (
    WasteDetector
)

from smartenergy.entity.config_entity import (
    WasteDetectionConfig
)

from smartenergy.utils.main_utils.database_utils import (
    get_appliance_history
)

from smartenergy.logging.logger import logging


@asynccontextmanager
async def lifespan(app: FastAPI):

    logging.info("SmartEnergy API initialization initiated.")

    config = WasteDetectionConfig()

    pipeline = PredictionPipeline(
        model_file_path=config.model_file_path,

        feature_config=get_prediction_feature_config()
    )

    # Verify waste thresholds during startup.
    WasteDetector(
        config=config,
        model_sha256=pipeline.model_sha256
    )

    app.state.prediction_pipeline = pipeline

    logging.info("SmartEnergy API initialized successfully.")

    yield

    logging.info("SmartEnergy API shutting down.")


app = FastAPI(
    title="SmartEnergy API",

    description=(
        "Household appliance energy consumption prediction "
        "and potential energy waste detection."
    ),

    version="1.0.0",

    lifespan=lifespan
)


def build_prediction_input(
    data: PredictionRequest
) -> PredictionInput:

    try:

        prediction_input = PredictionInput(

            home_id=data.home_id,

            appliance_type=data.appliance_type,

            reading_datetime=data.reading_datetime.isoformat(
                sep=" "
            ),

            outdoor_temperature=data.outdoor_temperature,

            household_size=data.household_size,

            season=data.season
        )

        validate_prediction_input(prediction_input)

        return prediction_input

    except (ValueError, TypeError) as e:

        raise HTTPException(
            status_code=422,
            detail=str(e)
        ) from e


@app.get("/health")
def health(request: Request):

    pipeline = request.app.state.prediction_pipeline

    return {
        "status": "healthy",

        "model_loaded": True,

        "expected_feature_count": len(
            pipeline.expected_columns
        )
    }


@app.post("/predict")
def predict(
    data: PredictionRequest,
    request: Request
):

    prediction_input = build_prediction_input(data)

    try:

        pipeline = request.app.state.prediction_pipeline

        result = pipeline.predict(
            prediction_input
        )

        return result

    except Exception:

        logging.exception("API prediction failed.")

        raise HTTPException(
            status_code=500,

            detail="Energy prediction failed. Check application logs."
        )


@app.post("/detect")
def detect(
    data: WasteDetectionRequest,
    request: Request
):

    prediction_input = build_prediction_input(data)

    try:

        pipeline = request.app.state.prediction_pipeline

        result = pipeline.detect_energy_waste(

            prediction_input=prediction_input,

            actual_consumption=data.actual_consumption,

            save_actual=data.save_actual
        )

        return result

    except Exception:

        logging.exception("API waste detection failed.")

        raise HTTPException(
            status_code=500,

            detail="Waste detection failed. Check application logs."
        )


@app.get("/history")
def history(

    request: Request,

    home_id: int,

    appliance_type: str,

    reading_datetime: str,

    limit: int = Query(
        default=50,
        ge=1,
        le=500
    )
):

    try:

        if home_id < 1:
            raise ValueError("Home ID must be positive.")

        if appliance_type not in ALLOWED_APPLIANCES:
            raise ValueError("Invalid appliance type.")

        reading_datetime = normalize_datetime(
            reading_datetime
        )

    except (ValueError, TypeError) as e:

        raise HTTPException(
            status_code=422,
            detail=str(e)
        ) from e

    try:

        pipeline = request.app.state.prediction_pipeline

        dataframe = get_appliance_history(

            database_config=pipeline.database_config,

            home_id=home_id,

            appliance_type=appliance_type,

            reading_datetime=reading_datetime
        )

        return {

            "home_id": home_id,

            "appliance_type": appliance_type,

            "total_history_count": len(dataframe),

            "records": dataframe.tail(limit).to_dict(
                orient="records"
            )
        }

    except Exception:

        logging.exception("API history retrieval failed.")

        raise HTTPException(
            status_code=500,

            detail="Historical data retrieval failed."
        )