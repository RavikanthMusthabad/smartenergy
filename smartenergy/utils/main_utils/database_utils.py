import os, math
import sys
import sqlite3
from contextlib import closing
import pandas as pd
from smartenergy.entity.config_entity import DatabaseConfig
from smartenergy.logging.logger import logging
from smartenergy.exception.exception import SmartEnergyException
from smartenergy.components.feature_engineering import (
    PredictionInput,
    normalize_datetime,
    validate_prediction_input
)

def initialize_database(database_config: DatabaseConfig) -> None:
    try:
        logging.info("Database initialization initiated.")

        os.makedirs(database_config.database_dir, exist_ok=True)

        table_name = database_config.table_name

        if not table_name.isidentifier():
            raise ValueError("Invalid database table name.")

        with closing(sqlite3.connect(
            database_config.database_file_path
        )) as connection:

            with connection:
                cursor = connection.cursor()

                cursor.execute(f"""
                    CREATE TABLE IF NOT EXISTS "{table_name}" (

                        home_id INTEGER NOT NULL
                            CHECK (home_id > 0),

                        appliance_type TEXT NOT NULL
                            CHECK (appliance_type IN (
                                'Air Conditioning',
                                'Computer',
                                'Dishwasher',
                                'Fridge',
                                'Heater',
                                'Lights',
                                'Microwave',
                                'Oven',
                                'TV',
                                'Washing Machine'
                            )),

                        reading_datetime TEXT NOT NULL,

                        energy_consumption REAL NOT NULL
                            CHECK (energy_consumption >= 0),

                        outdoor_temperature REAL NOT NULL,

                        household_size INTEGER NOT NULL
                            CHECK (household_size >= 1),

                        season TEXT NOT NULL
                            CHECK (season IN (
                                'Winter', 'Spring',
                                'Summer', 'Fall'
                            )),

                        PRIMARY KEY (
                            home_id,
                            appliance_type,
                            reading_datetime
                        )
                    );
                """)

                logging.info(f"Table '{table_name}' is ready.")

                cursor.execute(f"""
                    CREATE INDEX IF NOT EXISTS "idx_{table_name}_home_datetime"
                    ON "{table_name}" (home_id, reading_datetime);
                """)

                logging.info("Database index initialized successfully.")

        logging.info(
            f"Database initialized successfully at "
            f"{database_config.database_file_path}"
        )

    except Exception as e:
        logging.exception("Database initialization failed.")
        raise SmartEnergyException(e, sys) from e

def import_historical_data(csv_file_path: str, database_config: DatabaseConfig) -> int:
    try:
        logging.info("Historical data import initiated.")

        dataframe = pd.read_csv(csv_file_path)

        required_columns = [
            "Home_ID",
            "Appliance_Type",
            "Datetime",
            "Energy_Consumption(kWh)",
            "Outdoor_Temperature(°C)",
            "Household_Size(Original)",
            "Season"
        ]

        missing_columns = (
            set(required_columns) - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        records = []

        for row in dataframe[required_columns].itertuples(
            index=False,
            name=None
        ):

            (
                home_id,
                appliance_type,
                reading_datetime,
                energy_consumption,
                outdoor_temperature,
                household_size,
                season
            ) = row

            prediction_input = PredictionInput(
                home_id=home_id,
                appliance_type=appliance_type,
                reading_datetime=reading_datetime,
                outdoor_temperature=outdoor_temperature,
                household_size=household_size,
                season=season
            )

            validate_prediction_input(prediction_input)

            energy_consumption = float(energy_consumption)

            if (
                not math.isfinite(energy_consumption)
                or energy_consumption < 0
            ):
                raise ValueError("Invalid energy consumption.")

            records.append((
                int(home_id),
                appliance_type,
                normalize_datetime(reading_datetime),
                energy_consumption,
                float(outdoor_temperature),
                int(household_size),
                season
            ))

        table_name = database_config.table_name

        query = f"""
            INSERT INTO "{table_name}" (
                home_id,
                appliance_type,
                reading_datetime,
                energy_consumption,
                outdoor_temperature,
                household_size,
                season
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT (
                home_id,
                appliance_type,
                reading_datetime
            )
            DO NOTHING;
        """

        with closing(sqlite3.connect(
            database_config.database_file_path
        )) as connection:

            with connection:
                cursor = connection.cursor()
                cursor.executemany(query, records)

                inserted_records = cursor.rowcount

        logging.info(
            f"Historical data import completed. "
            f"Inserted: {inserted_records}, "
            f"Skipped duplicates: {len(records) - inserted_records}"
        )

        return inserted_records

    except Exception as e:
        logging.exception("Historical data import failed.")
        raise SmartEnergyException(e, sys) from e

def get_appliance_history(
    database_config: DatabaseConfig,
    home_id: int,
    appliance_type: str,
    reading_datetime: str
) -> pd.DataFrame:

    query = f"""
        SELECT
            reading_datetime,
            energy_consumption

        FROM "{database_config.table_name}"

        WHERE home_id = ?
            AND appliance_type = ?
            AND reading_datetime < ?

        ORDER BY reading_datetime ASC;
    """

    with closing(sqlite3.connect(
        database_config.database_file_path
    )) as connection:

        history = pd.read_sql_query(
            query,
            connection,
            params=(
                int(home_id),
                appliance_type,
                normalize_datetime(reading_datetime)
            )
        )

    logging.info(
        f"Retrieved {len(history)} historical readings "
        f"for home {home_id} and appliance {appliance_type}."
    )

    return history

def get_first_household_size(database_config: DatabaseConfig, home_id: int, reading_datetime: str) -> int | None:

    query = f"""
        SELECT household_size

        FROM "{database_config.table_name}"

        WHERE home_id = ?
            AND reading_datetime < ?

        ORDER BY
            reading_datetime ASC,
            appliance_type ASC

        LIMIT 1;
    """

    with closing(sqlite3.connect(database_config.database_file_path)) as connection:

        cursor = connection.cursor()

        cursor.execute(
            query,
            (
                int(home_id),
                normalize_datetime(reading_datetime)
            )
        )

        result = cursor.fetchone()

    if result is None:
        return None

    return int(result[0])

def insert_actual_reading( database_config: DatabaseConfig, prediction_input: PredictionInput, actual_consumption: float) -> bool:

    validate_prediction_input(prediction_input)

    actual_consumption = float(actual_consumption)

    if (
        not math.isfinite(actual_consumption)
        or actual_consumption < 0
    ):
        raise ValueError("Invalid actual energy consumption.")

    query = f"""
        INSERT INTO "{database_config.table_name}" (
            home_id,
            appliance_type,
            reading_datetime,
            energy_consumption,
            outdoor_temperature,
            household_size,
            season
        )

        VALUES (?, ?, ?, ?, ?, ?, ?)

        ON CONFLICT (
            home_id,
            appliance_type,
            reading_datetime
        )
        DO NOTHING;
    """

    with closing(sqlite3.connect(database_config.database_file_path)) as connection:

        with connection:
            cursor = connection.cursor()

            cursor.execute(
                query,
                (
                    int(prediction_input.home_id),
                    prediction_input.appliance_type,
                    normalize_datetime(
                        prediction_input.reading_datetime
                    ),
                    actual_consumption,
                    float(prediction_input.outdoor_temperature),
                    int(prediction_input.household_size),
                    prediction_input.season
                )
            )

            inserted = cursor.rowcount == 1

    if inserted:
        logging.info("Actual energy reading inserted successfully.")

    else:
        logging.warning(
            "Reading already exists. Duplicate insertion skipped."
        )

    return inserted

