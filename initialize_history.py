from smartenergy.entity.config_entity import DatabaseConfig

from smartenergy.utils.main_utils.database_utils import (
    initialize_database,
    import_historical_data
)


if __name__ == "__main__":

    database_config = DatabaseConfig()

    initialize_database(database_config)

    records = import_historical_data(
        csv_file_path=r"Energy_Data\home_energy_consumption_cleaned.csv",
        database_config=database_config
    )

    print(f"Inserted records: {records}")