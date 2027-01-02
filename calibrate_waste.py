import argparse

from smartenergy.entity.config_entity import (
    WasteDetectionConfig
)

from smartenergy.components.waste_calibration import (
    WasteCalibration
)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "train_file_path",
        help="Path to the validated chronological training CSV"
    )

    args = parser.parse_args()

    config = WasteDetectionConfig()

    waste_calibration = WasteCalibration(config)

    threshold_report = (
        waste_calibration.initiate_waste_calibration(
            args.train_file_path
        )
    )

    print(threshold_report)