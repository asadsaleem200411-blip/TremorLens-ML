
"""
TremorLens-ML
Earthquake Prediction Input Validator
"""

from typing import Any


def validate_prediction_input(
    latitude: Any,
    longitude: Any,
    magnitude: Any,
    mag_type: Any
) -> list[str]:

    errors = []

    # Validate latitude
    try:
        lat = float(latitude)

        if not -90 <= lat <= 90:
            errors.append(
                "Latitude must be between -90 and 90."
            )
    except (ValueError, TypeError):
        errors.append("Latitude must be a valid number.")

    # Validate longitude
    try:
        lon = float(longitude)

        if not -180 <= lon <= 180:
            errors.append(
                "Longitude must be between -180 and 180."
            )
    except (ValueError, TypeError):
        errors.append("Longitude must be a valid number.")

    # Validate magnitude
    try:
        mag = float(magnitude)

        if not -2 <= mag <= 10:
            errors.append(
                "Magnitude must be between -2 and 10."
            )
    except (ValueError, TypeError):
        errors.append("Magnitude must be a valid number.")

    # Validate magnitude type
    if not isinstance(mag_type, str) or not mag_type.strip():
        errors.append("Magnitude type cannot be empty.")

    return errors


if __name__ == "__main__":

    result = validate_prediction_input(
        latitude=33.7,
        longitude=73.0,
        magnitude=5.2,
        mag_type="Mw"
    )

    if result:
        print("Invalid prediction input:")
        for error in result:
            print("-", error)
    else:
        print("All prediction inputs are valid!")
