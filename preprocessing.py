# preprocessing.py
# Parses and validates the comma-separated feature string
# sent by the WhatsApp user before passing to the model.

FEATURE_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal'
]

EXPECTED_COUNT = len(FEATURE_NAMES)  # 13

FEATURE_GUIDE = (
    "age, sex(0/1), cp(0-3), trestbps, chol, fbs(0/1), "
    "restecg(0-2), thalach, exang(0/1), oldpeak, slope(0-2), ca(0-4), thal(0-3)"
)


def parse_features(raw_text: str, expected: int = EXPECTED_COUNT) -> list:
    """
    Convert a raw WhatsApp message body into a validated list of floats.

    Parameters
    ----------
    raw_text : str
        Comma-separated values sent by the user, e.g. "63,1,3,145,233,1,0,150,0,2.3,0,0,1"
    expected : int
        How many numeric features the model expects.

    Returns
    -------
    list of float

    Raises
    ------
    ValueError
        If the count is wrong or any value is not numeric.
    """
    parts = [p.strip() for p in raw_text.split(",")]

    if len(parts) != expected:
        raise ValueError(
            f"Expected {expected} values, got {len(parts)}.\n"
            f"Feature order:\n{FEATURE_GUIDE}"
        )

    features = []
    for i, p in enumerate(parts):
        try:
            features.append(float(p))
        except ValueError:
            raise ValueError(
                f"Value #{i+1} ('{p}') is not a valid number."
            )

    return features
