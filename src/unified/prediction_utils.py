"""Validated prediction helper shared by the application and CLI checks."""

import math
from typing import Any

import pandas as pd


def predict_mpg(pipeline: Any, values: dict[str, Any], features: list[str]) -> float:
    values = dict(values)
    missing = [name for name in features if name not in values or values[name] is None]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")
    for field in ["model_year", "engine_size_l"]:
        value = values[field]
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be numeric") from exc
        if not math.isfinite(numeric) or numeric <= 0:
            raise ValueError(f"{field} must be a finite positive value")
        values[field] = numeric
    for field in ["make", "model", "transmission", "fuel_type", "region"]:
        if not isinstance(values[field], str) or not values[field].strip():
            raise ValueError(f"{field} must be a non-empty selection")
    row = pd.DataFrame([{name: values[name] for name in features}], columns=features)
    prediction = float(pipeline.predict(row)[0])
    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError("Model returned a non-positive or non-finite MPG prediction")
    return prediction
