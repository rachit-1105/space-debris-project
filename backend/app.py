
import json
import os
import warnings
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from joblib import load
from sgp4.api import Satrec, jday


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "random_forest_model.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "feature_names.json")

EARTH_RADIUS = 6371.0
MU = 398600.4418

app = FastAPI(title="Space Debris Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load(MODEL_PATH)

with open(FEATURES_PATH, "r", encoding="utf-8") as file:
    FEATURE_NAMES = json.load(file)

router = APIRouter()


class TLERequest(BaseModel):
    line1: str
    line2: str


def extract_features(line1: str, line2: str):
    line1 = line1.strip()
    line2 = line2.strip()

    if not line1.startswith("1 ") or not line2.startswith("2 "):
        raise ValueError("Please provide a valid TLE line 1 and line 2.")

    satellite = Satrec.twoline2rv(line1, line2)

    eccentricity = satellite.ecco
    inclination = satellite.inclo
    raan = satellite.nodeo
    arg_perigee = satellite.argpo
    mean_anomaly = satellite.mo
    mean_motion = satellite.no_kozai

    # Match the original training script's feature calculations exactly.
    denom = 1.0 - satellite.ecco
    if abs(denom) < 1e-6:
        denom = 1e-6

    semi_major_axis = 6378.1 / denom
    altitude = semi_major_axis - EARTH_RADIUS
    perigee = semi_major_axis * (1.0 - eccentricity)
    apogee = semi_major_axis * (1.0 + eccentricity)
    orbital_period = 86400.0 / mean_motion if mean_motion > 0 else 0.0

    now = datetime.now(timezone.utc)
    jd, fr = jday(
        now.year, now.month, now.day,
        now.hour, now.minute, now.second
    )

    error_code, position, velocity = satellite.sgp4(jd, fr)

    position = np.array(position, dtype=float)
    velocity = np.array(velocity, dtype=float)

    if error_code != 0:
        raise ValueError(
            f"SGP4 could not propagate this TLE (error code {error_code}). "
            "The TLE may be too old or its orbit may have decayed."
        )

    if np.isnan(position).any() or np.isnan(velocity).any():
        raise ValueError("SGP4 returned invalid position or velocity values.")

    x, y, z = position.tolist()
    vx, vy, vz = velocity.tolist()

    distance_from_center = float(np.sqrt(x*x + y*y + z*z))
    velocity_magnitude = float(np.sqrt(vx*vx + vy*vy + vz*vz))

    if distance_from_center > 0:
        specific_orbital_energy = (
            velocity_magnitude**2 / 2.0
            - MU / distance_from_center
        )
    else:
        specific_orbital_energy = 0.0

    feature_values = {
        "eccentricity": eccentricity,
        "inclination": inclination,
        "raan": raan,
        "arg_perigee": arg_perigee,
        "mean_anomaly": mean_anomaly,
        "mean_motion": mean_motion,
        "semi_major_axis": semi_major_axis,
        "x": x,
        "y": y,
        "z": z,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "altitude": altitude,
        "perigee": perigee,
        "apogee": apogee,
        "orbital_period": orbital_period,
        "distance_from_center": distance_from_center,
        "specific_orbital_energy": specific_orbital_energy,
        "velocity_magnitude": velocity_magnitude,
    }

    row = [feature_values[name] for name in FEATURE_NAMES]

    if not np.isfinite(row).all():
        raise ValueError("The TLE produced invalid numerical features.")

    return feature_values, row


@router.get("/")
def root():
    return {
        "message": "Space Debris Detection API is running",
        "model": "RandomForestClassifier",
    }


@router.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@router.post("/predict")
def predict(request: TLERequest):
    try:
        features, row = extract_features(request.line1, request.line2)

        input_array = np.array([row], dtype=float)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )
            prediction = int(model.predict(input_array)[0])
            probabilities = model.predict_proba(input_array)[0]

        class_probabilities = {
            str(class_label): float(probability)
            for class_label, probability
            in zip(model.classes_, probabilities)
        }

        confidence = class_probabilities[str(prediction)]

        return {
            "prediction": prediction,
            "label": "Space Debris Fragment" if prediction == 1 else "Active Satellite",
            "confidence": confidence,
            "probabilities": class_probabilities,
            "features": features,
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(error)}")


app.include_router(router)
app.include_router(router, prefix="/api")
