
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import BaseModel, Field
import joblib

# Initialize FastAPI
app = FastAPI(
    title="StayFinder ML Prediction API",
    description="Machine Learning API for predicting Airbnb room types",
    version="1.0.0"
)

# CORS Configuration
origins = [
    "https://stayfinder-premium-property-website.vercel.app",
    "http://localhost:5173",
    "http://127.0.0.1:5173"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Input feature columns
columns = [
    'neighbourhood_group',
    'neighbourhood',
    'latitude',
    'longitude',
    'price',
    'minimum_nights',
    'number_of_reviews',
    'reviews_per_month',
    'calculated_host_listings_count',
    'availability_365'
]

# Load trained ML pipeline
model = joblib.load("model_Pipeline.pkl")


# Pydantic Input Validation
class Features(BaseModel):

    neighbourhood_group: str = Field(
        ..., min_length=1,
        description="Borough or neighbourhood group"
    )

    neighbourhood: str = Field(
        ..., min_length=1,
        description="Specific neighbourhood name"
    )

    latitude: float = Field(
        ..., ge=-90, le=90,
        description="Latitude coordinate"
    )

    longitude: float = Field(
        ..., ge=-180, le=180,
        description="Longitude coordinate"
    )

    price: float = Field(
        ..., gt=0,
        description="Price per night"
    )

    minimum_nights: int = Field(
        ..., ge=1, le=365,
        description="Minimum nights required for booking"
    )

    number_of_reviews: int = Field(
        ..., ge=0,
        description="Total number of reviews"
    )

    reviews_per_month: float | None = Field(
        None, ge=0,
        description="Average reviews per month"
    )

    calculated_host_listings_count: int = Field(
        ..., ge=0,
        description="Number of listings by this host"
    )

    availability_365: int = Field(
        ..., ge=0, le=365,
        description="Days available out of 365"
    )


# Root Endpoint
@app.get("/")
def greet():
    return {
        "message": "Welcome to StayFinder ML Prediction API",
        "status": "running",
        "docs": "/docs"
    }


# Health Check Endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ML Prediction Endpoint
@app.post("/predict")
def predict(features: Features):

    row = pd.DataFrame(
        [features.model_dump()],
        columns=columns
    )

    prediction = model.predict(row)
    probability = model.predict_proba(row)

    return {
        "Predicted_room_type": str(prediction[0]),
        "Probability": {
            str(cls): float(prob)
            for cls, prob in zip(model.classes_, probability[0])
        }
    }
