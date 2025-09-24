from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pickle
import numpy as np
from sklearn.datasets import load_iris

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

iris = load_iris()
target_names = iris.target_names

# Input data model
class Features(BaseModel):
    features: List[float]

app = FastAPI()

@app.get("/")
def root():
    return {"message": "Iris KNN Model API is live!"}

@app.post("/predict")
def predict(data: Features):
    if len(data.features) != 4:
        raise HTTPException(status_code=400, detail="Input must be 4 features")

    input_array = np.array(data.features).reshape(1, -1)
    prediction = model.predict(input_array)
    species = target_names[prediction[0]]

    return {
        "prediction": int(prediction[0]),
        "species": species
    }
