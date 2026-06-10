import os
import joblib  
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()


MODELS = {}


@app.on_event("startup")
def load_models():
    global MODELS
    try:
        MODELS["train"] = joblib.load("train.pkl")
        MODELS["arima"] = joblib.load("arima_model.pkl")
        MODELS["lsst"] = joblib.load("lsst.pkl")
        print("Все модели успешно загружены в память!")
    except Exception as e:
        print(f"Ошибка при загрузке моделей: {e}")

class ClientData(BaseModel):
    city: str
    model: str
    horizon: int

@app.post("/forecast")
def forecast(req: ClientData):
    model_key = req.model.lower()
    model = MODELS.get(model_key)
    
    if model is None:
        raise HTTPException(status_code=400, detail="Unknown model")

    try:
        if model_key == "arima":
            prediction = model.forecast(steps=req.horizon)
        else:
            
            X_test = [[req.city, req.horizon]] 
            prediction = model.predict(X_test)
        
        
        if hasattr(prediction, "tolist"):
            prediction = prediction.tolist()
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction error: {str(e)}")

    return {
        "city": req.city, 
        "model": req.model, 
        "forecast": prediction
    }
