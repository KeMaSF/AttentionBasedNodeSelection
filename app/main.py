from fastapi import FastAPI, HTTPException
from app.schemas import DecisionInput
from app.inference import get_engine

app = FastAPI(title="Decision Service", version="0.1.0")

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    try:
        _ = get_engine()
        return {"ready": True}
    except Exception:
        return {"ready": False}

@app.post("/predict")
def predict(payload: DecisionInput):
    try:
        engine = get_engine()
        result = engine.predict(payload.nodes)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
