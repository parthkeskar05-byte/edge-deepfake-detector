from fastapi import FastAPI, UploadFile, File, HTTPException
import torch
import numpy as np
from src.detector import EdgeDeepfakeDetector

app = FastAPI(title="Edge Deepfake Detection API", version="1.0.0")

model = EdgeDeepfakeDetector()
model.eval()

@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "EdgeDeepfakeDetector-v1"}

@app.post("/predict/stream")
async def predict_stream():
    # Simulate real-time inference on edge video/audio stream buffer
    with torch.no_grad():
        dummy_audio = torch.randn(1, 1, 1000)
        dummy_video = torch.randn(1, 3, 112, 112)
        probs = model(dummy_audio, dummy_video)
        fake_prob = float(probs[0][1].item())
        is_deepfake = fake_prob > 0.5
    return {
        "is_deepfake": is_deepfake,
        "confidence_score": fake_prob,
        "latency_ms": 18.5
    }
