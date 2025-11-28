import os
import shutil
import numpy as np
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ------------------ Model & Utils ------------------
from utils import extract_audio_fast, get_mfcc_fast, get_frames_fast
from model import load_model, TRAITS

app = FastAPI()

# Load model khi start server
model = load_model("model/best_model.h5")
print("✅ Model loaded!")

# ------------------ Static & Templates ------------------
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ------------------ Prediction function ------------------
def predict_video(video_path):
    audio = extract_audio_fast(video_path)
    mfcc = get_mfcc_fast(audio)
    frames = get_frames_fast(video_path)

    mfcc = np.expand_dims(mfcc, axis=0)    # batch size = 1
    frames = np.expand_dims(frames, axis=0)

    pred = model.predict([mfcc, frames], verbose=0)[0]
    pred = np.clip(pred, 0, 1)
    return {t: float(p) for t, p in zip(TRAITS, pred)}

# ------------------ Routes ------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        temp_path = "temp_video.mp4"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = predict_video(temp_path)
        os.remove(temp_path)
        return JSONResponse({"status": "success", "scores": result})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)})
