import os
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from src.pipeline_service import TargetDiarizationService

app = FastAPI(title="Target Speaker Diarization API")

# CORS (so frontend JS can call API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static directories
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/output", StaticFiles(directory="output"), name="output")


service = TargetDiarizationService(threshold=0.60, model_name="tiny")


@app.get("/", response_class=HTMLResponse)
async def root():
    # serve frontend
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/process")
async def process_audio(
    mixture_file: UploadFile = File(...),
    target_file: UploadFile = File(...)
):
    # Save uploads to temp paths
    os.makedirs("uploads", exist_ok=True)

    mixture_path = os.path.join("uploads", mixture_file.filename)
    target_path = os.path.join("uploads", target_file.filename)

    with open(mixture_path, "wb") as f:
        f.write(await mixture_file.read())

    with open(target_path, "wb") as f:
        f.write(await target_file.read())

    # Run pipeline
    result = service.process(mixture_path, target_path, output_dir="output")

    # Build URL for target audio (served via /output)
    target_audio_url = "/output/target_speaker.wav"

    return JSONResponse({
        "segments": result["segments"],
        "target_audio_url": target_audio_url
    })
