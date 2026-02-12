from fastapi.middleware.cors import CORSMiddleware

from fastapi import FastAPI, UploadFile, File
import shutil
import os
from analysis_engine import analyze_image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    
    file_location = f"temp_{file.filename}"
    
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = analyze_image(file_location)

    os.remove(file_location)

    return result
