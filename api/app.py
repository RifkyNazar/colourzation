from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from colorization.colorizer import colorize_image
import os
import shutil
import uuid

# Create FastAPI application
app = FastAPI()

# Home API
@app.get("/")
def home():
    return {
        "project": "TATA VISION",
        "module": "Colorization API",
        "status": "Running"
    }


# Colorization API
@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):

    # Check supported file types
    allowed_extensions = [".jpg", ".jpeg", ".png"]

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in allowed_extensions:
        return {
            "error": "Only JPG, JPEG and PNG images are allowed."
        }

    # Generate unique filename
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"

    # Save uploaded image
    upload_path = os.path.join("uploads", unique_name)

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Output filename
    output_name = "colorized_" + unique_name

    # Run AI
    output_path = colorize_image(
        upload_path,
        output_name
    )

    # Return colorized image
    response = FileResponse(output_path)

    # Delete uploaded file after processing
    if os.path.exists(upload_path):
        os.remove(upload_path)

    return response