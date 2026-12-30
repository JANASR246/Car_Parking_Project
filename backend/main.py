
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from parking_service import parking_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    parking_service.start()
    yield


app = FastAPI(
    title="YOLO Smart Parking API",
    lifespan=lifespan
)


# Frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Home API
@app.get("/")
def home():
    return {
        "message": "Smart Parking Backend Running"
    }


# Backend health
@app.get("/api/health")
def health():
    return {
        "status": "online",
        "message": "Backend connection successful"
    }


# Parking dashboard status
@app.get("/api/parking/status")
def parking_status():
    return parking_service.get_snapshot()


# Start parking service
@app.post("/api/parking/start")
def start_parking():
    parking_service.start()

    return {
        "message": "Parking service started"
    }


# Recommend vacant parking slot
@app.post("/api/parking/recommend")
def recommend_parking():
    slot = parking_service.recommend_slot()

    return {
        "recommended_slot": slot,
        "message": (
            f"Recommended parking slot: {slot}"
            if slot is not None
            else "No vacant parking slot available"
        )
    }


# Vehicle entry and exit history
@app.get("/api/parking/history")
def parking_history():
    return {
        "events": parking_service.get_events()
    }


# Live video generator
def video_generator():
    while True:
        frame = parking_service.get_frame()

        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame
                + b"\r\n"
            )

        time.sleep(0.04)


# Live YOLO video
@app.get("/api/parking/video")
def parking_video():
    return StreamingResponse(
        video_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
