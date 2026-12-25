from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
from .model_manager import ModelManager
from .training_manager import TrainingManager
from .dialer import DialerManager

app = FastAPI(title="Junaya AI Backend")

# Initialize managers (simple singletons for demo)
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
model_manager = ModelManager(models_dir=MODEL_DIR)
training_manager = TrainingManager(models_dir=MODEL_DIR)
dialer_manager = DialerManager()


# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    # 5173 is the port Vite uses, so without it the browser blocks every request from the frontend
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                   "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def check_name(name: str) -> str:
    try:
        model_manager.local_path(name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return name


class InferenceRequest(BaseModel):
    model_name: str
    prompt: str
    max_tokens: Optional[int] = 128


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    """Redirect root URL to the interactive API docs for convenience."""
    return RedirectResponse(url="/docs")


@app.get("/models")
def list_models():
    return {"local_models": model_manager.get_local_models(), "available_models": model_manager.get_available_models()}


@app.post("/models/download")
def download_model(name: str):
    success, info = model_manager.download_model(check_name(name))
    if not success:
        raise HTTPException(status_code=500, detail=info)
    return {"downloaded": info}


@app.post("/models/load")
def load_model(name: str):
    success, info = model_manager.load_model(check_name(name))
    if not success:
        raise HTTPException(status_code=500, detail=info)
    return {"loaded": info}


@app.post("/infer")
def infer(req: InferenceRequest):
    try:
        output = model_manager.generate_response(req.model_name, req.prompt, max_tokens=req.max_tokens)
        return {"output": output}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        raise HTTPException(status_code=404, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
def start_training(background_tasks: BackgroundTasks, base_model: str, training_data_path: str, output_dir: str, epochs: int = 3):
    if not os.path.exists(training_data_path):
        raise HTTPException(status_code=400, detail="Training data path not found")

    # Schedule background training
    task_id = training_manager.start_training_async(base_model, training_data_path, output_dir, epochs=epochs)
    return {"task_id": task_id}


@app.get("/train/status")
def train_status(task_id: str):
    status = training_manager.get_task_status(task_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, "status": status}


@app.get("/train/tasks")
def list_training_tasks():
    return {"tasks": training_manager.tasks}


@app.get("/models/{name}/info")
def model_info(name: str):
    local = os.path.exists(model_manager.local_path(check_name(name)))
    loaded = name in model_manager.loaded
    return {"name": name, "local": local, "loaded": loaded}


@app.post("/dialer/start")
def dialer_start(phone_number: str):
    try:
        call_id = dialer_manager.start_call(phone_number)
        return {"call_id": call_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/dialer/stop")
def dialer_stop(call_id: str):
    ok = dialer_manager.stop_call(call_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Call not found or already stopped")
    return {"stopped": call_id}


@app.get("/dialer/status")
def dialer_status(call_id: str):
    status = dialer_manager.get_status(call_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return {"call_id": call_id, "status": status}


if __name__ == "__main__":
    uvicorn.run("Backend.main:app", host="127.0.0.1", port=8000, reload=True)
