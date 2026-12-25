# Junaya AI Backend

This folder contains a minimal FastAPI backend scaffold for the Junaya AI Platform. It provides:

- Health endpoint
- Model listing, download and load endpoints
- Inference endpoint (uses local loaded models)
- Training trigger endpoint (background task, scaffold)

Files added:
- `main.py` - FastAPI application
- `model_manager.py` - lightweight model manager using transformers/huggingface-hub
- `training_manager.py` - scaffold for background training tasks
- `requirements.txt` - Python dependencies for the backend

How to run (recommended in Conda environment `junaya_ai`):

1. Install dependencies:

```powershell
pip install -r Backend/requirements.txt
```

2. Start the server:

```powershell
python -m Backend.main
```

The server will run on `http://127.0.0.1:8000` by default.
