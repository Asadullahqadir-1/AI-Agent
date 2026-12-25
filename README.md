# Junaya AI Platform

A local playground for open AI chat models. Download a model, load it and chat with it, from a
web page, a desktop app or an API.

| Part | Built with | What it does |
|---|---|---|
| `Backend/` | FastAPI | Downloads and runs models, and offers an API |
| `Frontend/` | React, Vite | Web page for the backend |
| `junaya_desktop.py` | PyQt5 | Desktop app for models, training and the server |
| `setup.ps1` | PowerShell | Sets up a Conda environment on Windows and downloads models |

## Run it

Backend, from the main folder:

```
pip install -r Backend/requirements.txt
python -m Backend.main
```

The API guide is at http://127.0.0.1:8000/docs.

Frontend, in a second terminal:

```
cd Frontend
npm install
npm run dev
```

Then open http://localhost:5173.

## Tests

```
pip install pytest httpx
python -m pytest
```

They cover access from the frontend, model name safety and the call simulator. No model is needed.

## What is not finished

- **The phone dialer is a simulation.** It makes no real calls.
- **Training in the backend is a placeholder.** It waits, then creates an empty result folder.
- There is no login, so run it only on your own computer.
