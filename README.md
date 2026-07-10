# PassportAI - Local VLM Passport Scanner

PassportAI is a full-stack web app that extracts structured passport data from an uploaded image using a local Ollama vision-language model, with MRZ validation and portrait detection as supporting checks.

It was originally adapted from a Tesseract-style OCR workflow, then rebuilt as a web application around a local Qwen vision model.

## Features

- Local VLM extraction through Ollama, configured for `qwen2.5vl:3b`
- Document type classification for passports, ID cards, and other documents
- Structured JSON output for name, passport number, nationality, dates, sex, and MRZ
- MRZ parsing and check-digit validation with the `mrz` library
- EasyOCR fallback for MRZ recovery when the VLM result is missing or invalid
- MediaPipe face detection for cropped passport portraits
- FastAPI backend with a vanilla HTML/CSS/JavaScript frontend
- Drag-and-drop upload UI with dark/light theme support

## Important Privacy Note

Do not commit real passport photos, uploaded scans, or extracted personal data. Runtime uploads are ignored by git through `backend/uploads/`, and the separate sample image folder outside this project is intentionally not part of this repository.

## Requirements

- Python 3.10+
- Ollama running locally
- A pulled vision model, for example:

```bash
ollama pull qwen2.5vl:3b
```

## Quick Start

```bash
pip install -r requirements.txt
python -m backend.main
```

Then open:

```text
http://localhost:8000
```

The backend expects Ollama at:

```text
http://localhost:11434/api/generate
```

## Configuration

The app runs with safe local defaults, but these environment variables can be
overridden when needed:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_API_URL` | `http://localhost:11434/api/generate` | Ollama generate endpoint |
| `VLM_MODEL_NAME` | `qwen2.5vl:3b` | Local vision model name |
| `EASYOCR_GPU` | `false` | Set to `true` to let EasyOCR use CUDA |

Example:

```bash
EASYOCR_GPU=true VLM_MODEL_NAME=qwen2.5vl:3b python -m backend.main
```

On Windows PowerShell:

```powershell
$env:EASYOCR_GPU = "true"
python -m backend.main
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## API

### `POST /api/scan`

Upload a passport image as form data using the `file` field.

Example response:

```json
{
  "success": true,
  "processing_time_ms": 1234,
  "passport_data": {
    "document_type": "passport",
    "name": "ERIKSSON, ANNA MARIA",
    "passport_number": "L898902C3",
    "nationality": "UTO",
    "date_of_birth": "12/08/1974",
    "expiry_date": "15/04/2012",
    "mrz_valid": true,
    "check_digits_valid": true
  },
  "confidence": {
    "overall": 0.94,
    "mrz_read": 0.97,
    "face_detected": true
  },
  "portrait_base64": "..."
}
```

### `GET /api/health`

Returns service health information:

```json
{
  "status": "ok",
  "gpu_available": true
}
```

## Project Structure

```text
passport-ocr-web/
  backend/
    main.py              FastAPI entry point
    config.py            Runtime configuration
    routers/scan.py      Upload and health API routes
    services/
      ocr_service.py     Ollama/Qwen VLM integration
      mrz_service.py     MRZ parsing and validation
      face_service.py    Portrait detection and crop
      image_service.py   Image preprocessing
    models/schemas.py    Pydantic response models
  frontend/
    index.html           Single-page web app
    css/styles.css       UI styles
    js/                  Upload, results, theme, and app logic
  requirements.txt
```

## Tech Stack

| Layer | Technology |
| --- | --- |
| Backend | FastAPI, Uvicorn |
| Vision extraction | Ollama + Qwen2.5-VL |
| MRZ fallback | EasyOCR, OpenCV, mrz |
| Face detection | MediaPipe |
| Frontend | HTML, CSS, JavaScript |

## License

MIT
