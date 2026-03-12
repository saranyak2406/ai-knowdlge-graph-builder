# AI Knowledge Graph Backend

Python FastAPI backend for entity extraction and relationship detection using spaCy NLP.

## Setup

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Download spaCy language model:
```bash
python -m spacy download en_core_web_sm
```

3. Run the server:
```bash
python main.py
```

The server will start on `http://localhost:8000`

## API Endpoints

- `POST /upload` - Upload a text file and extract entities/relationships
- `GET /health` - Health check endpoint
- `GET /` - API status

## Features

- Entity extraction (PERSON, ORG, GPE, DATE, etc.)
- Automatic relationship detection between entities
- CORS enabled for frontend integration
- File validation and error handling
