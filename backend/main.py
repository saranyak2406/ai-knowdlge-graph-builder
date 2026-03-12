from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import spacy
from typing import List, Dict
import uvicorn

app = FastAPI(title="AI Knowledge Graph Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy model...")
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")


def extract_entities_and_relationships(text: str) -> Dict:
    doc = nlp(text)

    entities = []
    entity_map = {}

    for ent in doc.ents:
        entity_data = {
            "text": ent.text,
            "label": ent.label_,
            "start": ent.start_char,
            "end": ent.end_char,
        }
        entities.append(entity_data)
        entity_map[ent.text] = ent.label_

    relationships = []
    for sent in doc.sents:
        sent_entities = [ent for ent in doc.ents if sent.start <= ent.start < sent.end]

        for i in range(len(sent_entities)):
            for j in range(i + 1, len(sent_entities)):
                source = sent_entities[i].text
                target = sent_entities[j].text

                relationships.append({
                    "source": source,
                    "target": target,
                    "type": "RELATED_TO"
                })

    return {
        "entities": entities,
        "relationships": relationships
    }


@app.get("/")
async def root():
    return {"message": "AI Knowledge Graph API", "status": "running"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        if not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")

        content = await file.read()
        text = content.decode('utf-8')

        if len(text.strip()) == 0:
            raise HTTPException(status_code=400, detail="File is empty")

        result = extract_entities_and_relationships(text)

        return JSONResponse(content={
            "document_id": "temp",
            "entities": result["entities"],
            "relationships": result["relationships"]
        })

    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Unable to decode file. Please ensure it's a valid UTF-8 text file")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "nlp_model": "en_core_web_sm"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
