from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

app = FastAPI(title="FewShotNER - Nhận Diện Thực Thể")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = BASE_DIR.parent / "FewShotNER_Model"
MODEL_DIR = MODEL_ROOT / "model"
TOKENIZER_DIR = MODEL_ROOT / "tokenizer"
LABEL_PATH = MODEL_ROOT / "label_mapping.json"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model and tokenizer from:", MODEL_DIR)
model = AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR))
tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), use_fast=True)
model.to(device)
model.eval()
print("Model and tokenizer loaded. Device:", device)

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    label_mapping = json.load(f)
id2label = {int(k): v for k, v in label_mapping["id2label"].items()}

def normalize_label(bio_label: str) -> str:
    if bio_label == "O":
        return "O"
    core = bio_label.split("-", 1)[-1].lower()
    mapping = {
        "person": "PERSON",
        "organization": "ORGANIZATION",
        "location": "LOCATION",
        "building": "BUILDING",
        "other": "OTHER",
    }
    return mapping.get(core, "OTHER")

class TextInput(BaseModel):
    text: str

class PredictionResult(BaseModel):
    tokens: list
    labels: list
    entities: list

@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionResult)
async def predict(input_data: TextInput):
    text = input_data.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text không được để trống")

    # Tokenize
    inputs = tokenizer(
        text,
        truncation=True,
        return_tensors="pt",
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = outputs.logits.argmax(dim=-1)[0].cpu().tolist()
    input_ids = inputs["input_ids"][0].cpu().tolist()

    # Raw subtokens (may contain leading Ġ for RoBERTa-like tokenizers)
    subtokens = tokenizer.convert_ids_to_tokens(input_ids)

    result_tokens = []
    result_labels = []
    entities = []

    current_subtokens = []
    current_label = None

    for raw_tok, pred_id in zip(subtokens, predictions):
        # Map id -> BIO label string (e.g., "B-person" or "O")
        bio_label = id2label.get(int(pred_id), "O")
        prefix = bio_label.split("-", 1)[0] if "-" in bio_label else "O"
        coarse_label = normalize_label(bio_label)

        # Skip special tokens
        if raw_tok in tokenizer.all_special_tokens:
            continue

        # For token-level display, remove leading Ġ if present
        display_tok = raw_tok[1:] if raw_tok.startswith("Ġ") else raw_tok
        result_tokens.append(display_tok)
        result_labels.append(coarse_label)

        # Build entities using BIO and subtokens; assemble with tokenizer to preserve spacing
        if prefix == "B":
            # flush previous
            if current_subtokens:
                ent_text = tokenizer.convert_tokens_to_string(current_subtokens)
                entities.append({"text": ent_text, "label": current_label})
            current_subtokens = [raw_tok]
            current_label = coarse_label
        elif prefix == "I" and current_subtokens and current_label == coarse_label:
            current_subtokens.append(raw_tok)
        else:
            # O or inconsistent I -> close any open entity
            if current_subtokens:
                ent_text = tokenizer.convert_tokens_to_string(current_subtokens)
                entities.append({"text": ent_text, "label": current_label})
                current_subtokens = []
                current_label = None
            # if prefix is I but no current entity or label mismatch, treat as O (already handled)

    # flush last
    if current_subtokens:
        ent_text = tokenizer.convert_tokens_to_string(current_subtokens)
        entities.append({"text": ent_text, "label": current_label})

    return PredictionResult(
        tokens=result_tokens,
        labels=result_labels,
        entities=entities
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)