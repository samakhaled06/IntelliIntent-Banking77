"""Local Banking77 inference. Only load trusted artifacts produced by the notebooks."""
import csv
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

import joblib
import torch
from scipy.special import softmax
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, StringConstraints
from torch.ao.quantization import (default_dynamic_qconfig, float_qparams_weight_only_qconfig,
                                   quantize_dynamic)
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
NAMES = ("distilbert", "int8", "baseline", "baseline_int8", "roberta_int8", "bert", "roberta", "albert", "electra", "deberta")
lock = Lock()


def load_transformer(folder, compressed):
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if compressed:
        torch.backends.quantized.engine = "x86"
        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        model = AutoModelForSequenceClassification.from_config(config).eval()
        model = quantize_dynamic(model, {
            torch.nn.Linear: default_dynamic_qconfig,
            torch.nn.Embedding: float_qparams_weight_only_qconfig,
        })
        # Expanded token-type IDs can have stride zero in RoBERTa batches.
        for layer in model.modules():
            if isinstance(layer, torch.ao.nn.quantized.Embedding):
                layer.register_forward_pre_hook(lambda module, args: (args[0].contiguous(),))
        weights = folder / "weights.pt"
        if folder.name == "roberta_int8":
            weights = io.BytesIO(b"".join((folder / part).read_bytes() for part in ("weights.01", "weights.02")))
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
    model.eval()
    labels = model.config.id2label
    if len(labels) != 77 or labels[0] != "activate_my_card":
        raise ValueError(f"Invalid Banking77 label mapping in {folder}")

    @torch.inference_mode()
    def predict(text):
        batch = tokenizer(text, max_length=64, truncation=True, return_tensors="pt")
        scores = model(**batch).logits[0].softmax(0)
        return labels[int(scores.argmax())], float(scores.max())

    return predict


def load_compressed_baseline(file):
    vectorizer, labels, weights, scale, bias = joblib.load(file)

    def predict(text):
        row = vectorizer.transform([text])
        scores = softmax(weights[:, row.indices] @ row.data * scale + bias)
        return labels[scores.argmax()], float(scores.max())

    return predict


def load_baseline(file):
    pipeline, labels = joblib.load(file)

    def predict(text):
        scores = pipeline.predict_proba([text])[0]
        return labels[pipeline.classes_[scores.argmax()]], float(scores.max())

    return predict


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(4)
    models = {}
    for name in NAMES:
        if name in {"baseline", "baseline_int8"}:
            file = MODELS / f"{name}.joblib"
            if file.is_file():
                models[name] = load_baseline(file) if name == "baseline" else load_compressed_baseline(file)
        else:
            files = {"int8": "weights.pt", "roberta_int8": "weights.01"}
            if (MODELS / name / files.get(name, "model.safetensors")).is_file():
                models[name] = load_transformer(MODELS / name, name in files)
    if not models:
        raise RuntimeError("No checkpoints. Run the notebooks or restore the models directory.")
    app.state.models = models
    ranking = ROOT / "results/local/comparison.csv"
    preferred = next(iter(models))
    if ranking.exists():
        with ranking.open(encoding="utf-8") as stream:
            candidates = [r for r in csv.DictReader(stream) if r["model"] in models]
        if candidates:
            preferred = max(candidates, key=lambda r: float(r["validation_f1"]))["model"]
    if "roberta" not in models and "roberta_int8" in models:
        preferred = "roberta_int8"
    app.state.default = os.getenv("INTENT_MODEL", preferred)
    if app.state.default not in models:
        raise RuntimeError("INTENT_MODEL must name an installed checkpoint.")
    yield
    models.clear()


app = FastAPI(title="IntelliIntent", version="1.0", lifespan=lifespan)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"text": "How do I activate my card?"}]
    })
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    model: str | None = None


class Result(BaseModel):
    model: str
    label: str
    confidence: float


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(ROOT / "frontend/index.html")


@app.get("/health")
def health():
    """List the models loaded at startup and the current default."""
    return {"status": "ok", "models": list(app.state.models), "default": app.state.default}


@app.post("/predict")
def predict(query: Query) -> Result:
    """Classify an English banking question. See /health for available model IDs."""
    name = app.state.default if query.model is None else query.model
    if name not in app.state.models:
        raise HTTPException(422, f"Choose one of: {', '.join(app.state.models)}")
    with lock:
        label, confidence = app.state.models[name](" ".join(query.text.split()))
    return Result(model=name, label=label, confidence=confidence)
