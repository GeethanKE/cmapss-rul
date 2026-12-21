"""Serve the four fixed ridge models with the same training transformations."""

import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from inference import WINDOW, predict

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())
app = FastAPI(title="C-MAPSS remaining cycles")
Row = Annotated[list[FiniteFloat], Field(min_length=24, max_length=24)]


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subset: Literal["FD001", "FD002", "FD003", "FD004"]
    cycle: int = Field(gt=0, le=100000, strict=True)
    history: list[Row] = Field(min_length=1, max_length=WINDOW)


@app.get("/health")
def health():
    return {"subsets": sorted(MODELS)}


@app.post("/predict")
def estimate(obs: Observation):
    try:
        rul = predict(MODELS[obs.subset], obs.history, obs.cycle)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"remaining_cycles": rul}
