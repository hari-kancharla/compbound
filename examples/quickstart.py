"""Test the bound on the DETR ResNet-50 box head."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import DetrForObjectDetection, DetrImageProcessor

from compbound import Box, MaxBound
from compbound.layers import run_backwards

cfg = json.loads(Path(__file__).with_suffix(".json").read_text())
torch.manual_seed(cfg["seed"])

name, rev = cfg["model"], cfg["revision"]
detr = DetrForObjectDetection.from_pretrained(name, revision=rev, use_pretrained_backbone=False).eval()
processor = DetrImageProcessor.from_pretrained(name, revision=rev)
photo = Image.open(
    hf_hub_download(cfg["photo"], "cats_image.jpeg", repo_type="dataset", revision=cfg["photo_revision"])
)
with torch.no_grad():
    queries = detr(**processor(images=photo, return_tensors="pt")).last_hidden_state

model = detr.bbox_predictor
cl_func = torch.compile
cl_model = cl_func(model)

print(f"{'eps':<7}{'bound':<11}{'torch.compile':<15}{'backwards sum'}")
for eps in cfg["eps"]:
    X = Box.around(queries, eps)
    bound = MaxBound(model, cl_model, X, cfg["bound"])

    seen = seen_backwards = 0.0
    with torch.no_grad():
        for _ in range(cfg["samples"]):
            x = X.sample()
            y = model(x)
            seen = max(seen, (y - cl_model(x)).abs().max().item())
            seen_backwards = max(seen_backwards, (y - run_backwards(model, x)).abs().max().item())
    assert max(seen, seen_backwards) <= bound
    print(f"{eps:<7}{bound:<11.2e}{seen:<15.2e}{seen_backwards:.2e}")
