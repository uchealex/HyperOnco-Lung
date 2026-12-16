"""Tile image encoder: turns each 224×224 tile into an embedding vector.

Choices (set ENCODER in notebook 04):
  "resnet50"            torchvision ResNet50, ImageNet weights (downloaded automatically, ~100 MB).
                        Works out of the box; a general-purpose baseline.
  "hf:<repo>"           a Hugging Face transformers ViT; the CLS token is the tile embedding, e.g.
                        "hf:owkin/phikon" (Phikon, ViT-B/16 trained on 40M TCGA H&E tiles incl. lung,
                        not gated, 768-d). This is the encoder of the CPTAC slide models
                        (chosen over the ImageNet ResNet50 baseline; pathology-trained encoders
                        are consistently stronger on H&E in published benchmarks).
  "timm:<model name>"   any timm model, e.g. a pathology foundation model from Hugging Face:
                        "timm:hf-hub:MahmoodLab/UNI" (gated: accept the licence on Hugging Face,
                        then `huggingface-cli login`). Pathology-trained encoders are usually much
                        stronger for H&E than ImageNet ones.
    pip install torch torchvision   (and `pip install timm huggingface_hub` for timm models)

A GPU speeds this up ~20×, but CPU works: ~1–3 min per slide at 1,000 tiles.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_encoder(name: str = "resnet50", pretrained: bool | None = None, timm_kwargs: dict | None = None):
    """Returns (model in eval mode on the best device, embedding dimension, transform).

    pretrained=None reads HYPERONCO_ENCODER_PRETRAINED (default "1"). Set it to "0" only for
    offline software tests: random weights produce meaningless features.
    """
    import os

    import torch
    if pretrained is None:
        pretrained = os.environ.get("HYPERONCO_ENCODER_PRETRAINED", "1") != "0"
    from torchvision import transforms
    dev = device()
    if name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        model.fc = torch.nn.Identity()
        dim = 2048
    elif name.startswith("timm:"):
        import timm
        model = timm.create_model(name[5:], pretrained=pretrained, num_classes=0, **(timm_kwargs or {}))
        dim = model.num_features
    elif name.startswith("hf:"):
        from transformers import AutoConfig, AutoModel

        class _CLS(torch.nn.Module):
            def __init__(self, repo):
                super().__init__()
                self.vit = AutoModel.from_pretrained(repo) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(repo))

            def forward(self, x):
                return self.vit(pixel_values=x).last_hidden_state[:, 0]

        model = _CLS(name[3:])
        dim = model.vit.config.hidden_size
    else:
        raise ValueError(f"unknown encoder {name!r}: use 'resnet50', 'hf:<repo>' or 'timm:<model>'")
    tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return model.eval().to(dev), dim, tf


def encode_slide(path, model, transform, out_file: Path, batch: int = 64, quiet: bool = False,
                 expect_dim: int | None = None, encoder_name: str | None = None, on_batch=None, **grid_kw) -> Path:
    """Tile one slide, embed every tile, save {features (float16), coords, grid, meta} to out_file (.npz).

    A cached .npz is reused only if its embedding width matches `expect_dim` (the current encoder's output
    dim). Without that check, swapping the encoder (ResNet50 2048 -> Phikon 768) silently serves stale
    features of the wrong width and the classifier fails deep inside torch.
    """
    import torch

    from ..busy import wait_while_assistant_busy
    from .tiling import open_slide, read_tile, tissue_grid
    out_file = Path(out_file)
    if out_file.exists():
        if expect_dim is None:
            return out_file
        try:
            with np.load(out_file) as d:
                got = int(d["features"].shape[1]) if d["features"].ndim == 2 else -1
        except Exception:                                    # noqa: BLE001  (truncated/corrupt cache: re-encode)
            got = -1
        if got == expect_dim:
            return out_file
        if not quiet:
            print(f"  {out_file.name}: cached features are {got}-d, encoder gives {expect_dim}-d - re-encoding")
    t0 = time.time()
    slide = open_slide(path)
    g = tissue_grid(path, slide=slide, **grid_kw)
    dev = next(model.parameters()).device
    feats = []
    if on_batch is not None:
        on_batch(0, len(g.coords))              # start the clock BEFORE the first batch, else the ETA
    with torch.no_grad():                       # is derived from an elapsed time of ~0 and is far too low
        for s in range(0, len(g.coords), batch):
            wait_while_assistant_busy()             # let the local LLM have the CPU while it answers
            x = torch.stack([transform(read_tile(slide, g, i)) for i in range(s, min(s + batch, len(g.coords)))]).to(dev)
            feats.append(model(x).float().cpu().numpy())
            if on_batch is not None:                # report progress to the UI (batch granularity)
                on_batch(min(s + batch, len(g.coords)), len(g.coords))
    F = np.concatenate(feats) if feats else np.zeros((0, 1), dtype=np.float32)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, features=F.astype(np.float16), coords=g.coords, grid=g.grid,
                        meta=np.array([g.n_tissue, g.mpp or -1, g.step0], dtype=float),
                        encoder=np.array(encoder_name or "", dtype="U64"))
    if not quiet:
        print(f"  {Path(path).name}: {len(g.coords)} tiles (of {g.n_tissue} tissue tiles) in {time.time() - t0:.0f}s")
    return out_file


def load_features(npz: Path) -> dict:
    d = np.load(npz)
    return {"features": d["features"].astype(np.float32), "coords": d["coords"], "grid": d["grid"], "meta": d["meta"]}
