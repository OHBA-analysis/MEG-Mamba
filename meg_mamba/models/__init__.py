"""Model registry.

Each model module provides ``MODEL_CLASS``, ``TRAIN_DEFAULTS``, ``add_args(parser)``
and ``model_kwargs(args, n_parcels, vocab_size, sess_emb_feat_dim, n_sessions)``. ``MODEL_CLASS``
has ``batch_loss(batch)``: the loss and metrics for a batch from the data loader.

A checkpoint directory holds ``model_config.json`` (the ``__init__`` kwargs plus
``"model"``, the registry name). Configs without ``"model"`` are ``meg-mamba``.
"""

import importlib
import json
from pathlib import Path

import numpy as np
import torch

MODELS = {
    "meg-mamba": "meg_mamba.models.meg_mamba",
}


def get(name):
    """The module implementing model ``name``."""
    if name not in MODELS:
        raise SystemExit(f"Unknown model {name!r}; choose from {sorted(MODELS)}")
    return importlib.import_module(MODELS[name])


def load_model(checkpoint, device="cpu", session_features=None):
    """Build a model from ``model_config.json`` next to ``checkpoint`` and load its weights.

    ``checkpoint`` is a training checkpoint (``{"model": state_dict, ...}``) or a
    bare state dict (``weights.pt``). If ``session_features`` (an ``.npz`` with
    ``feat``) is given, it is installed with ``set_session_features`` (only for a model
    whose session embedding takes the features). Raises if
    ``training_config.json`` next to the checkpoint records another mamba_ssm version.
    """
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint.parent / "model_config.json").read_text())
    training_config = checkpoint.parent / "training_config.json"
    if training_config.exists():
        import mamba_ssm
        trained_with = json.loads(training_config.read_text()).get("mamba_ssm")
        if trained_with is not None and trained_with != mamba_ssm.__version__:
            raise RuntimeError(f"{checkpoint} was trained with mamba_ssm {trained_with}, "
                               f"but mamba_ssm {mamba_ssm.__version__} is installed")
    name = config.pop("model", "meg-mamba")
    model = get(name).MODEL_CLASS(**config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    model = model.to(device).eval()
    if session_features is not None and getattr(model, "session_embedding", "features") == "features":
        table = torch.tensor(np.load(session_features)["feat"], dtype=torch.float32)
        model.set_session_features(table)
    model.registry_name = name
    return model
