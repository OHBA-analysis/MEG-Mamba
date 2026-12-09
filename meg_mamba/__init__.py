"""MEG-Mamba: Mamba-3 foundation models for tokenized, parcellated MEG.

Modules:
    models/    model classes, registered by name (``meg-mamba``)
    prepare    build training inputs from a dataset release (manifest, hold-out, session features)
    features   per-(session, parcel) token features for the session embedding
    data       datasets and data loaders
    train      training loop (one GPU, or several on one node with torchrun)
    generate   autoregressive rollouts on held-out sessions
    peft       LoRA / freezing helpers for fine-tuning
    paths      the two root directories (datasets, project outputs)
"""
