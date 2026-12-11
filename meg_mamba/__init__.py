"""MEG-Mamba: Mamba-3 foundation models for tokenized, parcellated MEG.

Modules:
    models/    model classes, registered by name (``meg-mamba``)
    prepare    build training inputs from a dataset release (manifest, held-out sessions)
    data       datasets and data loaders
    train      training loop (one GPU, or several on one node with torchrun)
    distill    distil the trained lookup session embedding into a session encoder
    generate   autoregressive rollouts
    peft       LoRA / freezing helpers for fine-tuning
    paths      the two root directories (datasets, project outputs)
"""
