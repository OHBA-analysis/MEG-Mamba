"""MEG-Mamba: a Mamba-3 foundation model for tokenized, parcellated MEG.

Modules:
    tokenizer  mu-law tokenize / detokenize
    model      MEG-Mamba, MEG-Mamba-2, the session encoder and their loaders
    data       token files, the session split and the training data loaders
    train      training (one GPU, or several on one node with torchrun)
    distill    train the session encoder of a trained model
    generate   autoregressive rollouts
    peft       LoRA / freezing helpers for fine-tuning
"""

from .tokenizer import detokenize, tokenize

__all__ = ["tokenize", "detokenize"]
