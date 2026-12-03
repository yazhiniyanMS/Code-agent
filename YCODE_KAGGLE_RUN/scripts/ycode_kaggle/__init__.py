"""Kaggle GPU training and evaluation harness for YCode-LM.

A thin, tested layer around the repository's own trainer (`ycode.lm`): checkpoint slots (baseline, latest, best,
periodic) written atomically and verified by loading, an instability guard with rollback, a wall-clock budget,
a resumable state machine, deterministic data and split manifests, and one evaluation that scores the baseline
and the trained model under identical conditions.
"""

__version__ = "1.0.0"
