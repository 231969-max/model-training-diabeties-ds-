"""Shared loading helpers for the Stage 8 (controls) and Stage 9 (triage) experiments."""
import os
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

EXTENSIONS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(EXTENSIONS_DIR)
REPO_ROOT = os.path.dirname(PROJECT_ROOT)
for p in (PROJECT_ROOT, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.model import TabTransformer
from research_extensions.config import (
    BASELINE_CHECKPOINT_PATH, DATA_PATH, EXT_METRICS_DIR, EXT_MODELS_DIR,
    PAPER_CAT_COLS, PAPER_NUM_COLS, TARGET_BINARY,
)
from research_extensions.data_pipeline import (
    fit_preprocessor, load_raw_dataset, split_dataset_identical, transform_features,
)
from research_extensions.robust_model import RobustTabTransformer
from triage_core import NumpyTriageNet

SEEDS = [42, 101, 202]
DEVICE = torch.device("cpu")


def load_seed(df_raw: pd.DataFrame, seed: int) -> Dict[str, Any]:
    """Splits, train-fitted preprocessors, and the already-trained A0/A4 checkpoints for one seed."""
    splits = split_dataset_identical(df_raw, TARGET_BINARY, random_state=seed)
    fs = pd.read_csv(os.path.join(EXT_METRICS_DIR, "multiseed_consensus_fs_stability.csv"))
    row = fs[fs["seed"] == seed].iloc[0]
    cons_cat, cons_num = row["cons_cat"].split(","), row["cons_num"].split(",")
    prep_base = fit_preprocessor(splits["train"], PAPER_CAT_COLS, PAPER_NUM_COLS, add_missing_cat_token=False)
    prep_cons = fit_preprocessor(splits["train"], cons_cat, cons_num, add_missing_cat_token=True)

    a0 = TabTransformer(prep_base["cat_cardinalities"], len(PAPER_NUM_COLS), 32, 8, 4, 128, 0.1, [64, 32], 0.2, 1)
    a0_path = BASELINE_CHECKPOINT_PATH if seed == 42 else os.path.join(EXT_MODELS_DIR, f"audit_a0_seed{seed}.pt")
    a0.load_state_dict(torch.load(a0_path, map_location=DEVICE)["model_state_dict"])
    a0.eval()

    a4 = RobustTabTransformer(prep_cons["cat_cardinalities"], len(cons_num), use_missing_mask=True)
    a4.load_state_dict(
        torch.load(os.path.join(EXT_MODELS_DIR, f"audit_a4_seed{seed}.pt"), map_location=DEVICE)["model_state_dict"]
    )
    a4.eval()
    medians = pd.DataFrame([prep_cons["num_medians"]])[cons_num]
    return {
        "splits": splits, "cons_cat": cons_cat, "cons_num": cons_num,
        "prep_base": prep_base, "prep_cons": prep_cons, "a0": a0, "a4": a4,
        "imp_scaled": prep_cons["scaler"].transform(medians)[0].astype(np.float32),
        "y": {k: v[TARGET_BINARY].to_numpy(dtype=int) for k, v in splits.items()},
    }


def export_numpy_net(a4: RobustTabTransformer) -> NumpyTriageNet:
    """Tabulates the one-token Transformer encoder and copies the MLP weights."""
    assert a4.num_categorical == 1, "tabulation is exact only for a single categorical token"
    with torch.no_grad():
        n = a4.cat_embeddings[0].num_embeddings
        table = a4.transformer_encoder(a4.cat_embeddings[0](torch.arange(n)).unsqueeze(1)).squeeze(1).numpy()
        linears = [m for m in a4.mlp if isinstance(m, torch.nn.Linear)]
        weights = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in linears]
    return NumpyTriageNet(table, weights)
