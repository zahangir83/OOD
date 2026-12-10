#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Out-of-Distribution (OOD) Detection for Sarcoma Classification
Author: malom
Refactored: improved structure, bug fixes, type hints, logging
"""

from __future__ import print_function

import argparse
import json
import logging
import os
import random
import time
from os.path import join as join_path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import umap
from sklearn import metrics
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

np.set_printoptions(precision=2, floatmode="fixed", suppress=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IND_LABELS_SARCOMA = {"CTRL-REA", "SBRCT-CIC", "SHW", "SFT", "CHORD", "EWS"}
IND_LABELS_GSE91   = {"CONTR-REACT", "EFT-CIC", "SCHW", "SFTHMPC", "CHORDM", "EWS"}


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

def apply_pca(data: np.ndarray, n_components: int) -> np.ndarray:
    """Reduce dimensionality with PCA."""
    return PCA(n_components=n_components).fit_transform(data)


def apply_tsne(data: np.ndarray, n_components: int = 2,
               perplexity: int = 40, n_iter: int = 300) -> np.ndarray:
    """Reduce dimensionality with t-SNE."""
    logger.info("Running t-SNE (n_components=%d, perplexity=%d, n_iter=%d)…",
                n_components, perplexity, n_iter)
    t0 = time.time()
    embedding = TSNE(
        n_components=n_components,
        verbose=1,
        perplexity=perplexity,
        n_iter=n_iter,
    ).fit_transform(data)
    logger.info("t-SNE finished in %.1f s.", time.time() - t0)
    return embedding


def apply_umap(data: np.ndarray, n_neighbors: int = 15) -> np.ndarray:
    """Reduce dimensionality with UMAP (always outputs 2-D)."""
    return umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=0.0,
        n_components=2,
        random_state=42,
    ).fit_transform(data)


# ---------------------------------------------------------------------------
# OOD core helpers
# ---------------------------------------------------------------------------

def preprocess(
    data: np.ndarray,
    labels: Optional[np.ndarray] = None,
) -> Union[List[np.ndarray], np.ndarray]:
    """
    Transpose data (no labels) or group columns by class label.

    When *labels* is None the whole matrix is transposed so that each
    column is one sample — the format expected by calculate_sing_vec /
    score_func.
    """
    if labels is None:
        return np.array(data).T          # shape: (features, n_samples)

    result = []
    for label in np.unique(labels):
        subset = np.array(data[labels == label])
        if subset.size:
            result.append(subset.T)      # shape: (features, n_class_samples)
    return result


def calculate_sing_vec(matrix: np.ndarray) -> np.ndarray:
    """Return the first (dominant) left singular vector of *matrix*."""
    try:
        import irlb                       # fast truncated SVD when available
        u = irlb.irlb(matrix, 2)[0][:, 0]
    except ImportError:
        u = np.linalg.svd(matrix, full_matrices=False)[0][:, 0]
    return u


def correlation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Absolute cosine similarity between vector A and columns of B."""
    corr = np.matmul(A, B)
    if B.ndim == 2:
        corr /= np.linalg.norm(B, axis=0) + 1e-4
    elif B.ndim == 3:
        corr /= np.linalg.norm(B, axis=1)[:, None, :] + 1e-8
    return np.abs(corr)


def score_func(data: np.ndarray, first_sing_vecs: np.ndarray) -> np.ndarray:
    """
    Compute OOD scores as the minimum arccos-distance to any class
    singular vector.
    """
    corr  = correlation(first_sing_vecs, data)
    score = np.arccos(corr)
    if score.ndim == 3:
        score = score.min(axis=1).min(axis=0)
    elif score.ndim == 2:
        score = score.min(axis=0)
    return score


def ood_score(data: np.ndarray, sing_vecs: np.ndarray) -> np.ndarray:
    """Thin wrapper kept for naming clarity."""
    return score_func(sing_vecs, data)


def minmax_scale(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]; avoids division by zero."""
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-12)


# ---------------------------------------------------------------------------
# Dataset filtering
# ---------------------------------------------------------------------------

def _split_ind_ood(
    case_ids: np.ndarray,
    data: np.ndarray,
    ac_labels: np.ndarray,
    preds: np.ndarray,
    ind_label_set: set,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generic helper: split arrays into in-distribution (IND) and
    out-of-distribution (OOD) subsets based on *ind_label_set*.
    """
    mask_in  = np.array([lbl in ind_label_set for lbl in ac_labels])
    mask_out = ~mask_in

    return (
        case_ids[mask_in],  data[mask_in],  ac_labels[mask_in],  preds[mask_in],
        case_ids[mask_out], data[mask_out], ac_labels[mask_out], preds[mask_out],
    )


def split_sarcoma(case_ids, data, ac_labels, preds):
    return _split_ind_ood(case_ids, data, ac_labels, preds, IND_LABELS_SARCOMA)


def split_gse91(case_ids, data, ac_labels, preds):
    return _split_ind_ood(case_ids, data, ac_labels, preds, IND_LABELS_GSE91)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_npy(path: str) -> np.ndarray:
    """Load and squeeze a .npy file."""
    return np.squeeze(np.load(path, allow_pickle=True))


def decode_labels(
    pred_matrix: np.ndarray,
    unique_ac_labels: np.ndarray,
) -> np.ndarray:
    """Map argmax indices back to actual class names."""
    indices = np.argmax(pred_matrix, axis=1)
    return unique_ac_labels[indices]


def build_result_df(
    ids:              np.ndarray,
    tsne_embed:       np.ndarray,
    ac_labels:        np.ndarray,
    dnn_pred_max:     np.ndarray,
    decoded_labels:   np.ndarray,
    oda_targets:      np.ndarray,
    oda_scores:       np.ndarray,
    oda_scores_scaled: np.ndarray,
) -> pd.DataFrame:
    """Assemble the standard results DataFrame."""
    return pd.DataFrame({
        "IDs":              ids,
        "tSNE_1":           tsne_embed[:, 0],
        "tSNE_2":           tsne_embed[:, 1],
        "AC_labels":        ac_labels,
        "DNN_pred":         dnn_pred_max,
        "DEC_Labels":       decoded_labels,
        "ODA_target":       oda_targets,
        "ODA_pred_wo_scaled": oda_scores,
        "ODA_pred":         oda_scores_scaled,
    })


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Out-of-Distribution Detection"
    )
    parser.add_argument(
        "--project_name",
        type=str,
        default="DNMC_SARCOMA_65cls_IN_GSE_91cls_OUT_50K_probs",
        help="Name of your project (also used as directory prefix)",
    )
    parser.add_argument("--num_features",  type=int, default=500)
    parser.add_argument("--number_pca",    type=int, default=25)
    parser.add_argument("--num_tsne",      type=int, default=3,
                        help="t-SNE output dimensions (≥2)")
    parser.add_argument("--case_num",      type=int, default=2801,
                        help="Number of GSE91 samples to use")
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)

    project_name = args.project_name
    file_name    = project_name.split("/")[0]
    num_features = str(args.num_features)

    # ── Paths ──────────────────────────────────────────────────────────────
    project_path          = join_path("experimental_logs", project_name)
    sarcoma_feat_dir      = join_path(project_path, "extracted_features_SARCOMA")
    gse91_feat_dir        = join_path(project_path, "extracted_features_GSE91")
    label_path            = join_path(project_path, "train_test_set")
    testing_log_path      = join_path(project_path, "testing")
    os.makedirs(testing_log_path, exist_ok=True)

    testing_log_saving_path_final = join_path(project_path,'testing/SARC(IND)_BT(OOD)_50K_500_outputs')
    os.makedirs(testing_log_saving_path_final, exist_ok=True)
    
    # ── Load SARCOMA training data ─────────────────────────────────────────
    logger.info("Loading SARCOMA training data…")
    train_ids       = load_npy(join_path(label_path, "chip_id_train.npy"))
    train_inputs    = load_npy(join_path(sarcoma_feat_dir, f"EF_train_{num_features}.npy"))
    labels_enc_train = load_npy(join_path(label_path, "y_train.npy")).astype(int)
    labels_ac_train = load_npy(join_path(label_path, "y_ac_train.npy"))
    train_pred      = load_npy(join_path(testing_log_path, "y_pred_train.npy"))
    train_pred_max  = train_pred.max(axis=1)

    unique_enc, indices     = np.unique(labels_enc_train, return_index=True)
    unique_ac_from_train    = labels_ac_train[indices]    # maps enc → ac label

    # ── Load SARCOMA test + val data ───────────────────────────────────────
    logger.info("Loading SARCOMA test / val data…")
    def _load_split(split: str):
        ids     = load_npy(join_path(label_path,       f"chip_id_{split}.npy"))
        feats   = load_npy(join_path(sarcoma_feat_dir, f"EF_{split}_{num_features}.npy"))
        ac_lbl  = load_npy(join_path(label_path,       f"y_ac_{split}.npy"))
        pred    = load_npy(join_path(testing_log_path,  f"y_pred_{split}.npy"))
        return ids, feats, ac_lbl, pred

    test_ids, test_feats, test_ac_labels, test_pred = _load_split("test")
    val_ids,  val_feats,  val_ac_labels,  val_pred  = _load_split("val")

    test_pred_max    = test_pred.max(axis=1)
    val_pred_max     = val_pred.max(axis=1)
    test_dec_labels  = decode_labels(test_pred, unique_ac_from_train)
    val_dec_labels   = decode_labels(val_pred,  unique_ac_from_train)

    # Merge test + val into a single "in-distribution" test set
    in_ids       = np.concatenate([test_ids,       val_ids])
    in_feats     = np.concatenate([test_feats,     val_feats])
    in_ac_labels = np.concatenate([test_ac_labels, val_ac_labels])
    in_pred_max  = np.concatenate([test_pred_max,  val_pred_max])
    in_dec_labels = np.concatenate([test_dec_labels, val_dec_labels])

    # ── Load GSE91 (OOD candidate) data ────────────────────────────────────
    logger.info("Loading GSE91 data…")
    gse91_ids    = load_npy(join_path(gse91_feat_dir, "case_ids.npy"))
    gse91_feats  = load_npy(join_path(gse91_feat_dir, f"EF_test_{num_features}.npy"))
    gse91_ac_lbl = load_npy(join_path(gse91_feat_dir, "y_ac_labels.npy"))
    gse91_pred   = load_npy(join_path(gse91_feat_dir, "y_pred_labels.npy"))

    # Random shuffle then slice ── FIX: was calling bare `shuffle` (undefined)
    rng   = np.random.default_rng(args.seed)
    perm  = rng.permutation(len(gse91_ids))
    n     = min(args.case_num, len(gse91_ids))
    perm  = perm[:n]

    gse91_ids    = gse91_ids[perm]
    gse91_feats  = gse91_feats[perm]
    gse91_ac_lbl = gse91_ac_lbl[perm]
    gse91_pred   = gse91_pred[perm]

    logger.info("GSE91 samples selected: %d", n)

    # Split GSE91 into IND and OOD subsets
    (_, _, labels_in_gse91, _,
     ood_ids, ood_feats, ood_ac_labels, ood_pred) = split_gse91(
        gse91_ids, gse91_feats, gse91_ac_lbl, gse91_pred
    )

    ood_pred_max  = ood_pred.max(axis=1)
    ood_dec_labels = decode_labels(ood_pred, unique_ac_from_train)

    logger.info("GSE91 IND subset : %d samples", len(labels_in_gse91))
    logger.info("GSE91 OOD subset : %d samples", len(ood_ac_labels))

    # ── Fit OOD model on training data ────────────────────────────────────
    logger.info("Computing first singular vectors per class…")
    train_preprocessed = preprocess(train_inputs, labels_enc_train)

    first_sing_vecs, fsv_labels = [], []
    for l, class_data in enumerate(train_preprocessed):
        if class_data.size:
            first_sing_vecs.append(calculate_sing_vec(class_data))
            fsv_labels.append(l)

    first_sing_vecs = np.array(first_sing_vecs)   # (n_classes, n_features)
    fsv_labels      = np.array(fsv_labels)
    fsv_ac_labels   = unique_ac_from_train[fsv_labels]

    # Save FSV lookup table
    fsv_df = pd.DataFrame(
        np.column_stack([first_sing_vecs, fsv_labels, fsv_ac_labels])
    )
    fsv_df.to_csv(
        join_path(testing_log_saving_path_final,
                  f"{file_name}_{n}_{num_features}_FSV_train.csv"),
        index=False,
    )

    # ── Score TRAINING samples ─────────────────────────────────────────────
    logger.info("Scoring training samples…")
    train_proc    = preprocess(train_inputs)          # un-labelled: (feats, N)
    score_train   = ood_score(train_proc, first_sing_vecs)
    scaled_train  = minmax_scale(score_train)
    target_train  = np.zeros(len(train_inputs))

    embed_train   = apply_tsne(train_inputs, n_components=args.num_tsne)
    df_train = build_result_df(
        ids=train_ids,
        tsne_embed=embed_train,
        ac_labels=labels_ac_train,
        dnn_pred_max=train_pred_max,
        decoded_labels=decode_labels(train_pred, unique_ac_from_train),
        oda_targets=target_train,
        oda_scores=score_train,
        oda_scores_scaled=scaled_train,
    )
    logger.info("Training result preview:\n%s", df_train.head())
    df_train.to_csv(
        join_path(testing_log_saving_path_final, f"{file_name}_{n}_{num_features}_train.csv"),
        index=False,
    )

    # ── Score IN-DIST test + OOD test samples ─────────────────────────────
    logger.info("Scoring test (IND) and OOD samples…")
    score_in  = ood_score(preprocess(in_feats),  first_sing_vecs)
    score_out = ood_score(preprocess(ood_feats), first_sing_vecs)

    scores  = np.concatenate([score_in,  score_out])
    targets = np.concatenate([np.zeros(len(score_in)),
                              np.ones(len(score_out))])
    scaled  = minmax_scale(scores)

    fpr, tpr, _ = metrics.roc_curve(targets, scores)
    fpr95       = fpr[tpr >= 0.95][0]
    det_error   = float(np.min(0.5 * (1 - tpr) + 0.5 * fpr))
    auc         = metrics.auc(fpr, tpr)

    logger.info("FPR@95TPR     : %.4f", fpr95)
    logger.info("TNR@95TPR     : %.4f", 1 - fpr95)
    logger.info("Detection Err : %.4f", det_error)
    logger.info("AUC           : %.4f", auc)

    result_log = {
        "FPR@95TPR":      fpr95,
        "TNR@95TPR":      1 - fpr95,
        "Detection_Error": det_error,
        "AUC":            auc,
    }
    with open(
        join_path(testing_log_saving_path_final, f"{file_name}_{n}_{num_features}.json"), "w"
    ) as fh:
        json.dump(result_log, fh, indent=4, sort_keys=True)

    # ── t-SNE for combined IND + OOD test set ─────────────────────────────
    logger.info("Running t-SNE on combined IND+OOD test set…")
    all_test_feats = np.concatenate([in_feats, ood_feats], axis=0)
    embed_test     = apply_tsne(all_test_feats, n_components=args.num_tsne)

    df_test = build_result_df(
        ids=np.concatenate([in_ids, ood_ids]),
        tsne_embed=embed_test,
        ac_labels=np.concatenate([in_ac_labels, ood_ac_labels]),
        dnn_pred_max=np.concatenate([in_pred_max, ood_pred_max]),
        decoded_labels=np.concatenate([in_dec_labels, ood_dec_labels]),
        oda_targets=targets,
        oda_scores=scores,
        oda_scores_scaled=scaled,
    )
    logger.info("Test result preview:\n%s", df_test.head())
    df_test.to_csv(
        join_path(testing_log_saving_path_final, f"{file_name}_{n}_{num_features}_testing.csv"),
        index=False,
    )
    logger.info("Done.")


if __name__ == "__main__":
    main()
