"""Model definitions and per-fold training routines for DSSRF-miLoc.

Branches
--------
* DL main branch (`dl_main`): six-token multi-head attention network.
  Inputs are the four 256-d structural views (disease, drug, mRNA, target),
  the 4-d co-localization channel and the 64-d sequence embedding.  The last
  two are projected to 256-d tokens; a single 4-head attention block with a
  residual connection is followed by global average pooling and a shared MLP
  head predicting 7 localization labels (sigmoid).  Training uses AdamW
  (lr=8e-4, weight_decay=0.0) and the composite P01 loss: asymmetric loss
  (cls_w=0.68) + ranking AUC loss (auc_w=0.17) + pairwise hinge loss
  (pair_w=0.15), 80 epochs, batch 32, early stopping on val_loss (patience 15).

* DL RNA-FM residual branch (`dl_rna`): LayerNorm -> Dense(256, relu) ->
  Dropout(0.2) -> Dense(128, relu) -> Dense(7, sigmoid) on the 256-d fold-wise
  RNA-FM PCA features.  Adam(lr=1e-3), BCE, 50 epochs, batch 32, early
  stopping on val_loss (patience 10).

* ML baseline branch (`ml_baseline`): seven one-vs-rest LightGBM binary
  classifiers on the 1348-d feature matrix.

* ML label-specific branches (`ml_ev`, `ml_nuc`): dedicated LightGBM models
  for Extracellular vesicle and Nucleolus on selected feature subsets.

All branches fit their scalers/preprocessing on the fold's training indices
only; the outer test fold is never used for fitting or early stopping.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Sequence

# Suppress TensorFlow C++ info/warning banners (e.g. CPU instruction notices)
# while keeping errors. Set before TensorFlow is imported anywhere.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from sklearn.preprocessing import StandardScaler

CLASS_NAMES = [
    "Cytoplasm",
    "Exosome",
    "Nucleolus",
    "Nucleus",
    "Extracellular vesicle",
    "Microvesicle",
    "Mitochondrion",
]
STRUCT_VIEWS = ("disease", "drug", "mrna", "target")

# ---------------------------------------------------------------------------
# Hyper-parameter configurations (formal protocol)
# ---------------------------------------------------------------------------
P01_LOSS_SPEC = {
    "cls": "asl",
    "cls_w": 0.68,
    "auc_w": 0.17,
    "pair_w": 0.15,
    "asl_gp": 0.0,
    "asl_gn": 4.0,
}

DL_MAIN_CONFIG = {
    "seed": 42,
    "dim": 256,
    "coloc_dim": 4,
    "seq_dim": 64,
    "heads": 4,
    "dropout": 0.2,
    "proj_dropout": 0.1,
    "attn_dropout": 0.1,
    "head_dropout": 0.1,
    "lr": 8e-4,
    "weight_decay": 0.0,
    "epochs": 80,
    "batch_size": 32,
    "patience": 15,
    "loss_spec": P01_LOSS_SPEC,
    "fold_seed_formula": "seed + fold_no",
}

DL_RNA_CONFIG = {
    "seed": 42,
    "hidden_dim": 256,
    "dropout": 0.2,
    "lr": 1e-3,
    "epochs": 50,
    "batch_size": 32,
    "patience": 10,
    "fold_seed_formula": "seed + fold_no",
}

ML_BASELINE_CONFIG = {
    "seed": 42,
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "n_jobs": -1,
    "feature_dim": 1348,
    "random_state_formula": "seed + fold_no*17 + class_idx*1009",
}

LABEL_SPECIFIC_CONFIGS = {
    "Extracellular vesicle": {
        "label_idx": 4,
        "feature_set": "V3_full_minus_mrna",
        "components": ("disease", "drug", "target", "rnafm", "coloc", "seq64"),
        "feature_dim": 1092,
        "seed": 42,
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 20,
        "max_depth": -1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 3.0,
        "class_weight": "balanced",
        "n_jobs": 1,
        "importance_type": "gain",
        "random_state_formula": "seed + fold_no*1009 + label_idx*7919",
    },
    "Nucleolus": {
        "label_idx": 2,
        "feature_set": "F5_struct_rna_coloc",
        "components": ("disease", "drug", "mrna", "target", "rnafm", "coloc"),
        "feature_dim": 1284,
        "seed": 42,
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 20,
        "max_depth": -1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "n_jobs": 1,
        "importance_type": "gain",
        "random_state_formula": "seed + fold_no*1009 + label_idx*7919",
    },
}


# ---------------------------------------------------------------------------
# DL main branch: six-token MHA network + P01 composite loss
# ---------------------------------------------------------------------------
def _compute_class_stats(y_train, cb_beta=0.999):
    pos = np.maximum(y_train.sum(axis=0), 1.0).astype(np.float32)
    neg = np.maximum(y_train.shape[0] - pos, 1.0).astype(np.float32)
    pos_weight = np.clip(neg / pos, 1.0, 50.0).astype(np.float32)

    effective_num = 1.0 - np.power(cb_beta, pos)
    cb_weight = ((1.0 - cb_beta) / np.maximum(effective_num, 1e-8)).astype(np.float32)
    cb_weight = cb_weight / np.maximum(cb_weight.mean(), 1e-8)
    cb_weight = np.clip(cb_weight, 0.2, 10.0).astype(np.float32)
    return pos_weight, cb_weight


def make_loss_fn(spec: dict, y_train: np.ndarray):
    """Build the composite loss (ASL + ranking AUC loss + pairwise hinge loss)."""
    import tensorflow as tf

    pos_weight_np, cb_weight_np = _compute_class_stats(y_train, spec.get("cb_beta", 0.999))
    eps = tf.constant(1e-7, dtype=tf.float32)

    def asl_loss(y_true, y_pred):
        gamma_pos = tf.constant(spec.get("asl_gp", 0.0), dtype=tf.float32)
        gamma_neg = tf.constant(spec.get("asl_gn", 4.0), dtype=tf.float32)
        clip = tf.constant(0.05, dtype=tf.float32)
        y_pred_c = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        pos_loss = y_true * tf.pow(1.0 - y_pred_c, gamma_pos) * tf.math.log(y_pred_c)
        neg_prob = tf.clip_by_value(1.0 - y_pred_c + clip, eps, 1.0)
        neg_loss = (1.0 - y_true) * tf.pow(y_pred_c, gamma_neg) * tf.math.log(neg_prob)
        return -tf.reduce_mean(pos_loss + neg_loss)

    def ranking_auc_loss(y_true, y_pred):
        losses = []
        for c in range(len(CLASS_NAMES)):
            yc = y_true[:, c]
            pc = y_pred[:, c]
            pos_scores = tf.boolean_mask(pc, yc > 0.5)
            neg_scores = tf.boolean_mask(pc, yc <= 0.5)

            def class_loss():
                diff = tf.expand_dims(pos_scores, 1) - tf.expand_dims(neg_scores, 0)
                return tf.reduce_mean(tf.nn.softplus(-diff))

            losses.append(
                tf.cond(
                    tf.logical_and(tf.size(pos_scores) > 0, tf.size(neg_scores) > 0),
                    class_loss,
                    lambda: 0.0,
                )
            )
        return tf.add_n(losses) / float(len(CLASS_NAMES))

    def pairwise_hinge_loss(y_true, y_pred):
        margin = tf.constant(0.2, dtype=tf.float32)
        losses = []
        for c in range(len(CLASS_NAMES)):
            yc = y_true[:, c]
            pc = y_pred[:, c]
            pos_scores = tf.boolean_mask(pc, yc > 0.5)
            neg_scores = tf.boolean_mask(pc, yc <= 0.5)

            def class_loss():
                diff = tf.expand_dims(pos_scores, 1) - tf.expand_dims(neg_scores, 0)
                return tf.reduce_mean(tf.nn.relu(margin - diff))

            losses.append(
                tf.cond(
                    tf.logical_and(tf.size(pos_scores) > 0, tf.size(neg_scores) > 0),
                    class_loss,
                    lambda: 0.0,
                )
            )
        return tf.add_n(losses) / float(len(CLASS_NAMES))

    cls_w = float(spec.get("cls_w", 1.0))
    auc_w = float(spec.get("auc_w", 0.0))
    pair_w = float(spec.get("pair_w", 0.0))

    def combined_loss(y_true, y_pred):
        loss = cls_w * asl_loss(y_true, y_pred)
        if auc_w:
            loss = loss + auc_w * ranking_auc_loss(y_true, y_pred)
        if pair_w:
            loss = loss + pair_w * pairwise_hinge_loss(y_true, y_pred)
        return loss

    stats = {"pos_weight": pos_weight_np.tolist(), "cb_weight": cb_weight_np.tolist()}
    return combined_loss, stats


def _make_optimizer(cfg: dict):
    import tensorflow as tf

    if hasattr(tf.keras.optimizers, "AdamW"):
        return tf.keras.optimizers.AdamW(learning_rate=cfg["lr"], weight_decay=cfg["weight_decay"])
    return tf.keras.optimizers.Adam(learning_rate=cfg["lr"])


def _token_projection(x, out_dim, dropout, name):
    import tensorflow as tf

    z = tf.keras.layers.Dense(out_dim, name=f"{name}_proj1")(x)
    z = tf.keras.layers.Activation("gelu", name=f"{name}_gelu")(z)
    z = tf.keras.layers.Dropout(dropout, name=f"{name}_dropout")(z)
    z = tf.keras.layers.Dense(out_dim, name=f"{name}_proj2")(z)
    return tf.keras.layers.LayerNormalization(name=f"{name}_ln")(z)


def build_dl_main_model(struct_views: Iterable[str], cfg: dict, seed: int, loss_fn):
    """Six-token MHA network with shared MLP head (sigmoid multi-label output)."""
    import tensorflow as tf

    struct_views = list(struct_views)
    tf.keras.utils.set_random_seed(seed)
    view_inputs = [tf.keras.Input(shape=(cfg["dim"],), name=view) for view in struct_views]
    coloc_in = tf.keras.Input(shape=(cfg["coloc_dim"],), name="coloc")
    seq_in = tf.keras.Input(shape=(cfg["seq_dim"],), name="seq64")

    tokens = list(view_inputs)
    tokens.append(_token_projection(coloc_in, cfg["dim"], cfg["proj_dropout"], "coloc"))
    tokens.append(_token_projection(seq_in, cfg["dim"], cfg["proj_dropout"], "seq64"))
    token_stack = tf.keras.layers.Lambda(lambda xs: tf.stack(xs, axis=1), name="token_stack")(tokens)

    attn = tf.keras.layers.MultiHeadAttention(
        num_heads=cfg["heads"],
        key_dim=max(1, cfg["dim"] // cfg["heads"]),
        dropout=cfg["attn_dropout"],
        name="token_mha",
    )(token_stack, token_stack)
    x = tf.keras.layers.LayerNormalization(name="mha_res_ln")(token_stack + attn)
    x = tf.keras.layers.GlobalAveragePooling1D(name="token_mean_pool")(x)

    x = tf.keras.layers.Dense(256, name="shared_mlp_dense256")(x)
    x = tf.keras.layers.Activation("gelu", name="shared_mlp_gelu256")(x)
    x = tf.keras.layers.Dropout(cfg["dropout"], name="shared_mlp_dropout256")(x)
    x = tf.keras.layers.Dense(64, name="shared_mlp_dense64")(x)
    x = tf.keras.layers.Activation("gelu", name="shared_mlp_gelu64")(x)
    x = tf.keras.layers.Dropout(cfg["head_dropout"], name="shared_mlp_dropout64")(x)
    out = tf.keras.layers.Dense(len(CLASS_NAMES), activation="sigmoid", name="shared_mlp_out")(x)

    model = tf.keras.Model(view_inputs + [coloc_in, seq_in], out)
    model.compile(optimizer=_make_optimizer(cfg), loss=loss_fn)
    return model


# ---------------------------------------------------------------------------
# Training log callback (display only; no effect on training or metrics)
# ---------------------------------------------------------------------------
def _quiet_tf_logging(tf) -> None:
    """Silence TensorFlow Python warnings/deprecation notices, keeping errors."""
    try:
        tf.get_logger().setLevel("ERROR")
    except Exception:
        pass


def _epoch_logger_callback(total_epochs: int):
    """Keras callback printing exactly one line per epoch without step details."""
    import tensorflow as tf

    total = int(total_epochs)

    class EpochLogger(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            line = f"Epoch {int(epoch) + 1:02d}/{total:02d}"
            if "loss" in logs:
                line += f" - loss: {float(logs['loss']):.4f}"
            if "val_loss" in logs:
                line += f" - val_loss: {float(logs['val_loss']):.4f}"
            print(line, flush=True)

    return EpochLogger()


def train_dl_main_fold(
    arrays: Sequence[np.ndarray],
    labels: np.ndarray,
    fold: dict,
    config: dict = None,
    epochs: int = None,
):
    """Train and evaluate the DL main branch for one outer fold (val/test predictions)."""
    import tensorflow as tf

    _quiet_tf_logging(tf)
    cfg = dict(DL_MAIN_CONFIG if config is None else config)
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    fold_no = int(fold["fold"])
    train_idx = np.asarray(fold["train_indices"], dtype=int)
    val_idx = np.asarray(fold["validation_indices"], dtype=int)
    test_idx = np.asarray(fold["test_indices"], dtype=int)

    scalers = []
    for arr in arrays:
        scaler = StandardScaler()
        scaler.fit(arr[train_idx])
        scalers.append(scaler)

    def transform(indices):
        return [s.transform(a[indices]).astype(np.float32) for a, s in zip(arrays, scalers)]

    x_train = transform(train_idx)
    x_val = transform(val_idx)
    x_test = transform(test_idx)

    # coloc / seq dimensions are fixed by the feature inputs (4 and 64).
    cfg["coloc_dim"] = int(arrays[len(STRUCT_VIEWS)].shape[1])
    cfg["seq_dim"] = int(arrays[len(STRUCT_VIEWS) + 1].shape[1])

    tf.keras.backend.clear_session()
    loss_fn, _ = make_loss_fn(cfg["loss_spec"], labels[train_idx])
    model = build_dl_main_model(STRUCT_VIEWS, cfg, cfg["seed"] + fold_no, loss_fn)
    fit_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg["patience"],
            restore_best_weights=True,
            verbose=0,
        ),
        _epoch_logger_callback(cfg["epochs"]),
    ]
    hist = model.fit(
        x_train,
        labels[train_idx],
        validation_data=(x_val, labels[val_idx]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        verbose=0,
        callbacks=fit_callbacks,
    )
    val_pred = model.predict(x_val, batch_size=cfg["batch_size"], verbose=0).astype(np.float32)
    test_pred = model.predict(x_test, batch_size=cfg["batch_size"], verbose=0).astype(np.float32)
    val_loss_hist = list(map(float, hist.history.get("val_loss", [])))
    return {
        "val_pred": val_pred,
        "test_pred": test_pred,
        "epochs_run": int(len(hist.history.get("loss", []))),
        "best_epoch": int(np.argmin(val_loss_hist) + 1) if val_loss_hist else None,
        "best_val_loss": float(np.min(val_loss_hist)) if val_loss_hist else None,
    }


# ---------------------------------------------------------------------------
# DL RNA-FM residual branch
# ---------------------------------------------------------------------------
def build_dl_rna_model(input_dim: int, cfg: dict, seed: int):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    hidden = int(cfg["hidden_dim"])
    inp = tf.keras.Input(shape=(input_dim,))
    x = tf.keras.layers.LayerNormalization()(inp)
    x = tf.keras.layers.Dense(hidden, activation="relu")(x)
    x = tf.keras.layers.Dropout(cfg["dropout"])(x)
    x = tf.keras.layers.Dense(max(32, hidden // 2), activation="relu")(x)
    out = tf.keras.layers.Dense(len(CLASS_NAMES), activation="sigmoid")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["lr"]), loss="binary_crossentropy")
    return model


def train_dl_rna_fold(
    x_rna: np.ndarray,
    labels: np.ndarray,
    fold: dict,
    config: dict = None,
    epochs: int = None,
):
    """Train and evaluate the RNA-FM residual MLP for one outer fold."""
    import tensorflow as tf

    _quiet_tf_logging(tf)
    cfg = dict(DL_RNA_CONFIG if config is None else config)
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    fold_no = int(fold["fold"])
    train_idx = np.asarray(fold["train_indices"], dtype=int)
    val_idx = np.asarray(fold["validation_indices"], dtype=int)
    test_idx = np.asarray(fold["test_indices"], dtype=int)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_rna[train_idx]).astype(np.float32)
    x_val = scaler.transform(x_rna[val_idx]).astype(np.float32)
    x_test = scaler.transform(x_rna[test_idx]).astype(np.float32)

    tf.keras.backend.clear_session()
    model = build_dl_rna_model(x_rna.shape[1], cfg, cfg["seed"] + fold_no)
    fit_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg["patience"],
            restore_best_weights=True,
            verbose=0,
        ),
        _epoch_logger_callback(cfg["epochs"]),
    ]
    hist = model.fit(
        x_train,
        labels[train_idx],
        validation_data=(x_val, labels[val_idx]),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        verbose=0,
        callbacks=fit_callbacks,
    )
    val_pred = model.predict(x_val, batch_size=cfg["batch_size"], verbose=0).astype(np.float32)
    test_pred = model.predict(x_test, batch_size=cfg["batch_size"], verbose=0).astype(np.float32)
    return {
        "val_pred": val_pred,
        "test_pred": test_pred,
        "epochs_run": int(len(hist.history.get("loss", []))),
    }


# ---------------------------------------------------------------------------
# LightGBM branches
# ---------------------------------------------------------------------------
def train_lgb_baseline_fold(
    x: np.ndarray,
    labels: np.ndarray,
    fold: dict,
    config: dict = None,
    fold_no_override: int = None,
    n_estimators: int = None,
):
    """Seven one-vs-rest LightGBM classifiers on the 1348-d matrix."""
    import lightgbm as lgb

    cfg = dict(ML_BASELINE_CONFIG if config is None else config)
    if n_estimators is not None:
        cfg["n_estimators"] = int(n_estimators)
    fold_no = int(fold["fold"]) if fold_no_override is None else int(fold_no_override)
    train_idx = np.asarray(fold["train_indices"], dtype=int)
    val_idx = np.asarray(fold["validation_indices"], dtype=int)
    test_idx = np.asarray(fold["test_indices"], dtype=int)

    val_pred = np.zeros((len(val_idx), len(CLASS_NAMES)), dtype=np.float32)
    test_pred = np.zeros((len(test_idx), len(CLASS_NAMES)), dtype=np.float32)
    y_train = labels[train_idx]
    for c in range(len(CLASS_NAMES)):
        y_c = y_train[:, c].astype(int)
        if len(np.unique(y_c)) < 2:
            val_pred[:, c] = float(y_c[0])
            test_pred[:, c] = float(y_c[0])
            continue
        clf = lgb.LGBMClassifier(
            n_estimators=int(cfg["n_estimators"]),
            learning_rate=float(cfg["learning_rate"]),
            num_leaves=int(cfg["num_leaves"]),
            max_depth=int(cfg["max_depth"]),
            min_child_samples=int(cfg["min_child_samples"]),
            subsample=float(cfg["subsample"]),
            colsample_bytree=float(cfg["colsample_bytree"]),
            reg_alpha=float(cfg["reg_alpha"]),
            reg_lambda=float(cfg["reg_lambda"]),
            class_weight=cfg["class_weight"],
            random_state=int(cfg["seed"] + fold_no * 17 + c * 1009),
            n_jobs=int(cfg["n_jobs"]),
            verbosity=-1,
        )
        clf.fit(x[train_idx], y_c)
        val_pred[:, c] = clf.predict_proba(x[val_idx])[:, 1].astype(np.float32)
        test_pred[:, c] = clf.predict_proba(x[test_idx])[:, 1].astype(np.float32)
    return {"val_pred": val_pred, "test_pred": test_pred}


def train_lgb_label_specific_fold(
    x: np.ndarray,
    y: np.ndarray,
    fold: dict,
    label_name: str,
    fold_no: int,
    n_estimators: int = None,
):
    """Train one label-specific LightGBM binary classifier for one outer fold."""
    import lightgbm as lgb

    spec = LABEL_SPECIFIC_CONFIGS[label_name]
    train_idx = np.asarray(fold["train_indices"], dtype=int)
    val_idx = np.asarray(fold["validation_indices"], dtype=int)
    test_idx = np.asarray(fold["test_indices"], dtype=int)
    params = {
        "n_estimators": int(spec["n_estimators"] if n_estimators is None else n_estimators),
        "learning_rate": float(spec["learning_rate"]),
        "num_leaves": int(spec["num_leaves"]),
        "max_depth": int(spec["max_depth"]),
        "min_child_samples": int(spec["min_child_samples"]),
        "subsample": float(spec["subsample"]),
        "colsample_bytree": float(spec["colsample_bytree"]),
        "reg_alpha": float(spec["reg_alpha"]),
        "reg_lambda": float(spec["reg_lambda"]),
        "random_state": int(spec["seed"] + fold_no * 1009 + spec["label_idx"] * 7919),
        "n_jobs": int(spec["n_jobs"]),
        "verbosity": -1,
        "force_col_wise": True,
        "deterministic": True,
        "importance_type": spec["importance_type"],
        "class_weight": spec["class_weight"],
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(x[train_idx], y[train_idx])
    proba_val = model.predict_proba(x[val_idx])
    proba_test = model.predict_proba(x[test_idx])
    val_pred = (
        proba_val[:, 1].astype(np.float32)
        if proba_val.ndim == 2 and proba_val.shape[1] > 1
        else np.zeros(len(val_idx), dtype=np.float32)
    )
    test_pred = (
        proba_test[:, 1].astype(np.float32)
        if proba_test.ndim == 2 and proba_test.shape[1] > 1
        else np.zeros(len(test_idx), dtype=np.float32)
    )
    return {"val_pred": val_pred, "test_pred": test_pred, "random_state": params["random_state"]}
