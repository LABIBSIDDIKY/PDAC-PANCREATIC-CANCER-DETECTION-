# Debernardi 2020: baseline ML vs deep learning (Google Colab)
# Same code as debernardi_model_comparison.ipynb, as one file.
# Use: in Colab, paste the whole file into a single cell (or several cells split at the "# %%" lines) and run.
# The "!pip" line only works in Colab/Jupyter.

# %% [markdown]
# # Pancreatic cancer urine-biomarker study: baseline ML vs deep learning
#
# Dataset: `debernardi_2020.csv` (590 samples, 3 classes: 1 = control, 2 = benign hepatobiliary disease, 3 = pancreatic ductal adenocarcinoma, PDAC).
#
# **Models compared (10):** DT, RF, NB, Boosting, Stacking, Voting (baseline ML) and CNN, DNN, RNN, MLP (deep learning).
#
# **Pipeline:** load data -> remove leaking columns -> one shared feature set -> tune every model on validation data only -> score once on the untouched test set -> build a PDF report and download it.
#
# **How to use in Google Colab**
# 1. Run the cells from top to bottom (Runtime -> Run all).
# 2. When the upload cell asks for a file, choose `debernardi_2020.csv`.
# 3. The last cell downloads `comparative_analysis.pdf` (plus the results CSV).

# %% [markdown]
# ## Step 1. Install and import the libraries
# Colab already has numpy, pandas, scikit-learn, TensorFlow and matplotlib. Only Optuna (hyperparameter search) needs installing.

# %%
!pip install -q optuna

# %%
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import tensorflow as tf
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    PredefinedSplit,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
print("TensorFlow", tf.__version__, "| GPU:", bool(tf.config.list_physical_devices("GPU")))

# %% [markdown]
# ## Step 2. Upload the dataset
# Choose `debernardi_2020.csv` when the file picker appears. If the file is already in the Colab session, this cell skips the upload.

# %%
DATA_PATH = "debernardi_2020.csv"

if not os.path.exists(DATA_PATH):
    try:
        from google.colab import files
        uploaded = files.upload()
        print("Uploaded:", list(uploaded.keys()))
    except ImportError:
        raise FileNotFoundError(f"Put {DATA_PATH} next to this notebook.")

# %% [markdown]
# ## Step 3. Configuration
# Everything you may want to change is in this one cell.
#
# **Columns removed on purpose**
# - `sample_id`: just an identifier.
# - `stage`: filled in only for PDAC patients, so it gives away the answer (data leakage).
# - `benign_sample_diagnosis`: filled in only for benign patients, same problem.
# - `patient_cohort` and `sample_origin`: strongly tied to the diagnosis (for example every control comes from one site and one site has no PDAC). A model could learn the hospital instead of the disease. Set `USE_SITE_COLUMNS = True` if you want them anyway.

# %%
TARGET = "diagnosis"
CLASS_NAMES = {1: "Control", 2: "Benign", 3: "PDAC"}

LEAKAGE_COLS = ["sample_id", "stage", "benign_sample_diagnosis"]
SITE_COLS = ["patient_cohort", "sample_origin"]
USE_SITE_COLUMNS = False
ADD_MISSING_INDICATORS = False      # True adds "was this value missing" flags (missingness differs by class)

# Skewed biomarkers get a log(1 + x) transform before scaling (all values are >= 0)
LOG_COLS = ["plasma_CA19_9", "creatinine", "LYVE1", "REG1B", "TFF1", "REG1A"]

# Which of the 10 models is YOURS? Use one of: "DT","RF","NB","Boosting","Stacking","Voting","CNN","DNN","RNN","MLP"
# The report then compares your model against all the others. Leave None to skip that comparison.
MY_MODEL = None
BOOTSTRAP_N = 1000                  # resamples used to test whether differences are real

SEED = 42
TEST_SIZE = 0.20                    # 20% test
VAL_SIZE = 0.25                     # 25% of the remaining 80% = 20% validation -> 60/20/20 split
ML_SEARCH_ITER = 20                 # random-search iterations per ML model
DL_TRIALS = 10                      # Optuna trials per deep-learning model
DL_MAX_EPOCHS = 100

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)
REPORT_PATH = OUT_DIR / "comparative_analysis.pdf"

METRICS = ["accuracy", "f1_macro", "roc_auc"]          # drawn in the bar chart
GROUP_OF = {
    "DT": "Baseline ML", "RF": "Baseline ML", "NB": "Baseline ML",
    "Boosting": "Baseline ML", "Stacking": "Baseline ML", "Voting": "Baseline ML",
    "CNN": "Deep learning", "DNN": "Deep learning",
    "RNN": "Deep learning", "MLP": "Deep learning",
}
GROUP_COLOR = {"Baseline ML": "#0F6E56", "Deep learning": "#534AB7"}

assert MY_MODEL is None or MY_MODEL in GROUP_OF, f"MY_MODEL must be None or one of {list(GROUP_OF)}"
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
CTX = {"test_pred": {}}          # holds objects the report needs later

# %% [markdown]
# ## Step 4. Load and explore the data

# %%
df_raw = pd.read_csv(DATA_PATH)
print("Shape:", df_raw.shape)
display(df_raw.head())

print("\nClass counts (target):")
print(df_raw[TARGET].map(CLASS_NAMES).value_counts())

print("\nMissing values per column:")
print(df_raw.isna().sum()[df_raw.isna().sum() > 0])

print("\nHow the leaking columns line up with the target:")
display(pd.crosstab(df_raw[TARGET].map(CLASS_NAMES), df_raw["stage"].notna(), rownames=["class"], colnames=["stage filled in"]))
display(pd.crosstab(df_raw[TARGET].map(CLASS_NAMES), df_raw["sample_origin"]))

# --- Verify everything the code assumes, using the file itself (nothing is guessed) ---
needed = [TARGET] + LEAKAGE_COLS + SITE_COLS + LOG_COLS + ["age", "sex"]
absent = [c for c in needed if c not in df_raw.columns]
assert not absent, f"Columns not found in the CSV: {absent}"

g = df_raw.groupby(TARGET)
check = pd.DataFrame({
    "share_with_stage": g["stage"].apply(lambda x: x.notna().mean()),
    "share_with_benign_dx": g["benign_sample_diagnosis"].apply(lambda x: x.notna().mean()),
})
display(check)
assert check.loc[3, "share_with_stage"] == 1 and check.loc[[1, 2], "share_with_stage"].sum() == 0
assert check.loc[2, "share_with_benign_dx"] == 1 and check.loc[[1, 3], "share_with_benign_dx"].sum() == 0
assert df_raw["sample_id"].is_unique and df_raw.duplicated().sum() == 0
print("Confirmed from the data: class 3 is the only class with a cancer stage (PDAC), "
      "class 2 is the only class with a benign diagnosis, class 1 has neither (control).")
print("Confirmed: no duplicate rows or sample ids. stage and benign_sample_diagnosis "
      "identify the class perfectly, so they must be removed.")

# %% [markdown]
# ## Step 5. Build the shared feature set (once, for all 10 models)
# - One stratified split: 60% train, 20% validation, 20% test.
# - Imputation, log transform, scaling and encoding are **fitted on the training rows only**, then applied to validation and test (no leakage).
# - The arrays are saved, and every model uses these same arrays.

# %%
def build_shared_features():
    drop = list(LEAKAGE_COLS) + ([] if USE_SITE_COLUMNS else list(SITE_COLS))
    drop = [c for c in drop if c in df_raw.columns]
    X = df_raw.drop(columns=[TARGET] + drop)

    le = LabelEncoder()
    y = le.fit_transform(df_raw[TARGET])
    class_labels = [CLASS_NAMES[c] for c in le.classes_]

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=VAL_SIZE, stratify=y_trval, random_state=SEED)

    CTX["idx"] = (X_train.index.tolist(), X_val.index.tolist(), X_test.index.tolist())
    CTX["used_cols"] = list(X.columns)

    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    log_cols = [c for c in num_cols if c in LOG_COLS]
    lin_cols = [c for c in num_cols if c not in LOG_COLS]
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    def imputer():
        return SimpleImputer(strategy="median", add_indicator=ADD_MISSING_INDICATORS)

    transformers = []
    if log_cols:
        transformers.append(("log", Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("impute", imputer()),
            ("scale", StandardScaler()),
        ]), log_cols))
    if lin_cols:
        transformers.append(("num", Pipeline([
            ("impute", imputer()),
            ("scale", StandardScaler()),
        ]), lin_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols))

    prep = Pipeline([
        ("columns", ColumnTransformer(transformers)),
        ("variance", VarianceThreshold(0.0)),
    ])

    X_train = prep.fit_transform(X_train, y_train)      # fit on TRAIN only
    X_val = prep.transform(X_val)
    X_test = prep.transform(X_test)

    names = prep["columns"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names[prep["variance"].get_support()]]

    joblib.dump(prep, OUT_DIR / "prep.pkl")
    joblib.dump(le, OUT_DIR / "label_encoder.pkl")
    np.savez(OUT_DIR / "features.npz", X_train=X_train, X_val=X_val, X_test=X_test,
             y_train=y_train, y_val=y_val, y_test=y_test)

    CTX.update(feature_names=names, dropped=drop, class_labels=class_labels,
               split_sizes=(len(y_train), len(y_val), len(y_test)))
    print(f"Dropped columns : {drop}")
    print(f"Features used   : {names}")
    print(f"Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test, len(le.classes_)


X_train, X_val, X_test, y_train, y_val, y_test, n_classes = build_shared_features()

# %% [markdown]
# ## Step 5b. Automatic leakage checks
# The run stops with an error if any of these fail.
# 1. Train, validation and test rows never overlap.
# 2. The target and the leaking columns are not among the model inputs.
# 3. The scalers saw only the training rows.
# 4. No single feature predicts the class almost perfectly (a sign of a hidden leak).
# 5. A model trained on **shuffled** labels scores near chance on the test set. If it scored high, the features would be leaking the answer.

# %%
from sklearn.dummy import DummyClassifier

idx_tr, idx_va, idx_te = (set(i) for i in CTX["idx"])
assert not (idx_tr & idx_va) and not (idx_tr & idx_te) and not (idx_va & idx_te), "split overlap"
assert len(idx_tr) + len(idx_va) + len(idx_te) == len(df_raw), "rows lost or duplicated"

banned = set([TARGET] + LEAKAGE_COLS)
assert not (set(CTX["used_cols"]) & banned), "target or leaking column is a model input"

prep_loaded = joblib.load(OUT_DIR / "prep.pkl")
for tname, tpipe in prep_loaded["columns"].named_transformers_.items():
    if hasattr(tpipe, "named_steps") and "scale" in tpipe.named_steps:
        seen = np.min(tpipe.named_steps["scale"].n_samples_seen_)
        assert seen == len(y_train), f"scaler '{tname}' saw {seen} rows, expected {len(y_train)}"

best_single = 0.0
for j in range(X_train.shape[1]):
    for k in range(n_classes):
        a = roc_auc_score(y_train == k, X_train[:, j])
        best_single = max(best_single, a, 1 - a)
print(f"Strongest single-feature AUC on train: {best_single:.3f}")
assert best_single < 0.99, "one feature almost perfectly separates a class: possible leak"

shuffled = np.random.RandomState(SEED).permutation(y_train)
rf_shuf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1).fit(X_train, shuffled)
shuf_acc = accuracy_score(y_test, rf_shuf.predict(X_test))
chance = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test)
print(f"Shuffled-label accuracy on test: {shuf_acc:.3f} (majority-class baseline: {chance:.3f})")
assert shuf_acc < 0.5, "shuffled labels still score high: leakage"

CTX.update(chance_acc=chance, shuffled_acc=shuf_acc, best_single_auc=best_single)
print("All leakage checks passed.")

# %% [markdown]
# ## Step 6. Metrics helper
# Because there are 3 classes, precision, recall and F1 are **macro** averaged (every class counts equally) and ROC AUC is one-vs-rest.

# %%
def evaluate(name, y_true, y_pred, y_proba, n_classes):
    row = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    try:
        p = np.asarray(y_proba, dtype="float64")
        p = p / p.sum(axis=1, keepdims=True)
        if n_classes == 2:
            row["roc_auc"] = roc_auc_score(y_true, p[:, 1])
        else:
            row["roc_auc"] = roc_auc_score(y_true, p, multi_class="ovr", average="macro")
    except Exception:
        row["roc_auc"] = np.nan
    return row

# %% [markdown]
# ## Step 7. Baseline ML models (DT, RF, NB, Boosting, Stacking, Voting)
# Each model is tuned with a validation-only search (`PredefinedSplit`: fit on train rows, score on validation rows, optimise macro F1). The best settings are then refit on the training rows, so the validation set stays a clean hold-out.
#
# - **DT / RF / Boosting:** random search.
# - **NB:** grid search over `var_smoothing`.
# - **Stacking:** the four tuned models above plus a logistic-regression meta-learner (its `C` is tuned).
# - **Voting:** soft vote over the same four tuned models (the weights are tuned).

# %%
def make_val_split(n_train, n_val):
    return PredefinedSplit(test_fold=np.r_[np.full(n_train, -1), np.zeros(n_val)])


def tune_and_fit(name, estimator, space, search="random"):
    t0 = time.perf_counter()
    X_tv = np.vstack([X_train, X_val])
    y_tv = np.r_[y_train, y_val]
    cv = make_val_split(len(X_train), len(X_val))
    if search == "grid":
        gs = GridSearchCV(estimator, space, cv=cv, scoring="f1_macro", n_jobs=-1, refit=False)
    else:
        gs = RandomizedSearchCV(estimator, space, n_iter=ML_SEARCH_ITER, cv=cv,
                                scoring="f1_macro", n_jobs=-1, refit=False,
                                random_state=SEED)
    gs.fit(X_tv, y_tv)
    model = clone(estimator).set_params(**gs.best_params_)
    model.fit(X_train, y_train)
    secs = time.perf_counter() - t0
    print(f"[{name:8s}] val F1 {gs.best_score_:.4f} | {secs:5.1f}s | {gs.best_params_}")
    return model, gs.best_params_, secs


def run_baseline_models():
    specs = {
        "DT": (DecisionTreeClassifier(random_state=SEED), {
            "max_depth": [2, 3, 4, 5, 8, 12, None],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8],
            "criterion": ["gini", "entropy"]}, "random"),
        "RF": (RandomForestClassifier(random_state=SEED, n_jobs=-1), {
            "n_estimators": [100, 200, 400, 600],
            "max_depth": [None, 4, 8, 12, 20],
            "max_features": ["sqrt", "log2", 0.5],
            "min_samples_leaf": [1, 2, 4]}, "random"),
        "NB": (GaussianNB(), {"var_smoothing": np.logspace(-11, -4, 8)}, "grid"),
        "Boosting": (GradientBoostingClassifier(random_state=SEED), {
            "n_estimators": [100, 200, 400],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "max_depth": [2, 3, 4],
            "subsample": [0.7, 0.85, 1.0]}, "random"),
    }
    fitted, params, times = {}, {}, {}
    for name, (est, space, search) in specs.items():
        fitted[name], params[name], times[name] = tune_and_fit(name, est, space, search)

    base4 = [(n.lower(), clone(m)) for n, m in fitted.items()]

    stack = StackingClassifier(estimators=base4,
                               final_estimator=LogisticRegression(max_iter=2000),
                               cv=5, n_jobs=-1)
    fitted["Stacking"], params["Stacking"], times["Stacking"] = tune_and_fit(
        "Stacking", stack, {"final_estimator__C": [0.01, 0.1, 1.0, 10.0]}, "grid")

    vote = VotingClassifier(estimators=[(n, clone(m)) for n, m in base4],
                            voting="soft", n_jobs=-1)
    fitted["Voting"], params["Voting"], times["Voting"] = tune_and_fit(
        "Voting", vote,
        {"weights": [None, [1, 1, 1, 1], [1, 2, 1, 2], [1, 2, 1, 3], [1, 3, 1, 2]]}, "grid")

    results = []
    for name, model in fitted.items():
        CTX["test_pred"][name] = model.predict(X_test)
        row = evaluate(name, y_test, CTX["test_pred"][name], model.predict_proba(X_test), n_classes)
        row["val_f1_macro"] = f1_score(y_val, model.predict(X_val), average="macro")
        row["tuning_s"] = times[name]
        results.append(row)
        joblib.dump(model, OUT_DIR / f"{name.lower()}.pkl")
    return results, params, fitted

# %% [markdown]
# ## Step 8. Deep-learning models (CNN, DNN, RNN, MLP)
# The deep models receive **the same feature columns**. Only the array shape changes:
# - MLP and DNN: `(samples, features)`.
# - CNN and RNN: `(samples, features, 1)`, so the features are read as a short sequence.
#
# Optuna searches learning rate, batch size, dropout, weight decay and the architecture, maximising validation macro F1 (the same metric the ML models use), with early stopping. The best configuration is retrained and scored once on the test set.

# %%
def reshape_for(kind, X):
    if kind in ("cnn", "rnn"):
        return X[..., np.newaxis].astype("float32")
    return X.astype("float32")


def build_dl_model(kind, p, input_shape, n_classes):
    inputs = keras.Input(shape=input_shape)
    x = inputs
    if kind == "mlp":
        for _ in range(p["n_layers"]):
            x = layers.Dense(p["units"], activation=p["activation"])(x)
            x = layers.Dropout(p["dropout"])(x)
    elif kind == "dnn":
        units = p["units"]
        for _ in range(p["n_layers"]):
            x = layers.Dense(units, activation=p["activation"])(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(p["dropout"])(x)
            units = max(16, units // 2)
    elif kind == "cnn":
        filters = p["filters"]
        for _ in range(p["n_conv"]):
            x = layers.Conv1D(filters, p["kernel"], padding="same", activation="relu")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(p["dropout"])(x)
            filters *= 2
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(p["units"], activation="relu")(x)
    elif kind == "rnn":
        cell = layers.LSTM if p["cell"] == "lstm" else layers.GRU
        for i in range(p["n_layers"]):
            last = i == p["n_layers"] - 1
            x = cell(p["units"], return_sequences=not last, dropout=p["dropout"])(x)
        x = layers.Dense(p["dense_units"], activation="relu")(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(p["lr"], weight_decay=p["weight_decay"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def sample_dl_params(trial, kind):
    p = {
        "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    }
    if kind == "mlp":
        p.update(n_layers=trial.suggest_int("n_layers", 1, 2),
                 units=trial.suggest_categorical("units", [32, 64, 128, 256]),
                 activation=trial.suggest_categorical("activation", ["relu", "tanh"]))
    elif kind == "dnn":
        p.update(n_layers=trial.suggest_int("n_layers", 3, 5),
                 units=trial.suggest_categorical("units", [64, 128, 256]),
                 activation=trial.suggest_categorical("activation", ["relu", "elu"]))
    elif kind == "cnn":
        p.update(n_conv=trial.suggest_int("n_conv", 1, 3),
                 filters=trial.suggest_categorical("filters", [16, 32, 64]),
                 kernel=trial.suggest_categorical("kernel", [3, 5]),
                 units=trial.suggest_categorical("units", [32, 64, 128]))
    elif kind == "rnn":
        p.update(cell=trial.suggest_categorical("cell", ["lstm", "gru"]),
                 n_layers=trial.suggest_int("n_layers", 1, 2),
                 units=trial.suggest_categorical("units", [32, 64, 128]),
                 dense_units=trial.suggest_categorical("dense_units", [32, 64]))
    return p


def fit_dl(kind, p, Xtr, ytr, Xva, yva):
    keras.backend.clear_session()
    model = build_dl_model(kind, p, Xtr.shape[1:], n_classes)
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=DL_MAX_EPOCHS,
              batch_size=p["batch_size"], verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=10, restore_best_weights=True)])
    return model


def run_dl_models():
    results, params = [], {}
    for kind in ["cnn", "dnn", "rnn", "mlp"]:
        t0 = time.perf_counter()
        Xtr, Xva, Xte = (reshape_for(kind, a) for a in (X_train, X_val, X_test))

        def objective(trial):
            p = sample_dl_params(trial, kind)
            model = fit_dl(kind, p, Xtr, y_train, Xva, y_val)
            pred = model.predict(Xva, verbose=0).argmax(axis=1)
            return f1_score(y_val, pred, average="macro")

        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=DL_TRIALS)

        model = fit_dl(kind, study.best_params, Xtr, y_train, Xva, y_val)
        proba = model.predict(Xte, verbose=0)
        CTX["test_pred"][kind.upper()] = proba.argmax(axis=1)
        row = evaluate(kind.upper(), y_test, CTX["test_pred"][kind.upper()], proba, n_classes)
        row["val_f1_macro"] = f1_score(
            y_val, model.predict(Xva, verbose=0).argmax(axis=1), average="macro")
        row["tuning_s"] = time.perf_counter() - t0
        results.append(row)
        params[kind.upper()] = study.best_params
        model.save(OUT_DIR / f"{kind}.keras")
        print(f"[{kind.upper():8s}] val F1 {study.best_value:.4f} | "
              f"{row['tuning_s']:5.1f}s | {study.best_params}")
    return results, params

# %% [markdown]
# ## Step 9. Run everything
# This is the long step. The time depends on the Colab machine; progress is printed as each model finishes.

# %%
print("=== Baseline ML ===")
ml_results, ml_params, fitted_ml = run_baseline_models()

# %%
print("=== Deep learning ===")
dl_results, dl_params = run_dl_models()

# %%
table = (pd.DataFrame(ml_results + dl_results)
         .sort_values("f1_macro", ascending=False).reset_index(drop=True))
table.to_csv(OUT_DIR / "results.csv", index=False)
all_params = {**ml_params, **dl_params}
with open(OUT_DIR / "best_params.json", "w") as f:
    json.dump(all_params, f, indent=2, default=str)

print("Test-set results (all 10 models, identical features):")
display(table.round(4))

# %% [markdown]
# ## Step 10. Build the comparative-analysis PDF
# Pages: (1) summary, (2) dataset overview, (3) bar chart of all models, (4) baseline ML vs deep learning, (5) full results table with all metrics, (6) my model vs the others (bar chart), (7) my model vs each other model (table with differences and a bootstrap test), (8) top features (Random Forest), (9) tuned hyperparameters. Set `MY_MODEL` in Step 3 first.

# %%
def _style_table(tbl, font=8):
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font)
    tbl.scale(1, 1.5)
    for (r, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#B3B3B3")
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_facecolor("#2C2C2C")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F3F3F3")


def _text_page(pdf, title, lines):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.06, 0.92, title, fontsize=20, weight="bold")
    y = 0.85
    for line in lines:
        fig.text(0.06, y, line, fontsize=11)
        y -= 0.04
    pdf.savefig(fig)
    plt.close(fig)


def _table_page(pdf, df, title, col_widths=None, font=8):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.93, title, fontsize=16, weight="bold")
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.80])
    ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="upper center",
                   cellLoc="center", colWidths=col_widths)
    _style_table(tbl, font)
    pdf.savefig(fig)
    plt.close(fig)


def _overview_page(pdf):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    counts = df_raw[TARGET].map(CLASS_NAMES).value_counts()
    axes[0].bar(counts.index, counts.values, color="#878787")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 3, str(v), ha="center")
    axes[0].set_title("Samples per class")
    axes[0].grid(axis="y", alpha=0.3)
    used = [c for c in df_raw.columns if c not in CTX["dropped"] + [TARGET]]
    miss = (df_raw[used].isna().mean() * 100).sort_values()
    axes[1].barh(miss.index, miss.values, color="#BA7517")
    axes[1].set_title("Missing values in the features used (%)")
    axes[1].set_xlim(0, 100)
    axes[1].grid(axis="x", alpha=0.3)
    fig.suptitle("Dataset overview", fontsize=16, weight="bold", x=0.05, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig)
    plt.close(fig)


def _bar_page(pdf, tbl):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    order = tbl.sort_values("f1_macro", ascending=False)
    x = np.arange(len(order))
    w = 0.26
    hatches = ["", "//", ".."]
    for i, m in enumerate(METRICS):
        ax.bar(x + (i - 1) * w, order[m].fillna(0), w,
               color=[GROUP_COLOR[g] for g in order["group"]],
               alpha=0.55 + 0.2 * i, hatch=hatches[i], edgecolor="white")
        for xi, v in zip(x + (i - 1) * w, order[m]):
            if pd.notna(v):
                ax.text(xi, v + 0.005, f"{v:.2f}", ha="center", fontsize=6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(order["model"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Test-set performance, all models (sorted by macro F1)")
    ax.grid(axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    handles += [plt.Rectangle((0, 0), 1, 1, facecolor="#999", hatch=h, edgecolor="white")
                for h in hatches]
    ax.legend(handles, list(GROUP_COLOR) + METRICS, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _group_page(pdf, tbl):
    fig, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
    for ax, (title, agg) in zip(axes, [("Average", "mean"), ("Best", "max")]):
        g = tbl.groupby("group")[METRICS].agg(agg)
        x = np.arange(len(METRICS))
        for i, (grp, row) in enumerate(g.iterrows()):
            ax.bar(x + (i - 0.5) * 0.38, row.values, 0.38, color=GROUP_COLOR[grp], label=grp)
            for xi, v in zip(x + (i - 0.5) * 0.38, row.values):
                ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(METRICS)
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{title} score by group")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _importance_page(pdf):
    rf = fitted_ml["RF"]
    imp = pd.Series(rf.feature_importances_, index=CTX["feature_names"]).sort_values()
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.barh(imp.index, imp.values, color=GROUP_COLOR["Baseline ML"])
    for i, v in enumerate(imp.values):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_title("Which features matter most (Random Forest importance)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def paired_bootstrap_f1(y, pred_a, pred_b, n=BOOTSTRAP_N, seed=SEED):
    """Mean and 95% interval of macro-F1(A) - macro-F1(B), resampling the SAME test rows for both."""
    rng = np.random.RandomState(seed)
    diffs = np.empty(n)
    for i in range(n):
        k = rng.randint(0, len(y), len(y))
        diffs[i] = (f1_score(y[k], pred_a[k], average="macro")
                    - f1_score(y[k], pred_b[k], average="macro"))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), lo, hi


def _mine_chart_page(pdf, t):
    me = t[t.model == MY_MODEL].iloc[0]
    others = t[t.model != MY_MODEL]
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    x = np.arange(len(METRICS))
    w = 0.26
    series = [
        (f"My model ({MY_MODEL})", [me[m] for m in METRICS], "#BA7517"),
        ("Best of the others (per metric)", [others[m].max() for m in METRICS], "#5E5E5E"),
        ("Mean of the others", [others[m].mean() for m in METRICS], "#B3B3B3"),
    ]
    for i, (label, vals, color) in enumerate(series):
        ax.bar(x + (i - 1) * w, vals, w, label=label, color=color)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(METRICS)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"My model ({MY_MODEL}) vs the other {len(others)} models (test set)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _mine_table_page(pdf, t):
    me = t[t.model == MY_MODEL].iloc[0]
    rows = []
    for _, o in t[t.model != MY_MODEL].sort_values("f1_macro", ascending=False).iterrows():
        d, lo, hi = paired_bootstrap_f1(y_test, CTX["test_pred"][MY_MODEL], CTX["test_pred"][o["model"]])
        verdict = ("mine higher" if lo > 0 else "mine lower" if hi < 0 else "no clear difference")
        rows.append([
            o["model"], o["group"],
            f"{o['accuracy']:.4f}", f"{o['f1_macro']:.4f}", f"{o['roc_auc']:.4f}",
            f"{me['accuracy'] - o['accuracy']:+.4f}", f"{me['f1_macro'] - o['f1_macro']:+.4f}",
            f"{me['roc_auc'] - o['roc_auc']:+.4f}",
            f"[{lo:+.3f}, {hi:+.3f}]", verdict,
        ])
    cols = ["other model", "group", "their acc", "their F1", "their AUC",
            "acc diff", "F1 diff", "AUC diff", "F1 diff 95% CI", "verdict"]
    _table_page(pdf, pd.DataFrame(rows, columns=cols),
                f"My model ({MY_MODEL}: acc {me['accuracy']:.4f}, F1 {me['f1_macro']:.4f}, "
                f"AUC {me['roc_auc']:.4f}) vs each other model", font=7)


def generate_report(results_table, best_params):
    t = results_table.copy()
    t["group"] = t["model"].map(GROUP_OF)
    t["rank"] = t["f1_macro"].rank(ascending=False, method="min").astype(int)

    sel = t.sort_values("val_f1_macro", ascending=False).iloc[0]     # chosen WITHOUT looking at test
    top_test = t.sort_values("f1_macro", ascending=False).iloc[0]    # descriptive only
    ml_mean = t[t.group == "Baseline ML"]["f1_macro"].mean()
    dl_mean = t[t.group == "Deep learning"]["f1_macro"].mean()
    stronger = "Deep learning" if dl_mean > ml_mean else "Baseline ML"
    tr, va, te = CTX["split_sizes"]

    with PdfPages(REPORT_PATH) as pdf:
        _text_page(pdf, "Comparative analysis: baseline ML vs deep learning", [
            f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
            "Dataset: Debernardi 2020 urinary biomarkers (control / benign / PDAC)",
            f"Samples: train {tr}, validation {va}, test {te}  |  Features: {len(CTX['feature_names'])}",
            f"Features used: {', '.join(CTX['feature_names'])}",
            f"Columns removed: {', '.join(CTX['dropped'])}",
            "Protocol: one split, preprocessing fit on train only, tuning on validation only,",
            "test set used once. All 10 models receive identical features.",
            "",
            f"Selected on validation F1: {sel['model']} (val F1 {sel['val_f1_macro']:.4f}) -> test macro F1 {sel['f1_macro']:.4f}, accuracy {sel['accuracy']:.4f}, ROC AUC {sel['roc_auc']:.4f}",
            f"Highest test macro F1 (descriptive, not used for selection): {top_test['model']} ({top_test['f1_macro']:.4f})",
            f"Mean test macro F1: baseline ML {ml_mean:.4f} vs deep learning {dl_mean:.4f} ({stronger} higher)",
            f"Majority-class baseline accuracy on test: {CTX['chance_acc']:.4f}",
            (f"My model: {MY_MODEL} (test F1 rank {int(t.loc[t.model == MY_MODEL, 'rank'].iloc[0])} of {len(t)})"
             if MY_MODEL else "My model: not set"),
            "",
            "Integrity checks passed: no split overlap, no leaking columns, scalers fit on train only,",
            f"strongest single-feature AUC {CTX['best_single_auc']:.3f}, shuffled-label test accuracy {CTX['shuffled_acc']:.3f}.",
            f"With {te} test samples one sample is {100 / te:.2f} percentage points, so small gaps are within noise.",
        ])
        _overview_page(pdf)
        _bar_page(pdf, t)
        _group_page(pdf, t)

        cols = ["rank", "model", "group", "accuracy", "precision_macro", "recall_macro",
                "f1_macro", "roc_auc", "val_f1_macro", "tuning_s"]
        full = t.sort_values("rank")[cols].copy()
        for c in cols[3:9]:
            full[c] = full[c].map(lambda v: "n/a" if pd.isna(v) else f"{v:.4f}")
        full["tuning_s"] = full["tuning_s"].map(lambda v: f"{v:.1f}")
        _table_page(pdf, full, "Full results table (test set unless marked val)", font=8)

        if MY_MODEL is not None:
            _mine_chart_page(pdf, t)
            _mine_table_page(pdf, t)
        else:
            _text_page(pdf, "My model vs the others", [
                "MY_MODEL is not set, so this comparison was skipped.",
                'Set MY_MODEL in Step 3 (for example MY_MODEL = "RNN") and re-run the report cell.',
            ])

        _importance_page(pdf)

        prm = pd.DataFrame([(m, json.dumps(p, default=str)[:115]) for m, p in best_params.items()],
                           columns=["model", "best hyperparameters (truncated)"])
        _table_page(pdf, prm, "Tuned hyperparameters", col_widths=[0.12, 0.88], font=7)
    print("Report saved:", REPORT_PATH.resolve())


generate_report(table, all_params)

# %% [markdown]
# ## Step 11. Preview and download
# The first cell shows the main results inline. The second downloads the PDF (and the CSV of results) to your computer.

# %%
t_show = table.copy()
t_show["group"] = t_show["model"].map(GROUP_OF)
fig, ax = plt.subplots(figsize=(9, 4.5))
order = t_show.sort_values("f1_macro", ascending=False)
ax.bar(order["model"], order["f1_macro"], color=[GROUP_COLOR[g] for g in order["group"]])
ax.set_ylabel("Macro F1 (test)")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.3)
plt.show()

# %%
try:
    from google.colab import files
    files.download(str(REPORT_PATH))
    files.download(str(OUT_DIR / "results.csv"))
except ImportError:
    print("Not running in Colab. The report is at:", REPORT_PATH.resolve())
