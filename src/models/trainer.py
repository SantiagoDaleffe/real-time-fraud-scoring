import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)
import matplotlib.pyplot as plt
import seaborn as sns


class FraudModelTrainer:
    def __init__(self, pipeline, params, config):
        self.pipe = pipeline
        self.params = params
        self.config = config
        self.models = []
        self.scores = {"auc": [], "pr_auc": [], "biz_precision": [], "biz_recall": []}
        self.final_model = None
        self.last_fold_data = {}

    def run_cv(self, df, target_col="is_fraud", n_splits=3):
        # asegurar orden temporal
        if "application_date" in df.columns:
            df = df.sort_values("application_date").reset_index(drop=True)

        X = df.drop(columns=[target_col], errors="ignore")
        y = df[target_col]

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold = 1

        print(f"Iniciando CV con {n_splits} folds")

        for train_idx, val_idx in tscv.split(X):
            print(f"Procesando fold {fold}/{n_splits}")

            X_tr_raw = X.iloc[train_idx].copy()
            X_val_raw = X.iloc[val_idx].copy()
            y_tr = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            self._reset_pipeline()

            # fit train y transform val
            X_tr, X_val = self._apply_fe_strategy(X_tr_raw, X_val_raw, y_tr)
            X_tr, X_val = self._finalize_data(X_tr, X_val)

            model = lgb.LGBMClassifier(**self.params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )

            preds = model.predict_proba(X_val)[:, 1]
            self._evaluate_fold(y_val, preds, fold)

            self.models.append(model)
            if fold == n_splits:
                self.last_fold_data = {
                    "y_val": y_val,
                    "preds": preds,
                    "model": model,
                    "X_val": X_val,
                }

            fold += 1

        self._print_summary()
        return self.scores

    def fit_final_model(self, df, target_col="is_fraud"):
        # reseteo pipeline para aprender con toda la data
        self._reset_pipeline()

        X = df.drop(columns=[target_col], errors="ignore")
        y = df[target_col]

        X_processed = self._apply_fe_full_fit(X, y)
        X_final, _ = self._finalize_data(X_processed, X_processed)

        # aumento n_estimators por tener mas data
        final_params = self.params.copy()
        final_params["n_estimators"] = int(final_params["n_estimators"] * 1.2)

        model = lgb.LGBMClassifier(**final_params)
        model.fit(X_final, y)

        self.final_model = model
        return model

    def predict_new_data(self, df_new):
        if self.final_model is None:
            raise ValueError("Ejecutar fit_final_model primero")

        # transform con estado guardado
        X_new_fe = self._apply_fe_transform(df_new)
        X_final, _ = self._finalize_data(X_new_fe, X_new_fe)

        return self.final_model.predict_proba(X_final)[:, 1]

    def run_adversarial_validation(self, df_train_full, df_eval_proc):
        print("Empezando ADV")
        train = df_train_full.copy()
        test = df_eval_proc.copy()
        train["is_test"] = 0
        test["is_test"] = 1

        data_adv = (
            pd.concat([train, test], axis=0)
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
        )

        ignore = [
            "is_fraud",
            "is_test",
            "loan_request_id",
            "client_id",
            "application_date",
            "client_name",
            "email",
            "phone_number",
            "disbursement_date",
            "due_date",
            "fulfillment_date",
            "status",
        ]
        if self.config.get("manual_drop"):
            ignore += self.config["manual_drop"]

        X = data_adv.drop(columns=list(set(ignore)), errors="ignore")
        y = data_adv["is_test"]

        cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
        for col in cat_cols:
            X[col] = X[col].astype("category")

        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        aucs = []

        adv_params = {
            "objective": "binary",
            "metric": "auc",
            "n_estimators": 100,
            "max_depth": 4,
            "verbose": -1,
        }

        for tr_idx, val_idx in kf.split(X, y):
            model = lgb.LGBMClassifier(**adv_params)
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            preds = model.predict_proba(X.iloc[val_idx])[:, 1]
            aucs.append(roc_auc_score(y.iloc[val_idx], preds))

        mean_auc = np.mean(aucs)
        print(f"ADV auc: {mean_auc:.4f}")

    def run_robustness_test(self, df_full, risky_cols):
        print("Robustness test")

        df_clean = df_full.copy()
        drop_cols = [c for c in self.config["manual_drop"] if c in df_clean.columns]
        y = df_clean["is_fraud"]
        X = df_clean.drop(columns=["is_fraud"] + drop_cols, errors="ignore")

        for col in X.select_dtypes(include=["object"]).columns:
            X[col] = X[col].astype("category")

        split_idx = int(len(X) * 0.8)
        X_tr, y_tr = X.iloc[:split_idx], y.iloc[:split_idx]
        X_te, y_te = X.iloc[split_idx:], y.iloc[split_idx:]

        # modelo a (full)
        m_a = lgb.LGBMClassifier(**self.params)
        m_a.fit(X_tr, y_tr)
        auc_a = average_precision_score(y_te, m_a.predict_proba(X_te)[:, 1])

        # modelo b (sin risky cols)
        exist_risky = [c for c in risky_cols if c in X_tr.columns]
        m_b = lgb.LGBMClassifier(**self.params)
        m_b.fit(X_tr.drop(columns=exist_risky), y_tr)
        auc_b = average_precision_score(
            y_te, m_b.predict_proba(X_te.drop(columns=exist_risky))[:, 1]
        )

        diff = auc_a - auc_b
        print(f"pr-auc full: {auc_a:.4f} | pr-auc robust: {auc_b:.4f}")
        print(f"impacto: {diff:.4f}")

    def _reset_pipeline(self):
        self.pipe.freq_maps = {}
        self.pipe.agg_maps = {}
        self.pipe.target_maps = {}
        self.pipe.iso_forest = None

    def _apply_fe_strategy(self, X_tr, X_val, y_tr):
        if self.config.get("comb_pairs"):
            X_tr = self.pipe.combine_features(X_tr, self.config["comb_pairs"])
            X_val = self.pipe.combine_features(X_val, self.config["comb_pairs"])

        if self.config.get("freq_cols"):
            X_tr = self.pipe.fit_transform_frequency(X_tr, self.config["freq_cols"])
            X_val = self.pipe.transform_frequency(X_val, self.config["freq_cols"])

        if self.config.get("target_enc_cols"):
            X_tr_temp = X_tr.copy()
            X_tr_temp["target_temp"] = y_tr
            X_tr = self.pipe.fit_transform_target_encoding(
                X_tr_temp, self.config["target_enc_cols"], "target_temp", smooth=50
            )
            X_tr = X_tr.drop(columns=["target_temp"], errors="ignore")
            X_val = self.pipe.transform_target_encoding(
                X_val, self.config["target_enc_cols"]
            )

        if self.config.get("agg_groups"):
            X_tr = self.pipe.fit_transform_aggregations(
                X_tr, self.config["agg_groups"], self.config["agg_targets"]
            )
            X_val = self.pipe.transform_aggregations(X_val)

        if self.config.get("iso_cols"):
            cols = [c for c in self.config["iso_cols"] if c in X_tr.columns]
            X_tr = self.pipe.fit_transform_anomaly_score(X_tr, cols)
            X_val = self.pipe.transform_anomaly_score(X_val, cols)

        return X_tr, X_val

    def _apply_fe_full_fit(self, X, y):
        if self.config.get("comb_pairs"):
            X = self.pipe.combine_features(X, self.config["comb_pairs"])
        if self.config.get("freq_cols"):
            X = self.pipe.fit_transform_frequency(X, self.config["freq_cols"])

        if self.config.get("target_enc_cols"):
            X_temp = X.copy()
            X_temp["target_temp"] = y
            X = self.pipe.fit_transform_target_encoding(
                X_temp, self.config["target_enc_cols"], "target_temp", smooth=50
            )
            X = X.drop(columns=["target_temp"], errors="ignore")

        if self.config.get("agg_groups"):
            X = self.pipe.fit_transform_aggregations(
                X, self.config["agg_groups"], self.config["agg_targets"]
            )

        if self.config.get("iso_cols"):
            cols = [c for c in self.config["iso_cols"] if c in X.columns]
            X = self.pipe.fit_transform_anomaly_score(X, cols)
        return X

    def _apply_fe_transform(self, X):
        if self.config.get("comb_pairs"):
            X = self.pipe.combine_features(X, self.config["comb_pairs"])
        if self.config.get("freq_cols"):
            X = self.pipe.transform_frequency(X, self.config["freq_cols"])
        if self.config.get("target_enc_cols"):
            X = self.pipe.transform_target_encoding(X, self.config["target_enc_cols"])
        if self.config.get("agg_groups"):
            X = self.pipe.transform_aggregations(X)
        if self.config.get("iso_cols"):
            cols = [c for c in self.config["iso_cols"] if c in X.columns]
            X = self.pipe.transform_anomaly_score(X, cols)
        return X

    def _finalize_data(self, X_tr, X_val):
        if self.config.get("manual_drop"):
            drop = [c for c in self.config["manual_drop"] if c in X_tr.columns]
            X_tr = X_tr.drop(columns=drop)
            X_val = X_val.drop(columns=drop)

        cat_cols = X_tr.select_dtypes(include=["object"]).columns.tolist()
        for col in cat_cols:
            X_tr[col] = X_tr[col].astype("category")
            X_val[col] = X_val[col].astype("category")

        return X_tr, X_val

    def _evaluate_fold(self, y_true, preds, fold):
        auc = roc_auc_score(y_true, preds)
        pr = average_precision_score(y_true, preds)
        cut = int(len(y_true) * 0.02)
        df_res = pd.DataFrame({"y": y_true, "p": preds}).sort_values(
            "p", ascending=False
        )
        prec_2 = df_res.iloc[:cut]["y"].mean()
        rec_2 = df_res.iloc[:cut]["y"].sum() / (df_res["y"].sum() + 1e-6)

        print(
            f"fold {fold}: auc={auc:.4f} | prec@2%={prec_2:.2%} | recall@2%={rec_2:.2%}"
        )
        self.scores["auc"].append(auc)
        self.scores["pr_auc"].append(pr)
        self.scores["biz_precision"].append(prec_2)
        self.scores["biz_recall"].append(rec_2)

    def _print_summary(self):
        print("\n")
        print(f"auc roc promedio:      {np.mean(self.scores['auc']):.4f}")
        print(f"auc pr promedio:       {np.mean(self.scores['pr_auc']):.4f}")
        print(f"precision @ 2%:        {np.mean(self.scores['biz_precision']):.2%}")
        print(f"recall @ 2%:           {np.mean(self.scores['biz_recall']):.2%}")

    def plot_diagnostics(self):
        if not self.last_fold_data:
            return
        model = self.models[-1]
        y_val, preds = self.last_fold_data["y_val"], self.last_fold_data["preds"]

        # feature importance
        lgb.plot_importance(
            model, max_num_features=15, importance_type="gain", figsize=(10, 5)
        )
        plt.title("feature importance (gain)")
        plt.tight_layout()
        plt.show()

        # confusion matrix
        thresholds = np.linspace(0, 1, 100)
        best_t = 0.28

        best_f1 = 0
        for t in thresholds:
            y_pred = (preds >= t).astype(int)
            tp = ((y_pred == 1) & (y_val == 1)).sum()
            fp = ((y_pred == 1) & (y_val == 0)).sum()
            fn = ((y_pred == 0) & (y_val == 1)).sum()
            p = tp / (tp + fp + 1e-6)
            r = tp / (tp + fn + 1e-6)
            f1 = 2 * p * r / (p + r + 1e-6)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t

        final_preds = (preds >= best_t).astype(int)

        cm = confusion_matrix(y_val, final_preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"confusion matrix (thresh {best_t:.2f})")
        plt.ylabel("realidad")
        plt.xlabel("prediccion")
        plt.show()
