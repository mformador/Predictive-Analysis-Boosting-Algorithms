import os
import warnings
import requests
import numpy as np
import pandas as pd
import optuna

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping


warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = "../data"
DATA_FILE = "../data/insurance.csv"
OPTIMIZED_FILE = "../data/optimized.csv"


def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(DATA_FILE):
        url = "https://www.dropbox.com/scl/fi/r5033u0e89bpjrk3n9snx/insurance.csv?rlkey=8sv6cnesc6kkqmu6jrizvn9ux&dl=1"
        response = requests.get(url, allow_redirects=True)

        with open(DATA_FILE, "wb") as file:
            file.write(response.content)


class DataAnalysis:
    def __init__(self):
        self.df = pd.read_csv(DATA_FILE)

        self.X_train = None
        self.X_val = None
        self.X_test = None

        self.y_train = None
        self.y_val = None
        self.y_test = None

        self.transformer = None

        self.scores = pd.DataFrame(
            index=["mae_train", "mae_val", "mae_test"]
        )

        self.random_state = 10
        self.n_jobs = -1
        self.stopping_rounds = 5
        self.eval_set = None

    def preprocess(self):
        self.df = self.df.drop_duplicates()

        self.df["z_score"] = self.df["charges"].apply(
            lambda x: np.abs(
                (x - self.df["charges"].mean()) / self.df["charges"].std()
            )
        )

        self.df = self.df[self.df["z_score"] < 3]
        self.df = self.df.drop("z_score", axis=1)

    def split_data(self):
        X = self.df.drop("charges", axis=1)
        y = self.df["charges"]

        X_train, self.X_test, y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=self.random_state
        )

        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.2,
            random_state=self.random_state
        )

    def transform(self):
        num_features = self.X_train.select_dtypes(
            include=["int64", "float64"]
        ).columns.to_list()

        cat_features = self.X_train.select_dtypes(
            exclude=["int64", "float64"]
        ).columns.to_list()

        self.transformer = ColumnTransformer(
            transformers=[
                ("num_standard", StandardScaler(), num_features),
                ("cat_preprocess", OneHotEncoder(sparse_output=False), cat_features)
            ]
        )

        self.X_train = self.transformer.fit_transform(self.X_train)
        self.X_val = self.transformer.transform(self.X_val)
        self.X_test = self.transformer.transform(self.X_test)

        self.eval_set = [(self.X_val, self.y_val)]

    def get_score(self, model):
        mae_train = mean_absolute_error(
            self.y_train,
            model.predict(self.X_train)
        )

        mae_val = mean_absolute_error(
            self.y_val,
            model.predict(self.X_val)
        )

        mae_test = mean_absolute_error(
            self.y_test,
            model.predict(self.X_test)
        )

        return mae_train, mae_val, mae_test

    def optimize_xgb(self):
        def xgb_objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 25, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 20),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 1),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.01, 1),
                "objective": trial.suggest_categorical(
                    "objective",
                    ["reg:squarederror", "reg:gamma", "reg:absoluteerror", "reg:tweedie"]
                ),
                "alpha": trial.suggest_float("alpha", 0, 5),
                "lambda": trial.suggest_float("lambda", 0, 5),
                "subsample": trial.suggest_float("subsample", 0.01, 1),
                "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1, 2),
            }

            model = XGBRegressor(
                n_jobs=self.n_jobs,
                seed=self.random_state,
                verbosity=0,
                early_stopping_rounds=self.stopping_rounds,
                **params
            )

            try:
                model.fit(
                    self.X_train,
                    self.y_train,
                    eval_set=self.eval_set,
                    verbose=False
                )
                pred = model.predict(self.X_val)
                return mean_absolute_error(self.y_val, pred)
            except Exception:
                return float("inf")

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )

        study.optimize(
            xgb_objective,
            n_trials=500,
            n_jobs=-1
        )

        model = XGBRegressor(
            early_stopping_rounds=self.stopping_rounds,
            verbosity=0,
            n_jobs=self.n_jobs,
            seed=self.random_state,
            **study.best_params
        )

        model.fit(
            self.X_train,
            self.y_train,
            eval_set=self.eval_set,
            verbose=False
        )

        return model

    def optimize_catboost(self):
        def cat_objective(trial):
            params = {
                "iterations": trial.suggest_int("iterations", 100, 1000),
                "loss_function": trial.suggest_categorical(
                    "loss_function",
                    ["RMSE", "MAE", "MAPE", "Tweedie:variance_power=1.99"]
                ),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.01, 1),
                "max_depth": trial.suggest_int("max_depth", 2, 16),
                "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
                "min_child_samples": trial.suggest_int("min_child_samples", 1, 10),
                "subsample": trial.suggest_float("subsample", 0.01, 1),
            }

            model = CatBoostRegressor(
                silent=True,
                thread_count=self.n_jobs,
                random_seed=self.random_state,
                early_stopping_rounds=self.stopping_rounds,
                **params
            )

            try:
                model.fit(
                    self.X_train,
                    self.y_train,
                    eval_set=self.eval_set,
                    verbose=False
                )
                pred = model.predict(self.X_val)
                return mean_absolute_error(self.y_val, pred)
            except Exception:
                return float("inf")

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )

        study.optimize(
            cat_objective,
            n_trials=500,
            n_jobs=-1
        )

        model = CatBoostRegressor(
            silent=True,
            thread_count=self.n_jobs,
            random_seed=self.random_state,
            early_stopping_rounds=self.stopping_rounds,
            **study.best_params
        )

        model.fit(
            self.X_train,
            self.y_train,
            eval_set=self.eval_set,
            verbose=False
        )

        return model

    def optimize_lgbm(self):
        def lgbm_objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 25, 1000),
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 20),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.01, 1),
                "objective": trial.suggest_categorical("objective", ["regression", "gamma"]),
                "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
                "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
                "subsample": trial.suggest_float("subsample", 0.01, 1),
                "min_child_weight": trial.suggest_float("min_child_weight", 1e-5, 1.0, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 2, 30),
            }

            callbacks = [
                early_stopping(
                    stopping_rounds=self.stopping_rounds,
                    verbose=False
                )
            ]

            model = LGBMRegressor(
                verbosity=-1,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                **params
            )

            try:
                model.fit(
                    self.X_train,
                    self.y_train,
                    eval_set=self.eval_set,
                    callbacks=callbacks
                )
                pred = model.predict(self.X_val)
                return mean_absolute_error(self.y_val, pred)
            except Exception:
                return float("inf")

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state)
        )

        study.optimize(
            lgbm_objective,
            n_trials=500,
            n_jobs=-1
        )

        callbacks = [
            early_stopping(
                stopping_rounds=self.stopping_rounds,
                verbose=False
            )
        ]

        model = LGBMRegressor(
            verbosity=-1,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            **study.best_params
        )

        model.fit(
            self.X_train,
            self.y_train,
            eval_set=self.eval_set,
            callbacks=callbacks
        )

        return model

    def fit_optimized_models(self):
        xgb_reg = self.optimize_xgb()
        cat_reg = self.optimize_catboost()
        lgbm_reg = self.optimize_lgbm()

        self.scores["xgb_reg"] = self.get_score(xgb_reg)
        self.scores["cat_reg"] = self.get_score(cat_reg)
        self.scores["lgbm_reg"] = self.get_score(lgbm_reg)

    def run(self):
        self.preprocess()
        self.split_data()
        self.transform()
        self.fit_optimized_models()

        self.scores.to_csv(OPTIMIZED_FILE)

        print(self.scores)


if __name__ == "__main__":
    download_data()

    analyzer = DataAnalysis()
    analyzer.run()