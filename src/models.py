"""The three base learners from Chen et al. (2026), Section 2.2.

All models are trained on z-scored features and a z-scored pH target
(see src/data.py); predictions are mapped back to the dataset's pH scale
before evaluation.

- SVR: RBF kernel, C = 1, epsilon = 0.1, gamma = 1/d (d = 11 features).
- GPR: squared exponential kernel. For more than 2000 samples the paper uses
  the Subset of Regressors (SR) approximation with an active set of 500
  (MATLAB fitrgp). scikit-learn has no SR option, so SRGaussianProcess below
  implements it: kernel hyperparameters are estimated on a random 500-point
  active set, then the SR predictive mean uses all training samples through
  those 500 points.
- RF: 100 trees, minimum leaf size 5, ceil(sqrt(d)) = 4 features per split,
  out-of-bag scoring enabled.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.svm import SVR


class SRGaussianProcess(RegressorMixin, BaseEstimator):
    """Gaussian Process Regression with the Subset of Regressors approximation.

    1. Pick `active_set_size` training points at random (the active set).
    2. Fit a full GP (signal variance x isotropic squared exponential + noise)
       on the active set to estimate the kernel hyperparameters.
    3. SR predictive mean, using all n training points:
           mu(x*) = K(x*, Z) [K(Z, X) K(X, Z) + s2_noise K(Z, Z)]^-1 K(Z, X) y
       where Z is the active set and X all training inputs.
    """

    def __init__(self, active_set_size: int = 500, n_restarts_optimizer: int = 2,
                 random_state: int | None = None):
        self.active_set_size = active_set_size
        self.n_restarts_optimizer = n_restarts_optimizer
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(self.random_state)
        m = min(self.active_set_size, len(X))
        idx = rng.choice(len(X), m, replace=False)
        self.active_set_ = X[idx]

        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e3))
                  + WhiteKernel(0.1, (1e-6, 1e1)))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False,
                                      n_restarts_optimizer=self.n_restarts_optimizer,
                                      random_state=self.random_state)
        gp.fit(self.active_set_, y[idx])
        k = gp.kernel_
        self.kernel_ = k
        self.signal_kernel_ = k.k1          # ConstantKernel * RBF
        self.noise_variance_ = float(k.k2.noise_level)

        Kzx = self.signal_kernel_(self.active_set_, X)          # m x n
        Kzz = self.signal_kernel_(self.active_set_)              # m x m
        A = Kzx @ Kzx.T + self.noise_variance_ * Kzz
        A[np.diag_indices_from(A)] += 1e-8 * np.trace(A) / m     # jitter for stability
        self.weights_ = cho_solve(cho_factor(A, lower=True), Kzx @ y)
        return self

    def predict(self, X):
        return self.signal_kernel_(np.asarray(X, float), self.active_set_) @ self.weights_


class TabNetModel(RegressorMixin, BaseEstimator):
    """scikit-learn style wrapper around pytorch-tabnet's TabNetRegressor.

    TabNet needs a validation set for early stopping. The last `valid_fraction`
    of the training rows is held out for this. Rows are ordered by day, so this
    is the most recent block of training days; the test set is never used.
    """

    def __init__(self, n_d=8, n_a=8, n_steps=3, max_epochs=200, patience=20,
                 batch_size=1024, virtual_batch_size=128, valid_fraction=0.2, random_state=0):
        self.n_d, self.n_a, self.n_steps = n_d, n_a, n_steps
        self.max_epochs, self.patience = max_epochs, patience
        self.batch_size, self.virtual_batch_size = batch_size, virtual_batch_size
        self.valid_fraction, self.random_state = valid_fraction, random_state

    def fit(self, X, y):
        from pytorch_tabnet.tab_model import TabNetRegressor

        X, y = np.asarray(X, np.float32), np.asarray(y, np.float32).reshape(-1, 1)
        cut = int(len(X) * (1 - self.valid_fraction))
        self.model_ = TabNetRegressor(n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
                                      seed=self.random_state, verbose=0, device_name="cpu")
        self.model_.fit(X[:cut], y[:cut], eval_set=[(X[cut:], y[cut:])], eval_metric=["mae"],
                        max_epochs=self.max_epochs, patience=self.patience,
                        batch_size=self.batch_size, virtual_batch_size=self.virtual_batch_size)
        self.best_epoch_ = int(self.model_.best_epoch)
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, np.float32)).ravel()


def build_comparison_models(cfg: dict) -> dict[str, BaseEstimator]:
    """LightGBM, XGBoost and TabNet, compared against the ensemble in the paper's Table 1.

    The paper gives no hyperparameters for these, so library defaults are used.
    """
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    c, seed = cfg["comparison_models"], cfg["seed"]
    return {
        "LightGBM": LGBMRegressor(**c["lightgbm"], random_state=seed, n_jobs=-1, verbose=-1),
        "XGBoost": XGBRegressor(**c["xgboost"], random_state=seed, n_jobs=-1),
        "TabNet": TabNetModel(**c["tabnet"], random_state=seed),
    }


def build_models(cfg: dict, n_features: int) -> dict[str, BaseEstimator]:
    """Create SVR, GPR and RF with the paper's settings (configs/config.yaml)."""
    m, seed = cfg["models"], cfg["seed"]
    rf_max_features = m["rf"]["max_features"]
    if rf_max_features == "ceil_sqrt":
        rf_max_features = math.ceil(math.sqrt(n_features))
    return {
        "SVR": SVR(kernel=m["svr"]["kernel"], C=m["svr"]["C"], epsilon=m["svr"]["epsilon"],
                   gamma=m["svr"]["gamma"]),
        "GPR": SRGaussianProcess(active_set_size=m["gpr"]["active_set_size"],
                                 n_restarts_optimizer=m["gpr"]["n_restarts_optimizer"],
                                 random_state=seed),
        "RF": RandomForestRegressor(n_estimators=m["rf"]["n_estimators"],
                                    min_samples_leaf=m["rf"]["min_samples_leaf"],
                                    max_features=rf_max_features,
                                    oob_score=m["rf"]["oob_score"],
                                    n_jobs=-1, random_state=seed),
    }
