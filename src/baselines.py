"""Deterministic forecasting references for SAGRA."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.utils.validation import check_array, check_is_fitted


class PersistenceRegressor(BaseEstimator, RegressorMixin):
    """Repeat the latest target value at every forecast horizon.

    Inputs follow the pipeline's flattened, chronological variable-lag ordering.
    Scaling and inverse scaling are handled by the existing experiment pipeline.
    """

    def __init__(self, target_index, pred_len):
        self.target_index = target_index
        self.pred_len = pred_len

    def fit(self, X, y=None):
        X = check_array(X)
        if self.pred_len < 1 or not 0 <= self.target_index < X.shape[1]:
            raise ValueError('Invalid persistence target index or forecast horizon')
        self.n_features_in_ = X.shape[1]
        # Fixed usage indicator, not a learned feature-importance estimate.
        self.feature_importances_ = np.zeros(self.n_features_in_)
        self.feature_importances_[self.target_index] = 1
        return self

    def predict(self, X):
        check_is_fitted(self, 'n_features_in_')
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Input dimension differs from fit')
        return np.repeat(X[:, self.target_index, None], self.pred_len, axis=1)


class DirectRidgeAutoregressor(BaseEstimator, RegressorMixin):
    """Direct H-step Ridge model for an already selected univariate lag matrix."""

    def __init__(self, log10_alpha=-2.0):
        self.log10_alpha = log10_alpha

    def fit(self, X, y):
        X, y = check_array(X), check_array(y)
        self.alpha_ = float(10.0 ** self.log10_alpha)
        self.regressor_ = Ridge(alpha=self.alpha_).fit(X, y)
        self.n_features_in_ = self.regressor_.n_features_in_
        self.coef_ = self.regressor_.coef_
        return self

    def predict(self, X):
        check_is_fitted(self, 'regressor_')
        return self.regressor_.predict(check_array(X))
