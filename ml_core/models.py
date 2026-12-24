"""The 20 algorithms, in classifier and regressor versions."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Callable

from sklearn import ensemble, linear_model, neighbors, neural_network, svm, tree
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import RANDOM_STATE

RS = RANDOM_STATE


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


@dataclass
class ModelSpec:
    key: str
    clf_name: str
    reg_name: str
    build_clf: Callable[[int], object]
    build_reg: Callable[[], object]
    needs_scaling: bool = False
    scale_target: bool = False         # regression: standardise y too
    max_rows: int | None = None        # train on a sample above this many rows
    requires: str | None = None        # optional package
    description: str = ""
    extra: dict = field(default_factory=dict)

    def name(self, task: str) -> str:
        return self.clf_name if task == "classification" else self.reg_name

    def available(self) -> tuple[bool, str]:
        if self.requires and not _has(self.requires):
            return False, f"Package '{self.requires}' is not installed (pip install {self.requires})."
        return True, ""

    def build(self, task: str, n_classes: int = 2):
        """Return an unfitted estimator (scaler included when needed)."""
        if task == "classification":
            est = self.build_clf(n_classes)
        else:
            est = self.build_reg()
            if self.scale_target:
                est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
        if self.needs_scaling:
            return Pipeline([("scale", StandardScaler()), ("model", est)])
        return est


# ---- optional libraries ---------------------------------------------------- #
def _xgb_clf(n_classes):
    from xgboost import XGBClassifier

    return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, tree_method="hist",
                         random_state=RS, n_jobs=-1, verbosity=0)


def _xgb_reg():
    from xgboost import XGBRegressor

    return XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, tree_method="hist",
                        random_state=RS, n_jobs=-1, verbosity=0)


def _lgbm_clf(n_classes):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=RS, n_jobs=-1, verbose=-1)


def _lgbm_reg():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=RS, n_jobs=-1, verbose=-1)


def _cat_clf(n_classes):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(iterations=300, random_seed=RS, verbose=0, allow_writing_files=False,
                              thread_count=-1, loss_function="MultiClass" if n_classes > 2 else "Logloss")


def _cat_reg():
    from catboost import CatBoostRegressor

    return CatBoostRegressor(iterations=300, random_seed=RS, verbose=0, allow_writing_files=False, thread_count=-1)


# ---- ensembles of ensembles ------------------------------------------------ #
def _stack_clf(n_classes):
    return ensemble.StackingClassifier(
        estimators=[
            ("rf", ensemble.RandomForestClassifier(n_estimators=100, random_state=RS, n_jobs=-1)),
            ("lr", linear_model.LogisticRegression(max_iter=2000)),
            ("hgb", ensemble.HistGradientBoostingClassifier(random_state=RS)),
        ],
        final_estimator=linear_model.LogisticRegression(max_iter=2000),
        cv=3,
    )


def _stack_reg():
    return ensemble.StackingRegressor(
        estimators=[
            ("rf", ensemble.RandomForestRegressor(n_estimators=100, random_state=RS, n_jobs=-1)),
            ("ridge", linear_model.Ridge()),
            ("hgb", ensemble.HistGradientBoostingRegressor(random_state=RS)),
        ],
        final_estimator=linear_model.RidgeCV(),
        cv=3,
    )


def _vote_clf(n_classes):
    return ensemble.VotingClassifier(
        estimators=[
            ("lr", linear_model.LogisticRegression(max_iter=2000)),
            ("rf", ensemble.RandomForestClassifier(n_estimators=100, random_state=RS, n_jobs=-1)),
            ("hgb", ensemble.HistGradientBoostingClassifier(random_state=RS)),
        ],
        voting="soft",
    )


def _vote_reg():
    return ensemble.VotingRegressor(
        estimators=[
            ("ridge", linear_model.Ridge()),
            ("rf", ensemble.RandomForestRegressor(n_estimators=100, random_state=RS, n_jobs=-1)),
            ("hgb", ensemble.HistGradientBoostingRegressor(random_state=RS)),
        ]
    )


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec("linear", "Logistic Regression", "Linear Regression",
              lambda k: linear_model.LogisticRegression(max_iter=2000),
              lambda: linear_model.LinearRegression(),
              needs_scaling=True,
              description="draws the simplest possible straight-line boundary through the data. It is fast and easy to explain, but misses curved patterns."),
    ModelSpec("knn", "K-Nearest Neighbors", "K-Nearest Neighbors",
              lambda k: neighbors.KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
              lambda: neighbors.KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
              needs_scaling=True,
              description="looks at the 5 most similar rows it has seen and copies their answer."),
    ModelSpec("tree", "Decision Tree", "Decision Tree",
              lambda k: tree.DecisionTreeClassifier(random_state=RS),
              lambda: tree.DecisionTreeRegressor(random_state=RS),
              description="asks a series of yes/no questions about the columns, like a flowchart."),
    ModelSpec("svm_rbf", "SVM (RBF)", "SVM (RBF)",
              lambda k: svm.SVC(kernel="rbf", probability=True, random_state=RS),
              lambda: svm.SVR(kernel="rbf"),
              needs_scaling=True, scale_target=True,
              description="finds a flexible, curved boundary that keeps the groups as far apart as possible."),
    ModelSpec("rf", "Random Forest", "Random Forest",
              lambda k: ensemble.RandomForestClassifier(n_estimators=200, random_state=RS, n_jobs=-1),
              lambda: ensemble.RandomForestRegressor(n_estimators=200, random_state=RS, n_jobs=-1),
              description="builds 200 decision trees on random parts of the data and lets them vote. It handles mixed data and curved patterns well."),
    ModelSpec("xgb", "XGBoost", "XGBoost", _xgb_clf, _xgb_reg, requires="xgboost",
              description="builds trees one after another, each fixing the mistakes of the ones before. It is one of the strongest methods for tables of data."),
    ModelSpec("ada", "AdaBoost", "AdaBoost",
              lambda k: ensemble.AdaBoostClassifier(random_state=RS),
              lambda: ensemble.AdaBoostRegressor(random_state=RS),
              description="combines many very small trees, giving more attention to the rows that earlier trees got wrong."),
    ModelSpec("stack", "Stacking", "Stacking", _stack_clf, _stack_reg,
              needs_scaling=True,
              description="trains three different models (Random Forest, a linear model and Hist Gradient Boosting) and then a fourth model that learns how to best combine their answers."),
    ModelSpec("mlp", "MLP Neural Network", "MLP Neural Network",
              lambda k: neural_network.MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, early_stopping=True, random_state=RS),
              lambda: neural_network.MLPRegressor(hidden_layer_sizes=(100,), max_iter=300, early_stopping=True, random_state=RS),
              needs_scaling=True, scale_target=True,
              description="is a small neural network with one hidden layer of 100 units that learns patterns by adjusting weights."),
    ModelSpec("et", "Extra Trees", "Extra Trees",
              lambda k: ensemble.ExtraTreesClassifier(n_estimators=200, random_state=RS, n_jobs=-1),
              lambda: ensemble.ExtraTreesRegressor(n_estimators=200, random_state=RS, n_jobs=-1),
              description="is like Random Forest but picks its split points more randomly, which makes it fast and less likely to over-fit."),
    ModelSpec("gb", "Gradient Boosting", "Gradient Boosting",
              lambda k: ensemble.GradientBoostingClassifier(random_state=RS),
              lambda: ensemble.GradientBoostingRegressor(random_state=RS),
              description="builds small trees one after another, each correcting the errors of the previous ones."),
    ModelSpec("hgb", "Hist Gradient Boosting", "Hist Gradient Boosting",
              lambda k: ensemble.HistGradientBoostingClassifier(random_state=RS),
              lambda: ensemble.HistGradientBoostingRegressor(random_state=RS),
              description="is a fast version of gradient boosting that groups values into bins. It works well on large tables."),
    ModelSpec("lgbm", "LightGBM", "LightGBM", _lgbm_clf, _lgbm_reg, requires="lightgbm",
              description="is a very fast gradient boosting library that grows trees leaf by leaf. It is strong on large tables."),
    ModelSpec("cat", "CatBoost", "CatBoost", _cat_clf, _cat_reg, requires="catboost",
              description="is a gradient boosting library known for strong results with little tuning."),
    ModelSpec("bag", "Bagging", "Bagging",
              lambda k: ensemble.BaggingClassifier(n_estimators=50, random_state=RS, n_jobs=-1),
              lambda: ensemble.BaggingRegressor(n_estimators=50, random_state=RS, n_jobs=-1),
              description="trains 50 decision trees on random copies of the data and averages their answers."),
    ModelSpec("vote", "Voting", "Voting", _vote_clf, _vote_reg,
              needs_scaling=True,
              description="lets three different models (a linear model, Random Forest and Hist Gradient Boosting) vote and averages their answers."),
    ModelSpec("ridge", "Ridge", "Ridge",
              lambda k: linear_model.RidgeClassifier(),
              lambda: linear_model.Ridge(),
              needs_scaling=True,
              description="is a straight-line model with a penalty that keeps it from relying too much on any one column."),
    ModelSpec("sgd", "SGD", "SGD",
              lambda k: linear_model.SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, random_state=RS),
              lambda: linear_model.SGDRegressor(max_iter=1000, tol=1e-3, random_state=RS),
              needs_scaling=True, scale_target=True,
              description="is a straight-line model trained in small steps. It scales to very large data."),
    ModelSpec("linsvm", "Linear SVM", "Linear SVM",
              lambda k: svm.LinearSVC(random_state=RS, max_iter=5000),
              lambda: svm.LinearSVR(random_state=RS, max_iter=5000),
              needs_scaling=True, scale_target=True,
              description="finds the straight boundary that keeps the groups as far apart as possible."),
    ModelSpec("extratree", "Single Extra Tree", "Single Extra Tree",
              lambda k: tree.ExtraTreeClassifier(random_state=RS),
              lambda: tree.ExtraTreeRegressor(random_state=RS),
              description="is one very random decision tree. It is extremely fast, but usually less accurate than a forest."),
]

SPECS_BY_KEY = {s.key: s for s in MODEL_SPECS}


def unwrap(est):
    """Get the core model out of scaler pipelines and target transformers."""
    if isinstance(est, Pipeline):
        est = est.steps[-1][1]
    if isinstance(est, TransformedTargetRegressor):
        est = getattr(est, "regressor_", est.regressor)
    return est
