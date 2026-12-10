"""Build trace representations and assign benchmark-cluster groups."""

from inspect import signature

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, normalize

from features import BEHAVIOR, CONTEXT, NUMERIC


def representation(train, test, use_context=True, use_behavior=True):
    numerical = list(NUMERIC + (BEHAVIOR if use_behavior else ()))
    imputer_options = {}
    if "keep_empty_features" in signature(SimpleImputer).parameters:
        imputer_options["keep_empty_features"] = True
    else:
        # Older versions would drop entirely missing training columns.
        empty = train[numerical].columns[train[numerical].isna().all()]
        fill = dict.fromkeys(empty, 0)
        train = train.fillna(fill)
        test = test.fillna(fill)

    encoder_options = (
        {"sparse_output": False}
        if "sparse_output" in signature(OneHotEncoder).parameters
        else {"sparse": False}
    )
    transform = ColumnTransformer([
        ("numerical", make_pipeline(
            SimpleImputer(strategy="median", **imputer_options),
            FunctionTransformer(np.log1p),
            RobustScaler(),
        ), numerical),
        ("context", OneHotEncoder(handle_unknown="ignore", **encoder_options),
         list(CONTEXT) if use_context else []),
    ])
    return transform.fit_transform(train), transform.transform(test)


def transition_representation(train, test, train_x, test_x):
    vectorizer = DictVectorizer()
    train_edges = vectorizer.fit_transform(train.transition_features)
    if not train_edges.shape[1]:
        return normalize(train_x), normalize(test_x)
    train_edges = normalize(train_edges)
    test_edges = normalize(vectorizer.transform(test.transition_features))
    return (
        hstack([csr_matrix(normalize(train_x)), train_edges], format="csr"),
        hstack([csr_matrix(normalize(test_x)), test_edges], format="csr"),
    )


def group_ids(benchmarks, clusters):
    groups = list(zip(benchmarks, clusters))
    codes = {group: index for index, group in enumerate(sorted(set(groups)))}
    return np.array([codes[group] for group in groups])


def fit_groups(train, test, benchmarks, count, seed):
    model = MiniBatchKMeans(n_clusters=min(count, train.shape[0]), n_init=3, random_state=seed)
    return group_ids(benchmarks, model.fit(train).predict(test))
