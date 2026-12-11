"""Build trace representations and assign benchmark-cluster groups."""

from inspect import signature

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, normalize

from src.features import BEHAVIOR, CONTEXT, NUMERIC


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
        # Learn medians, scaling, and context categories from the historical split only.
    return transform.fit_transform(train), transform.transform(test)


def transition_representation(train, test, train_x, test_x):
    vectorizer = DictVectorizer()
    train_edges = vectorizer.fit_transform(train.transition_features)
    if not train_edges.shape[1]:
        return normalize(train_x), normalize(test_x)
        # Normalize each block separately so raw transition counts do not dominate the original features.
    train_edges = normalize(train_edges)
    test_edges = normalize(vectorizer.transform(test.transition_features))
    return (
        hstack([csr_matrix(normalize(train_x)), train_edges], format="csr"),
        hstack([csr_matrix(normalize(test_x)), test_edges], format="csr"),
    )


def group_ids(benchmarks, clusters):
        # One cluster can represent different groups in different benchmarks.
    groups = list(zip(benchmarks, clusters))
    codes = {group: index for index, group in enumerate(sorted(set(groups)))}
    return np.array([codes[group] for group in groups])


def fit_clusters(train, test, count, seed):
    model = MiniBatchKMeans(n_clusters=min(count, train.shape[0]), n_init=3, random_state=seed)
    model.fit(train)
    return model, model.predict(test)


def fit_groups(train, test, benchmarks, count, seed):
    _, clusters = fit_clusters(train, test, count, seed)
    return group_ids(benchmarks, clusters)


def project_clusters(train, test, model, clusters):
    """Project a fitted dense clustering into two display dimensions."""
        # Keep a plottable two-axis result even when the training data cannot support two components.
    if train.shape[0] == 1:
        return np.zeros((len(clusters), 2)), np.zeros((1, 2)), clusters, np.zeros(2)

    dimensions = min(2, train.shape[1])
    pca = PCA(n_components=dimensions).fit(train)
    padding = 2 - dimensions
    points = np.pad(pca.transform(test), ((0, 0), (0, padding)))
    centers = np.pad(pca.transform(model.cluster_centers_), ((0, 0), (0, padding)))
    explained = np.pad(np.nan_to_num(pca.explained_variance_ratio_), (0, padding))
    return points, centers, clusters, explained
