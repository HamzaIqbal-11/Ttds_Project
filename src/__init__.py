"""CS-808 semester project: Superstore margin-risk pipeline.

Modules
-------
config      paths, seed, split boundaries, feature lists, contract bounds
make_raw    optional provenance step: public extract -> the six normalised tables
prepare     validated joins over the six tables -> outputs/features.parquet
train       chronological split, baseline vs model -> outputs/model_bundle.joblib
"""

__all__ = ["config", "make_raw", "prepare", "train"]
