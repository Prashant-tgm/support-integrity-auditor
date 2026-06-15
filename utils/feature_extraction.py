"""
utils/feature_extraction.py

Builds the structured (non-text) feature vector that is concatenated with
the DeBERTa text embedding in Stage 2. Per the spec, inputs must include
text fields plus at least one structured metadata feature (channel, domain
tier, or resolution time) -- this module provides all three.
"""

import numpy as np
import pandas as pd

CHANNELS = ["Email", "Chat", "Phone", "Social media", "Web Form"]


def encode_channel(channel_series):
    """One-hot encode Ticket Channel. Unseen/unknown channels map to all-zeros."""
    channel_series = channel_series.astype(str)
    one_hot = np.zeros((len(channel_series), len(CHANNELS)), dtype=np.float32)
    for i, val in enumerate(channel_series):
        for j, c in enumerate(CHANNELS):
            if val.strip().lower() == c.lower():
                one_hot[i, j] = 1.0
    return one_hot


def fit_domain_tiers(product_series, n_tiers=3):
    """
    Buckets each unique 'Product Purchased' value into a domain tier based on
    its overall frequency in the training set (a simple proxy for customer
    tier / domain importance -- e.g. high-frequency consumer products vs
    low-frequency enterprise/niche products). Returns a {product: tier}
    mapping (0..n_tiers-1) to be reused at inference time.
    """
    counts = product_series.value_counts()
    # Rank first (method="first" breaks ties deterministically) so qcut can
    # always form n_tiers bins even when many products share the same count.
    ranks = counts.rank(method="first")
    try:
        tiers = pd.qcut(ranks, q=n_tiers, labels=False, duplicates="drop")
    except ValueError:
        tiers = pd.Series(0, index=counts.index)
    tiers = tiers.fillna(n_tiers // 2).astype(int)
    return tiers.to_dict()


def encode_domain_tier(product_series, tier_map, n_tiers=3):
    default_tier = n_tiers // 2
    tiers = product_series.map(lambda p: tier_map.get(p, default_tier)).astype(float)
    return tiers.values.reshape(-1, 1)


def encode_resolution_time(time_series):
    """Log-scale resolution time (hours) to compress the long tail."""
    values = pd.to_numeric(time_series, errors="coerce").fillna(0.0)
    return np.log1p(values.values).reshape(-1, 1)


class StructuredFeatureEncoder:
    """
    Fits normalization stats + domain-tier map on training data, then applies
    a consistent transform to any dataframe (train, val, or inference CSV).
    Persisted alongside the model so predict.py / app.py reproduce features.
    """

    def __init__(self, n_domain_tiers=3):
        self.n_domain_tiers = n_domain_tiers
        self.domain_tier_map_ = None
        self.res_time_mean_ = None
        self.res_time_std_ = None
        self.domain_tier_mean_ = None
        self.domain_tier_std_ = None

    def fit(self, df):
        self.domain_tier_map_ = fit_domain_tiers(df["Product_Purchased"], self.n_domain_tiers)

        domain_tiers = encode_domain_tier(df["Product_Purchased"], self.domain_tier_map_, self.n_domain_tiers)
        res_time = encode_resolution_time(df["Resolution_Time_Hours"])

        self.domain_tier_mean_ = float(domain_tiers.mean())
        self.domain_tier_std_ = float(domain_tiers.std() + 1e-6)
        self.res_time_mean_ = float(res_time.mean())
        self.res_time_std_ = float(res_time.std() + 1e-6)
        return self

    def transform(self, df):
        channel_feats = encode_channel(df["Ticket_Channel"])

        domain_tiers = encode_domain_tier(df["Product_Purchased"], self.domain_tier_map_, self.n_domain_tiers)
        domain_tiers = (domain_tiers - self.domain_tier_mean_) / self.domain_tier_std_

        res_time = encode_resolution_time(df["Resolution_Time_Hours"])
        res_time = (res_time - self.res_time_mean_) / self.res_time_std_

        return np.hstack([channel_feats, domain_tiers, res_time]).astype(np.float32)

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

    @property
    def feature_dim(self):
        return len(CHANNELS) + 2  # channels + domain tier + resolution time

    def to_dict(self):
        return {
            "n_domain_tiers": self.n_domain_tiers,
            "domain_tier_map": self.domain_tier_map_,
            "res_time_mean": self.res_time_mean_,
            "res_time_std": self.res_time_std_,
            "domain_tier_mean": self.domain_tier_mean_,
            "domain_tier_std": self.domain_tier_std_,
        }

    @classmethod
    def from_dict(cls, d):
        enc = cls(n_domain_tiers=d["n_domain_tiers"])
        enc.domain_tier_map_ = d["domain_tier_map"]
        enc.res_time_mean_ = d["res_time_mean"]
        enc.res_time_std_ = d["res_time_std"]
        enc.domain_tier_mean_ = d["domain_tier_mean"]
        enc.domain_tier_std_ = d["domain_tier_std"]
        return enc
