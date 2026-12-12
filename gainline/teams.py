"""Unsupervised team assignment from jersey colours.

1. The referee is found first from a kit colour that no team wears (pink/magenta in the
   Top 14, fluorescent yellow-green in many test matches).
2. The remaining on-pitch detections are clustered into two kits with K-Means.
3. Per-track majority voting (in the tracker) removes the frame-level noise.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DARK, LIGHT, REFEREE, OTHER = 0, 1, 2, -1
TEAM_KEYS = {DARK: "dark", LIGHT: "light", REFEREE: "referee"}

# columns of gainline.detect.jersey_features
_L, _A, _B, _DARK, _WHITE, _PINK, _RED = range(7)
_NEON = 15
REFEREE_FEATURE = {"pink": _PINK, "neon": _NEON}


class TeamClassifier:
    def __init__(self, pink_thresh: float = 0.22, referee: str = "pink"):
        self.pink_thresh = pink_thresh
        self.ref_col = REFEREE_FEATURE[referee]
        self.scaler = None
        self.km = None
        self.dark_cluster = 0

    def _x(self, feats: np.ndarray) -> np.ndarray:
        f = np.asarray(feats)
        return np.column_stack([f[:, _L], f[:, _DARK], f[:, _WHITE], f[:, _A], f[:, _B], f[:, _RED]])

    def fit(self, feats: np.ndarray) -> "TeamClassifier":
        feats = np.asarray(feats)
        players = feats[feats[:, self.ref_col] < self.pink_thresh]
        X = self._x(players)
        self.scaler = StandardScaler().fit(X)
        self.km = KMeans(2, n_init=10, random_state=0).fit(self.scaler.transform(X))
        centers = self.scaler.inverse_transform(self.km.cluster_centers_)
        self.dark_cluster = int(np.argmin(centers[:, 0]))  # lowest lightness = dark kit
        return self

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        """(N, 3) probabilities for [dark, light, referee]."""
        feats = np.asarray(feats)
        if len(feats) == 0:
            return np.zeros((0, 3))
        Z = self.scaler.transform(self._x(feats))
        d = np.linalg.norm(Z[:, None, :] - self.km.cluster_centers_[None], axis=2)
        logits = -0.5 * d ** 2
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        if self.dark_cluster == 1:
            p = p[:, ::-1]
        ref = np.clip((feats[:, self.ref_col] - self.pink_thresh * 0.6) / (self.pink_thresh * 0.8), 0, 1)
        out = np.column_stack([p * (1 - ref[:, None]), ref])
        return out
