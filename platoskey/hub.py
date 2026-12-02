"""PlatonicHub: a shared space that every model's hidden states are rotated into."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .procrustes import SpokeKey, fit_platonic_hub, fit_spoke_to_hub


class PlatonicHub:
    """Shared space fit with Generalized Procrustes; one orthogonal key (spoke) per model."""

    def __init__(self, hub_dim: int = 256):
        self.hub_dim = hub_dim
        self.hub_anchors: Optional[np.ndarray] = None  # (K, hub_dim)
        self.spokes: Dict[str, SpokeKey] = {}

    @property
    def spoke_names(self) -> List[str]:
        return list(self.spokes.keys())

    def fit(
        self,
        spoke_states: Dict[str, np.ndarray],
        spoke_meta: Dict[str, Tuple[str, int]],
        n_iters: int = 8,
    ) -> "PlatonicHub":
        """Fit canonical hub and all initial spoke keys in closed form."""
        H, keys = fit_platonic_hub(
            spoke_states=spoke_states,
            spoke_meta=spoke_meta,
            hub_dim=self.hub_dim,
            n_iters=n_iters,
        )
        self.hub_anchors = H
        self.hub_dim = H.shape[1]
        self.spokes = keys
        return self

    def register_spoke(
        self,
        name: str,
        model_id: str,
        layer_idx: int,
        anchor_states: np.ndarray,
    ) -> SpokeKey:
        """O(1) onboarding of a new model onto an existing calibrated hub."""
        if self.hub_anchors is None:
            raise RuntimeError("Hub must be fit before registering additional spokes.")
        key = fit_spoke_to_hub(
            X=anchor_states,
            H=self.hub_anchors,
            model_name=name,
            model_id=model_id,
            layer_idx=layer_idx,
        )
        self.spokes[name] = key
        return key

    def save(self, path: str | Path) -> None:
        """Persist hub anchors and all spoke keys to a compact .npz + .json pair."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        if self.hub_anchors is not None:
            arrays["hub_anchors"] = self.hub_anchors
        meta = {"hub_dim": self.hub_dim, "spokes": {}}
        for name, key in self.spokes.items():
            arrays[f"{name}__mu"] = key.mu
            arrays[f"{name}__R"] = key.R
            meta["spokes"][name] = {
                "model_id": key.model_id,
                "layer_idx": key.layer_idx,
                "hidden_dim": key.hidden_dim,
                "hub_dim": key.hub_dim,
                "enc_scale": key.enc_scale,
                "dec_scale": key.dec_scale,
                "mean_norm": key.mean_norm,
            }
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "PlatonicHub":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        data = np.load(path.with_suffix(".npz"))
        hub = cls(hub_dim=meta["hub_dim"])
        if "hub_anchors" in data:
            hub.hub_anchors = data["hub_anchors"]
        for name, s in meta["spokes"].items():
            hub.spokes[name] = SpokeKey(
                model_name=name,
                model_id=s["model_id"],
                layer_idx=s["layer_idx"],
                hidden_dim=s["hidden_dim"],
                hub_dim=s["hub_dim"],
                mu=data[f"{name}__mu"],
                R=data[f"{name}__R"],
                enc_scale=s["enc_scale"],
                dec_scale=s["dec_scale"],
                mean_norm=s["mean_norm"],
            )
        return hub
