"""Versioned model registry and active chain profile.

A *profile* is a compatible (stage-1 encoder version, stage-2 scorer version)
pair.  Switching the active profile is the "version replacement" operation:
the stage-1 cache is keyed by the encoder's ``model_id@version``, so old
intermediates remain available under their own namespace but are never served
to the new version.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .models import EncoderArtifact, LinearRiskScorer, ScorerArtifact, TinyEncoder


DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    encoder: TinyEncoder
    scorer: LinearRiskScorer

    @property
    def key(self) -> str:
        return f"{self.encoder.key}|{self.scorer.key}"

    def describe(self) -> Dict[str, str]:
        return {"name": self.name, "label": self.label,
                "stage1": self.encoder.key, "stage2": self.scorer.key}


class ModelRegistry:
    def __init__(self, artifact_dir: Optional[str | Path] = None):
        self.dir = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
        self._lock = threading.RLock()
        self._profiles: Dict[str, Profile] = {}
        self._active_name = ""
        manifest_path = self.dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for name, spec in manifest["profiles"].items():
                enc = TinyEncoder(EncoderArtifact.load(self.dir / spec["encoder"]))
                sc = LinearRiskScorer(ScorerArtifact.load(self.dir / spec["scorer"]))
                self._profiles[name] = Profile(
                    name=name, label=spec.get("label", name), encoder=enc, scorer=sc)
            self._active_name = manifest.get("active", next(iter(self._profiles)))
        else:  # pragma: no cover - fallback for ad-hoc layouts
            self._load_default_layout()
        if self._active_name not in self._profiles:
            self._active_name = next(iter(self._profiles))

    def _load_default_layout(self) -> None:
        for name, ev, sv in [
            ("stable", "encoder_v1.json", "scorer_v1.json"),
            ("upgraded", "encoder_v2.json", "scorer_v2.json"),
        ]:
            ep, sp = self.dir / ev, self.dir / sv
            if ep.exists() and sp.exists():
                self._profiles[name] = Profile(
                    name=name, label=name,
                    encoder=TinyEncoder(EncoderArtifact.load(ep)),
                    scorer=LinearRiskScorer(ScorerArtifact.load(sp)))
        if not self._active_name:
            self._active_name = "stable"

    @property
    def active_name(self) -> str:
        with self._lock:
            return self._active_name

    @property
    def active(self) -> Profile:
        with self._lock:
            return self._profiles[self._active_name]

    def get(self, name: str) -> Profile:
        with self._lock:
            if name not in self._profiles:
                raise KeyError(f"unknown profile {name!r}; have {sorted(self._profiles)}")
            return self._profiles[name]

    def profile_names(self) -> List[str]:
        with self._lock:
            return list(self._profiles.keys())

    def switch(self, name: str) -> Profile:
        """Switch active profile; returns the newly active profile."""
        with self._lock:
            if name not in self._profiles:
                raise KeyError(f"unknown profile {name!r}; have {sorted(self._profiles)}")
            self._active_name = name
            return self._profiles[name]

    def describe(self) -> Dict[str, object]:
        with self._lock:
            return {
                "active": self._active_name,
                "profiles": [p.describe() for p in self._profiles.values()],
            }
