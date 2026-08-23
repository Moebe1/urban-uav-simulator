"""Scheduling-independent deterministic random-stream derivation."""

from __future__ import annotations

import hashlib

import numpy as np

SEED_SCHEME_VERSION = "uavsim-seed-v1"


def derive_seed(root_seed: int, *parts: str | int) -> int:
    """Derive an unsigned 64-bit seed from a root and ordered labels."""

    digest = hashlib.sha256(SEED_SCHEME_VERSION.encode("utf-8"))
    for part in (root_seed, *parts):
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big", signed=False)


def rng_for(root_seed: int, *parts: str | int) -> np.random.Generator:
    """Return a fresh NumPy generator for one deterministic stream."""

    return np.random.default_rng(derive_seed(root_seed, *parts))
