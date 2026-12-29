"""Deterministic random generators used by the FADE pipeline."""

import hashlib

import numpy as np


def generator(seed, *parts):
    """Return a stable independent generator for a seed and logical scope."""
    material = "\0".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    digest = hashlib.blake2b(material, digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def random_seed():
    """Generate an effective seed when the caller did not provide one."""
    return int(np.random.SeedSequence().entropy)
