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
    # NumPy's module generator is initialized from system entropy in normal
    # executions, while the project's seeded harness can initialize it before
    # launching an entry point.  In both cases the generated value is exposed
    # as the pipeline's effective seed and all subsequent randomness uses
    # independent ``Generator`` instances.
    return int(np.random.randint(0, np.iinfo(np.int64).max, dtype=np.int64))
