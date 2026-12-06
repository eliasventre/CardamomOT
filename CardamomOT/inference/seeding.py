"""
Reproducible seeding for the main process and joblib workers.

Global seeding does not reach loky worker processes, so each parallel task
is seeded with a deterministic child seed derived from the model seed.
"""
import random

import numpy as np


def task_seed(seed, *keys):
    """Deterministic child seed from a base seed and integer task keys (None if seed is None)."""
    if seed is None:
        return None
    return int(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]).generate_state(1)[0])


def seed_everything(seed):
    """Seed python, numpy and torch global generators (no-op if seed is None)."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def seeded_call(seed, fn, *args, **kwargs):
    """Seed the current process, then call fn: wrap joblib tasks with it."""
    seed_everything(seed)
    return fn(*args, **kwargs)


def common_uniforms(seed, shape, *keys):
    """Uniforms in (0, 1) of a stream fixed by (seed, keys): the same in every simulation (common random numbers)."""
    u = np.random.default_rng(task_seed(seed, *keys)).random(shape)
    return np.clip(u, 1e-12, 1.0 - 1e-12)


def common_nb(n, p, u):
    """NB counts (numpy parameterisation: n, success probability p) by inverse CDF of the uniforms u: draws with the
    same u and parameters are equal, and a change of parameters moves the counts monotonically (common random numbers)."""
    from scipy import stats
    return stats.nbinom.ppf(np.clip(u, 1e-12, 1.0 - 1e-12), n, p)


def common_poisson(mu, u):
    """Poisson counts of mean mu by inverse CDF of the uniforms u (common random numbers, as common_nb)."""
    from scipy import stats
    return stats.poisson.ppf(np.clip(u, 1e-12, 1.0 - 1e-12), np.maximum(mu, 0.0))
