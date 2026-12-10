"""
Numerical solvers and utilities for gene regulatory network simulations.

This module provides both Numba-accelerated low-level functions and
higher-level classes for the two simulation regimes used by CARDAMOM:

* deterministic ordinary differential equation (ODE) dynamics handled by
  :class:`ApproxODE`;
* stochastic piecewise-deterministic Markov process (PDMP) modelling
  bursty protein production encapsulated in :class:`BurstyPDMP`;
* the bursty PDMP with explicit mRNA (bursts of mRNA, proteins translated from them),
  :class:`BurstyPDMPmRNA`.

The network model follows the Harissa package (U. Herbach, https://github.com/ulysseherbach/harissa;
model of Herbach et al. 2017): the bursty PDMP (bursts at rate kon(P), exponential burst sizes, exact
deterministic flow between the jumps) and the mean-field ODE, adapted to the CardamomOT setting: sigmoid
kon between the extreme modes of the mixture, several stimuli, per-sample parameters, protein dilution at
the birth rate of the cells, time-dependent rates, and the chromatin regions.

The PDMPs are simulated exactly by thinning with one channel per gene (constant bound: its highest
mode, kon being a sigmoid between the extreme modes) and per chromatin allele and region (ChannelClock).
Each channel has its own stream of random numbers, so that a perturbation leaves the draws of the
channels it does not reach unchanged (common random numbers): the KO of a gene without targets only
changes that gene.

References:
    Herbach U, Bonnaffoux A, Espinasse T, Gandrillon O (2017). Inferring gene regulatory networks
    from single-cell data: a mechanistic approach. BMC Systems Biology 11:105.
    Harissa: https://github.com/ulysseherbach/harissa

Each of them optionally carries the accessibility of chromatin regions (:class:`ChromatinModel`), a
Markov chain on discrete levels that gates the regulated part of kon and is regulated by the proteins.

kon is computed by the GRN regulation function of sigma.py (kon_ref, kon_chrom, kon_one), shared with the
inference; spec: its families (model_learning_grn), None = logistic. The chromatin opening function is the separate
sigma_c of sigma.py (chrom_open_pair; spec_c of the ChromatinModel, model_learning_chrom), None = logistic.
"""
import heapq
import math
from typing import Any
import numpy as np
from numba import njit
import logging

from CardamomOT.logging import get_logger
from .sigma import (sigma_pairs as base_kon_vector, kon_last as kon_ref, kon_last_gated as kon_chrom,  # noqa: F401
                    kon_one, edge_constants, edge_lists, sigma_consts, chrom_open_pair)

# module logger
logger = get_logger(__name__)


# Counter-based streams of the channels (SplitMix64 finaliser of (seed, channel, proposal))
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_GOLD, _KMUL = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD1B54A32D192ED03)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


@njit(cache=True)
def _mix64(z):
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def _unit(h):
    """Uniform in (0, 1) from the 53 high bits of h."""
    return (np.float64(h >> _S11) + 0.5) / 9007199254740992.0


@njit(cache=True)
def channel_draws(seed, ch, k):
    """(Exp(1) waiting time, uniform of acceptance, Exp(1) jump size) of proposal k of channel ch: a function of
    (seed, ch, k) only, whatever the other channels draw."""
    h = _mix64(np.uint64(seed) ^ _mix64(np.uint64(ch) * _GOLD + _KMUL))
    h = _mix64(h ^ _mix64(np.uint64(k) * _KMUL + _GOLD))
    h = _mix64(h + _GOLD)
    e1 = -np.log(_unit(h))
    h = _mix64(h + _GOLD)
    u = _unit(h)
    h = _mix64(h + _GOLD)
    return e1, u, -np.log(_unit(h))


def stream_seed():
    """Seed of the channel streams of one simulation, drawn from the global stream (seeded per cell and interval by
    simulate_trajectories)."""
    return int(np.random.randint(0, 2**63 - 1, dtype=np.int64))


class ChannelClock:
    """Candidate jumps of independent channels, each a Poisson process at its constant bound with its own stream
    (channel_draws): the superposition is the thinning at the total bound, and proposal k of a channel keeps its time,
    uniform and jump size whatever the other channels do. Channels of bound 0 never propose."""
    def __init__(self, bounds, seed):
        self.bounds = np.asarray(bounds, dtype=np.float64)
        self.seed = int(seed)
        self.k = np.zeros(self.bounds.shape[0], dtype=np.int64)
        self.heap = []
        for ch in np.flatnonzero(self.bounds > 0):
            self._push(int(ch), 0.0)

    def _push(self, ch, t):
        e1, u, e2 = channel_draws(self.seed, ch, self.k[ch])
        self.k[ch] += 1
        heapq.heappush(self.heap, (t + e1 / self.bounds[ch], ch, u, e2))

    def next_time(self):
        return self.heap[0][0] if self.heap else np.inf

    def pop(self):
        """Next candidate (time, channel, uniform, Exp(1) jump size); the next candidate of its channel is drawn."""
        t, ch, u, e2 = heapq.heappop(self.heap)
        self._push(ch, t)
        return t, ch, u, e2


def channel_bounds(G, ns, ks=None, chrom=None, delta=None):
    """Constant bounds of the channels: genes 0..G-1 (highest mode of ks, kon being at most k_high; 0 for the
    stimuli; with delta, the highest burst frequency kon e^{delta (1 - sigma)}, burst_bound), then the chromatin alleles
    and regions (channel G + a R + r, bound of the region)."""
    b = np.zeros(G + (0 if chrom is None else chrom.n_alleles * chrom.R))
    if ks is not None:
        ks = np.asarray(ks, dtype=np.float64)
        b[ns:G] = np.max(ks[ns:G], axis=1) if delta is None else \
            burst_bound(ks[ns:G, 0], np.max(ks[ns:G], axis=1), np.asarray(delta, dtype=np.float64)[ns:G])
    if chrom is not None:
        b[G:] = np.tile(chrom.region_bound, chrom.n_alleles)
    return b


def burst_bound(k_lo, k_hi, delta):
    """Highest burst frequency (k_lo + (k_hi - k_lo) sigma) e^{delta (1 - sigma)} over sigma in [0, 1] (log-concave:
    sigma* = 1 / delta - k_lo / (k_hi - k_lo), clipped), slightly enlarged against rounding; k_hi where delta <= 0."""
    span = k_hi - k_lo
    pos = (delta > 0) & (span > 0)
    sig = np.ones_like(k_hi)
    sig[pos] = np.clip(1.0 / delta[pos] - k_lo[pos] / span[pos], 0.0, 1.0)
    return np.where(pos, np.maximum((k_lo + span * sig) * np.exp(delta * (1.0 - sig)), k_hi) * (1.0 + 1e-9), k_hi)


def burst_factors(ks, delta):
    """(k_lo, 1 / (k_hi - k_lo) (0 without span), delta) of the burst factor f = e^{delta (1 - sigma)} of each gene, sigma
    read from kon (burst_factor); None without delta."""
    if delta is None:
        return None
    ks = np.asarray(ks, dtype=np.float64)
    k_lo, span = ks[:, 0], np.max(ks, axis=1) - ks[:, 0]
    inv = np.where(span > 1e-12 * np.maximum(np.max(ks, axis=1), 1e-300), 1.0 / np.maximum(span, 1e-300), 0.0)
    return k_lo, inv, np.where(inv > 0, np.asarray(delta, dtype=np.float64), 0.0)


def burst_factor(bf, i, kon):
    """Burst factor f of gene i at its kon (dispersion per mode: bursts f times more frequent and f times smaller than
    in the high mode), from the sigma of kon itself; 1 without (bf None)."""
    if bf is None or bf[2][i] == 0.0:
        return 1.0
    sig = min(max((kon - bf[0][i]) * bf[1][i], 0.0), 1.0)
    return math.exp(bf[2][i] * (1.0 - sig))


def _edge_consts(inter, spec):
    """(c1, c2, ptr, idx), computed once per simulation: edge_constants of spec (dummies without spec) and the
    regulators of each target (edge_lists: kon_one visits only them)."""
    inter = np.ascontiguousarray(inter, dtype=np.float64)
    ptr, idx = edge_lists(inter)
    if spec is None:
        return np.zeros((1, 1)), np.zeros((1, 1)), ptr, idx
    return (*edge_constants(inter, spec), ptr, idx)


@njit(cache=True)
def chrom_values(lvl, c_levels):
    """Accessibility c (R,) = mean over alleles of the levels lvl (A, R) (indices into c_levels (R, Kmax))."""
    A, R = lvl.shape
    c = np.zeros(R)
    for r in range(R):
        for a in range(A):
            c[r] += c_levels[r, lvl[a, r]]
        c[r] /= A
    return c


@njit(cache=True)
def chrom_gate(c, w, has_region, g0):
    """Gate cbar_g = g0_g + sum_r w[g, r] c_r (g0: constant regions), 1 for genes without region (and stimuli)."""
    G = w.shape[0]
    cbar = np.ones(G)
    for g in range(G):
        if has_region[g]:
            z = g0[g]
            for r in range(w.shape[1]):
                z += w[g, r] * c[r]
            cbar[g] = z
    return cbar


@njit(cache=True)
def chrom_open_close(P, inter_c, basal_c, kbar_c, k_close_const, spec_c=None):
    """Opening / closing rates (R,): k_open = kbar sigma_c(Zc); k_close = kbar (1 - sigma_c(Zc)) (mirror,
    k_close_const NaN) or k_close_const; sigma_c the chromatin opening function (spec_c, None = logistic)."""
    R = basal_c.shape[0]
    ko = np.empty(R)
    kc = np.empty(R)
    for r in range(R):
        s_close, s_open = chrom_open_pair(P, inter_c, basal_c, r, spec_c)
        ko[r] = kbar_c[r] * s_open
        if np.isnan(k_close_const[r]):
            kc[r] = kbar_c[r] * s_close
        else:
            kc[r] = k_close_const[r]
    return ko, kc


@njit(cache=True)
def chrom_allele_rates(P, inter_c, basal_c, kbar_c, k_close_const, c_levels, n_levels, r, k, spec_c=None):
    """Rates (up, down) of an allele of region r at level k: up k_open (1 - c_k) / (c_k+1 - c_k), down
    k_close c_k / (c_k - c_k-1), so that dE[c]/dt = k_open (1 - c) - k_close c."""
    s_close, s_open = chrom_open_pair(P, inter_c, basal_c, r, spec_c)
    ko = kbar_c[r] * s_open
    kc = kbar_c[r] * s_close if np.isnan(k_close_const[r]) else k_close_const[r]
    up, down = 0.0, 0.0
    if k < n_levels[r] - 1:
        up = ko * (1.0 - c_levels[r, k]) / (c_levels[r, k + 1] - c_levels[r, k])
    if k > 0:
        down = kc * c_levels[r, k] / (c_levels[r, k] - c_levels[r, k - 1])
    return up, down


@njit(cache=True)
def step_ode_chrom(d1, ks, inter, basal, dt, scale, P, ns, cfac, c, w, has_region, g0, inter_c, basal_c,
                   kbar_c, k_close_const, spec, sc, spec_c=None):
    """Exact step of (P, c) with rates frozen over dt; c follows dc/dt = k_open (1 - c) - k_close c (sc: sigma_consts
    of the network)."""
    a = kon_chrom(P, ks, inter, basal, chrom_gate(c, w, has_region, g0), spec, sc) * cfac
    Pnew = scale*a + (P[-1, :] - scale*a)*np.exp(-d1*dt)
    for s in range(ns):
        Pnew[s] = P[-1, s]
    ko, kc = chrom_open_close(P[-1, :], inter_c, basal_c, kbar_c, k_close_const, spec_c)
    cnew = c.copy()
    for r in range(c.shape[0]):
        k = ko[r] + kc[r]
        if k > 0:
            ceq = ko[r] / k
            cnew[r] = ceq + (c[r] - ceq) * np.exp(-k * dt)
    return Pnew, cnew


@njit(cache=True)
def step_ode_gate(d1, ks, inter, basal, dt, scale, P, ns, cfac, cbar, spec, sc):
    """step_ode with the kon gated by cbar (chromatin levels fixed over dt)."""
    a = kon_chrom(P, ks, inter, basal, cbar, spec, sc) * cfac
    Pnew = scale*a + (P[-1, :] - scale*a)*np.exp(-d1*dt)
    for s in range(ns):
        Pnew[s] = P[-1, s]
    return Pnew


class ChromatinModel:
    """
    Accessibility of R regulatory regions and their regulation by the proteins.

    w (G, R): weights of the regions of each gene (zero rows = gene without region, gate 1), g0 (G,) gate offsets of
    the genes (constant regions; default 0; g0 + row sum = 1);
    basal_c (R,), inter_c (G, R): Zc = basal_c + P @ inter_c (rows = regulators, stimuli included);
    kbar_c (R,): chromatin speed; k_close_const (R,): constant closing rate, NaN = mirror (default);
    c_levels: levels of each region, (K,) shared or (R, Kmax) NaN-padded, first 0 and last 1 (default [0, 1]);
    diploid: two independent chains per region, c_r = mean of the alleles;
    c0: initial level index (int, or (A, R)), 0 = closed. The current levels are kept in lvl (A, R).
    spec_c (R, N_SPEC_CHROM) or (R + G, N_SPEC_CHROM): families of the chromatin opening function, then the regulators
    (sigma.chrom_spec), None = logistic.
    """
    def __init__(self, w, basal_c, inter_c, kbar_c, c_levels=None, k_close_const=None, diploid=False, c0=0,
                 spec_c=None, g0=None):
        self.w = np.ascontiguousarray(w, dtype=np.float64)
        G, R = self.w.shape
        self.g0 = np.zeros(G) if g0 is None else np.ascontiguousarray(g0, dtype=np.float64).reshape(G)
        self.R = R
        self.basal_c = np.asarray(basal_c, dtype=np.float64).reshape(R)
        self.inter_c = np.ascontiguousarray(inter_c, dtype=np.float64).reshape(G, R)
        self.kbar_c = np.asarray(kbar_c, dtype=np.float64).reshape(R)
        self.k_close_const = (np.full(R, np.nan) if k_close_const is None
                              else np.asarray(k_close_const, dtype=np.float64).reshape(R))
        self.has_region = np.abs(self.w).sum(axis=1) > 0
        # spec_c rows: the R regions, then (model learning) the G regulators (sigma.chrom_spec), as chrom_input reads it
        self.spec_c = None if spec_c is None else np.ascontiguousarray(np.atleast_2d(spec_c), dtype=np.float64)
        lev = np.array([0.0, 1.0]) if c_levels is None else np.asarray(c_levels, dtype=np.float64)
        if lev.ndim == 1:
            lev = np.tile(lev, (R, 1))
        self.c_levels = np.ascontiguousarray(lev.reshape(R, -1) if R > 0 else np.zeros((0, 2)))
        self.n_levels = np.sum(~np.isnan(self.c_levels), axis=1).astype(np.int64)
        for r in range(R):
            v = self.c_levels[r, :self.n_levels[r]]
            if (self.n_levels[r] < 2 or np.any(np.isnan(self.c_levels[r, self.n_levels[r]:]))
                    or v[0] != 0.0 or v[-1] != 1.0 or np.any(np.diff(v) <= 0)):
                raise ValueError(f"c_levels of region {r} must increase from 0 to 1 (NaN padding at the end): {v}")
        self.n_alleles = 2 if diploid else 1
        self.lvl = np.zeros((self.n_alleles, R), dtype=np.int64)
        self.lvl[:] = c0
        self.lvl = np.minimum(self.lvl, self.n_levels[None, :] - 1)
        self.region_bound = self._region_bound()

    def _region_bound(self):
        """Bound (R,) of the jump rate of an allele of each region: max over levels of the up + down rates."""
        out = np.zeros(self.R)
        for r in range(self.R):
            v = self.c_levels[r, :self.n_levels[r]]
            fu = np.zeros(len(v))
            fd = np.zeros(len(v))
            fu[:-1] = (1.0 - v[:-1]) / np.diff(v)
            fd[1:] = v[1:] / np.diff(v)
            kb = self.kbar_c[r]
            if np.isnan(self.k_close_const[r]):
                b = kb * np.max(np.maximum(fu, fd))  # k_open + k_close = kbar
            else:
                b = np.max(kb * fu + self.k_close_const[r] * fd)
            out[r] = b
        return out

    def values(self):
        return chrom_values(self.lvl, self.c_levels)

    def gate(self):
        return chrom_gate(self.values(), self.w, self.has_region, self.g0)

    def channel_jump(self, j, P, u):
        """Candidate jump of allele / region j = a R + r at the bound region_bound[r], uniform u: up, down or none."""
        a, r = divmod(j, self.R)
        up, down = chrom_allele_rates(P, self.inter_c, self.basal_c, self.kbar_c, self.k_close_const, self.c_levels,
                                      self.n_levels, r, self.lvl[a, r], self.spec_c)
        x = u * self.region_bound[r]
        if x < up:
            self.lvl[a, r] += 1
            return True
        if x < up + down:
            self.lvl[a, r] -= 1
            return True
        return False

    def alleles(self):
        """Levels (A, R) of each allele."""
        return self.c_levels[np.arange(self.R)[None, :], self.lvl]


@njit(cache=True)
def flow(time, d1, P, ns=1):
    """
    Deterministic flow for the bursty model.
    """
    Pnew = P*np.exp(-time*d1)
    for s in range(ns):
        Pnew[s] = P[s]  # preserve stimulus dimensions 0..ns-1
    return Pnew

@njit(cache=True)
def step_ode(d1, ks, inter, basal, dt, scale, P, ns, cfac, spec, sc):
        """
        Euler step for the deterministic limit model; cfac: target factor d1 / (d1 + b) with dilution at the
        birth rate b (d1 then being d1 + b), ones otherwise; sc: sigma_consts of the network (once per simulation).
        """
        a = kon_ref(P, ks, inter, basal, spec, sc) * cfac
        Pnew = scale*a + (P[-1, :] - scale*a)*np.exp(-d1*dt)
        for s in range(ns):
            Pnew[s] = P[-1, s]  # preserve stimulus dimensions 0..ns-1
        return Pnew


class ApproxODE:
    """
    ODE version of the network model (mean field of the bursty PDMP, as the ODE simulation of Harissa,
    Herbach et al. 2017).
    """
    def __init__(self, d, basal, inter, chrom=None, chrom_stochastic=True, spec=None) -> None:
        # Kinetic parameters
        G = basal.shape[0]
        # Network parameters (spec: families of sigma, None = logistic)
        self.basal: Any = basal
        self.inter: Any = np.ascontiguousarray(inter, dtype=np.float64)
        self.spec = spec
        self.sc = sigma_consts(self.inter, spec)  # edge lists and constants of sigma, once
        # Default state
        type: list[tuple[str, str]] = [('P', 'float')]
        self.state: np.ndarray[Any, np.dtype[Any]] = np.array([(0) for i in range(G)], dtype=type)
        # Simulation parameter
        self.euler_step = 1e-2/np.max(d)
        # Chromatin (ChromatinModel or None): Markov chain on the levels (exact thinning along the ODE),
        # or its mean accessibility c following dc/dt = k_open (1 - c) - k_close c (chrom_stochastic=False)
        self.chrom = chrom if (chrom is not None and chrom.R > 0) else None
        self.chrom_stochastic = chrom_stochastic
        if self.chrom is not None:
            self.c = self.chrom.values()
            kmax = np.max(np.concatenate([self.chrom.kbar_c, np.nan_to_num(self.chrom.k_close_const)]))
            if kmax > 0:
                self.euler_step = min(self.euler_step, 1e-2/kmax)


    def simulation(self, d1, ks, timepoints, scale, ns=1, verb=False, cfac=None):
        """
        Simulation of the deterministic limit model, which is relevant when
        promoters and mRNA are much faster than proteins.
        1. Nonlinear ODE system involving proteins only
        2. Mean level of mRNA given protein levels
        Dilution at the birth rate b: d1 = d1 + b and cfac = d1 / (d1 + b) (target factor).
        """
        G = d1.size
        cfac = np.ones(G) if cfac is None else np.asarray(cfac, dtype=np.float64)
        dt = self.euler_step
        if np.size(timepoints) > 1:
            dt = np.min([dt, np.min(timepoints[1:] - timepoints[:-1])])
        type: list[tuple[str, str]] = [('P', 'float64')]
        sim = []
        T, c = 0, 0
        ch = self.chrom
        c_rec, ca_rec = [], []
        if ch is not None and self.chrom_stochastic:
            sim = self._simulation_chrom_jumps(d1, ks, timepoints, scale, ns, cfac, dt, c_rec, ca_rec)
            self.c_rec, self.c_alleles_rec = np.array(c_rec), np.array(ca_rec)
            return sim
        # Core loop for simulation and recording
        for t in timepoints:
            while T < t:
                if ch is None:
                    self.state['P'] = step_ode(d1, ks, self.inter, self.basal, dt, scale, self.state['P'].reshape((1, -1)), ns, cfac,
                                               self.spec, self.sc)
                else:
                    self.state['P'], self.c = step_ode_chrom(
                        d1, ks, self.inter, self.basal, dt, scale, self.state['P'].reshape((1, -1)), ns, cfac,
                        self.c, ch.w, ch.has_region, ch.g0, ch.inter_c, ch.basal_c, ch.kbar_c, ch.k_close_const, self.spec,
                        self.sc, ch.spec_c)
                T += dt
                c += 1
            sim += [np.array([(self.state['P'][i]) for i in range(1,G)], dtype=type)]
            if ch is not None:
                c_rec.append(self.c.copy())
        self.c_rec = np.array(c_rec)
        # Display info about steps
        if verb:
            if c > 0:
                logger.info("ODE simulation used %d steps (step size = %.5f)", c, dt)
            else:
                logger.debug("ODE simulation used no step")
        return np.array(sim)

    def _simulation_chrom_jumps(self, d1, ks, timepoints, scale, ns, cfac, dt, c_rec, ca_rec):
        """ODE for P between the chromatin jumps, candidate jumps of each allele and region on its own channel
        (exact thinning, ChannelClock)."""
        ch = self.chrom
        G = d1.size
        type: list[tuple[str, str]] = [('P', 'float64')]
        sim = []
        clock = ChannelClock(channel_bounds(G, ns, chrom=ch), stream_seed())
        T = 0.0
        cbar = ch.gate()
        for t in timepoints:
            while T < t:
                T_jump = clock.next_time()
                hit = T + dt >= T_jump
                h = T_jump - T if hit else dt
                self.state['P'] = step_ode_gate(d1, ks, self.inter, self.basal, h, scale,
                                                self.state['P'].reshape((1, -1)), ns, cfac, cbar, self.spec, self.sc)
                if hit:
                    T, j, u, _ = clock.pop()
                    if ch.channel_jump(j - G, self.state['P'], u):
                        cbar = ch.gate()
                else:
                    T += h
            sim += [np.array([(self.state['P'][i]) for i in range(1, G)], dtype=type)]
            c_rec.append(ch.values())
            ca_rec.append(ch.alleles())
        return np.array(sim)


class BurstyPDMP:
    """
    Bursty PDMP version of the network model (promoters not described), protein-only: the bursty PDMP of Harissa
    (Herbach et al. 2017; https://github.com/ulysseherbach/harissa) with the bursts acting directly on the proteins.
    Exact simulation by thinning, one channel per gene and per chromatin allele and region (ChannelClock).
    """
    def __init__(self, ks, basal, inter, ns=1, chrom=None, spec=None) -> None:
        G = basal.shape[0]
        # Network parameters (spec: families of sigma, None = logistic)
        self.basal = np.asarray(basal, dtype=np.float64)
        self.inter = np.ascontiguousarray(inter, dtype=np.float64)
        self.spec = spec
        self.c1, self.c2, self.ptr, self.idx = _edge_consts(self.inter, spec)
        self.P = np.zeros(G)
        # Chromatin (ChromatinModel or None): one channel per allele and region
        self.chrom = chrom if (chrom is not None and chrom.R > 0) else None

    def simulation(self, d1, ks, c, timepoints, scale, ns=1, verb=False, delta=None):
        """
        Exact simulation of the network in the bursty PDMP case: proteins (n_t, G-1) of the dimensions 1..G-1 at the
        time points. ks (G, n_modes) burst rates, c / scale the inverse mean burst sizes; delta (G,) (dispersion per
        mode): bursts f = e^{delta (1 - sigma)} times more frequent and smaller at sigma (burst_factor), None: f = 1.
        """
        G = self.P.shape[0]
        ch = self.chrom
        ks = np.ascontiguousarray(ks, dtype=np.float64)
        r_burst = np.asarray(c, dtype=np.float64) / scale
        bf = burst_factors(ks, delta)
        clock = ChannelClock(channel_bounds(G, ns, ks, ch, delta), stream_seed())
        bounds = clock.bounds
        cbar = np.ones(G) if ch is None else ch.gate()
        P, T = self.P.copy(), 0.0
        sim, c_rec, ca_rec = [], [], []
        n_prop, n_jump = 0, 0
        for t in timepoints:
            while clock.next_time() < t:
                tj, i, u, e = clock.pop()
                P = flow(tj - T, d1, P, ns)
                T = tj
                n_prop += 1
                if i < G:
                    kon = kon_one(P, ks, self.inter, self.basal, i, cbar[i], self.spec, self.c1, self.c2, self.ptr,
                                  self.idx)
                    f = 1.0 if bf is None else burst_factor(bf, i, kon)
                    if u * bounds[i] < kon * f:
                        P[i] += e / (r_burst[i] * f)
                        n_jump += 1
                elif ch.channel_jump(i - G, P, u):
                    cbar = ch.gate()
                    n_jump += 1
            P = flow(t - T, d1, P, ns)
            T = t
            sim.append(P[1:].copy())
            if ch is not None:
                c_rec.append(ch.values())
                ca_rec.append(ch.alleles())
        self.P = P
        if ch is not None:
            self.c_rec = np.array(c_rec)
            self.c_alleles_rec = np.array(ca_rec)
        if verb:
            logger.info("Exact simulation used %d candidate jumps (%d accepted)", n_prop, n_jump)
        return np.array(sim)


class Simulation:
    """
    Basic object to store simulations.
    """
    def __init__(self, t, p, c=None, c_alleles=None, m=None) -> None:
        self.t: Any = t          # Time points
        self.p: Any = p          # Proteins
        self.m: Any = m          # mRNA (explicit mRNA PDMP), continuous levels in count units
        self.c: Any = c          # Region accessibility (n_t, R), with chromatin
        self.c_alleles: Any = c_alleles  # Levels of each allele (n_t, A, R), PDMP with chromatin


def simulate_next_prot_ode(d, a, basal, inter, t, scale, **kwargs) -> Simulation:
        """
        Perform simulation of the network model (ODE version).
        """
        p0 = kwargs.get('P0')
        ns = kwargs.get('ns', 1)
        stim_vals = kwargs.get('stim_vals', None)  # schedule values at current time ti
        verb = kwargs.get('verb', False)
        cfac = kwargs.get('cfac', None)  # dilution: target factor d1 / (d1 + b), d being d1 + b
        if np.size(t) == 1:
            t = np.array([t])
        if np.any(t != np.sort(t)):
            msg = 'Time points must appear in increasing order'
            raise ValueError(msg)
        chrom = kwargs.get('chrom', None)  # ChromatinModel: (P, c) system
        network: ApproxODE = ApproxODE(d, basal, inter, chrom=chrom,
                                       chrom_stochastic=kwargs.get('chrom_stochastic', True), spec=kwargs.get('spec'))
        if p0 is not None:
            network.state['P'][ns:] = p0[ns:]  # gene dims only
        # Stimulus dims: schedule is authoritative; fall back to p0 if not provided
        if stim_vals is not None:
            for s in range(ns):
                network.state['P'][s] = stim_vals[s]
        else:
            if p0 is not None:
                network.state['P'][1:ns] = p0[1:ns]  # stim2..stimN from p0
            network.state['P'][0] = 1  # backward-compat: stim1 always active
        sim = network.simulation(d, a, t, scale, ns=ns, verb=verb, cfac=cfac)
        p = sim['P']
        if network.chrom is not None:
            return Simulation(t, p, c=network.c_rec, c_alleles=getattr(network, 'c_alleles_rec', None))
        return Simulation(t, p)


def simulate_next_prot_pdmp(d, a, c, basal, inter, t, scale, **kwargs) -> Simulation:
        """
        Perform simulation of the network model (PDMP version).
        """
        p0 = kwargs.get('P0')
        ns = kwargs.get('ns', 1)
        stim_vals = kwargs.get('stim_vals', None)  # schedule values at current time ti
        verb = kwargs.get('verb', False)
        if np.size(t) == 1:
            t = np.array([t])
        if np.any(t != np.sort(t)):
            msg = 'Time points must appear in increasing order'
            raise ValueError(msg)
        chrom = kwargs.get('chrom', None)  # ChromatinModel (state updated in place)
        network: BurstyPDMP = BurstyPDMP(a, basal, inter, ns=ns, chrom=chrom, spec=kwargs.get('spec'))
        if p0 is not None:
            network.P[ns:] = p0[ns:]  # gene dims only
        # Stimulus dims: schedule is authoritative; fall back to p0 if not provided
        if stim_vals is not None:
            network.P[:ns] = stim_vals[:ns]
        else:
            if p0 is not None:
                network.P[1:ns] = p0[1:ns]  # stim2..stimN from p0
            network.P[0] = 1  # stim1 always active
        p = network.simulation(d, a, c, t, scale, ns=ns, verb=verb, delta=kwargs.get('delta'))
        if network.chrom is not None:
            return Simulation(t, p, c=network.c_rec, c_alleles=network.c_alleles_rec)
        return Simulation(t, p)

# ----------------------------------------------------------------------------------------------------------------
# Bursty PDMP with explicit mRNA (adapted from harissa.simulation.pdmp.BurstyPDMP, U. Herbach):
# mRNA bursts M_g += Exp(1 / c_g) at rate kon_g(P, c), dM/dt = -d0 M, dP/dt = s1 M - d1 P between the jumps.

@njit(cache=True)
def _mrna_kernel(time, d0, d1):
    """(exp(-d1 t) - exp(-d0 t)) / (d0 - d1), t exp(-d1 t) in the limit d0 = d1."""
    if abs(d0 - d1) <= 1e-12 * max(d0, d1):
        return time * np.exp(-d1 * time)
    return (np.exp(-d1 * time) - np.exp(-d0 * time)) / (d0 - d1)


@njit(cache=True)
def flow_mrna(time, d0, d1, s1, M, P, ns=1):
    """Exact flow of (M, P) between the jumps (stimulus dimensions 0..ns-1 preserved)."""
    G = M.shape[0]
    Mnew = M.copy()
    Pnew = P.copy()
    for g in range(ns, G):
        Mnew[g] = M[g] * np.exp(-time * d0[g])
        Pnew[g] = s1[g] * M[g] * _mrna_kernel(time, d0[g], d1[g]) + P[g] * np.exp(-time * d1[g])
    return Mnew, Pnew


class BurstyPDMPmRNA:
    """
    Bursty PDMP with explicit mRNA (promoters not described), following harissa.simulation.pdmp.BurstyPDMP
    (Herbach et al. 2017; https://github.com/ulysseherbach/harissa): same flow and burst sizes, adapted to the
    extensions below.

    ks (G, n_modes): burst rates (per hour, kz d0; extreme modes used); c_nb (G,): inverse mRNA burst size;
    d0, d1 (G,): mRNA and protein degradation; scale: protein level of the highest mode, s1 = scale d0 d1 c / k_high;
    dilution (G,): birth rate b added to the protein decay (d1 + b in the flow, s1 unchanged); mrna_dilution: also to
    the mRNA decay (d0 + b), the burst rates scaled by (d0 + b) / d0 (same mRNA levels, s1 unchanged); growth (G,):
    synthesis factor g of the proteins (mRNA content of growing cells), s1 x g;
    stimulus dimensions 0..ns-1 constant, without bursts; chrom: ChromatinModel (state updated in place).
    Exact simulation by thinning, one channel per gene (bound: its highest mode) and per chromatin allele and region
    (ChannelClock).
    """
    def __init__(self, ks, c_nb, d0, d1, basal, inter, scale=1.0, ns=1, chrom=None, dilution=None, spec=None,
                 mrna_dilution=False, growth=None, delta=None) -> None:
        G = basal.shape[0]
        self.ks = np.ascontiguousarray(ks, dtype=np.float64)
        self.c_nb = np.asarray(c_nb, dtype=np.float64)
        self.d0 = np.asarray(d0, dtype=np.float64)
        d1 = np.asarray(d1, dtype=np.float64)
        self.d1 = d1 + (0.0 if dilution is None else np.asarray(dilution, dtype=np.float64))
        k_high = np.max(self.ks, axis=1)
        self.s1 = np.zeros(G)
        self.s1[ns:] = scale * self.d0[ns:] * d1[ns:] * self.c_nb[ns:] / np.maximum(k_high[ns:], 1e-300)
        if growth is not None:
            self.s1 = self.s1 * np.asarray(growth, dtype=np.float64)
        if mrna_dilution and dilution is not None:
            dil = np.asarray(dilution, dtype=np.float64)
            self.ks = np.ascontiguousarray(self.ks * ((self.d0 + dil) / np.maximum(self.d0, 1e-300))[:, None])
            self.d0 = self.d0 + dil
        self.basal = np.asarray(basal, dtype=np.float64)
        self.inter = np.ascontiguousarray(inter, dtype=np.float64)
        self.spec = spec  # families of sigma, None = logistic
        self.ns = ns
        self.M = np.zeros(G)
        self.P = np.zeros(G)
        self.chrom = chrom if (chrom is not None and chrom.R > 0) else None
        self.c1, self.c2, self.ptr, self.idx = _edge_consts(self.inter, spec)
        self.delta = delta  # dispersion per mode (burst_factor), None: shared rate

    def simulation(self, timepoints, verb=False):
        """Exact simulation; records (M, P) of the dimensions 1..G-1 and the chromatin at the time points."""
        ns = self.ns
        ch = self.chrom
        G = self.P.shape[0]
        bf = burst_factors(self.ks, self.delta)
        clock = ChannelClock(channel_bounds(G, ns, self.ks, ch, self.delta), stream_seed())
        bounds = clock.bounds
        cbar = np.ones(G) if ch is None else ch.gate()
        M, P, T = self.M.copy(), self.P.copy(), 0.0
        m_rec, p_rec, c_rec, ca_rec = [], [], [], []
        n_prop, n_jump = 0, 0
        for t in timepoints:
            while clock.next_time() < t:
                tj, i, u, e = clock.pop()
                M, P = flow_mrna(tj - T, self.d0, self.d1, self.s1, M, P, ns)
                T = tj
                n_prop += 1
                if i < G:
                    kon = kon_one(P, self.ks, self.inter, self.basal, i, cbar[i], self.spec, self.c1, self.c2,
                                  self.ptr, self.idx)
                    f = 1.0 if bf is None else burst_factor(bf, i, kon)
                    if u * bounds[i] < kon * f:
                        M[i] += e / (self.c_nb[i] * f)
                        n_jump += 1
                elif ch.channel_jump(i - G, P, u):
                    cbar = ch.gate()
                    n_jump += 1
            M, P = flow_mrna(t - T, self.d0, self.d1, self.s1, M, P, ns)
            T = t
            m_rec.append(M[1:].copy())
            p_rec.append(P[1:].copy())
            if ch is not None:
                c_rec.append(ch.values())
                ca_rec.append(ch.alleles())
        self.M, self.P = M, P
        self.c_rec = np.array(c_rec) if ch is not None else None
        self.c_alleles_rec = np.array(ca_rec) if ch is not None else None
        if verb:
            logger.info("Exact simulation (mRNA) used %d candidate jumps (%d accepted)", n_prop, n_jump)
        return np.array(m_rec), np.array(p_rec)


def simulate_next_mrna_pdmp(d0, d1, ks, c_nb, basal, inter, t, scale, **kwargs) -> Simulation:
    """
    Perform simulation of the network model (bursty PDMP with explicit mRNA).

    kwargs: P0, M0 (G,) initial states; ns; stim_vals (ns,) stimulus values (authoritative over P0);
    chrom (ChromatinModel, updated in place); dilution (G,) birth rates added to the protein decay (and to the mRNA
    decay with mrna_dilution); growth (G,) synthesis factor of the proteins (s1 x g); spec (families of sigma,
    None = logistic); delta (G,) dispersion per mode (burst_factor), None: shared rate; verb.
    Returns Simulation with p and m (dimensions 1..G-1 at the time points) and the chromatin if any.
    """
    p0, m0 = kwargs.get('P0'), kwargs.get('M0')
    ns = kwargs.get('ns', 1)
    stim_vals = kwargs.get('stim_vals', None)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if np.any(t != np.sort(t)):
        raise ValueError('Time points must appear in increasing order')
    network = BurstyPDMPmRNA(ks, c_nb, d0, d1, basal, inter, scale=scale, ns=ns, chrom=kwargs.get('chrom'),
                             dilution=kwargs.get('dilution'), spec=kwargs.get('spec'),
                             mrna_dilution=kwargs.get('mrna_dilution', False), growth=kwargs.get('growth'),
                             delta=kwargs.get('delta'))
    if p0 is not None:
        network.P[ns:] = p0[ns:]
    if m0 is not None:
        network.M[ns:] = m0[ns:]
    if stim_vals is not None:
        network.P[:ns] = stim_vals[:ns]
    else:
        if p0 is not None:
            network.P[1:ns] = p0[1:ns]
        network.P[0] = 1
    m, p = network.simulation(t, verb=kwargs.get('verb', False))
    return Simulation(t, p, c=network.c_rec, c_alleles=network.c_alleles_rec, m=m)
