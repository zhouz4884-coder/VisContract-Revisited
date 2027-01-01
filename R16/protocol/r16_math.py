"""Numerical reference for R16. Python 3.10+, NumPy. All indices are zero based.
The intervention code takes no answer labels. Cross-query axes must refer to a
single shared evidence prefix. Never apply it to the last dimension of logits
without first selecting the two specified candidate KEY POSITIONS.
"""
from itertools import permutations
import numpy as np


def _real(x):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite input; use visible unmasked positions only")
    return a


def double_center(s):
    s = _real(s)
    a = s - s.mean(axis=-1, keepdims=True)
    return a - a.mean(axis=-2, keepdims=True)


def cycle_margins(s):
    """s has two to six rows and as many columns; truth on diagonal."""
    s = _real(s)
    n = s.shape[-1]
    if s.shape[-2] != n or not 2 <= n <= 6:
        raise ValueError("expected square aligned matrix of size 2..6")
    cycles = [p for k in range(2, n+1) for p in permutations(range(n), k)
              if p[0] == min(p)]
    loss = np.stack([(s[..., p, p] - s[..., p, p[1:]+p[:1]]).mean(-1)
                     for p in cycles], axis=-1)
    gaps = np.diagonal(s, axis1=-2, axis2=-1)[..., None] - s
    gaps[..., np.arange(n), np.arange(n)] = np.inf
    return gaps.min(axis=(-1,-2)), loss.min(axis=-1)


def pair_coordinates(scores):
    """Two fixed question rows, two fixed physical candidates, no truth alignment."""
    a = _real(scores)
    if a.shape[-2:] != (2, 2):
        raise ValueError("expected (..., question=2, physical_slot=2)")
    ell = a[..., 0] - a[..., 1]
    return (ell[..., 0]+ell[..., 1])/2, (ell[..., 0]-ell[..., 1])/2


def conditional_gap(b, d):
    """sigma(b+d)-sigma(b-d); useful even without the intervention arms."""
    b, d = np.broadcast_arrays(_real(b), _real(d))
    return (np.tanh((b+d)/2) - np.tanh((b-d)/2))/2


def _logcosh(x):
    return np.logaddexp(x, -x) - np.log(2.0)


def matched_arms(logits, masses):
    """Construct N, A, G from a shared pair of positions, per head and prefix.
    logits: (..., two questions, two positions), native pre-softmax scores.
    masses: (..., two questions), native sum over the two positions per question.
    Returns conditional distributions and absolute weights. A is the exposure-
    matched control. A and G are NOT full four-question centering.
    """
    l = _real(logits)
    m = _real(masses)
    b, d = pair_coordinates(l)
    if m.shape != l.shape[:-1] or np.any(m < 0) or np.any(m > 1+1.e-5):
        raise ValueError("incompatible or invalid pair masses")
    # Logistic odds, implemented stably. lambda well-defined also when d=0.
    def sigmoid(x):
        return np.exp(-np.logaddexp(0., -x))
    pN = sigmoid(l[..., 0]-l[..., 1])
    pG = sigmoid(np.stack((d,-d), axis=-1))
    lam = np.exp(np.logaddexp(0., _logcosh(d)) -
                 np.logaddexp(_logcosh(b), _logcosh(d)))
    tot = m.sum(-1)
    mean = np.divide((m*pG).sum(-1), tot, out=np.full_like(tot,.5), where=tot>0)
    pA = (1-lam[...,None])*mean[...,None] + lam[...,None]*pG
    p = {k:np.stack((u,1-u), axis=-1) for k,u in [('N',pN),('A',pA),('G',pG)]}
    w = {k:u*m[...,None] for k,u in p.items()}
    harmonic = np.divide(m[...,0]*m[...,1], tot, out=np.zeros_like(tot), where=tot>0)
    coeff = harmonic*(1-lam)*np.tanh(d/2)
    # Delta weights G-A = [[c,-c],[-c,c]]. No clipping of negatives.
    return dict(b=b, d=d, lam=lam, p=p, w=w, coeff=coeff, zero_mass=(m==0).any(-1))


def delta_value(arms, values, mode='G', ref='A'):
    """Return exact per-head update before W_O for ideal, recomputed weights.
    values: (..., two positions, d_v) shared across both questions.
    For a live model always subtract the actual native attention weights,
    compare their conditional probabilities with N, and audit sham replay.
    """
    v = _real(values)
    change = arms['w'][mode] - arms['w'][ref]
    if v.shape[:-1] != change.shape[:-1]:
        raise ValueError("value shape mismatch")
    return change @ v


def live_delta(logits, native_w, values, mode, atol=1e-6):
    """Reference delta for the result of one attention head, measured before W_O.
    Explicitly preserves the native no-op. Inputs are the two gathered slots.
    Call at the same answer prompt position only, never broadcast to all tokens.
    Pass the realized scores from the model's actual attention path, not scores
    recomputed with another precision. If the consistency check fails, replay
    that block through one fixed higher-precision path and record the incident.
    """
    l,w,v = map(_real, (logits,native_w,values))
    if w.shape!=l.shape or v.shape[:-1]!=l.shape[:-1] or np.any(w<0):
        raise ValueError("bad native attention/value shape or probability")
    a=matched_arms(l,w.sum(-1))
    err=np.max(np.abs(w-a['w']['N']))
    if err>atol:
        raise ValueError(f"native vs recomputed pair weights differ by {err}")
    if mode not in ('N','A','G'):
        raise KeyError(mode)
    delta=np.zeros_like(w) if mode=='N' else a['w'][mode]-w
    return delta@v, err


def margin_prediction(r, g1, g2):
    """r is the exact +r,-r perturbation after the head output projection.
    g1,g2: gradients of the same physical logit difference for the two prompts
    at the common pre-intervention baseline. This step is a local approximation.
    Returns predicted change of b_out and d_out, in this order.
    """
    r,g1,g2 = map(_real, (r,g1,g2))
    if not (r.shape==g1.shape==g2.shape):
        raise ValueError("gradient and perturbation shapes must coincide")
    return ((r*(g1-g2)).sum(-1)/2,(r*(g1+g2)).sum(-1)/2)
