"""Agreement-Gated Progressive Fusion (AGF) -- FedGTFP v2, C3.

For each cross-client edge (i, j) and each node-matrix parameter (bs / Vs), up to
four estimates of the missing off-diagonal entry are available:

    s1 = heuristic  ((term1+term2)/2 boundary averaging -- always computed),
    s2 = s_A[i,j]   (client A's halo-learned view, if HALO on),
    s3 = s_B[i,j]   (client B's halo-learned view, if HALO on),
    s4 = SBAC       (server self-supervised regression, if SBAC on).

AGF fuses the *available* estimates with two multiplicative controls:

  * Agreement weight  w_agree = 1 / (1 + d / (tau + |mean|*eps)), where d is the
    population variance of the available estimates -- high disagreement shrinks
    the fused entry toward 0 (don't inject boundary structure the estimators
    can't agree on).
  * Progressive gate   lambda_t * rho_t, where
        lambda_t = clip((t - t0) / T_ramp, 0, 1)      -- ramp boundary influence
        rho_t    = exp(-eta * drift_t)                -- suppress while unstable
    with drift_t the mean relative-L2 drift of the node-independent consensus
    between consecutive rounds.

  fused = lambda_t * rho_t * w_agree * mean(available estimates).

With ``disable_agf`` the fused value is the plain mean of the available estimates
(no agreement weight, no gate). When only the heuristic is available (SBAC + HALO
both off) and AGF is disabled, this is exactly the heuristic -- so the fully
disabled path is bit-identical to the frozen reconstruction.
"""

from __future__ import annotations

import math

import torch


class AGFuser:
    """Stateless agreement-gated fusion of per-edge boundary estimates."""

    def __init__(self, t0=5, t_ramp=20, tau=1e-3, eps=1.0, eta=10.0, w_floor=0.0):
        self.t0 = float(t0)
        self.t_ramp = float(t_ramp)
        self.tau = float(tau)
        self.eps = float(eps)
        self.eta = float(eta)
        # Lower bound on the agreement weight: keeps disagreement from shrinking
        # the fused entry below this fraction of its mean. 0.0 = original
        # behaviour (weight can reach 0); ~0.7 stops SBAC's large disagreement
        # from throttling the boundary injection.
        self.w_floor = float(w_floor)

    def gate(self, round_idx, drift):
        """Return (gate, lambda_t, rho_t) for the round.

        Args:
            round_idx (int): current federated round t.
            drift (float): mean relative-L2 drift of the node-independent
                consensus between consecutive rounds.
        """
        if self.t_ramp > 0:
            lam = (round_idx - self.t0) / self.t_ramp
            lam = min(1.0, max(0.0, lam))
        else:
            lam = 1.0 if round_idx >= self.t0 else 0.0
        rho = math.exp(-self.eta * max(0.0, float(drift)))
        return lam * rho, lam, rho

    def fuse_scalar(self, avail, gate, disable_agf):
        """Fuse a non-empty list of scalar estimates for one edge.

        Args:
            avail (list): scalar tensors, the available estimates (>= 1).
            gate (float): lambda_t * rho_t for this round.
            disable_agf (bool): if True, return the plain mean (no gate/agree).

        Returns:
            Scalar tensor -- the fused entry.
        """
        n = len(avail)
        acc = avail[0]
        for a in avail[1:]:
            acc = acc + a
        mean = acc / n
        if disable_agf:
            return mean
        if n > 1:
            vacc = (avail[0] - mean) ** 2
            for a in avail[1:]:
                vacc = vacc + (a - mean) ** 2
            # Population STANDARD DEVIATION, not variance. The denominator below
            # is linear in the entry magnitude, so dividing a variance (squared
            # units) by it makes the ratio scale-DEPENDENT: the same relative
            # disagreement then shrinks large entries far harder than small ones,
            # and with a small eps it drove w_agree -> 0 for essentially any
            # disagreement, zeroing the very cross-client entries this module
            # exists to reconstruct. Using the std makes the ratio dimensionless
            # (spread relative to scale), so w_agree depends only on RELATIVE
            # disagreement.
            d = torch.sqrt(vacc / n + 1e-12)
        else:
            d = mean * 0.0
        w_agree = 1.0 / (1.0 + d / (self.tau + mean.abs() * self.eps))
        if self.w_floor > 0.0:
            w_agree = w_agree.clamp(min=self.w_floor)
        return gate * w_agree * mean
