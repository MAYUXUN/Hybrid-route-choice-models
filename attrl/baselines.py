"""
NRL and RL-LS baselines of PD-100 (ref_pd100/rl_model.py NestedRecursiveLogit / RecursiveLogitLS) on the sparse SF
network (data_city_neatfix5c), never forming an L x L matrix.

Systematic utility (both, = rcm.RL):  v[k,a] = w0 TT[a] + w1 SPD[a] + w2 turn[k,a] + w3 - 20 ut[k,a]

NRL (Mai et al.; PD-100 NestedRecursiveLogit)
  mu_k = max(exp(clip(q0 TT[k] + q1 SPD[k] + q2 O(k), -3, 3)), 1e-4)       O(k) = number of successors of k
  value V = mu * log z, destination d absorbing (V_d = 0):  V_k = mu_k LSE_{a in O(k)} [(v[k,a] + V_a) / mu_k]
  P(a|k,d) = exp((v[k,a] + V_a) / mu_k - LSE_k);  trip NLL = -sum_steps log P(a|k,d)   (PD-100 nrl_dests_nll)
  PD-100 iterates the fixed point 100 times with damping 0.7, which does not converge on SF trips (30+ links).
  Here the fixed point is solved exactly by policy iteration (= Newton's method on V - T(V); T is convex, so it
  converges monotonically and quadratically):  P <- softmax policy of V,  V <- (I - P~)^{-1} c,
  c_k = sum_a P(a|k) (v[k,a] - mu_k log P(a|k))  (row d of P~ zero, c_d = 0),  until max|dV| < 1e-10.
  Warm start = RL value with the same v (log z - log z_d; exact when mu = 1).
  Gradient: implicit function theorem, lambda = (I - P~)^{-T} dL/dV with the final LU, then
  dL/dtheta += lambda^T dT/dtheta (autograd through one application of T at the solution).
  Identity used as a test: at q = 0, NLL_NRL = NLL_RL - log z_d[d]  (RL keeps d non-absorbing).

RL-LS (Fosgerau link size; PD-100 RecursiveLogitLS + build_ls.py)
  LS^{od}[a] = expected number of visits of link a by a unit demand at o under a FIXED base RL (the split's RL
  estimate), d absorbing (PD-100: (I - P_d^T) F = e_o).  Closed form with Z = (I - M_base)^{-1}:
      LS[a] = Z[o,a] Z[a,d] / Z[o,d] - Z[d,a] Z[a,d] / Z[d,d]   (a != d),   LS[d] = 1
  u^{od}[k,a] = v[k,a] + w4 LS^{od}[a];   z^{od} = (I - exp(u^{od}))^{-1} e_d (one sparse LU per (date,hour,o,d));
  trip NLL = -sum_path u^{od} + log z^{od}[o]  (as RL);  w4 = 0 reproduces RL exactly.
  Gradient: dNLL/du_tau = -[tau on path] + W[k] z[a] M[tau] / z[o],  W = (I - M)^{-T} e_o.
"""
import math, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scipy.sparse.linalg as spl
import torch as t
import torch.nn as nn
import rcm

DT = t.float32


# ============================================================ sparse helpers
class CSCTemplate:
    """I - X on the transition pattern T, assembled straight into CSC arrays (no COO conversion per call)."""

    def __init__(self, net):
        L, nT = net.L, net.nT
        rows = np.r_[np.arange(L), net.k]; cols = np.r_[np.arange(L), net.a]
        key = cols * L + rows                                   # CSC order: column, then row
        uk, self.inv = np.unique(key, return_inverse=True)
        self.indices = (uk % L).astype(np.int32)
        self.indptr = np.r_[0, np.cumsum(np.bincount(uk // L, minlength=L))].astype(np.int32)
        self.nnz, self.L, self.nT = len(uk), L, nT
        self.one = np.ones(L)

    retries = 0                                                 # process-wide count of retried factorisations

    def lu(self, X):
        """splu of I - X (X given on T). A SuperLU RuntimeError other than singularity (one unexplained
        'SUPERLU_MALLOC fails' was seen once in a test, not reproducible) is retried up to 3 times."""
        import gc, time as _time
        import scipy.sparse as sp
        data = np.bincount(self.inv, weights=np.r_[self.one, -X], minlength=self.nnz)
        B = sp.csc_matrix((data, self.indices, self.indptr), shape=(self.L, self.L))
        for k in range(4):
            try:
                return spl.splu(B, permc_spec="COLAMD")
            except RuntimeError as e:
                if "singular" in str(e).lower() or k == 3 or not np.isfinite(data).all():
                    raise
                CSCTemplate.retries += 1
                gc.collect(); _time.sleep(0.5 * (k + 1))


class Net:
    """index arrays shared by the solvers."""

    def __init__(self, data):
        self.k, self.a, self.L, self.nT = data.k, data.a, data.L, data.nT
        self.tstart = np.searchsorted(data.k, np.arange(data.L + 1))
        self.deg = np.diff(self.tstart)
        assert self.deg.min() >= 1, "a link without successor: the NRL value needs every state to have an exit"
        self.ks = self.tstart[:-1]
        self.tmpl = CSCTemplate(data)
        self.kt = t.tensor(self.k); self.at = t.tensor(self.a)


def seg_lse_np(s, net):
    """LSE over the successors of every state; s [..., nT] -> [..., L]."""
    m = np.maximum.reduceat(s, net.ks, axis=-1)
    e = np.exp(s - np.take(m, net.k, axis=-1))
    return m + np.log(np.add.reduceat(e, net.ks, axis=-1))


def seg_lse_t(s, net):
    """torch version (differentiable), s [B, nT] -> [B, L]."""
    B = s.shape[0]
    idx = net.kt.view(1, -1).expand(B, -1)
    m = t.full((B, net.L), -1e300, dtype=s.dtype).scatter_reduce(1, idx, s, "amax", include_self=True).detach()
    e = t.exp(s - m.gather(1, idx))
    return m + t.log(t.zeros(B, net.L, dtype=s.dtype).scatter_add(1, idx, e))


def base_utility(w, data, di, h, a_idx, turn, ut):
    tt, spd = data.TT[di, h].to(w.dtype), data.SPD[di, h].to(w.dtype)     # float64 tests need float64 features
    return (w[0] * tt[a_idx] + w[1] * spd[a_idx] + w[2] * turn + w[3] - 20.0 * ut)


# ============================================================ NRL
def nrl_policy(v, mu, V, net):
    s = (v + V[net.a]) / mu[net.k]
    lse = seg_lse_np(s, net)
    logP = s - lse[net.k]
    return np.exp(logP), logP


def nrl_solve(v, mu, d, V0, net, tol=1e-10, max_it=100):
    """exact NRL value for destination d by policy iteration. Returns V [L], final LU of (I - P~), iterations, last |dV|."""
    V = V0.copy(); V[d] = 0.0
    s0, s1 = net.tstart[d], net.tstart[d + 1]
    lu, diff = None, np.inf
    for it in range(1, max_it + 1):
        P, logP = nrl_policy(v, mu, V, net)
        c = np.add.reduceat(P * (v - mu[net.k] * logP), net.ks)
        c[d] = 0.0
        P[s0:s1] = 0.0
        lu = net.tmpl.lu(P)
        Vn = lu.solve(c)
        diff = float(np.max(np.abs(Vn - V)))
        V = Vn
        if not np.isfinite(diff):
            break
        if diff < tol * max(1.0, float(np.max(np.abs(V)))):
            break
    return V, lu, it, diff


def nrl_adjoint(v, mu, d, V, g, net):
    """lambda = (I - P~)^{-T} g, P~ = policy of the solution V with row d zero. The LU is made and freed here:
    scipy 1.13 tracks SuperLU memory per thread, an LU freed in another thread than the one that made it is never
    released (measured: ~50 MB per LU)."""
    P, _ = nrl_policy(v, mu, V, net)
    P[net.tstart[d]:net.tstart[d + 1]] = 0.0
    return net.tmpl.lu(P).solve(np.ascontiguousarray(g), trans="T")


def run_threads(fn, n, threads):
    """[fn(j) for j in range(n)] on a thread pool. fn must not return SuperLU objects (see nrl_adjoint)."""
    if threads > 1 and n > 1:
        with ThreadPoolExecutor(threads) as ex:
            return list(ex.map(fn, range(n)))
    return [fn(j) for j in range(n)]


def rl_warm(v, dests, net):
    """RL value with utilities v (mu = 1): V0[:, j] = log z - log z_d (exact NRL value when mu = 1)."""
    lu = net.tmpl.lu(np.exp(v))
    R = np.zeros((net.L, len(dests))); R[dests, np.arange(len(dests))] = 1.0
    Z = lu.solve(R)
    with np.errstate(divide="ignore", invalid="ignore"):
        V0 = np.log(np.maximum(Z, 1e-300)) - np.log(np.maximum(Z[dests, np.arange(len(dests))], 1e-300))[None, :]
    V0[~np.isfinite(V0)] = 0.0
    return V0.T, Z                                               # [D, L], [L, D]


class NRLValue(t.autograd.Function):
    """V [D, L] for the destinations of one block; backward = implicit-function adjoint."""

    @staticmethod
    def forward(ctx, v_t, mu_t, V_np, dests, net, threads):
        ctx.save_for_backward(v_t, mu_t)
        ctx.V, ctx.dests, ctx.net, ctx.threads = V_np, dests, net, threads
        return t.tensor(V_np, dtype=t.float64)

    @staticmethod
    def backward(ctx, gV):
        v_t, mu_t = ctx.saved_tensors
        net, dests = ctx.net, ctx.dests
        g = gV.detach().numpy()
        v_np, mu_np = v_t.detach().numpy(), mu_t.detach().numpy()
        lam = np.stack(run_threads(lambda j: nrl_adjoint(v_np, mu_np, int(dests[j]), ctx.V[j], g[j], net),
                                   len(dests), ctx.threads))
        with t.enable_grad():
            v = v_t.detach().requires_grad_(True); mu = mu_t.detach().requires_grad_(True)
            V = t.tensor(ctx.V, dtype=t.float64)
            s = (v.view(1, -1) + V[:, net.at]) / mu[net.kt].view(1, -1)
            T = mu.view(1, -1) * seg_lse_t(s, net)
            mask = t.ones_like(T); mask[t.arange(len(dests)), t.tensor(dests)] = 0.0
            gv, gmu = t.autograd.grad((T * mask * t.tensor(lam)).sum(), (v, mu))
        return gv, gmu, None, None, None, None


class NRL(nn.Module):
    """PD-100 NestedRecursiveLogit. feature_weight [tt, spd, turn, const], scale_weight [q_tt, q_spd, q_outdeg]."""
    kind = "nrl"

    def __init__(self, data, w_init=(-1.0, 0.0, 0.0, -1.0), lambda_clip=3.0, threads=2, block=64):
        super().__init__()
        self.data = data
        self.feature_weight = nn.Parameter(t.tensor(w_init, dtype=DT))
        self.scale_weight = nn.Parameter(t.zeros(3, dtype=DT))
        self.register_buffer("a_idx", t.tensor(data.a)); self.register_buffer("turn", t.tensor(data.turn))
        self.register_buffer("ut", t.tensor(data.ut))
        self.net = Net(data)
        self.register_buffer("outdeg", t.tensor(self.net.deg, dtype=DT))
        self.lambda_clip, self.threads, self.block = lambda_clip, threads, block
        self.stats = dict(dests=0, iters=0, max_iter=0, worst_diff=0.0)

    def v_mu(self, di, h):
        v = base_utility(self.feature_weight, self.data, di, h, self.a_idx, self.turn, self.ut).double()
        q = self.scale_weight
        lam = q[0] * self.data.TT[di, h].to(q.dtype) + q[1] * self.data.SPD[di, h].to(q.dtype) + q[2] * self.outdeg
        mu = t.exp(lam.clamp(-self.lambda_clip, self.lambda_clip)).clamp_min(1e-4).double()
        return v, mu

    def solve_block(self, v, mu, dests, V0):
        def one(j):
            try:
                V, _lu, it, diff = nrl_solve(v, mu, int(dests[j]), V0[j], self.net)
            except RuntimeError:                                  # singular / SuperLU failure: trips -> NaN NLL
                return np.full(self.net.L, np.nan), 0, np.inf
            return V, it, diff                                    # the LU is freed in this (its own) thread
        res = run_threads(one, len(dests), self.threads)
        for _, it, diff in res:
            self.stats["dests"] += 1; self.stats["iters"] += it
            self.stats["fail"] = self.stats.get("fail", 0) + int(it == 0)
            self.stats["max_iter"] = max(self.stats["max_iter"], it)
            self.stats["worst_diff"] = max(self.stats["worst_diff"], diff if np.isfinite(diff) else 1e300)
        return np.stack([r[0] for r in res])

    def chunk(self, di, h, ids, need_grad=True, scale=1.0):
        """per-trip NLL of trips ids (one (date, hour) group); with need_grad, accumulates d(sum NLL * scale)."""
        data, net = self.data, self.net
        dest = data.dest[ids]
        d_u = np.unique(dest)
        with t.no_grad():
            v0, mu0 = self.v_mu(di, h)
        v_np, mu_np = v0.numpy(), mu0.numpy()
        nll = t.full((len(ids),), float("nan"), dtype=t.float64)
        for b0 in range(0, len(d_u), self.block):
            db = d_u[b0:b0 + self.block]
            V0, _ = rl_warm(v_np, db, net)
            Vb = self.solve_block(v_np, mu_np, db, V0)
            sel = np.flatnonzero(np.isin(dest, db))
            jrow = np.searchsorted(db, dest[sel])
            lens = data.tau_off[ids[sel] + 1] - data.tau_off[ids[sel]]
            taus = np.concatenate([data.tau[data.tau_off[i]:data.tau_off[i + 1]] for i in ids[sel]])
            jstep = np.repeat(jrow, lens); seg = np.repeat(np.arange(len(sel)), lens)
            ctx = t.enable_grad() if need_grad else t.no_grad()
            with ctx:
                v, mu = self.v_mu(di, h)
                V = NRLValue.apply(v, mu, Vb, db, net, self.threads) if need_grad else t.tensor(Vb, dtype=t.float64)
                s = (v.view(1, -1) + V[:, net.at]) / mu[net.kt].view(1, -1)        # [Db, nT]
                lse = seg_lse_t(s, net)                                             # [Db, L]
                tt_ = t.tensor(taus); js = t.tensor(jstep)
                logp = s[js, tt_] - lse[js, net.kt[tt_]]
                trip = -t.zeros(len(sel), dtype=t.float64).index_add(0, t.tensor(seg), logp)
                if need_grad:
                    ok = t.isfinite(trip) & (trip >= 0)
                    if bool(ok.any()):
                        (trip[ok].sum() * scale).backward()
            nll[t.tensor(sel)] = trip.detach()
        return nll

    @t.no_grad()
    def policies(self, di, h, dests):
        """P(a|k,d) on T for each destination: yields (d, P [nT])."""
        v0, mu0 = self.v_mu(di, h)
        v_np, mu_np = v0.numpy(), mu0.numpy()
        for b0 in range(0, len(dests), self.block):
            db = np.asarray(dests[b0:b0 + self.block])
            V0, _ = rl_warm(v_np, db, self.net)
            Vb = self.solve_block(v_np, mu_np, db, V0)
            for j, d in enumerate(db):
                yield int(d), nrl_policy(v_np, mu_np, Vb[j], self.net)[0]

    def param_groups(self, lr):
        return [{"params": [self.feature_weight, self.scale_weight], "lr": lr["sys"], "name": "sys"}]

    def project(self):
        pass

    def describe(self):
        w = self.feature_weight.detach().tolist(); q = self.scale_weight.detach().tolist()
        return (f"w[tt,spd,turn,const]=[{w[0]:+.4f},{w[1]:+.4f},{w[2]:+.4f},{w[3]:+.4f}] "
                f"q[tt,spd,outdeg]=[{q[0]:+.4f},{q[1]:+.4f},{q[2]:+.4f}]")


# ============================================================ RL-LS
def ls_vectors(Zcol_d, Zrow_d, Zrow_o, o, d):
    """LS^{od} [L] from base-RL Z columns/rows (see module doc)."""
    if o == d:
        ls = np.zeros_like(Zcol_d); ls[d] = 1.0
        return ls
    ls = Zrow_o * Zcol_d / Zcol_d[o] - Zrow_d * Zcol_d / Zcol_d[d]
    ls[d] = 1.0
    return np.maximum(ls, 0.0)


class RLLS(nn.Module):
    """PD-100 RecursiveLogitLS. feature_weight [tt, spd, turn, const, LS]; base RL weights (for LS) fixed."""
    kind = "rlls"

    def __init__(self, data, base_w, w_init=(-1.0, 0.0, 0.0, -1.0, 0.0), threads=2, block=128):
        super().__init__()
        self.data = data
        self.feature_weight = nn.Parameter(t.tensor(w_init, dtype=DT))
        self.register_buffer("base_w", t.tensor(base_w, dtype=t.float64))
        self.register_buffer("a_idx", t.tensor(data.a)); self.register_buffer("turn", t.tensor(data.turn))
        self.register_buffer("ut", t.tensor(data.ut))
        self.net = Net(data)
        self.threads, self.block = threads, block
        self.stats = dict(ods=0, bad=0)

    def v(self, di, h, w=None):
        return base_utility(self.feature_weight if w is None else w, self.data, di, h, self.a_idx, self.turn,
                            self.ut).double()

    def ls_block(self, lub, ods):
        """LS vectors for a block of (o, d)."""
        net = self.net
        d_u = np.unique([d for _, d in ods]); o_u = np.unique([o for o, _ in ods])
        Rd = np.zeros((net.L, len(d_u))); Rd[d_u, np.arange(len(d_u))] = 1.0
        Ro = np.zeros((net.L, len(o_u))); Ro[o_u, np.arange(len(o_u))] = 1.0
        Zc = lub.solve(Rd); Zrd = lub.solve(Rd, trans="T"); Zro = lub.solve(Ro, trans="T")
        jd = {d: j for j, d in enumerate(d_u)}; jo = {o: j for j, o in enumerate(o_u)}
        return [ls_vectors(Zc[:, jd[d]], Zrd[:, jd[d]], Zro[:, jo[o]], o, d) for o, d in ods]

    def od_solve(self, v_np, w4, ls, o, d, want_w):
        u = v_np + w4 * ls[self.net.a]
        Mv = np.exp(u)
        lu = self.net.tmpl.lu(Mv)
        e = np.zeros(self.net.L); e[d] = 1.0
        x = lu.solve(e)
        W = None
        if want_w:
            eo = np.zeros(self.net.L); eo[o] = 1.0
            W = lu.solve(eo, trans="T")
        return u, Mv, x, W

    def groups_of(self, ids):
        od = {}
        for r, i in enumerate(ids):
            od.setdefault((int(self.data.origin[i]), int(self.data.dest[i])), []).append(r)
        return list(od.items())

    def chunk(self, di, h, ids, need_grad=True, scale=1.0):
        """per-trip NLL; with need_grad accumulates d(sum_ok NLL * scale) into feature_weight.grad."""
        data, net = self.data, self.net
        with t.no_grad():
            v_np = self.v(di, h).numpy()
            vb = self.v(di, h, self.base_w).numpy()
        w4 = float(self.feature_weight[4])
        lub = net.tmpl.lu(np.exp(vb))
        items = self.groups_of(ids)
        nll = np.full(len(ids), np.nan)
        G = np.zeros(net.nT); G4 = 0.0
        for b0 in range(0, len(items), self.block):
            blk = items[b0:b0 + self.block]
            LS = self.ls_block(lub, [od for od, _ in blk])

            def one(j):
                (o, d), rows = blk[j]
                return self.od_solve(v_np, w4, LS[j], o, d, need_grad)
            if self.threads > 1 and len(blk) > 1:
                with ThreadPoolExecutor(self.threads) as ex:
                    res = list(ex.map(one, range(len(blk))))
            else:
                res = [one(j) for j in range(len(blk))]
            for j, ((o, d), rows) in enumerate(blk):
                u, Mv, x, W = res[j]
                self.stats["ods"] += 1
                if not (x[o] > 0 and np.isfinite(x[o])):
                    self.stats["bad"] += 1
                    continue
                lx = math.log(x[o])
                cnt = np.zeros(net.nT); n_ok = 0
                for r in rows:
                    i = ids[r]
                    tau = data.tau[data.tau_off[i]:data.tau_off[i + 1]]
                    val = -u[tau].sum() + lx
                    nll[r] = val
                    if np.isfinite(val) and val >= 0:
                        np.add.at(cnt, tau, 1.0); n_ok += 1
                if need_grad and n_ok:
                    g = -cnt + n_ok * (W[net.k] * x[net.a] / x[o]) * Mv
                    G += g; G4 += float(np.dot(g, LS[j][net.a]))
        if need_grad:
            with t.enable_grad():
                vt = self.v(di, h)
                surrogate = (t.tensor(G) * vt).sum() + G4 * self.feature_weight[4].double()
                (surrogate * scale).backward()
        return t.tensor(nll)

    @t.no_grad()
    def policies(self, di, h, ods):
        """yields ((o, d), u [nT], Mv [nT], x [L]) per OD (non-absorbing z, as RL)."""
        v_np = self.v(di, h).numpy(); vb = self.v(di, h, self.base_w).numpy()
        w4 = float(self.feature_weight[4])
        lub = self.net.tmpl.lu(np.exp(vb))
        for b0 in range(0, len(ods), self.block):
            blk = ods[b0:b0 + self.block]
            LS = self.ls_block(lub, blk)

            def one(j):
                o, d = blk[j]
                return self.od_solve(v_np, w4, LS[j], o, d, False)
            if self.threads > 1 and len(blk) > 1:
                with ThreadPoolExecutor(self.threads) as ex:
                    res = list(ex.map(one, range(len(blk))))
            else:
                res = [one(j) for j in range(len(blk))]
            for j, od in enumerate(blk):
                u, Mv, x, _ = res[j]
                yield od, u, Mv, x

    def param_groups(self, lr):
        return [{"params": [self.feature_weight], "lr": lr["sys"], "name": "sys"}]

    def project(self):
        pass

    def describe(self):
        w = self.feature_weight.detach().tolist()
        return f"w[tt,spd,turn,const,LS]=[{w[0]:+.4f},{w[1]:+.4f},{w[2]:+.4f},{w[3]:+.4f},{w[4]:+.4f}]"


# ============================================================ build / load
def rl_weights(path):
    ck = t.load(path, map_location="cpu", weights_only=False)
    return ck["model"]["feature_weight"].double().tolist()


def build(args, data):
    here = os.path.dirname(os.path.abspath(__file__))
    if args.model == "nrl":
        return NRL(data, threads=args.threads)
    if args.model == "rlls":
        base = args.ls_base if os.path.isabs(args.ls_base) else os.path.join(here, args.ls_base)
        return RLLS(data, rl_weights(base), threads=args.threads)
    raise ValueError(args.model)
