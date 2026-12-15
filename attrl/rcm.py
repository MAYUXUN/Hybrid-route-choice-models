"""
Sparse, large-network implementation of RL / ResDGCN-RL / Att-RL (SPAM dynamic graph).

Follows PD-100/rl_model.py (Ma & Seo) term by term, but never forms an L x L matrix:
  * utilities live on the transition list T = {(k,a): a in O(k)} (adj = 1 positions);
  * RL value function z_d = (I - M)^{-1} e_d by sparse LU (scipy SuperLU); trajectory NLL
        NLL = -sum_path u[k,a] + log z_d[o]                     (exactly as RLBase)
    gradient through the solve by the adjoint (transposed) solve;
  * ResDGCN residual  h <- h + [log2 - softplus(S h theta)] (.) adj  needs S h theta only on T,
    so theta is stored on the pairs (a',a) that can reach T. This is *exactly* the dense
    model: all other theta entries receive zero gradient and stay at their zero init.
  * Att-RL: S(t) = a ZF + b ZSin + g ZSout + delta A(t),
        A(t) = softmax_j( lam * LeakyReLU_0.2(cos(Q_i, K_j)) - lam_d * hop_ij ),
        Q = W_Q e^ + W_dq x(t), K = W_K e^ + W_dk x(t), x(t) = standardized TT/SPD of the
        current and previous hist_T-1 hours, e^ = LINE embedding, block-wise L2 normalised.
    Candidates j are restricted to hop_ij <= att_radius (PD-100 option --att-radius); with the
    learned distance penalty the excluded mass is negligible, and a dense L x L softmax is
    impossible at L ~ 21k.
"""
import math, os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import torch as t
import torch.nn as nn

LOG2 = math.log(2.0)
DT = t.float32


# ============================================================ data
class Data:
    def __init__(self, ddir):
        net = np.load(os.path.join(ddir, "net.npz"))
        self.L = int(net["L"])
        self.k = net["k"].astype(np.int64); self.a = net["a"].astype(np.int64)
        self.nT = len(self.k)
        self.turn = net["turn"].astype(np.float32); self.ut = net["ut"].astype(np.float32)
        self.length_m = net["length_m"]
        f = np.load(os.path.join(ddir, "feats.npz"))
        self.dates = [str(x) for x in f["dates"]]
        self.day = f["day"]
        self.TT = t.tensor(f["TT"])            # [nd, 24, L] minutes
        self.SPD = t.tensor(f["SPD"])          # [nd, 24, L] km/min
        tr_idx = np.flatnonzero(np.isin(self.day, f["train_days"]))
        self.train_date_idx = tr_idx
        tt, sd = self.TT[tr_idx], self.SPD[tr_idx]
        self.f_mu = (float(tt.mean()), float(sd.mean()))
        self.f_sd = (float(tt.std()) + 1e-6, float(sd.std()) + 1e-6)
        z = np.load(os.path.join(ddir, "trajs.npz"))
        self.seq, self.off = z["seq"].astype(np.int64), z["off"]
        self.date_idx, self.hour, self.split = z["date_idx"].astype(int), z["hour"].astype(int), z["split"]
        self.n = len(self.split)
        # transition id of every step: T sorted by (k, a)
        keys = self.k * self.L + self.a
        assert (np.diff(keys) > 0).all()
        n_step = np.diff(self.off) - 1
        first = np.repeat(self.off[:-1], n_step)
        within = np.arange(n_step.sum()) - np.repeat(np.r_[0, np.cumsum(n_step)[:-1]], n_step)
        frm, to = self.seq[first + within], self.seq[first + within + 1]
        tau = np.searchsorted(keys, frm * self.L + to)
        assert (keys[tau] == frm * self.L + to).all(), "trajectory uses a transition outside T"
        self.tau, self.tau_off = tau, np.r_[0, np.cumsum(n_step)]
        self.origin = self.seq[self.off[:-1]]
        self.dest = self.seq[self.off[1:] - 1]
        e = np.load(os.path.join(ddir, "line_emb.npz"))
        self.emb, self.dim_each = e["emb"], int(e["dim_each"])

    def groups(self, split, batch=1024, rng=None):
        """(date_idx, hour, traj ids) chunks; a (date,hour) group larger than batch is split."""
        idx = np.flatnonzero(self.split == split)
        key = self.date_idx[idx] * 24 + self.hour[idx]
        out = []
        for kk in np.unique(key):
            ids = idx[key == kk]
            if rng is not None:
                ids = rng.permutation(ids)
            nch = int(math.ceil(len(ids) / batch))
            for c in np.array_split(ids, nch):
                out.append((int(kk // 24), int(kk % 24), c))
        return out

    def hist_feat(self, di, h, T):
        """[L, 2T] standardized TT/SPD for hours h, h-1, ..., h-T+1 (previous calendar date
        across midnight, else hour 0 of the same date - as PD-100 _hist_feat)."""
        tts, sps = [], []
        for k in range(T):
            hh = h - k
            if hh >= 0:
                d_, h_ = di, hh
            elif di - 1 >= 0 and self.day[di - 1] == self.day[di] - 1:
                d_, h_ = di - 1, hh + 24
            else:
                d_, h_ = di, 0
            tts.append(self.TT[d_, h_]); sps.append(self.SPD[d_, h_])
        tt = (t.stack(tts, 1) - self.f_mu[0]) / self.f_sd[0]
        sd = (t.stack(sps, 1) - self.f_mu[1]) / self.f_sd[1]
        return t.cat([tt, sd], 1).to(DT)


# ============================================================ sparse building blocks
class GatherMulScatter(t.autograd.Function):
    """out[i_out] += x[i_x] * y[i_y]  (chunked; nothing big saved for backward)."""
    CHUNK = 2_000_000

    @staticmethod
    def forward(ctx, x, y, ix, iy, io, n_out):
        out = x.new_zeros(n_out)
        C = GatherMulScatter.CHUNK
        for s in range(0, len(io), C):
            out.index_add_(0, io[s:s + C], x[ix[s:s + C]] * y[iy[s:s + C]])
        ctx.save_for_backward(x, y)
        ctx.idx = (ix, iy, io)
        return out

    @staticmethod
    def backward(ctx, g):
        x, y = ctx.saved_tensors
        ix, iy, io = ctx.idx
        gx = t.zeros_like(x) if ctx.needs_input_grad[0] else None
        gy = t.zeros_like(y) if ctx.needs_input_grad[1] else None
        C = GatherMulScatter.CHUNK
        for s in range(0, len(io), C):
            gg = g[io[s:s + C]]
            if gx is not None:
                gx.index_add_(0, ix[s:s + C], gg * y[iy[s:s + C]])
            if gy is not None:
                gy.index_add_(0, iy[s:s + C], gg * x[ix[s:s + C]])
        return gx, gy, None, None, None, None


class PairDot(t.autograd.Function):
    """c[p] = <Q[i_p], K[j_p]> for candidate pairs (chunked)."""
    CHUNK = 200_000

    @staticmethod
    def forward(ctx, Q, K, ii, jj):
        out = Q.new_empty(len(ii))
        C = PairDot.CHUNK
        for s in range(0, len(ii), C):
            out[s:s + C] = (Q[ii[s:s + C]] * K[jj[s:s + C]]).sum(1)
        ctx.save_for_backward(Q, K)
        ctx.idx = (ii, jj)
        return out

    @staticmethod
    def backward(ctx, g):
        Q, K = ctx.saved_tensors
        ii, jj = ctx.idx
        gQ, gK = t.zeros_like(Q), t.zeros_like(K)
        C = PairDot.CHUNK
        for s in range(0, len(ii), C):
            gg = g[s:s + C, None]
            gQ.index_add_(0, ii[s:s + C], gg * K[jj[s:s + C]])
            gK.index_add_(0, jj[s:s + C], gg * Q[ii[s:s + C]])
        return gQ, gK, None, None


class RLValue(t.autograd.Function):
    """log z_d[o] for trajectory pairs, z_d = (I - M)^{-1} e_d, M = exp(u) on T.

    Returns (logx [n_pairs], ) ; non-positive / non-finite z -> nan (caller drops them).
    Backward: d log x_p / d M_kj = w_p[k] x_p[j] / x_p[o_p],  w_p = (I-M)^{-T} e_{o_p}.
    """

    @staticmethod
    def forward(ctx, u, net, o_u, d_u, o_inv, d_inv, need_grad):
        L = net.L
        Mv = np.exp(u.detach().double().numpy())
        B = (sp.identity(L, format="csc")
             - sp.csc_matrix((Mv, (net.k, net.a)), shape=(L, L))).tocsc()
        lu = spl.splu(B, permc_spec="COLAMD")
        R = np.zeros((L, len(d_u))); R[d_u, np.arange(len(d_u))] = 1.0
        X = lu.solve(R)                                           # [L, nD]
        x = X[o_u[o_inv], d_inv]
        ok = np.isfinite(x) & (x > 0)
        logx = np.full(len(x), np.nan); logx[ok] = np.log(x[ok])
        if need_grad:
            ctx.lu, ctx.X, ctx.Mv, ctx.net = lu, X, Mv, net
            ctx.o_u, ctx.o_inv, ctx.d_inv, ctx.x, ctx.ok = o_u, o_inv, d_inv, x, ok
        return t.tensor(logx, dtype=u.dtype)

    @staticmethod
    def backward(ctx, g):
        net, L = ctx.net, ctx.net.L
        g = g.double().numpy()
        coef = np.where(ctx.ok, g / np.where(ctx.ok, ctx.x, 1.0), 0.0)     # dloss/dlogx / x
        R = np.zeros((L, len(ctx.o_u))); R[ctx.o_u, np.arange(len(ctx.o_u))] = 1.0
        W = ctx.lu.solve(R, trans="T")                                    # [L, nO]
        gM = np.zeros(net.nT)
        C = 256
        for s in range(0, len(coef), C):
            sl = slice(s, s + C)
            Wp = W[:, ctx.o_inv[sl]]                                      # [L, c]
            Xp = ctx.X[:, ctx.d_inv[sl]] * coef[sl][None, :]
            gM += np.einsum("ij,ij->i", Wp[net.k], Xp[net.a])
        gu = gM * ctx.Mv
        return t.tensor(gu, dtype=DT), None, None, None, None, None, None


def solve_dest(u, net, dests):
    """z columns for destinations (no grad): returns (Mv [nT], X [L, nD])."""
    L = net.L
    Mv = np.exp(u.detach().double().numpy())
    B = (sp.identity(L, format="csc") - sp.csc_matrix((Mv, (net.k, net.a)), shape=(L, L))).tocsc()
    lu = spl.splu(B, permc_spec="COLAMD")
    R = np.zeros((L, len(dests))); R[dests, np.arange(len(dests))] = 1.0
    return Mv, lu.solve(R)


# ============================================================ graphs
def sym_norm(X):
    """D^{-1/2} (X + I) D^{-1/2} (X symmetric, sparse) -> csr."""
    X = (X + sp.identity(X.shape[0])).tocsr()
    d = np.asarray(X.sum(1)).ravel()
    s = sp.diags(1.0 / np.sqrt(np.maximum(d, 1e-12)))
    return (s @ X @ s).tocsr()


def fixed_graphs(net):
    L = net.L
    A = sp.csr_matrix((np.ones(net.nT), (net.k, net.a)), shape=(L, L))
    Asym = ((A + A.T) > 0).astype(float)
    return sym_norm(Asym), sym_norm(A @ A.T), sym_norm(A.T @ A), Asym


def hop_pairs(Asym, R):
    """All (i, j, hop) with hop(i,j) <= R in the symmetrised link graph (including i == j)."""
    L = Asym.shape[0]
    reach = sp.identity(L, format="csr", dtype=bool)
    hop = sp.identity(L, format="csr", dtype=np.int8) * 0
    rows, cols, hops = [np.arange(L)], [np.arange(L)], [np.zeros(L, np.int8)]
    frontier = reach
    Ab = Asym.astype(bool).tocsr()
    for r in range(1, R + 1):
        nxt = (frontier @ Ab).astype(bool)
        new = (nxt - nxt.multiply(reach)).tocoo()
        new = sp.coo_matrix((np.ones(len(new.row), bool), (new.row, new.col)), shape=(L, L))
        rows.append(new.row); cols.append(new.col); hops.append(np.full(len(new.row), r, np.int8))
        reach = (reach + new.tocsr()).astype(bool)
        frontier = new.tocsr()
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(hops)


# ============================================================ models
class RL(nn.Module):
    """u[k,a] = w0 TT[a] + w1 SPD[a] + w2 turn[k,a] + w3 - 20 ut[k,a]   (PD-100 RecursiveLogit)."""
    clamp = False

    def __init__(self, net, w_init=(-1.0, 0.0, 0.0, -1.0)):
        super().__init__()
        self.net = net
        self.feature_weight = nn.Parameter(t.tensor(w_init, dtype=DT))
        self.register_buffer("a_idx", t.tensor(net.a))
        self.register_buffer("turn", t.tensor(net.turn))
        self.register_buffer("ut", t.tensor(net.ut))

    def base_utility(self, di, h):
        w = self.feature_weight
        tt = self.net.TT[di, h][self.a_idx]
        spd = self.net.SPD[di, h][self.a_idx]
        return w[0] * tt + w[1] * spd + w[2] * self.turn + w[3] - 20.0 * self.ut

    def utility(self, di, h):
        return self.base_utility(di, h)

    def param_groups(self, lr):
        return [{"params": list(self.parameters()), "lr": lr["sys"], "name": "sys"}]

    def project(self):
        pass

    def describe(self):
        w = self.feature_weight.detach().tolist()
        return f"w[tt,spd,turn,const]=[{w[0]:+.4f},{w[1]:+.4f},{w[2]:+.4f},{w[3]:+.4f}]"


class ResDGCN(RL):
    """ResDGCN-RL: S = a ZF + b ZSin + g ZSout, h^m = h^{m-1} + [log2 - softplus(S h theta_m)] (.) adj."""
    clamp = True

    def __init__(self, net, M=2, w_init=(-1.0, 0.0, 0.0, -1.0), extra_pairs=None, use_fixed=True):
        super().__init__(net, w_init)
        L, nT = net.L, net.nT
        ZF, ZSi, ZSo, Asym = fixed_graphs(net)
        self.Asym = Asym
        self.use_fixed = use_fixed
        # support Omega of S: union of fixed graphs (+ attention candidates)
        pat = (abs(ZF) + abs(ZSi) + abs(ZSo)).tocoo() if use_fixed else sp.coo_matrix((L, L))
        ri, ci = pat.row.astype(np.int64), pat.col.astype(np.int64)
        if extra_pairs is not None:
            ri, ci = np.r_[ri, extra_pairs[0]], np.r_[ci, extra_pairs[1]]
        okey = np.unique(ri * L + ci)
        self.om_r, self.om_c = okey // L, okey % L
        nO = len(okey)
        def on_omega(Z):                      # entries of Z outside Omega are dropped (use_fixed=False)
            Z = Z.tocoo(); v = np.zeros(nO)
            key = Z.row.astype(np.int64) * L + Z.col
            pos = np.minimum(np.searchsorted(okey, key), nO - 1); hit = okey[pos] == key
            v[pos[hit]] = Z.data[hit]
            return t.tensor(v, dtype=DT)
        self.register_buffer("zF", on_omega(ZF)); self.register_buffer("zSi", on_omega(ZSi))
        self.register_buffer("zSo", on_omega(ZSo))
        self.okey = okey
        # contraction 1: SH[(k,a')] = sum_{k'} S[k,k'] h[(k',a')]
        tstart = np.searchsorted(net.k, np.arange(L + 1))                 # T is sorted by k
        deg = np.diff(tstart)
        n1 = deg[self.om_c]
        om_idx = np.repeat(np.arange(nO), n1)
        tau_in = np.repeat(tstart[self.om_c] - np.r_[0, np.cumsum(n1)[:-1]], n1) + np.arange(n1.sum())
        qkey = self.om_r[om_idx] * L + net.a[tau_in]
        quniq, q_idx = np.unique(qkey, return_inverse=True)
        self.nQ = len(quniq)
        # contraction 2: X[(k,a)] = sum_{a'} SH[(k,a')] theta[(a',a)]
        qk, qa = quniq // L, quniq % L
        n2 = deg[qk]
        q2 = np.repeat(np.arange(self.nQ), n2)
        tau_out = np.repeat(tstart[qk] - np.r_[0, np.cumsum(n2)[:-1]], n2) + np.arange(n2.sum())
        pkey = qa[q2] * L + net.a[tau_out]
        puniq, p_idx = np.unique(pkey, return_inverse=True)
        self.nP = len(puniq)
        self.register_buffer("c1_om", t.tensor(om_idx)); self.register_buffer("c1_tau", t.tensor(tau_in))
        self.register_buffer("c1_q", t.tensor(q_idx))
        self.register_buffer("c2_q", t.tensor(q2)); self.register_buffer("c2_p", t.tensor(p_idx))
        self.register_buffer("c2_tau", t.tensor(tau_out))
        self.M = M
        self.theta_layers = nn.ParameterList([nn.Parameter(t.zeros(self.nP, dtype=DT)) for _ in range(M)])
        self.raw_alpha = nn.Parameter(t.tensor(1.0)); self.raw_beta = nn.Parameter(t.tensor(1.0))
        self.raw_gamma = nn.Parameter(t.tensor(1.0))
        self.sizes = dict(omega=nO, Q=self.nQ, theta_per_layer=self.nP, c1=len(om_idx), c2=len(q2))

    def S_values(self, di, h):
        if not self.use_fixed:
            return t.zeros(len(self.okey), dtype=DT)
        return self.raw_alpha * self.zF + self.raw_beta * self.zSi + self.raw_gamma * self.zSo

    def utility(self, di, h):
        v = self.base_utility(di, h)
        S = self.S_values(di, h)
        hh = v
        for th in self.theta_layers:
            SH = GatherMulScatter.apply(S, hh, self.c1_om, self.c1_tau, self.c1_q, self.nQ)
            x = GatherMulScatter.apply(SH, th, self.c2_q, self.c2_p, self.c2_tau, self.net.nT)
            hh = hh + (LOG2 - nn.functional.softplus(x))
        return hh.clamp(max=0.0)

    def param_groups(self, lr):
        sys_p = [self.feature_weight, self.raw_alpha, self.raw_beta, self.raw_gamma]
        return [{"params": sys_p, "lr": lr["sys"], "name": "sys"},
                {"params": list(self.theta_layers), "lr": lr["theta"], "name": "theta"}]

    def describe(self):
        return (super().describe() + f" abg=[{float(self.raw_alpha):+.3f},{float(self.raw_beta):+.3f},"
                f"{float(self.raw_gamma):+.3f}] |theta|={float(sum(p.norm() ** 2 for p in self.theta_layers)) ** 0.5:.4f}")


class ResRL(ResDGCN):
    """Res-RL (PD-100 ResRecursiveLogit): h^m = h^{m-1} + [log2 - softplus(h^{m-1} theta_m)] (.) adj,
    i.e. ResDGCN with S = I (no propagation, no alpha/beta/gamma).
    h is masked to adj, so x[k,a] = sum_{a' in O(k)} h[k,a'] theta[a',a]: theta lives only on pairs of
    exits (a', a) of a common link k, shared by every approach k into that node. Exactly the dense model."""

    def __init__(self, net, M=2, w_init=(-1.0, 0.0, 0.0, -1.0)):
        diag = np.arange(net.L)
        super().__init__(net, M=M, w_init=w_init, extra_pairs=(diag, diag), use_fixed=False)
        del self.raw_alpha, self.raw_beta, self.raw_gamma
        self.register_buffer("s_one", t.ones(len(self.okey), dtype=DT))

    def S_values(self, di, h):
        return self.s_one

    def param_groups(self, lr):
        return [{"params": [self.feature_weight], "lr": lr["sys"], "name": "sys"},
                {"params": list(self.theta_layers), "lr": lr["theta"], "name": "theta"}]

    def describe(self):
        return (RL.describe(self) +
                f" |theta|={float(sum(p.norm() ** 2 for p in self.theta_layers)) ** 0.5:.4f}")


def abg_from_state(sd):
    """(alpha, beta, gamma) of a ResDGCN-RL state dict: ResDGCNSum3 (abg_logit) or the free raw_alpha/beta/gamma."""
    if "abg_logit" in sd:
        l = sd["abg_logit"].double()
        return tuple(float(x) for x in 3.0 * t.softmax(t.cat([l, l.new_zeros(1)]), 0))
    return tuple(float(sd[k]) for k in ("raw_alpha", "raw_beta", "raw_gamma"))


def abg_delta(logits, cov):
    """alpha, beta, gamma = 3 softmax(l_a, l_b, 0) and their delta-method covariance from cov(l_a, l_b) (2x2)."""
    l = np.r_[np.asarray(logits, float), 0.0]
    p = np.exp(l - l.max()); p /= p.sum()
    J = 3.0 * (np.diag(p) - np.outer(p, p))[:, :2]           # d(3 p_i) / d l_j, j = a, b
    return 3.0 * p, J @ np.asarray(cov, float) @ J.T


class ResDGCNSum3(ResDGCN):
    """ResDGCN-RL with alpha, beta, gamma >= 0 and alpha + beta + gamma = 3 (user 12-15: fixes the scale of S, which
    otherwise trades off against theta: (c a, c b, c g, theta / c) gives the same utility for every layer).
    (alpha, beta, gamma) = 3 softmax(l_a, l_b, 0); abg_logit = (l_a, l_b), init 0 -> alpha = beta = gamma = 1."""

    def __init__(self, net, M=2, w_init=(-1.0, 0.0, 0.0, -1.0)):
        super().__init__(net, M=M, w_init=w_init)
        del self.raw_alpha, self.raw_beta, self.raw_gamma
        self.abg_logit = nn.Parameter(t.zeros(2, dtype=DT))

    def abg(self):
        return 3.0 * t.softmax(t.cat([self.abg_logit, self.abg_logit.new_zeros(1)]), 0)

    def S_values(self, di, h):
        a = self.abg()
        return a[0] * self.zF + a[1] * self.zSi + a[2] * self.zSo

    def param_groups(self, lr):
        return [{"params": [self.feature_weight, self.abg_logit], "lr": lr["sys"], "name": "sys"},
                {"params": list(self.theta_layers), "lr": lr["theta"], "name": "theta"}]

    def describe(self):
        a = self.abg().detach().tolist()
        return (RL.describe(self) + f" abg=[{a[0]:+.3f},{a[1]:+.3f},{a[2]:+.3f}] (sum 3)"
                f" |theta|={float(sum(p.norm() ** 2 for p in self.theta_layers)) ** 0.5:.4f}")


class AttRL(ResDGCN):
    """Att-RL (SPAM): S(t) = [a ZF + b ZSin + g ZSout] + delta * A(t)   (PD-100 att_resdgcn_rl3, dyn spam)."""

    def __init__(self, net, M=2, w_init=(-1.0, 0.0, 0.0, -1.0), att_radius=3, att_dim=128, hist_T=12,
                 lam=5.0, dist_decay=1.5, use_fixed=True, seed=42):
        L = net.L
        _, _, _, Asym = fixed_graphs(net)
        ci, cj, hop = hop_pairs(Asym, att_radius)
        super().__init__(net, M, w_init, extra_pairs=(ci.astype(np.int64), cj.astype(np.int64)), use_fixed=use_fixed)
        self.register_buffer("ci", t.tensor(ci.astype(np.int64))); self.register_buffer("cj", t.tensor(cj.astype(np.int64)))
        self.register_buffer("hop", t.tensor(hop.astype(np.float32)))
        self.register_buffer("c_om", t.tensor(np.searchsorted(self.okey, ci.astype(np.int64) * L + cj)))
        self.hist_T, self.att_dim = hist_T, att_dim
        emb = t.tensor(net.emb)
        de = net.dim_each
        emb = t.cat([b / b.norm(dim=1, keepdim=True).clamp_min(1e-12) for b in emb.split(de, 1)], 1)
        self.register_buffer("emb", emb)
        g = t.Generator().manual_seed(seed)
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        t.manual_seed(seed)
        self.WQ, self.WK = lin(emb.shape[1], att_dim), lin(emb.shape[1], att_dim)
        if hist_T > 0:
            self.W_dq, self.W_dk = lin(2 * hist_T, att_dim), lin(2 * hist_T, att_dim)
        self.lam = lam                                                       # --gamma-init 5 --gamma-fixed
        self.w_dist = nn.Parameter(t.tensor(math.log(math.expm1(dist_decay))))
        self.delta = nn.Parameter(t.tensor([0.0 if use_fixed else 1.0]))
        self.sizes.update(cand=len(ci), cand_per_row=len(ci) / L)

    def attention(self, di, h):
        Q, K = self.WQ(self.emb), self.WK(self.emb)
        if self.hist_T > 0:
            x = self.net.hist_feat(di, h, self.hist_T)
            Q, K = Q + self.W_dq(x), K + self.W_dk(x)
        Q, K = nn.functional.normalize(Q, dim=-1), nn.functional.normalize(K, dim=-1)
        c = PairDot.apply(Q, K, self.ci, self.cj)
        s = self.lam * nn.functional.leaky_relu(c, 0.2) - nn.functional.softplus(self.w_dist) * self.hop
        L = self.net.L
        mx = t.full((L,), -1e30, dtype=DT).scatter_reduce(0, self.ci, s.detach(), "amax")
        ex = t.exp(s - mx[self.ci])
        den = t.zeros(L, dtype=DT).index_add(0, self.ci, ex)
        return ex / den[self.ci]

    def S_values(self, di, h):
        S = super().S_values(di, h)
        A = self.attention(di, h)
        return S.index_add(0, self.c_om, self.delta * A)

    def param_groups(self, lr):
        att = [self.WQ.weight, self.WK.weight, self.w_dist] + (
            [self.W_dq.weight, self.W_dk.weight] if self.hist_T > 0 else [])
        sys_p = [self.feature_weight, self.raw_alpha, self.raw_beta, self.raw_gamma]
        return [{"params": sys_p, "lr": lr["sys"], "name": "sys"},
                {"params": list(self.theta_layers), "lr": lr["theta"], "name": "theta"},
                {"params": [self.delta], "lr": lr["gate"], "name": "gate"},
                {"params": att, "lr": lr["att"], "name": "att"}]

    @t.no_grad()
    def project(self):
        self.delta.clamp_(min=0.0)

    def describe(self):
        return (super().describe() + f" delta={float(self.delta):.4f}"
                f" lam_d={float(nn.functional.softplus(self.w_dist)):.3f}")


# ============================================================ likelihood
def chunk_nll(model, data, di, h, ids, need_grad=True):
    """Per-trajectory NLL for trajectories `ids` of one (date, hour) group."""
    u = model.utility(di, h)
    o, d = data.origin[ids], data.dest[ids]
    o_u, o_inv = np.unique(o, return_inverse=True)
    d_u, d_inv = np.unique(d, return_inverse=True)
    logx = RLValue.apply(u, data, o_u, d_u, o_inv, d_inv, need_grad)
    lens = data.tau_off[ids + 1] - data.tau_off[ids]
    taus = np.concatenate([data.tau[data.tau_off[i]:data.tau_off[i + 1]] for i in ids])
    seg = np.repeat(np.arange(len(ids)), lens)
    edge = t.zeros(len(ids), dtype=DT).index_add(0, t.tensor(seg), u[t.tensor(taus)])
    return -edge + logx
