"""
Phase 11 W1 - classical state-estimation filters (S-run, CPU). Textbook algorithms written here in numpy; simulated input
with known ground truth (seeded). value = 1 - error(filter) / error(simple reference); pass: finite and value > 0.05.
  pf             FU02 Particle Filter (bootstrap, systematic resampling): range-bearing landmark localisation; ref = dead reckoning
  complementary  FU03 Complementary filter; madgwick FU04 (IMU gradient-descent form); mahony FU05 (PI on SO(3)):
                 roll/pitch from a simulated 100 Hz IMU (gyro bias + noise, accelerometer noise + manoeuvres); ref = gyro integration
  imm            FU06 IMM (CV + two coordinated-turn models); ref = single constant-velocity Kalman filter
  ci             FU07 Covariance Intersection of two estimates with unknown correlation; ref = naive (independent) fusion,
                 error = |mean NEES / dim - 1| clipped below at 0 for conservative results (inconsistency)
"""
import argparse
import numpy as np
import p2common as P


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pf(rng, ex):
    L = rng.uniform(-20, 20, (12, 2)); N = 1000; dt = 0.1; T = 600
    x = np.zeros(3); dr = x.copy(); p = np.tile(x, (N, 1)); w = np.ones(N) / N; e, ed = [], []
    for t in range(T):
        v, om = 1.5, 0.25 * np.sin(t / 40)
        x = x + dt * np.array([v * np.cos(x[2]), v * np.sin(x[2]), om])
        vm, omm = v * 1.05 + rng.normal(0, .1), om + 0.02 + rng.normal(0, .03)
        dr = dr + dt * np.array([vm * np.cos(dr[2]), vm * np.sin(dr[2]), omm])
        vn, on = vm + rng.normal(0, .2, N), omm + rng.normal(0, .08, N)
        p += dt * np.stack([vn * np.cos(p[:, 2]), vn * np.sin(p[:, 2]), on], 1)
        if t % 5 == 0:
            d = L - x[:2]; vis = np.hypot(*d.T) < 15
            if vis.any():
                r = np.hypot(*d[vis].T) + rng.normal(0, .2, vis.sum()); b = wrap(np.arctan2(d[vis, 1], d[vis, 0]) - x[2] + rng.normal(0, .03, vis.sum()))
                q = L[vis][None] - p[:, None, :2]
                er = np.hypot(q[..., 0], q[..., 1]) - r; eb = wrap(np.arctan2(q[..., 1], q[..., 0]) - p[:, 2:3] - b)
                lw = -(er ** 2 / (2 * .3 ** 2) + eb ** 2 / (2 * .05 ** 2)).sum(1) + np.log(w + 1e-300)
                w = np.exp(lw - lw.max()); w /= w.sum()
                if 1 / (w ** 2).sum() < N / 2:
                    i = np.searchsorted(np.cumsum(w), (np.arange(N) + rng.uniform()) / N).clip(0, N - 1); p = p[i]; w[:] = 1 / N
        e.append(np.hypot(*(w @ p[:, :2] - x[:2]))); ed.append(np.hypot(*(dr[:2] - x[:2])))
    ex.update(rmse_m=float(np.sqrt(np.mean(np.square(e)))), ref_rmse_m=float(np.sqrt(np.mean(np.square(ed)))))
    return ex["rmse_m"], ex["ref_rmse_m"]


def qmul(a, b):
    w, x, y, z = a; W, X, Y, Z = b
    return np.array([w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W])


def grav(q):
    w, x, y, z = q
    return np.array([2 * (x * z - w * y), 2 * (w * x + y * z), w * w - x * x - y * y + z * z])


def attitude(kind, rng, ex):
    dt, T = .01, 12000
    q = np.array([1., 0, 0, 0]); qe = q.copy(); qg = q.copy(); I = np.zeros(3); bias = rng.normal(0, .02, 3)
    roll = pitch = 0.; e, eg = [], []
    ph = rng.uniform(0, 6, 3)
    for t in range(T):
        om = .5 * np.sin(np.array([.31, .23, .17]) * t * dt * 2 + ph)
        q = q + .5 * dt * qmul(q, np.r_[0, om]); q /= np.linalg.norm(q)
        g = grav(q); lin = .05 * np.sin(t * dt * np.array([3., 2.3, 1.7]))
        gy = om + bias + rng.normal(0, .01, 3); ac = g + lin + rng.normal(0, .03, 3); an = ac / np.linalg.norm(ac)
        qg = qg + .5 * dt * qmul(qg, np.r_[0, gy]); qg /= np.linalg.norm(qg)
        if kind == "complementary":
            r_, p_ = roll, pitch
            roll += dt * (gy[0] + np.tan(p_) * (np.sin(r_) * gy[1] + np.cos(r_) * gy[2])); pitch += dt * (np.cos(r_) * gy[1] - np.sin(r_) * gy[2])
            ar, ap = np.arctan2(an[1], an[2]), np.arctan2(-an[0], np.hypot(an[1], an[2])); a = .99
            roll = wrap(roll + (1 - a) * wrap(ar - roll)); pitch = a * pitch + (1 - a) * ap
            ge = np.array([-np.sin(pitch), np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch)])
        else:
            if kind == "madgwick":
                w, x, y, z = qe
                f = np.array([2*(x*z-w*y)-an[0], 2*(w*x+y*z)-an[1], 2*(.5-x*x-y*y)-an[2]])
                J = np.array([[-2*y, 2*z, -2*w, 2*x], [2*x, 2*w, 2*z, 2*y], [0, -4*x, -4*y, 0]])
                s = J.T @ f; s /= np.linalg.norm(s) + 1e-12
                qe = qe + dt * (.5 * qmul(qe, np.r_[0, gy]) - .04 * s)
            else:
                er = np.cross(an, grav(qe)); I = I + er * dt * .1
                qe = qe + .5 * dt * qmul(qe, np.r_[0, gy + 1.0 * er + I])
            qe /= np.linalg.norm(qe); ge = grav(qe)
        if t > 1000:
            e.append(np.degrees(np.arccos(np.clip(ge @ g, -1, 1)))); eg.append(np.degrees(np.arccos(np.clip(grav(qg) @ g, -1, 1))))
    ex.update(tilt_rmse_deg=float(np.sqrt(np.mean(np.square(e)))), ref_tilt_rmse_deg=float(np.sqrt(np.mean(np.square(eg)))))
    return ex["tilt_rmse_deg"], ex["ref_tilt_rmse_deg"]


def imm(rng, ex):
    dt = 1.0; H = np.array([[1, 0, 0, 0], [0, 0, 1, 0.]]); Rm = 25 * np.eye(2)

    def F(w):
        if abs(w) < 1e-9:
            return np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1.]])
        s, c = np.sin(w * dt), np.cos(w * dt)
        return np.array([[1, s/w, 0, -(1-c)/w], [0, c, 0, -s], [0, (1-c)/w, 1, s/w], [0, s, 0, c]])
    G = np.array([[.5, 0], [1, 0], [0, .5], [0, 1]]); W = .15; Fs = [F(0), F(W), F(-W)]; q = [.05, .3, .3]
    Pi = np.full((3, 3), .025) + np.eye(3) * .925
    e, e0 = [], []
    for run in range(20):
        x = np.array([0, 15, 0, 5.]); xs = [x + rng.normal(0, [5, 1, 5, 1]) for _ in range(3)]; Ps = [np.diag([25, 4, 25, 4.])] * 3; mu = np.ones(3) / 3
        k, K = xs[0].copy(), Ps[0].copy()
        for t in range(120):
            m = 0 if (t // 20) % 2 == 0 else (1 if (t // 40) % 2 else 2)
            x = Fs[m] @ x + G @ rng.normal(0, .05, 2); z = H @ x + rng.normal(0, 5, 2)
            c = Pi.T @ mu; mix = Pi * mu[:, None] / c[None]
            x0 = [sum(mix[i, j] * xs[i] for i in range(3)) for j in range(3)]
            P0 = [sum(mix[i, j] * (Ps[i] + np.outer(xs[i] - x0[j], xs[i] - x0[j])) for i in range(3)) for j in range(3)]
            lk = np.zeros(3)
            for j in range(3):
                xp = Fs[j] @ x0[j]; Pp = Fs[j] @ P0[j] @ Fs[j].T + q[j] * G @ G.T; S = H @ Pp @ H.T + Rm; y = z - H @ xp; Kk = Pp @ H.T @ np.linalg.inv(S)
                xs[j] = xp + Kk @ y; Ps[j] = (np.eye(4) - Kk @ H) @ Pp; lk[j] = np.exp(-.5 * y @ np.linalg.solve(S, y)) / np.sqrt(np.linalg.det(2 * np.pi * S)) + 1e-300
            mu = c * lk; mu /= mu.sum(); est = sum(mu[j] * xs[j] for j in range(3))
            xp = Fs[0] @ k; Pp = Fs[0] @ K @ Fs[0].T + .3 * G @ G.T; Kk = Pp @ H.T @ np.linalg.inv(H @ Pp @ H.T + Rm); k = xp + Kk @ (z - H @ xp); K = (np.eye(4) - Kk @ H) @ Pp
            e.append(((est - x)[[0, 2]] ** 2).sum()); e0.append(((k - x)[[0, 2]] ** 2).sum())
    ex.update(pos_rmse_m=float(np.sqrt(np.mean(e))), ref_pos_rmse_m=float(np.sqrt(np.mean(e0))))
    return ex["pos_rmse_m"], ex["ref_pos_rmse_m"]


def ci(rng, ex):
    A, B = np.array([[2, .6], [.6, 1.]]), np.array([[1., -.3], [-.3, 2.5]]); La, Lb = np.linalg.cholesky(A), np.linalg.cholesky(B)
    iA, iB = np.linalg.inv(A), np.linalg.inv(B); ws = np.linspace(0, 1, 201); w = min(ws, key=lambda w: np.trace(np.linalg.inv(w * iA + (1 - w) * iB)))
    Pc = np.linalg.inv(w * iA + (1 - w) * iB); Pn = np.linalg.inv(iA + iB); nc, nn, se_c, se_a, se_b = [], [], [], [], []
    for _ in range(20000):
        u = rng.normal(size=2); r = .9
        ea = La @ (np.sqrt(r) * u + np.sqrt(1 - r) * rng.normal(size=2)); eb = Lb @ (np.sqrt(r) * u + np.sqrt(1 - r) * rng.normal(size=2))
        c = Pc @ (w * iA @ ea + (1 - w) * iB @ eb); n = Pn @ (iA @ ea + iB @ eb)
        nc.append(c @ np.linalg.solve(Pc, c)); nn.append(n @ np.linalg.solve(Pn, n)); se_c.append(c @ c); se_a.append(ea @ ea); se_b.append(eb @ eb)
    ex.update(nees_ci=float(np.mean(nc) / 2), nees_naive=float(np.mean(nn) / 2), mse_ci=float(np.mean(se_c)), mse_a=float(np.mean(se_a)), mse_b=float(np.mean(se_b)), omega=float(w))
    return max(0., ex["nees_ci"] - 1), max(1e-9, ex["nees_naive"] - 1)


FN = {"pf": pf, "imm": imm, "ci": ci, **{k: (lambda r, e, k=k: attitude(k, r, e)) for k in ("complementary", "madgwick", "mahony")}}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(FN)); ap.add_argument("--name", required=True); a = ap.parse_args()

    def body(job):
        out = []
        for _ in range(2):                      # same seed twice: output must repeat
            ex = {}; out.append(FN[a.model](np.random.RandomState(P.SEED), ex))
        job.extra(**ex, seed=P.SEED, repeat_identical=out[0] == out[1], data="simulated, known ground truth")
        ok = out[0] == out[1] and np.isfinite(out[0]).all()
        job.finish(1 - out[0][0] / out[0][1], "ok" if ok else "fail", "" if ok else "not_repeatable_or_nan")
    P.run_guarded(lambda: P.Job(a.name, "FUSION", "S-run", "skill_vs_simple_ref", baseline=0., criteria={"metric_min": .05}), body)
