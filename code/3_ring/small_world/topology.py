import numpy as np

def ring_dist(n, L=1.0):
    idx = np.arange(n)
    raw = np.abs(idx[:, None] - idx[None, :])
    return (L / n) * np.minimum(raw, n - raw).astype(float)

def watts_strogatz(n, k, p, rng):
    """Symmetric 0/1 adjacency. k = neighbours per node (even). p = rewiring prob."""
    A = np.zeros((n, n), dtype=np.uint8)
    for s in range(1, k // 2 + 1):
        i = np.arange(n); A[i, (i + s) % n] = 1; A[(i + s) % n, i] = 1
    for s in range(1, k // 2 + 1):          # WS order: lap by lap
        for i in range(n):
            j = (i + s) % n
            if A[i, j] and rng.random() < p:
                free = np.flatnonzero((A[i] == 0) & (np.arange(n) != i))
                if free.size == 0:
                    continue
                new = rng.choice(free)
                A[i, j] = A[j, i] = 0
                A[i, new] = A[new, i] = 1
    return A

def clustering(A):
    A = A.astype(float); deg = A.sum(1)
    tri = np.diag(A @ A @ A) / 2
    return np.mean(np.where(deg > 1, tri / (deg * (deg - 1) / 2), 0))

def mean_path(A):
    n = len(A); tot = 0; cnt = 0
    for s in range(n):
        dist = -np.ones(n, int); dist[s] = 0; front = [s]
        while front:
            nxt = []
            for u in front:
                for v in np.flatnonzero(A[u]):
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1; nxt.append(v)
            front = nxt
        tot += dist[dist > 0].sum(); cnt += (dist > 0).sum()
    return tot / cnt

if __name__ == "__main__":
    n, k = 100, 10
    rng = np.random.default_rng(0)
    A0 = watts_strogatz(n, k, 0, rng); C0, L0 = clustering(A0), mean_path(A0)
    d = ring_dist(n)
    for p in [0, 0.001, 0.01, 0.03, 0.1, 0.3, 1.0]:
        Cs, Ls, ds = [], [], []
        for s in range(5):
            A = watts_strogatz(n, k, p, np.random.default_rng(s))
            assert (A == A.T).all() and A.sum() == n * k
            Cs.append(clustering(A)); Ls.append(mean_path(A)); ds.append(d[A > 0].mean())
        print(f"p={p:<6} C/C0={np.mean(Cs)/C0:.2f} L/L0={np.mean(Ls)/L0:.2f} mean edge length={np.mean(ds):.3f}")
