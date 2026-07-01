import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, rankdata, pearsonr
from scipy.stats import norm as sp_norm
import warnings, os, time, multiprocessing

warnings.filterwarnings('ignore')

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DPI   = 300
RNG_SEED   = 2024

N_SIM    = [40, 60, 100]
N_SCAN_A = [10, 15, 20, 30, 40, 60, 80, 100]

# Colorblind-safe palette (Wong 2011)
C_BLUE   = '#0072B2'
C_GREEN  = '#009E73'
C_RED    = '#D55E00'
C_YELLOW = '#E69F00'
C_SKY    = '#56B4E9'
C_PURPLE = '#CC79A7'
C_BLACK  = '#000000'

ARCH_COLORS     = {'unified_flow': C_BLUE,  'modular_flow': C_GREEN,
                   'fragmented_flow': C_RED}
ARCH_MARKERS    = {'unified_flow': 'o', 'modular_flow': 's',
                   'fragmented_flow': '^'}
ARCH_LINESTYLES = {'unified_flow': '-', 'modular_flow': '--',
                   'fragmented_flow': '-.'}
ARCH_FULLNAMES  = {
    'unified_flow':    'Archetype I — Unified Flow (TCI≈0.80)',
    'modular_flow':    'Archetype II — Modular Flow (TCI≈0.60)',
    'fragmented_flow': 'Archetype III — Fragmented Flow (TCI≈0.39)',
}


# ============================================================
# Publication figure style
# ============================================================

def set_pub_style():
    plt.rcParams.update({
        'font.family':          'serif',
        'font.serif':           ['Times New Roman', 'DejaVu Serif', 'Georgia'],
        'font.size':            9,
        'axes.titlesize':       10,
        'axes.titleweight':     'bold',
        'axes.labelsize':       9,
        'axes.labelweight':     'bold',
        'xtick.labelsize':      8,
        'ytick.labelsize':      8,
        'legend.fontsize':      7.5,
        'legend.title_fontsize':8,
        'figure.titlesize':     10,
        'axes.linewidth':       0.8,
        'axes.spines.top':      False,
        'axes.spines.right':    False,
        'axes.unicode_minus':   False,
        'xtick.direction':      'out',
        'ytick.direction':      'out',
        'xtick.major.width':    0.8,
        'ytick.major.width':    0.8,
        'xtick.major.size':     3.5,
        'ytick.major.size':     3.5,
        'axes.grid':            True,
        'grid.alpha':           0.22,
        'grid.linewidth':       0.5,
        'grid.linestyle':       ':',
        'lines.linewidth':      1.5,
        'lines.markersize':     5,
        'figure.dpi':           150,
        'savefig.dpi':          300,
        'savefig.bbox':         'tight',
        'savefig.facecolor':    'white',
        'legend.framealpha':    0.95,
        'legend.edgecolor':     '0.70',
        'legend.borderpad':     0.45,
        'legend.handlelength':  1.8,
    })


def _panel(ax, letter, x=-0.15, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top', ha='left')


# ============================================================
# Core mathematical functions
# ============================================================

def random_perm(n, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.permutation(n).astype(int) + 1


def _safe_entropy(probs):
    mask = probs > 0
    if not np.any(mask):
        return 0.0
    return float(-np.sum(probs[mask] * np.log(probs[mask])))


def cycle_decomp(p):
    vis, cycs = set(), []
    for i in range(1, len(p) + 1):
        if i not in vis:
            c, j = [], i
            while j not in vis:
                vis.add(j); c.append(j); j = p[j - 1]
            if len(c) > 1:
                cycs.append(c)
    return cycs


def count_all_cycles(p):
    n = len(p); vis = [False] * n; c = 0
    for i in range(n):
        if not vis[i]:
            c += 1; j = i
            while not vis[j]:
                vis[j] = True; j = p[j] - 1
    return c


def compute_TCI(cycs, nf, n):
    if n <= 1: return 0.0
    lengths = [len(c) for c in cycs]
    if not lengths: return 0.0
    total_moved = sum(lengths)
    move_ratio  = total_moved / n
    k = len(lengths)
    if k == 1:
        H_norm = 1.0
    else:
        probs  = np.array([l / total_moved for l in lengths])
        H      = _safe_entropy(probs)
        H_norm = H / np.log(k)
    return move_ratio * H_norm


def compute_TCI_from_perm(perm):
    n    = len(perm)
    cycs = cycle_decomp(perm)
    nf   = n - sum(len(c) for c in cycs)
    return compute_TCI(cycs, nf, n)


def tci_from_lengths(lengths, n):
    if not lengths or sum(lengths) == 0: return 0.0
    L = sum(lengths); m = len(lengths)
    if m == 1:
        H_norm = 1.0
    else:
        probs  = np.array(lengths, dtype=float) / L
        H      = _safe_entropy(probs)
        H_norm = H / np.log(m)
    return (L / n) * H_norm


def build_perm_with_cycles(lengths, n, rng=None):
    if rng is None: rng = np.random.default_rng()
    assert sum(lengths) <= n
    positions = rng.permutation(n)
    perm      = np.arange(1, n + 1, dtype=int)
    idx       = 0
    for L in lengths:
        cyc_pos = positions[idx: idx + L]
        for k in range(L - 1):
            perm[cyc_pos[k]] = cyc_pos[k + 1] + 1
        perm[cyc_pos[-1]] = cyc_pos[0] + 1
        idx += L
    return perm


def apply_random_swaps(perm, n_swaps, rng=None):
    if rng is None: rng = np.random.default_rng()
    p = perm.copy(); n = len(p)
    for _ in range(n_swaps):
        i, j = rng.choice(n, size=2, replace=False)
        p[i], p[j] = p[j], p[i]
    return p


def conjugate_perm(pi, tau):
    inv_tau = np.empty(len(tau), dtype=int)
    for i, val in enumerate(tau):
        inv_tau[val - 1] = i + 1
    step1 = np.array([pi[inv_tau[i] - 1] for i in range(len(pi))])
    return np.array([tau[step1[i] - 1] for i in range(len(tau))])


# ============================================================
# Kemeny solver
# ============================================================

def _total_kd(sigma, pmat):
    sigma_arr  = np.asarray(sigma, dtype=int)
    n          = len(sigma_arr)
    sigma_cmp  = sigma_arr[:, None] > sigma_arr[None, :]
    pmat_cmp   = pmat[:, :, None] > pmat[:, None, :]
    disagree   = sigma_cmp[None, :, :] != pmat_cmp
    mask       = np.triu(np.ones((n, n), dtype=bool), k=1)
    return int(np.sum(disagree[:, mask]))


def _swap_delta(sigma, pmat, i, j):
    si, sj   = sigma[i], sigma[j]
    n        = len(sigma)
    mask     = np.ones(n, dtype=bool); mask[i] = False; mask[j] = False
    s_other  = sigma[mask]
    pi_col_i = pmat[:, i]; pi_col_j = pmat[:, j]; pi_other = pmat[:, mask]

    agree    = ((si > sj) == (pi_col_i > pi_col_j))
    delta_ij = int(np.sum(agree)) - int(np.sum(~agree))

    old_gt   = (si > s_other); new_gt = (sj > s_other)
    p_gt_i   = (pi_col_i[:, None] > pi_other)
    delta_ik = (int(np.sum(new_gt[None, :] != p_gt_i)) -
                int(np.sum(old_gt[None, :] != p_gt_i)))

    old_gt2  = (sj > s_other); new_gt2 = (si > s_other)
    p_gt_j   = (pi_col_j[:, None] > pi_other)
    delta_jk = (int(np.sum(new_gt2[None, :] != p_gt_j)) -
                int(np.sum(old_gt2[None, :] != p_gt_j)))

    return delta_ij + delta_ik + delta_jk


def _greedy_refine(sigma, pmat, n):
    sigma    = sigma.copy()
    cur      = _total_kd(sigma, pmat)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                d = _swap_delta(sigma, pmat, i, j)
                if d < 0:
                    sigma[i], sigma[j] = sigma[j], sigma[i]
                    cur += d; improved = True
    return sigma, cur


def _kemeny_ilp(pmat, n):
    if not HAS_PULP or n > 60: return None, None
    m = pmat.shape[0]
    w = np.zeros((n, n), dtype=int)
    for r in range(m):
        pi = pmat[r]
        for i in range(n):
            for j in range(i + 1, n):
                if pi[i] < pi[j]: w[i][j] += 1
                else:             w[j][i] += 1
    prob = pulp.LpProblem("Kemeny", pulp.LpMinimize)
    x    = {(i, j): pulp.LpVariable(f"x_{i}_{j}", cat='Binary')
            for i in range(n) for j in range(i + 1, n)}
    prob += pulp.lpSum((m - 2 * w[i][j]) * x[i, j]
                       for i in range(n) for j in range(i + 1, n))
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                prob += x[i, j] + x[j, k] - x[i, k] <= 1
                prob += x[i, k] - x[i, j] - x[j, k] <= 0
    pulp.PULP_CBC_CMD(msg=0, timeLimit=30).solve(prob)
    if prob.status != 1: return None, None
    wins = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if int(round(pulp.value(x[i, j]))) == 1: wins[i] += 1
            else: wins[j] += 1
    result = rankdata(-wins, method='ordinal').astype(int)
    return result, _total_kd(result, pmat)


def kemeny_median(perms, n, rng=None):
    if rng is None: rng = np.random.default_rng()
    if len(perms) == 0:
        return np.arange(1, n + 1, dtype=int), 0, 'empty'
    if len(perms) == 1:
        return np.array(perms[0], dtype=int), 0, 'single'
    pmat = np.array([np.asarray(p, dtype=int) for p in perms])
    if HAS_PULP and n <= 60:
        try:
            s, kd = _kemeny_ilp(pmat, n)
            if s is not None: return s, kd, 'ILP'
        except Exception:
            pass
    best_s, best_kd = None, float('inf')
    for trial in range(5):
        if trial == 0:
            s0 = rankdata(np.mean(pmat.astype(float), axis=0),
                          method='ordinal').astype(int)
        else:
            s0 = rng.permutation(n).astype(int) + 1
        s, kd = _greedy_refine(s0, pmat, n)
        if kd < best_kd: best_kd = kd; best_s = s.copy()
    return best_s, best_kd, 'Greedy-5'


# ============================================================
# Scale-free topology archetypes
# ============================================================

def get_archetypes(n):
    raw = [
        ('unified_flow',    [int(round(0.80 * n))]),
        ('modular_flow',    [int(round(0.20 * n))] * 3),
        ('fragmented_flow', [int(round(0.50 * n)), int(round(0.10 * n))]),
    ]
    result = []
    for lbl, lens in raw:
        lens_v = [L for L in lens if L >= 2]
        if not lens_v or sum(lens_v) > n: continue
        tci = tci_from_lengths(lens_v, n)
        result.append((lbl, lens_v, ARCH_FULLNAMES[lbl], tci))
    return result


# ============================================================
# Parallel worker for Sim-C
# ============================================================

def _simC_worker(args):
    n, lbl, desc, lengths, true_tci, swap_ratio, n_swaps, m, n_reps, seed = args
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_reps):
        proto = build_perm_with_cycles(lengths, n, rng)
        obs   = [apply_random_swaps(proto, n_swaps, rng) for _ in range(m)]
        kem, _, _ = kemeny_median(obs, n, rng)
        estimates.append(compute_TCI_from_perm(kem))
    arr  = np.array(estimates)
    bias = float(arr.mean() - true_tci)
    sd   = float(arr.std())
    rmse = float(np.sqrt(bias ** 2 + sd ** 2))
    ci_w = float(np.percentile(arr, 97.5) - np.percentile(arr, 2.5))
    return {
        'n': n, 'struct': lbl, 'desc': desc, 'lengths': str(lengths),
        'true_tci': true_tci, 'swap_ratio': swap_ratio, 'n_swaps': n_swaps,
        'sample_size': m, 'est_mean': float(arr.mean()),
        'bias': bias, 'sd': sd, 'rmse': rmse, 'ci_width': ci_w,
        'solver': 'ILP' if n <= 60 else 'Greedy-5',
    }


# ============================================================
# Sim-A
# ============================================================

def run_simA():
    print("\n" + "=" * 60)
    print("  Sim-A: TCI Mathematical Properties (multi-n scan)")
    print("=" * 60)

    rng       = np.random.default_rng(RNG_SEED)
    THRESHOLD = 1e-10

    print(f"\n  [A1] Conjugacy invariance")
    a1_records = []
    for n in N_SCAN_A:
        max_err = 0.0
        for _ in range(500):
            pi  = random_perm(n, rng); tau = random_perm(n, rng)
            err = abs(compute_TCI_from_perm(conjugate_perm(pi, tau))
                      - compute_TCI_from_perm(pi))
            max_err = max(max_err, err)
        passed = max_err < THRESHOLD
        a1_records.append({'n': n, 'max_error': max_err, 'passed': passed})
        print(f"       n={n:3d}: max_err={max_err:.2e}  {'PASS' if passed else 'FAIL'}")

    print(f"\n  [A2] Cycle decomposition pipeline")
    a2_records = []
    for n in [15, 25, 40, 60, 100]:
        fail_count = 0; total_checks = 0
        for L in range(2, n + 1):
            proto = build_perm_with_cycles([L], n, rng)
            cycs  = cycle_decomp(proto); total_checks += 1
            if len(cycs) != 1 or len(cycs[0]) != L: fail_count += 1; continue
            nf = n - sum(len(c) for c in cycs)
            if nf != n - L: fail_count += 1
        checked_dual = 0
        for L1 in range(2, n // 2):
            L2 = min(L1 + 2, n - L1)
            if L1 + L2 > n or L2 < 2: continue
            proto = build_perm_with_cycles([L1, L2], n, rng)
            cycs  = cycle_decomp(proto); total_checks += 1; checked_dual += 1
            if len(cycs) != 2: fail_count += 1; continue
            if sorted([len(c) for c in cycs]) != sorted([L1, L2]): fail_count += 1
            if checked_dual >= 2 * n: break
        passed = (fail_count == 0)
        a2_records.append({'n': n, 'total_checks': total_checks,
                           'fail_count': fail_count, 'passed': passed})
        print(f"       n={n:3d}: {total_checks:4d} checks, failures={fail_count}  "
              f"{'PASS' if passed else 'FAIL'}")

    print(f"\n  [A3] Reference TCI distribution")
    a3_records = []
    for n in [15, 25, 40, 60, 100]:
        tcis = [compute_TCI_from_perm(random_perm(n, rng)) for _ in range(3000)]
        arr  = np.array(tcis)
        a3_records.append({
            'n': n, 'mean': float(arr.mean()), 'std': float(arr.std()),
            'p5': float(np.percentile(arr, 5)),
            'p95': float(np.percentile(arr, 95))
        })
        print(f"       n={n:3d}: {arr.mean():.4f} ± {arr.std():.4f}")

    return {'A1': a1_records, 'A2': a2_records, 'A3': a3_records}


# ============================================================
# Sim-B
# ============================================================

def run_simB():
    print("\n" + "=" * 60)
    print("  Sim-B: TCI Theoretical Properties")
    print("=" * 60)

    rng     = np.random.default_rng(RNG_SEED + 1)
    results = {}

    print("\n  [B1] Single-cycle formula TCI=L/n")
    b1_records = []
    for n in [20, 39, 60, 100]:
        max_err = 0.0; tci_vals = []
        for L in range(2, n + 1):
            proto   = build_perm_with_cycles([L], n, rng)
            tci_num = compute_TCI_from_perm(proto)
            max_err = max(max_err, abs(tci_num - L / n))
            tci_vals.append(tci_num)
        mono = all(tci_vals[i] <= tci_vals[i+1]
                   for i in range(len(tci_vals)-1))
        b1_records.append({'n': n, 'max_error': max_err,
                           'monotone': mono, 'tci_vals': tci_vals})
        print(f"       n={n:3d}: max_err={max_err:.2e}, "
              f"monotone={'YES' if mono else 'NO'}")
    results['B1'] = b1_records

    print("\n  [B2] Dual-cycle uniformity monotonicity")
    n = 40; L_TOTALS = [10, 20, 30, 39]; b2_records = []
    for L_total in L_TOTALS:
        u_arr, t_arr = [], []
        for l1 in range(2, L_total - 1):
            l2 = L_total - l1
            if l2 < 2: continue
            t_arr.append(tci_from_lengths([l1, l2], n))
            u_arr.append(min(l1, l2) / max(l1, l2))
        if len(u_arr) < 3: continue
        r_val, p_val = pearsonr(u_arr, t_arr)
        calib = (r_val > 0.85) and (p_val < 0.05)
        b2_records.append({'L_total': L_total, 'n_splits': len(t_arr),
                           'pearson_r': r_val, 'p_value': p_val,
                           'calibrated': calib,
                           'u_arr': u_arr, 't_arr': t_arr})
        print(f"       L_total={L_total:2d}: Pearson r={r_val:.3f}  "
              f"{'PASS' if calib else 'CHECK'}")
    results['B2'] = b2_records

    print("\n  [B3] Reference TCI distribution")
    b3_records = []
    for n in N_SCAN_A:
        tcis = [compute_TCI_from_perm(random_perm(n, rng)) for _ in range(500)]
        arr  = np.array(tcis)
        b3_records.append({
            'n': n, 'mean': float(arr.mean()), 'std': float(arr.std()),
            'p5': float(np.percentile(arr, 5)),
            'p95': float(np.percentile(arr, 95)), 'raw': tcis
        })
        print(f"       n={n:3d}: {arr.mean():.3f} ± {arr.std():.3f}")
    results['B3'] = b3_records
    return results


# ============================================================
# Sim-C
# ============================================================

def run_simC():
    print("\n" + "=" * 60)
    print("  Sim-C: Estimator Bias-Variance Parameter Sweep")
    print("=" * 60)

    SWAP_RATIOS  = [0.05, 0.10, 0.15, 0.25, 0.35]
    SAMPLE_SIZES = [5, 10, 20, 30, 50]
    N_REPS_BY_N  = {40: 200, 60: 200, 100: 100}

    tasks = []; task_idx = 0
    for n in N_SIM:
        for lbl, lens, desc, true_tci in get_archetypes(n):
            for swap_ratio in SWAP_RATIOS:
                n_swaps = max(1, int(round(swap_ratio * n)))
                for m in SAMPLE_SIZES:
                    seed = RNG_SEED + task_idx
                    tasks.append((n, lbl, desc, lens, true_tci,
                                  swap_ratio, n_swaps, m,
                                  N_REPS_BY_N[n], seed))
                    task_idx += 1

    total = len(tasks)
    num_cores = multiprocessing.cpu_count()
    print(f"\n  [Parallel] {num_cores} CPU cores, {total} total tasks")

    t0 = time.time(); raw = []
    with multiprocessing.Pool(processes=num_cores) as pool:
        if HAS_TQDM:
            with tqdm(total=total, desc="  Sim-C",
                      unit="task", ncols=80) as pbar:
                for result in pool.imap_unordered(
                        _simC_worker, tasks, chunksize=4):
                    raw.append(result); pbar.update(1)
        else:
            done = 0; ri = max(1, total // 20)
            for result in pool.imap_unordered(
                    _simC_worker, tasks, chunksize=4):
                raw.append(result); done += 1
                if done % ri == 0 or done == total:
                    el = time.time() - t0
                    print(f"  Progress: {done}/{total} "
                          f"({100*done/total:.0f}%)  "
                          f"elapsed={el/60:.1f} min")

    print(f"\n  [Done] Elapsed: {(time.time()-t0)/60:.1f} min")
    return pd.DataFrame(raw)


# ============================================================
# Sim-D
# ============================================================

def run_simD():
    print("\n" + "=" * 60)
    print("  Sim-D: Type-I Error Rate Calibration")
    print("=" * 60)

    rng    = np.random.default_rng(RNG_SEED + 3)
    ALPHA  = 0.05
    N_SIMS = 5000

    CONFIGS = [
        {'n': 40,  'n1': 10, 'n2': 10},
        {'n': 40,  'n1': 10, 'n2': 20},
        {'n': 60,  'n1': 20, 'n2': 20},
        {'n': 60,  'n1': 15, 'n2': 30},
        {'n': 100, 'n1': 30, 'n2': 50},
    ]

    results = []; t0 = time.time()
    for cfg in CONFIGS:
        n, n1, n2 = cfg['n'], cfg['n1'], cfg['n2']
        rej = 0
        for _ in range(N_SIMS):
            g1 = [compute_TCI_from_perm(random_perm(n, rng))
                  for _ in range(n1)]
            g2 = [compute_TCI_from_perm(random_perm(n, rng))
                  for _ in range(n2)]
            _, p = mannwhitneyu(g1, g2, alternative='two-sided')
            if p < ALPHA: rej += 1

        obs   = rej / N_SIMS
        z     = sp_norm.ppf(0.975)
        denom = 1 + z**2 / N_SIMS
        ctr   = (obs + z**2 / (2*N_SIMS)) / denom
        marg  = (z * np.sqrt(obs*(1-obs)/N_SIMS
                             + z**2/(4*N_SIMS**2)) / denom)
        lo    = max(0.0, ctr - marg)
        hi    = min(1.0, ctr + marg)

        if lo <= ALPHA <= hi:
            status = 'PASS'
        elif hi < ALPHA:
            status = 'CONSERVATIVE'
        else:
            status = 'FAIL'

        results.append({
            'n': n, 'n1': n1, 'n2': n2,
            'obs_alpha': obs, 'ci_lo': lo, 'ci_hi': hi, 'status': status,
            'calibrated': status in ('PASS', 'CONSERVATIVE'),
        })
        print(f"  n={n:3d} ({n1},{n2}): alpha_hat={obs:.4f}  "
              f"[{lo:.4f},{hi:.4f}]  {status}")

    return pd.DataFrame(results)


# ============================================================
# Sim-E
# ============================================================

def run_simE():
    print("\n" + "=" * 60)
    print("  Sim-E: Statistical Power Analysis + E2 Noise Sensitivity")
    print("=" * 60)

    rng = np.random.default_rng(RNG_SEED + 4)

    SIGMA_REF   = 0.18
    MU_BASE     = 0.74
    DELTAS      = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    N_PER_GROUP = [5, 10, 15, 20, 30, 50, 100]
    N_REPS      = 2000; ALPHA = 0.05

    print(f"\n  [E1] Statistical power surface")
    power_rows = []; t0 = time.time()
    for n_grp in N_PER_GROUP:
        for delta in DELTAS:
            rej = 0
            for _ in range(N_REPS):
                g1 = np.clip(
                    rng.normal(MU_BASE + delta, SIGMA_REF, n_grp), 0, 1)
                g2 = np.clip(
                    rng.normal(MU_BASE,         SIGMA_REF, n_grp), 0, 1)
                _, p = mannwhitneyu(g1, g2, alternative='greater')
                if p < ALPHA: rej += 1
            power_rows.append({'n_per_group': n_grp, 'delta': delta,
                                'power': rej/N_REPS})
        print(".", end="", flush=True)
    print(f" ({time.time()-t0:.0f}s)")
    df_power = pd.DataFrame(power_rows)

    n_e2 = 40; m_e2 = 20; N_E2_REPS = 100
    SWAP_RATIOS_E2 = [round(i*0.05, 2) for i in range(9)]
    archs_e2 = get_archetypes(n_e2)

    print(f"\n  [E2] Multi-archetype noise sensitivity")
    e2_records = []
    for lbl, lens, desc, true_tci in archs_e2:
        for sr in SWAP_RATIOS_E2:
            n_sw = max(0, int(round(sr * n_e2)))
            ests = []
            for _ in range(N_E2_REPS):
                proto = build_perm_with_cycles(lens, n_e2, rng)
                obs   = [apply_random_swaps(proto, n_sw, rng)
                         for _ in range(m_e2)]
                kem, _, _ = kemeny_median(obs, n_e2, rng)
                ests.append(compute_TCI_from_perm(kem))
            arr  = np.array(ests)
            bias = float(arr.mean() - true_tci)
            sd   = float(arr.std())
            rmse = float(np.sqrt(bias**2 + arr.var()))
            e2_records.append({'archetype': lbl, 'true_tci': true_tci,
                                'swap_ratio': sr, 'bias': bias,
                                'sd': sd, 'rmse': rmse})

    return {'E1_power': df_power, 'E2_noise': e2_records,
            'sigma_ref': SIGMA_REF, 'mu_base': MU_BASE}


# ============================================================
# Publication-quality figures
# ============================================================

def plot_all(simA, simB, simC_df, simD_df, simE):
    set_pub_style()

    def save_fig(fig, basename):
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(OUTPUT_DIR, f'{basename}.{ext}'),
                        dpi=SAVE_DPI, bbox_inches='tight',
                        facecolor='white', edgecolor='none')
        plt.close(fig)
        print(f"  Saved: {basename}.pdf / .png")

    # ── FigS1: Sim-A — wide canvas, all legends outside axes ─────────────
    if simA:
        fig = plt.figure(figsize=(20, 5.2))
        gs = gridspec.GridSpec(
            1, 6, figure=fig,
            width_ratios=[3.5, 2.0, 3.5, 2.0, 3.5, 2.0],
            left=0.04, right=0.98, top=0.82, bottom=0.14,
            wspace=0.06)

        ax_A = fig.add_subplot(gs[0, 0])
        ax_B = fig.add_subplot(gs[0, 2])
        ax_C = fig.add_subplot(gs[0, 4])
        # Legend axes (invisible)
        lax_A = fig.add_subplot(gs[0, 1]); lax_A.axis('off')
        lax_B = fig.add_subplot(gs[0, 3]); lax_B.axis('off')
        lax_C = fig.add_subplot(gs[0, 5]); lax_C.axis('off')

        # ── Panel A — Conjugacy invariance ────────────────────────────
        a1 = simA['A1']
        ns   = [r['n'] for r in a1]
        errs = [max(r['max_error'], 1e-17) for r in a1]
        l1, = ax_A.semilogy(ns, errs, 'o-', color=C_BLUE, lw=2.0, ms=6,
                            markerfacecolor='white', markeredgewidth=1.8,
                            zorder=3, label='Max conjugacy error')
        l2  = ax_A.axhline(1e-10, color=C_RED, ls='--', lw=1.4,
                            label='Threshold $10^{-10}$')

        ax_A.axhspan(1e-17, 1e-10, alpha=0.06, color=C_GREEN)
        ax_A.set_xlabel('Permutation size $n$')
        ax_A.set_ylabel('Maximum absolute error')
        ax_A.set_title('A  Conjugacy invariance\n'
                        r'$\mathrm{TCI}(\tau\pi\tau^{-1}) = \mathrm{TCI}(\pi)$')
        _panel(ax_A, 'A')
        # Legend in dedicated axes column
        lax_A.legend(handles=[l1, l2],
                     loc='center left', bbox_to_anchor=(-0.1, 0.5),
                     fontsize=7.0, framealpha=0.95, edgecolor='0.70',
                     handlelength=1.6, borderpad=0.6)

        # ── Panel B — Reference TCI distribution ──────────────────────
        a3    = simA['A3']
        ns3   = [r['n'] for r in a3]
        means = [r['mean'] for r in a3]
        stds  = [r['std']  for r in a3]
        p5s   = [r['p5']   for r in a3]
        p95s  = [r['p95']  for r in a3]
        l3 = ax_B.errorbar(ns3, means, yerr=stds,
                            fmt='s-', color=C_GREEN, lw=2.0, capsize=5,
                            ms=6, markerfacecolor='white',
                            markeredgewidth=1.8, zorder=3,
                            label='Mean ± SD')
        ax_B.fill_between(ns3, p5s, p95s, alpha=0.20, color=C_GREEN)
        fill_patch = mpatches.Patch(alpha=0.20, color=C_GREEN,
                                    label='5th–95th pct.')
        ax_B.set_xlabel('Permutation size $n$')
        ax_B.set_ylabel('TCI')
        ax_B.set_title('B  Reference TCI distribution\nRandom permutations '
                        r'($N_{\mathrm{sim}}=3000$ per $n$)')
        _panel(ax_B, 'B')
        lax_B.legend(handles=[l3, fill_patch],
                     loc='center left', bbox_to_anchor=(-0.1, 0.5),
                     fontsize=7.0, framealpha=0.95, edgecolor='0.70',
                     handlelength=1.6, borderpad=0.6)

        # ── Panel C — Single-cycle convergence ────────────────────────
        target_specs = [
            (0.30, C_RED,    '^', 'Target TCI ≈ 0.30'),
            (0.55, C_GREEN,  's', 'Target TCI ≈ 0.55'),
            (0.80, C_BLUE,   'o', 'Target TCI ≈ 0.80'),
        ]
        handles_C = []
        for tci_t, col, mk, lbl in target_specs:
            tcis = [tci_from_lengths([max(2, int(round(tci_t*n)))], n)
                    for n in range(5, 101)]
            h, = ax_C.plot(range(5, 101), tcis, color=col, lw=1.8,
                            label=lbl)
            handles_C.append(h)
        ax_C.set_xlabel('Permutation size $n$')
        ax_C.set_ylabel('Actual TCI (single-cycle)')
        ax_C.set_title('C  Single-cycle TCI convergence\n'
                        'Proportional cycle length '
                        '$L = \\mathrm{round}(r \\cdot n)$')
        _panel(ax_C, 'C')
        lax_C.legend(handles=handles_C,
                     loc='center left', bbox_to_anchor=(-0.1, 0.5),
                     fontsize=7.0, framealpha=0.95, edgecolor='0.70',
                     handlelength=1.6, borderpad=0.6)

        fig.suptitle(
            'Figure S1.  Sim-A: TCI mathematical properties '
            '(multi-$n$ scan, $n$ = permutation size)',
            fontsize=10, fontweight='bold', y=0.97)
        save_fig(fig, 'FigS1_SimA')

    # ── FigS2: Sim-B — all legends outside ───────────────────────────────
    if simB:
        fig = plt.figure(figsize=(19, 5.2))
        gs = gridspec.GridSpec(
            1, 6, figure=fig,
            width_ratios=[4, 1.3, 4, 1.5, 4, 1.6],
            left=0.05, right=0.99, top=0.82, bottom=0.14,
            wspace=0.08)

        ax_A  = fig.add_subplot(gs[0, 0])
        ax_B  = fig.add_subplot(gs[0, 2])
        ax_C  = fig.add_subplot(gs[0, 4])
        lax_A = fig.add_subplot(gs[0, 1]); lax_A.axis('off')
        lax_B = fig.add_subplot(gs[0, 3]); lax_B.axis('off')
        lax_C = fig.add_subplot(gs[0, 5]); lax_C.axis('off')

        # Panel A — single-cycle formula
        candidates = [r for r in simB['B1'] if r['n'] == 40]
        rec = candidates[0] if candidates else simB['B1'][0]
        n_  = rec['n']
        Lv  = list(range(2, n_+1))
        tv  = rec['tci_vals']
        h_num = ax_A.scatter(Lv, tv, s=14, color=C_BLUE, alpha=0.75,
                              label='Numerical', zorder=3)
        h_ana, = ax_A.plot(Lv, [L/n_ for L in Lv], color=C_RED,
                            lw=1.8, alpha=0.9,
                            label=f'Analytical $L/{n_}$')
        ax_A.set_xlabel('Cycle length $L$')
        ax_A.set_ylabel('TCI')
        ax_A.set_title(f'A  Single-cycle formula: TCI $= L/n$\n'
                        f'$n={n_}$, max error $= {rec["max_error"]:.1e}$')
        _panel(ax_A, 'A')
        lax_A.legend(handles=[h_num, h_ana],
                     loc='center left', bbox_to_anchor=(0.0, 0.5),
                     fontsize=7.5, framealpha=0.95, edgecolor='0.70',
                     handlelength=1.6, borderpad=0.6)

        # Panel B — dual-cycle uniformity
        b2   = simB['B2']
        clrs = [C_RED, C_GREEN, C_BLUE, C_PURPLE]
        handles_B2 = []
        for idx, rec in enumerate(b2[:4]):
            h = ax_B.scatter(rec['u_arr'], rec['t_arr'], s=20, alpha=0.75,
                              color=clrs[idx],
                              label=(f"$L_{{\\rm tot}}={rec['L_total']}$,"
                                     f" $r={rec['pearson_r']:.3f}$"))
            handles_B2.append(h)
        ax_B.set_xlabel(
            r'Uniformity $u = \min(L_1,L_2)/\max(L_1,L_2)$')
        ax_B.set_ylabel('TCI')
        ax_B.set_title('B  Dual-cycle uniformity monotonicity\n'
                        '$n=40$, all valid $\\{L_1,L_2\\}$ splits')
        _panel(ax_B, 'B')
        lax_B.legend(handles=handles_B2,
                     loc='center left', bbox_to_anchor=(0.0, 0.5),
                     fontsize=7.5, framealpha=0.95, edgecolor='0.70',
                     handlelength=0.8, borderpad=0.6,
                     labelspacing=0.5)

        # Panel C — Reference distributions
        b3   = simB['B3']
        cmap_vals = plt.cm.viridis(np.linspace(0.1, 0.9, len(b3)))
        handles_C2 = []
        for i, rec in enumerate(b3):
            p = ax_C.hist(rec['raw'], bins=25, alpha=0.52,
                           color=cmap_vals[i], density=True,
                           label=f"$n={rec['n']}$")
            handles_C2.append(
                mpatches.Patch(color=cmap_vals[i], alpha=0.52,
                               label=f"$n={rec['n']}$"))
        ax_C.set_xlabel('TCI'); ax_C.set_ylabel('Density')
        ax_C.set_title('C  Reference TCI distributions\n'
                        'Random permutations, multiple $n$ (500 reps each)')
        _panel(ax_C, 'C')
        lax_C.legend(handles=handles_C2,
                     loc='center left', bbox_to_anchor=(0.0, 0.5),
                     fontsize=7.5, framealpha=0.95, edgecolor='0.70',
                     ncol=1, handlelength=0.9, borderpad=0.6)

        fig.suptitle('Figure S2.  Sim-B: TCI theoretical properties',
                     fontsize=10, fontweight='bold', y=0.97)
        save_fig(fig, 'FigS2_SimB')

    # ── FigS3: Sim-C (2 × 3) — legends below each top-row panel ─────────
    if simC_df is not None and len(simC_df) > 0:
        N_VALS = sorted(simC_df['n'].unique())


        fig = plt.figure(figsize=(18, 11))
        gs  = gridspec.GridSpec(
            3, 3, figure=fig,
            height_ratios=[5, 1.2, 5],
            hspace=0.15, wspace=0.42,
            left=0.07, right=0.97,
            top=0.91, bottom=0.06)

        panel_letter = 65  # ord('A')


        rmse_axes = []
        for ai, n_val in enumerate(N_VALS):
            ax     = fig.add_subplot(gs[0, ai])
            rmse_axes.append(ax)
            sub    = simC_df[
                (simC_df['n'] == n_val) &
                (abs(simC_df['swap_ratio'] - 0.15) < 0.01)]
            solver = 'ILP (exact)' if n_val <= 60 else '5-start greedy'
            handles_row = []
            for s in ['unified_flow', 'modular_flow', 'fragmented_flow']:
                d = sub[sub['struct'] == s].sort_values('sample_size')
                if len(d) == 0: continue
                tci_val = d['true_tci'].values[0]
                col = ARCH_COLORS[s]; mkr = ARCH_MARKERS[s]
                ls  = ARCH_LINESTYLES[s]
                name = s.replace('_', ' ').title()
                h, = ax.plot(d['sample_size'], d['rmse'], mkr + ls,
                              color=col, lw=1.8, ms=5.5,
                              markerfacecolor='white', markeredgewidth=1.6,
                              label=f'{name}  (TCI={tci_val:.3f})')
                handles_row.append(h)

            ax.set_xlabel('Observations per Kemeny call $m$')
            ax.set_ylabel('RMSE')
            ax.set_title(f'{chr(panel_letter)}  RMSE vs. $m$\n'
                          f'$n={n_val}$, noise=0.15 [{solver}]')
            _panel(ax, chr(panel_letter), x=-0.17)
            panel_letter += 1

            # ── Legend strip below this RMSE panel (row 1) ────────────
            lax = fig.add_subplot(gs[1, ai])
            lax.axis('off')
            lax.legend(handles=handles_row,
                        loc='center',
                        fontsize=7.2, framealpha=0.95, edgecolor='0.70',
                        handlelength=1.8, ncol=1,
                        borderpad=0.5, labelspacing=0.35)

        # ── Row 2: RMSE heatmaps ───────────────────────────────────────
        n_ref      = N_VALS[0]
        solver_ref = 'ILP' if n_ref <= 60 else 'Greedy-5'
        for ai, lbl in enumerate(
                ['unified_flow', 'modular_flow', 'fragmented_flow']):
            ax  = fig.add_subplot(gs[2, ai])
            sub = simC_df[(simC_df['n'] == n_ref) &
                           (simC_df['struct'] == lbl)]
            if len(sub) == 0:
                ax.axis('off'); continue
            try:
                piv  = sub.pivot(index='swap_ratio',
                                  columns='sample_size',
                                  values='rmse')
                vmax = piv.values.max()
                im   = ax.imshow(piv.values, cmap='YlOrRd',
                                  aspect='auto', vmin=0, vmax=vmax)
                ax.set_xticks(range(len(piv.columns)))
                ax.set_xticklabels(
                    [str(c) for c in piv.columns], fontsize=7.5)
                ax.set_yticks(range(len(piv.index)))
                ax.set_yticklabels(
                    [f'{r:.2f}' for r in piv.index], fontsize=7.5)
                ax.set_xlabel('$m$')
                ax.set_ylabel('Noise ratio $\\eta$')
                tci_v = sub['true_tci'].values[0]
                name  = lbl.replace('_', ' ').title()
                ax.set_title(
                    f'{chr(panel_letter)}  RMSE heatmap [{solver_ref}]\n'
                    f'$n={n_ref}$, {name} (TCI={tci_v:.3f})')
                cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
                cbar.set_label('RMSE', fontsize=7.5)
                cbar.ax.tick_params(labelsize=7)
                for ri in range(piv.values.shape[0]):
                    for ci in range(piv.values.shape[1]):
                        v = piv.values[ri, ci]
                        ax.text(ci, ri, f'{v:.3f}',
                                ha='center', va='center', fontsize=5.8,
                                color='white' if v > 0.6*vmax else 'black')
            except Exception as e:
                ax.text(0.5, 0.5, str(e),
                        ha='center', va='center',
                        transform=ax.transAxes, fontsize=7)
                ax.axis('off')
            _panel(ax, chr(panel_letter), x=-0.17)
            panel_letter += 1

        fig.suptitle(
            'Figure S3.  Sim-C: Estimator bias-variance parameter sweep\n'
            r'$n$ = permutation size; $m$ = observations per Kemeny call; '
            '$n\\leq60$ ILP exact, $n=100$ 5-start greedy',
            fontsize=10, fontweight='bold', y=0.98)
        save_fig(fig, 'FigS3_SimC')

    # ── FigS4: Sim-D — legend outside right ──────────────────────────────
    if simD_df is not None and len(simD_df) > 0:
        fig = plt.figure(figsize=(12, 5.2))
        gs4 = gridspec.GridSpec(1, 2, figure=fig,
                                width_ratios=[5, 1.4],
                                left=0.08, right=0.99,
                                top=0.84, bottom=0.13,
                                wspace=0.05)
        ax    = fig.add_subplot(gs4[0, 0])
        lax4  = fig.add_subplot(gs4[0, 1]); lax4.axis('off')

        labels = [
            f"$n={int(r['n'])}$\n$({int(r['n1'])},{int(r['n2'])})$"
            for _, r in simD_df.iterrows()]
        obs      = simD_df['obs_alpha'].values
        lo       = simD_df['ci_lo'].values
        hi       = simD_df['ci_hi'].values
        statuses = simD_df['status'].values

        color_map = {'PASS': C_GREEN, 'CONSERVATIVE': C_YELLOW,
                     'FAIL': C_RED}
        clrs = [color_map[s] for s in statuses]
        x    = np.arange(len(simD_df))

        ax.bar(x, obs, color=clrs, alpha=0.82, width=0.55,
               edgecolor='white', linewidth=0.6, zorder=2)
        ax.errorbar(x, obs, yerr=[obs-lo, hi-obs],
                    fmt='none', color='#333333',
                    capsize=7, lw=1.4, zorder=3)
        h_nom = ax.axhline(0.05, color=C_RED, ls='--', lw=1.6,
                            label='Nominal $\\alpha=0.05$', zorder=4)
        ax.axhspan(0.040, 0.060, color='gray', alpha=0.10, zorder=1)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel('Observed Type-I error rate')
        ax.set_ylim(0, 0.11)
        ax.set_xlim(-0.55, len(simD_df)-0.45)

        legend_elements = [
            mpatches.Patch(facecolor=C_GREEN,  alpha=0.82,
                           label='PASS'),
            mpatches.Patch(facecolor=C_YELLOW, alpha=0.82,
                           label='CONSERVATIVE'),
            mpatches.Patch(facecolor=C_RED,    alpha=0.82,
                           label='FAIL (inflated)'),
            Line2D([0], [0], color=C_RED, ls='--', lw=1.6,
                   label='Nominal $\\alpha=0.05$'),
            mpatches.Patch(facecolor='gray', alpha=0.10,
                           label='±1% acceptance band'),
        ]
        lax4.legend(handles=legend_elements,
                    loc='center left', bbox_to_anchor=(0.0, 0.5),
                    fontsize=8, framealpha=0.95, edgecolor='0.70',
                    handlelength=1.5, borderpad=0.7, labelspacing=0.5)

        ax.set_title(
            'Figure S4.  Sim-D: Type-I error rate calibration\n'
            r'$H_0$: both groups from the same $S_n$ uniform TCI '
            f'distribution; $n_\\mathrm{{sim}}={5000}$ per configuration',
            fontsize=10, fontweight='bold', pad=8)
        save_fig(fig, 'FigS4_SimD')

    # ── FigS5: Sim-E — legends outside ───────────────────────────────────
    if simE and simE.get('E1_power') is not None:
        fig = plt.figure(figsize=(18, 5.8))
        gs5 = gridspec.GridSpec(
            1, 4, figure=fig,
            width_ratios=[5, 0.3, 5, 1.6],
            left=0.06, right=0.99, top=0.84, bottom=0.13,
            wspace=0.08)

        ax_A  = fig.add_subplot(gs5[0, 0])
        ax_B  = fig.add_subplot(gs5[0, 2])
        lax_B = fig.add_subplot(gs5[0, 3]); lax_B.axis('off')
        # Panel A has a colorbar — no extra legend needed

        # Panel A — Power heatmap
        df_p   = simE['E1_power']
        N_GRPS = sorted(df_p['n_per_group'].unique())
        DELTAS = sorted(df_p['delta'].unique())
        matrix = np.zeros((len(N_GRPS), len(DELTAS)))
        for i, ng in enumerate(N_GRPS):
            for j, d in enumerate(DELTAS):
                v = df_p[(df_p['n_per_group'] == ng) &
                          (df_p['delta'] == d)]['power']
                if len(v): matrix[i, j] = v.values[0]

        im = ax_A.imshow(matrix, cmap='RdYlGn', vmin=0, vmax=1,
                          aspect='auto')
        ax_A.set_xticks(range(len(DELTAS)))
        ax_A.set_xticklabels([f'{d:.2f}' for d in DELTAS], fontsize=8)
        ax_A.set_yticks(range(len(N_GRPS)))
        ax_A.set_yticklabels([str(n) for n in N_GRPS], fontsize=8)
        ax_A.set_xlabel('Effect size $\\delta$ (TCI group difference)',
                         fontsize=9)
        ax_A.set_ylabel('Subjects per group $m$', fontsize=9)
        ax_A.set_title(
            f'A  Statistical power surface\n'
            f'$\\sigma={simE["sigma_ref"]}$, '
            f'$\\mu_0={simE["mu_base"]}$ '
            f'(Sim-B3 reference; independent of real data)')
        for i in range(len(N_GRPS)):
            for j in range(len(DELTAS)):
                v = matrix[i, j]
                ax_A.text(j, i, f'{v:.2f}',
                           ha='center', va='center', fontsize=6.5,
                           color='white' if v > 0.60 else 'black',
                           fontweight='bold' if v >= 0.80 else 'normal')
        try:
            ax_A.contour(matrix, levels=[0.80], colors='#333333',
                          linewidths=1.6, linestyles='--')
        except Exception:
            pass
        cbar = plt.colorbar(im, ax=ax_A, shrink=0.92, pad=0.02)
        cbar.set_label('Statistical power', fontsize=8)
        cbar.ax.tick_params(labelsize=8)
        _panel(ax_A, 'A')

        # Panel B — Multi-archetype noise sensitivity
        df_e2     = pd.DataFrame(simE['E2_noise'])
        handles_B = []
        for lbl in ['unified_flow', 'modular_flow', 'fragmented_flow']:
            sub = df_e2[df_e2['archetype'] == lbl].sort_values('swap_ratio')
            if len(sub) == 0: continue
            col      = ARCH_COLORS[lbl]
            mkr      = ARCH_MARKERS[lbl]
            ls       = ARCH_LINESTYLES[lbl]
            true_tci = sub['true_tci'].values[0]
            name     = lbl.replace('_', ' ').title()
            h, = ax_B.plot(sub['swap_ratio'], sub['rmse'], mkr + ls,
                            color=col, lw=2.0, ms=6.5,
                            markerfacecolor='white', markeredgewidth=1.8,
                            label=f'{name}\n(TCI={true_tci:.3f})')
            handles_B.append(h)

        h_thr = ax_B.axvline(0.10, color='gray', ls=':', lw=1.2,
                              alpha=0.8, label='Low-noise threshold')
        handles_B.append(h_thr)
        ax_B.set_xlabel('Noise ratio $\\eta$ (swaps per position)',
                         fontsize=9)
        ax_B.set_ylabel('RMSE', fontsize=9)
        ax_B.set_title(
            'B  Multi-archetype noise sensitivity\n'
            '$n=40$ (ILP exact), $m=20$, 100 replications per point')
        _panel(ax_B, 'B')

        # Legend outside right of Panel B
        lax_B.legend(handles=handles_B,
                     loc='center left', bbox_to_anchor=(0.0, 0.5),
                     fontsize=8, framealpha=0.95, edgecolor='0.70',
                     handlelength=1.8, borderpad=0.7, labelspacing=0.5)

        fig.suptitle(
            'Figure S5.  Sim-E: Statistical power '
            'and noise sensitivity analysis',
            fontsize=10, fontweight='bold', y=0.97)
        save_fig(fig, 'FigS5_SimE')


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    multiprocessing.freeze_support()

    print("=" * 60)
    print("  Numerical Simulation Experiment v6.5 — LEGEND-FULLY-FIXED")
    print(f"  PuLP: "
          f"{'AVAILABLE' if HAS_PULP else 'UNAVAILABLE (fallback greedy)'}")
    print(f"  tqdm: {'AVAILABLE' if HAS_TQDM else 'UNAVAILABLE'}")
    print("=" * 60)

    t_start = time.time()

    simA    = run_simA()
    simB    = run_simB()
    simC_df = run_simC()
    simD_df = run_simD()
    simE    = run_simE()

    print("\n" + "=" * 60)
    print("  Generating figures FigS1–FigS5")
    print("=" * 60)
    plot_all(simA, simB, simC_df, simD_df, simE)

    # Save CSV outputs
    if simC_df is not None:
        simC_df.to_csv(
            os.path.join(OUTPUT_DIR, 'SimC_estimator.csv'),
            index=False, encoding='utf-8-sig')
    if simD_df is not None:
        simD_df.to_csv(
            os.path.join(OUTPUT_DIR, 'SimD_calibration.csv'),
            index=False, encoding='utf-8-sig')
    if simE and simE.get('E1_power') is not None:
        simE['E1_power'].to_csv(
            os.path.join(OUTPUT_DIR, 'SimE_power.csv'),
            index=False, encoding='utf-8-sig')

    print(f"\n  Total elapsed: {(time.time()-t_start)/60:.1f} minutes")
    print("=" * 60)