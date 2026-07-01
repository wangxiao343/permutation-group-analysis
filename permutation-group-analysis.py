import pandas as pd
import numpy as np
from scipy.stats import (rankdata, kruskal, spearmanr,
                         mannwhitneyu, norm, gaussian_kde, wilcoxon)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.colors as mcolors
import networkx as nx
import os
import warnings, re, time
from itertools import combinations

try:
    from statsmodels.stats.multitest import multipletests
    HAS_SM = True
except ImportError:
    HAS_SM = False

try:
    from networkx.algorithms.community import louvain_communities
    HAS_LV = True
except ImportError:
    HAS_LV = False

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False

np.random.seed(42)
warnings.filterwarnings('ignore')

# ==================== 全局配置 ====================

GROUPS = ['δAF≥40', '有效组', 'δAF<0']
COLORS = {
    'δAF≥40': '#1A6FBF',
    '有效组': '#2DA84E',
    'δAF<0': '#D63B2F'
}
SHORT  = {'δAF≥40': 'High', '有效组': 'Effective', 'δAF<0': 'None'}
RANK   = {'δAF≥40': 3, '有效组': 2, 'δAF<0': 1}
MERGE_MAP = {'δAF≥40': 'δAF≥40', 'δAF=20': '有效组',
             'δAF=10': '有效组', 'δAF<0': 'δAF<0'}
SAVE_DPI = 600
TIME_PAIRS = [(0, 14, 'D0→D14', '早期'),
              (14, 30, 'D14→D30', '晚期'),
              (0, 30, 'D0→D30', '总体')]
TP_COLORS = {'D0→D14': '#4DACD6', 'D14→D30': '#F58B44',
             'D0→D30': '#7B68C8'}

CORE_METRICS = [
    ('kendall',  'Kendall τ'),
    ('footrule', 'Footrule'),
    ('cayley',   'Cayley distance'),
    ('TCI',      'TCI'),
    ('n_cyc',    'Cycle count'),
]


CYCLE_PALETTE = [
    ('#2171B5',  '#08306B',  '#9ECAE1'),
    ('#E6550D',  '#7F2704',  '#FDAE6B'),
    ('#31A354',  '#006D2C',  '#A1D99B'),
    ('#756BB1',  '#3F007D',  '#BCBDDC'),
    ('#D7191C',  '#800000',  '#FC8D59'),
    ('#2CA25F',  '#006837',  '#99D8C9'),
    ('#F768A1',  '#7A0177',  '#FCC5C0'),
    ('#FEC44F',  '#993404',  '#FFF7BC'),
]

def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'font.size': 10,
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 12,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.major.size': 4,
        'ytick.major.size': 4,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': False,
        'figure.dpi': 150,
        'savefig.dpi': SAVE_DPI,
        'savefig.bbox': 'tight',
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
        'legend.frameon': True,
        'legend.framealpha': 0.92,
        'legend.edgecolor': '#CCCCCC',
        'axes.facecolor': 'white',
    })

setup_style()



def build_rank(z):
    return rankdata(-z, method='ordinal').astype(int)

def evo_perm(s0, s30):
    inv0 = np.argsort(s0)
    return s30[inv0].astype(int)



def make_pos_to_gene(s0, gene_names):

    inv0 = np.argsort(s0)
    return {j: gene_names[inv0[j - 1]] for j in range(1, len(s0) + 1)}



def kendall_dist(p):
    n = len(p); inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if p[i] > p[j]:
                inv += 1
    return inv / (n * (n - 1) / 2)

def footrule_dist(p):
    n = len(p)
    d = np.sum(np.abs(p - np.arange(1, n + 1)))
    return d / (n * n // 2) if n > 1 else 0.0

def cayley_dist(p):
    n = len(p)
    return (n - count_all_cycles(p)) / (n - 1) if n > 1 else 0.0

def count_all_cycles(p):

    n = len(p); vis = [False] * n; c = 0
    for i in range(n):
        if not vis[i]:
            c += 1; j = i
            while not vis[j]:
                vis[j] = True; j = p[j] - 1
    return c



def permutation_sign(p):

    n = len(p)
    c = count_all_cycles(p)
    return 1 if (n - c) % 2 == 0 else -1

def parity_str(sgn, n):

    return f"偶置换 ∈ A_{n}" if sgn == 1 else f"奇置换 ∉ A_{n}"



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

def compute_TCI(cycs, nf, n):
    if n <= 1:
        return 0.0
    lengths = [len(c) for c in cycs]
    if not lengths:
        return 0.0
    total_moved = sum(lengths)
    move_ratio = total_moved / n
    k = len(lengths)
    if k == 1:
        H_norm = 1.0
    else:
        probs = np.array([l / total_moved for l in lengths])
        H = float(-np.sum(probs * np.log(probs + 1e-15)))
        H_max = np.log(k)
        H_norm = H / (H_max + 1e-15)
    return move_ratio * H_norm

def compute_phi(cycs, nf, n):
    return 1.0 - (len(cycs) + nf) / n

def build_net(cycs, gc):
    n = len(gc); G = nx.Graph(); G.add_nodes_from(range(n))
    for c in cycs:
        idx = [p - 1 for p in c]; w = len(c)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                G.add_edge(idx[a], idx[b], weight=w)
    return G

def net_metrics(G, cycs):
    n = G.number_of_nodes(); ne = G.number_of_edges(); dens = nx.density(G)
    if HAS_LV and ne > 0:
        try:
            comms = louvain_communities(G, weight='weight', seed=42)
        except Exception:
            comms = [frozenset(range(n))]
    else:
        comms = [frozenset(range(n))]
    Q = nx.algorithms.community.quality.modularity(
        G, comms, weight='weight') if ne > 0 else 0.0
    try:
        mc = len(max(nx.find_cliques(G), key=len, default=[]))
    except Exception:
        mc = 0
    return {'n_edges': ne, 'density': dens,
            'n_comms': len([c for c in comms if len(c) > 1]),
            'Q': Q, 'max_clique': mc, 'communities': comms}

def compute_breakpoints(pi):
    pi = np.asarray(pi, dtype=int)
    return int(np.sum(pi[1:] != pi[:-1] + 1))



def jt_test(gd, alt='decreasing'):
    k = len(gd); J = 0; N = sum(len(g) for g in gd)
    for i in range(k):
        for j in range(i + 1, k):
            for a in gd[i]:
                for b in gd[j]:
                    if a > b:
                        J += 1
                    elif a == b:
                        J += 0.5
    nl = [len(g) for g in gd]
    EJ = (N ** 2 - sum(ni ** 2 for ni in nl)) / 4
    VJ = (N ** 2 * (2 * N + 3) - sum(
        ni ** 2 * (2 * ni + 3) for ni in nl)) / 72
    if VJ <= 0:
        return J, 0.0, 1.0
    z = (J - EJ) / np.sqrt(VJ)
    p = 1 - norm.cdf(z) if alt == 'decreasing' else norm.cdf(z)
    return J, z, p

def get_sig_stars(p):
    if p < 0.001: return '***'
    elif p < 0.01: return '**'
    elif p < 0.05: return '*'
    else: return 'ns'



def kendall_dist_raw(p, q):
    n = len(p); count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (p[i] - p[j]) * (q[i] - q[j]) < 0:
                count += 1
    return count

def total_kd(sigma, perms_mat):
    t = 0
    for k in range(perms_mat.shape[0]):
        t += kendall_dist_raw(sigma, perms_mat[k])
    return t

def swap_delta(sigma, perms_mat, i, j):
    si, sj = sigma[i], sigma[j]
    n = len(sigma)
    mask = np.ones(n, dtype=bool)
    mask[i] = False; mask[j] = False
    s_other = sigma[mask]
    pi_col_i = perms_mat[:, i]
    pi_col_j = perms_mat[:, j]
    pi_other = perms_mat[:, mask]
    agree = ((si > sj) == (pi_col_i > pi_col_j))
    delta_ij = int(np.sum(agree)) - int(np.sum(~agree))
    old_gt = (si > s_other); new_gt = (sj > s_other)
    p_gt_i = (pi_col_i[:, None] > pi_other)
    delta_ik = (int(np.sum(new_gt[None, :] != p_gt_i)) -
                int(np.sum(old_gt[None, :] != p_gt_i)))
    old_gt2 = (sj > s_other); new_gt2 = (si > s_other)
    p_gt_j = (pi_col_j[:, None] > pi_other)
    delta_jk = (int(np.sum(new_gt2[None, :] != p_gt_j)) -
                int(np.sum(old_gt2[None, :] != p_gt_j)))
    return delta_ij + delta_ik + delta_jk

def kemeny_ilp(perms_mat, n):
    if not HAS_PULP:
        return None, None


    if n > 60:
        return None, None
        # --------------------------------------------------------

    m = perms_mat.shape[0]
    w = np.zeros((n, n), dtype=int)
    for r in range(m):
        pi = perms_mat[r]
        for i in range(n):
            for j in range(i + 1, n):
                if pi[i] < pi[j]:
                    w[i][j] += 1
                else:
                    w[j][i] += 1
    prob = pulp.LpProblem("Kemeny", pulp.LpMinimize)
    x = {(i, j): pulp.LpVariable(f"x_{i}_{j}", cat='Binary')
         for i in range(n) for j in range(i + 1, n)}
    prob += pulp.lpSum((m - 2 * w[i][j]) * x[i, j]
                       for i in range(n) for j in range(i + 1, n))
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                prob += x[i, j] + x[j, k] - x[i, k] <= 1
                prob += x[i, k] - x[i, j] - x[j, k] <= 0
    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=300)
    prob.solve(solver)
    if prob.status != 1:
        return None, None
    wins = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if int(round(pulp.value(x[i, j]))) == 1:
                wins[i] += 1
            else:
                wins[j] += 1
    result = rankdata(-wins, method='ordinal').astype(int)
    kd = total_kd(result, perms_mat)
    return result, kd

def greedy_refine(sigma, perms_mat, n):
    sigma = sigma.copy()
    cur = total_kd(sigma, perms_mat)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                d = swap_delta(sigma, perms_mat, i, j)
                if d < 0:
                    sigma[i], sigma[j] = sigma[j], sigma[i]
                    cur += d; improved = True
    return sigma, cur

def kemeny_median(perms, n, verbose=True):
    if len(perms) == 0:
        return np.arange(1, n + 1, dtype=int), 0, 'empty'
    if len(perms) == 1:
        return np.array(perms[0], dtype=int), 0, 'single'
    pmat = np.array([np.asarray(p, dtype=int) for p in perms])
    t0 = time.time()
    if HAS_PULP:
        try:
            s, kd = kemeny_ilp(pmat, n)
            if s is not None:
                elapsed = time.time() - t0
                if verbose:
                    print(f"      ILP: TotalKD={kd} [{elapsed:.1f}s]")
                return s, kd, 'ILP'
        except Exception:
            if verbose:
                print(f"      ILP failed, fallback to greedy")
    best_s, best_kd = None, float('inf')
    for trial in range(5):
        if trial == 0:
            avg = np.mean(pmat.astype(float), axis=0)
            s0 = rankdata(avg, method='ordinal').astype(int)
        else:
            s0 = np.random.permutation(n).astype(int) + 1
        s, kd = greedy_refine(s0, pmat, n)
        if kd < best_kd:
            best_kd = kd; best_s = s.copy()
    elapsed = time.time() - t0
    if verbose:
        print(f"      Greedy: TotalKD={best_kd} [{elapsed:.1f}s]")
    return best_s, best_kd, 'Greedy'



def clean_fn(s):
    return re.sub(r'[<>:"/\\|?*≥=\s]', '_', s)

def _save(fig, fname):
    fig.savefig(fname, dpi=SAVE_DPI, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"    Saved: {fname}")

def _panel_label(ax, letter, x=-0.14, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')

def draw_confidence_ellipse(ax, x, y, color, alpha=0.20):
    if len(x) < 3:
        return
    mean_x, mean_y = np.mean(x), np.mean(y)
    cov = np.cov(x, y)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    chi_val = 5.991
    width, height = 2 * np.sqrt(chi_val * np.abs(eigenvalues))
    ellipse = Ellipse((mean_x, mean_y), width, height, angle=angle,
                     facecolor=color, alpha=alpha, edgecolor=color,
                     linewidth=2, linestyle='--')
    ax.add_patch(ellipse)

def _draw_half_violin(ax, data, pos, color, side='right',
                      width=0.36, alpha=0.65, bw='scott'):
    if len(data) < 3:
        return
    try:
        kde = gaussian_kde(data, bw_method=bw)
        y_lo = data.min() - 0.015
        y_hi = data.max() + 0.015
        y_arr = np.linspace(y_lo, y_hi, 300)
        k_arr = kde(y_arr)
        k_arr = k_arr / (k_arr.max() + 1e-12) * width
        if side == 'right':
            ax.fill_betweenx(y_arr, pos, pos + k_arr,
                             alpha=alpha, color=color, linewidth=0, zorder=2)
            ax.plot(pos + k_arr, y_arr, color=color,
                    lw=1.6, alpha=min(alpha + 0.2, 1.0), zorder=3)
        else:
            ax.fill_betweenx(y_arr, pos - k_arr, pos,
                             alpha=alpha, color=color, linewidth=0, zorder=2)
            ax.plot(pos - k_arr, y_arr, color=color,
                    lw=1.6, alpha=min(alpha + 0.2, 1.0), zorder=3)
    except Exception:
        pass

def _draw_full_bean(ax, data, pos, color, width=0.34, alpha=0.55, bw='scott'):
    if len(data) < 3:
        return
    try:
        kde = gaussian_kde(data, bw_method=bw)
        y_lo = data.min() - 0.02
        y_hi = data.max() + 0.02
        y_arr = np.linspace(y_lo, y_hi, 400)
        k_arr = kde(y_arr)
        k_arr = k_arr / (k_arr.max() + 1e-12) * width
        ax.fill_betweenx(y_arr, pos - k_arr, pos + k_arr,
                         alpha=alpha * 0.75, color=color, linewidth=0, zorder=2)
        inner = k_arr * 0.45
        ax.fill_betweenx(y_arr, pos - inner, pos + inner,
                         alpha=0.18, color='white', linewidth=0, zorder=3)
        ax.plot(pos + k_arr, y_arr, color=color, lw=1.8, alpha=0.9, zorder=4)
        ax.plot(pos - k_arr, y_arr, color=color, lw=1.8, alpha=0.9, zorder=4)
    except Exception:
        pass

def _add_significance_bracket(ax, x1, x2, y, p_val, h=0.015):
    stars = get_sig_stars(p_val)
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.2,
            color='#333333', clip_on=False)
    ax.text((x1+x2)/2, y+h+0.002, stars,
            ha='center', va='bottom', fontsize=9,
            color='#333333', fontweight='bold')

# ==================== 主分析类 ====================

class ThreeGroupAnalyzer:

    def __init__(self, df):
        self.df = df
        self.file = None
        self.gc = None; self.groups = []
        self.npg = {}; self.bm = None; self.bs = None
        self.pdf = None; self.pperms = {}; self.patient_ranks = {}
        self.rb = {}; self.gr = {}; self.gnet = {}
        self.top10_disp_genes = []; self.deg_genes = []
        self.traj_df = None
        self.gr_trajectory = {}; self.has_day14 = False
        self.kemeny_methods = {}
        self._kemeny_cache = {}
        self.trend_df = None
        self.parity_summary = {}

    def load(self):
        print("=" * 72)
        print("  基因排名演化 — 置换群分析 ")
        print("  核心指标: Kendall τ | Footrule | Cayley | TCI | n_cyc | Sign")
        print(f"  PuLP: {'✓ ILP可用' if HAS_PULP else '✗ 降级为贪心'}")
        print("=" * 72)
        self.df['疗效组'] = self.df['疗效组'].map(MERGE_MAP)
        print("\n  [INFO] δAF=20 和 δAF=10 合并为 '有效组'")
        ex = set(self.df['疗效组'].unique())
        self.groups = [g for g in GROUPS if g in ex]
        base = self.df[self.df['记录天数'] == 0].copy()
        self.gc = [c for c in base.columns
                   if c not in ['患者ID', '疗效组', '记录天数']]
        n = len(self.gc)
        self.bm = base[self.gc].mean().values
        self.bs = base[self.gc].std().replace(0, 1e-6).values
        for g in self.groups:
            self.npg[g] = len(
                self.df[self.df['疗效组'] == g]['患者ID'].unique())
        print(f"\n  Genes: {n}  |  Patients: {len(base)}")
        for g in self.groups:
            print(f"  {g} ({SHORT[g]}): n={self.npg[g]}")
        available_days = sorted(self.df['记录天数'].unique())
        print(f"\n  可用时间点: {available_days}")
        self.has_day14 = 14 in available_days
        print(f"  D14: {'存在 → 三时间段分析' if self.has_day14 else '缺失 → 仅D0→D30'}")

        print(f"\n  基线同质性检验 (Kruskal-Wallis)...")
        raw_ps = []
        for gene in self.gc:
            arrs = [self.df[(self.df['疗效组'] == g) &
                            (self.df['记录天数'] == 0)][gene].dropna().values
                    for g in self.groups]
            arrs = [a for a in arrs if len(a) > 0]
            if len(arrs) >= 2:
                _, p = kruskal(*arrs); raw_ps.append(p)
            else:
                raw_ps.append(1.0)
        ns_raw = sum(1 for p in raw_ps if p < 0.05)
        if HAS_SM:
            reject, _, _, _ = multipletests(raw_ps, method='fdr_bh', alpha=0.05)
            ns_fdr = sum(reject)
            print(f"    原始 p<0.05: {ns_raw}/{n}")
            print(f"    BH-FDR 显著: {ns_fdr}/{n} "
                  f"{'[基线同质 ✓]' if ns_fdr <= 2 else '[需检查]'}")
        else:
            print(f"    原始 p<0.05: {ns_raw}/{n}")

    def random_baseline(self, nsim=50000):
        print(f"\n  S{len(self.gc)} 随机置换基线 ({nsim} 次模拟)...")
        n = len(self.gc)
        E_kendall   = 0.5
        Var_kendall = (2 * n + 5) / (18.0 * n * (n - 1))
        SD_kendall  = np.sqrt(Var_kendall)
        print(f"\n  Kendall τ 解析公式:")
        print(f"    E[d_K]   = {E_kendall:.4f}")
        print(f"    SD[d_K]  = {SD_kendall:.6f}")

        ks = ['kendall', 'footrule', 'cayley']
        dist = {k: np.zeros(nsim) for k in ks}
        for i in range(nsim):
            p = np.random.permutation(n) + 1
            dist['kendall'][i]  = kendall_dist(p)
            dist['footrule'][i] = footrule_dist(p)
            dist['cayley'][i]   = cayley_dist(p)

        self.rb = {}
        for k in ks:
            v = dist[k]
            self.rb[k] = {'mean': np.mean(v), 'std': np.std(v),
                          'p5': np.percentile(v, 5),
                          'p95': np.percentile(v, 95), 'dist': v}
        self.rb['kendall']['E_analytical']   = E_kendall
        self.rb['kendall']['Var_analytical'] = Var_kendall

    def _get_kemeny_result(self, group, t1, t2):
        cache_key = (group, t1, t2)
        if cache_key in self._kemeny_cache:
            return self._kemeny_cache[cache_key]

        n = len(self.gc)
        pids_g = self.pdf[self.pdf['group'] == group]['pid'].values
        gperms = []
        pid_list = []
        for pid in pids_g:
            ranks = self.patient_ranks.get(pid, {})
            if t1 in ranks and t2 in ranks:
                gperms.append(evo_perm(ranks[t1], ranks[t2]))
                pid_list.append(pid)
        if not gperms:
            return None

        print(f"    {SHORT[group]} D{t1}→D{t2} ({len(gperms)} perms)...")
        pi, tkd, method = kemeny_median(gperms, n, verbose=True)
        self.kemeny_methods[f'{group}_D{t1}D{t2}'] = method


        kd_to_kemeny = [kendall_dist_raw(pi, gperms[i])
                        for i in range(len(gperms))]
        rep_idx = int(np.argmin(kd_to_kemeny))
        representative_pid = pid_list[rep_idx]
        rep_s0 = self.patient_ranks[representative_pid][t1]


        pos_to_gene = make_pos_to_gene(rep_s0, self.gc)
        print(f"      → 代表患者: {representative_pid} "
              f"(与Kemeny距离={kd_to_kemeny[rep_idx]})")

        cycs = cycle_decomp(pi)
        nf   = n - sum(len(c) for c in cycs)
        TCI  = compute_TCI(cycs, nf, n)
        K    = kendall_dist(pi)
        F    = footrule_dist(pi)
        cay  = cayley_dist(pi)
        Gn   = build_net(cycs, self.gc)
        nm   = net_metrics(Gn, cycs)
        mc   = max([len(c) for c in cycs]) if cycs else 0


        cycle_genes = {pos_to_gene.get(j, str(j)) for c in cycs for j in c}
        fixed_genes = set(self.gc) - cycle_genes


        sgn_kemeny = permutation_sign(pi)
        c_total    = count_all_cycles(pi)   # 含不动点的循环总数

        print(f"      → K={K:.3f} TCI={TCI:.3f} n_cyc={len(cycs)} nf={nf}")
        print(f"      → c(π)={c_total}, n-c={n-c_total}, "
              f"sgn={sgn_kemeny:+d} ({parity_str(sgn_kemeny, n)})")

        result = {
            'pi': pi, 'cycs': cycs, 'nf': nf,
            'TCI': TCI, 'K': K, 'footrule': F, 'cayley': cay,
            'net': Gn, 'nm': nm, 'kemeny_total_kd': tkd,
            'total_kd': tkd, 'method': method,
            'n_bp': compute_breakpoints(pi),
            'group_perms': gperms, 'n_used': len(gperms),
            'avg_kd': tkd / len(gperms) if len(gperms) > 0 else 0,
            'n_cyc': len(cycs), 'max_cyc': mc,

            'representative_pid': representative_pid,
            'pos_to_gene': pos_to_gene,
            'cycle_genes': cycle_genes, 'fixed_genes': fixed_genes,

            'sign': sgn_kemeny,
            'c_total': c_total,
            'n_minus_c': n - c_total,
        }

        self._kemeny_cache[cache_key] = result
        return result

    def patient_perms(self):
        print("\n" + "=" * 72)
        print("  第 1 层: 患者层面演化排列")
        print("=" * 72)
        n = len(self.gc); bm = self.bm; bs = self.bs; rows = []
        for pid in sorted(self.df['患者ID'].unique()):
            pd_ = self.df[self.df['患者ID'] == pid]
            g = pd_['疗效组'].iloc[0]
            self.patient_ranks[pid] = {}
            for t in [0, 14, 30]:
                dt = pd_[pd_['记录天数'] == t]
                if len(dt) > 0:
                    zt = (dt[self.gc].values[0].astype(float) - bm) / bs
                    self.patient_ranks[pid][t] = build_rank(zt)
            if 0 not in self.patient_ranks[pid] or \
               30 not in self.patient_ranks[pid]:
                continue
            s0  = self.patient_ranks[pid][0]
            s30 = self.patient_ranks[pid][30]
            pi  = evo_perm(s0, s30)
            self.pperms[pid] = pi

            K    = kendall_dist(pi)
            F    = footrule_dist(pi)
            cay  = cayley_dist(pi)
            cycs = cycle_decomp(pi)
            nf   = n - sum(len(c) for c in cycs)
            TCI  = compute_TCI(cycs, nf, n)
            dn   = float(np.linalg.norm(
                (pd_[pd_['记录天数'] == 30][self.gc].values[0] - bm) / bs -
                (pd_[pd_['记录天数'] == 0][self.gc].values[0] - bm) / bs))
            Kz   = (K - self.rb['kendall']['mean']) / \
                   (self.rb['kendall']['std'] + 1e-10)


            sgn = permutation_sign(pi)
            c_total_pat = count_all_cycles(pi)

            rows.append({
                'pid': pid, 'group': g, 'grank': RANK[g],
                'kendall':    K,
                'footrule':   F,
                'cayley':     cay,
                'TCI':        TCI,
                'n_cyc':      len(cycs),
                'max_cyc':    max([len(c) for c in cycs]) if cycs else 1,
                'n_fix':      nf,
                'delta_norm': dn,
                'K_z':        Kz,
                'n_bp':       compute_breakpoints(pi),

                'sign':       sgn,
                'c_total':    c_total_pat,
                'n_minus_c':  n - c_total_pat,
            })
        self.pdf = pd.DataFrame(rows)

        print(f"\n  完成: {len(self.pdf)} 例患者")
        for g in self.groups:
            s = self.pdf[self.pdf['group'] == g]
            print(f"  {g:10s} n={len(s)} K={s['kendall'].mean():.4f} "
                  f"TCI={s['TCI'].mean():.3f}")

    def trend_tests(self):
        print("\n" + "=" * 72)
        print("=" * 72)
        df = self.pdf
        metrics = [(col, lab, True) for col, lab in CORE_METRICS]
        rows = []
        for col, lab, is_main in metrics:
            if col not in df.columns:
                continue
            gd  = [df[df['group'] == g][col].dropna().values
                   for g in self.groups]
            gdc = [g_ for g_ in gd if len(g_) > 0]
            _, jtz, jtp = jt_test(gdc, 'decreasing')
            v = df[[col, 'grank']].dropna()
            rho, rhop = spearmanr(v['grank'], v[col]) \
                if len(v) > 2 else (0, 1)
            minp = min(jtp, rhop)
            row = {'metric': col, 'label': lab,
                   'JT_z': jtz, 'JT_p': jtp,
                   'rho': rho, 'rho_p': rhop, 'min_p': minp}
            rows.append(row)
        self.trend_df = pd.DataFrame(rows)

    def group_analysis(self):
        print("\n" + "=" * 72)
        print("  组级 Kemeny 中位数 (D0→D30)")
        print("=" * 72)
        for g in self.groups:
            r = self._get_kemeny_result(g, 0, 30)
            if r is None:
                print(f"  {g:10s}  [无数据]"); continue
            self.gr[g] = r
            self.gnet[g] = r['net']
            print(f"  {SHORT[g]:10s} K={r['K']:.3f} TCI={r['TCI']:.3f} "
                  f"cyc={r['n_cyc']} method={r['method']}")


    def parity_analysis(self):
        print("\n" + "=" * 72)
        print("  [v5.9] 置换奇偶性（符号）分析")
        print("  定义: sgn(π) = (-1)^(n-c(π))，c(π)含不动点在内的循环总数")
        print("  sgn=+1 → 偶置换 ∈ A_n；sgn=-1 → 奇置换 ∉ A_n")
        print("=" * 72)

        n = len(self.gc)


        print(f"\n  患者层面演化置换奇偶性统计 (D0→D30):")
        print(f"  {'Group':10s}  {'n':>4}  {'偶(+1)':>6}  {'奇(-1)':>6}  "
              f"{'偶%':>6}  {'均c(π)':>7}  {'均n-c':>7}")
        print("  " + "─" * 58)

        parity_rows = []
        for g in self.groups:
            s = self.pdf[self.pdf['group'] == g]
            n_total = len(s)
            n_even  = int((s['sign'] == 1).sum())
            n_odd   = int((s['sign'] == -1).sum())
            even_pct = n_even / n_total * 100 if n_total > 0 else 0
            mean_c   = s['c_total'].mean()
            mean_nc  = s['n_minus_c'].mean()
            print(f"  {SHORT[g]:10s}  {n_total:>4}  {n_even:>6}  {n_odd:>6}  "
                  f"{even_pct:>5.1f}%  {mean_c:>7.2f}  {mean_nc:>7.2f}")
            parity_rows.append({
                'group': g, 'group_short': SHORT[g],
                'n_total': n_total, 'n_even': n_even, 'n_odd': n_odd,
                'even_pct': even_pct, 'mean_c': mean_c, 'mean_nc': mean_nc,
            })
        self.parity_summary['patient'] = parity_rows


        print(f"\n  组级 Kemeny 中位数奇偶性 (D0→D30):")
        print(f"  {'Group':10s}  {'非平凡循环':>10}  {'不动点':>6}  "
              f"{'c(π)':>6}  {'n-c':>5}  {'sgn':>4}  {'奇偶':>20}")
        print("  " + "─" * 72)

        kemeny_parity_rows = []
        for g in self.groups:
            r = self.gr.get(g)
            if r is None:
                continue
            cycs   = r['cycs']
            nf     = r['nf']
            c_tot  = r['c_total']
            n_mc   = r['n_minus_c']
            sgn    = r['sign']
            ps     = parity_str(sgn, n)
            print(f"  {SHORT[g]:10s}  {len(cycs):>10}  {nf:>6}  "
                  f"{c_tot:>6}  {n_mc:>5}  {sgn:>+4}  {ps}")
            kemeny_parity_rows.append({
                'group': g, 'group_short': SHORT[g],
                'n_nontrivial_cycles': len(cycs),
                'n_fixed': nf, 'c_total': c_tot,
                'n_minus_c': n_mc, 'sign': sgn,
                'parity': ps,
            })
        self.parity_summary['kemeny'] = kemeny_parity_rows


        print(f"\n  [理论验证] 随机置换的偶置换期望比例 = 1/2 = 50.0%")
        print(f"  以上统计可与此理论值对比，检验各疗效组是否存在系统性偏差。")
        print(f"\n  [论文数据] 用于奇偶性段落:")
        for row in kemeny_parity_rows:
            g_short = row['group_short']
            c       = row['c_total']
            nc      = row['n_minus_c']
            sgn     = row['sign']
            ps      = row['parity']
            parity_word = "偶数" if nc % 2 == 0 else "奇数"
            print(f"  {g_short}组: c(π)={c}, n-c={nc}（{parity_word}），"
                  f"sgn={sgn:+d}，{ps}")

    def group_trajectory_analysis(self):
        if not self.has_day14:
            print("\n  [跳过] D14 缺失"); return
        print("\n" + "=" * 72)
        print("  组级 Kemeny 中位数 × 三时间段")
        print("=" * 72)
        self.gr_trajectory = {}
        for g in self.groups:
            self.gr_trajectory[g] = {}
            for t1, t2, label, _ in TIME_PAIRS:
                r = self._get_kemeny_result(g, t1, t2)
                if r is None:
                    continue
                key = f'{t1}_{t2}'
                self.gr_trajectory[g][key] = {**r, 'label': label}


    def gene_analysis(self):
        print("\n" + "=" * 72)
        print("  基因水平排序置换分析")
        print("=" * 72)
        n = len(self.gc); df = self.pdf; gd = {}


        for g in self.groups:
            pids = df[df['group'] == g]['pid'].values
            ds = np.zeros((len(pids), n))
            for ki, pid in enumerate(pids):
                s0  = self.patient_ranks.get(pid, {}).get(0)
                s30 = self.patient_ranks.get(pid, {}).get(30)
                if s0 is not None and s30 is not None:
                    ds[ki] = np.abs(s30 - s0)
            gd[g] = np.mean(ds, axis=0)

        diff = gd['δAF≥40'] - gd['δAF<0']

        all_order = np.argsort(-np.abs(diff))
        top = all_order[:10]

        self.gene_disp = gd
        self.top10_disp_genes = [self.gc[i] for i in top]


        g_headers = "  ".join(f"{SHORT[g]:>10}" for g in self.groups)
        sep_len = 14 + 10 * len(self.groups) + 2 * (len(self.groups) - 1) + 16 + 9
        print(f"\n  全部 {n} 个基因平均绝对位移 |rank_D30 - rank_D0|")
        print(f"  （按 |Δ(High-None)| 降序；Top-10 以 ◀ 标注）")
        print(f"\n  {'Rank':>4}  {'Gene':>12}  {g_headers}  {'Δ(High-None)':>13}  {'标注':>6}")
        print("  " + "─" * sep_len)
        for rank_i, idx in enumerate(all_order):
            gene   = self.gc[idx]
            vals   = "  ".join(f"{gd[g][idx]:>10.3f}" for g in self.groups)
            d_val  = diff[idx]
            marker = "◀ Top-10" if rank_i < 10 else ""
            print(f"  {rank_i+1:>4}  {gene:>12}  {vals}  {d_val:>+13.3f}  {marker}")


        print(f"\n  Top-10 差异基因汇总（|Δ(High-None)| 最大的10个）:")
        print(f"\n  {'Rank':>4}  {'Gene':>12}  {g_headers}  {'Δ(High-None)':>13}")
        print("  " + "─" * (sep_len - 9))
        for rank_i, idx in enumerate(top):
            gene  = self.gc[idx]
            vals  = "  ".join(f"{gd[g][idx]:>10.3f}" for g in self.groups)
            d_val = diff[idx]
            print(f"  {rank_i+1:>4}  {gene:>12}  {vals}  {d_val:>+13.3f}")

        print(f"\n  Top-10 基因: {self.top10_disp_genes}")

    def deg_compare(self):
        print("\n" + "=" * 72)
        print("  传统 DEG 比较")
        print("=" * 72)
        n = len(self.gc); bm = self.bm; bs = self.bs

        def gdz(grp):
            rs = []
            for pid in self.df[self.df['疗效组'] == grp]['患者ID'].unique():
                s30 = self.df[(self.df['患者ID'] == pid) &
                              (self.df['记录天数'] == 30)][self.gc]
                s0  = self.df[(self.df['患者ID'] == pid) &
                              (self.df['记录天数'] == 0)][self.gc]
                if len(s0) > 0 and len(s30) > 0:
                    rs.append((s30.values[0] - bm) / bs -
                               (s0.values[0] - bm) / bs)
            return np.array(rs) if rs else np.zeros((0, n))

        hi = gdz('δAF≥40'); no = gdz('δAF<0')
        sig = set(); raw_ps = []
        if len(hi) > 0 and len(no) > 0:
            for i, gene in enumerate(self.gc):
                _, p = mannwhitneyu(hi[:, i], no[:, i],
                                    alternative='two-sided')
                raw_ps.append(p)
                if p < 0.05: sig.add(gene)
        print(f"\n  DEG p<0.05: {len(sig)}")
        self.deg_genes = sorted(sig)
        overlap = set(self.top10_disp_genes) & set(self.deg_genes)
        print(f"  与置换Top10重叠: "
              f"{sorted(overlap) if overlap else '空集 (互补)'}")

    def trajectory_analysis(self):
        if not self.has_day14:
            print("\n  [跳过] D14 缺失"); return
        print("\n" + "=" * 72)
        print("  患者层面演化轨迹")
        print("=" * 72)
        rows = []; skipped = 0
        for pid in sorted(self.patient_ranks.keys()):
            ranks = self.patient_ranks[pid]
            if not all(t in ranks for t in [0, 14, 30]):
                skipped += 1; continue
            g    = self.pdf[self.pdf['pid'] == pid]['group'].iloc[0]
            pi_e = evo_perm(ranks[0],  ranks[14])
            pi_l = evo_perm(ranks[14], ranks[30])
            pi_t = evo_perm(ranks[0],  ranks[30])
            Ke = kendall_dist(pi_e); Kl = kendall_dist(pi_l)
            Kt = kendall_dist(pi_t)
            Fe = footrule_dist(pi_e); Fl = footrule_dist(pi_l)
            Ce = cayley_dist(pi_e);   Cl = cayley_dist(pi_l)
            Kr = Ke / (Ke + Kl + 1e-10)
            Fr = Fe / (Fe + Fl + 1e-10)
            gap = abs(Ke + Kl - Kt)
            rows.append({
                'pid': pid, 'group': g, 'grank': RANK[g],
                'K_early': Ke, 'K_late': Kl, 'K_total_check': Kt,
                'K_early_ratio': Kr, 'F_early': Fe, 'F_late': Fl,
                'F_early_ratio': Fr, 'Cayley_early': Ce,
                'Cayley_late': Cl, 'K_linearity_gap': gap
            })
        self.traj_df = pd.DataFrame(rows)
        print(f"  纳入: {len(self.traj_df)} 例 (跳过 {skipped})")

    # ==================================================================
    #  图表
    # ==================================================================

    def fig1_overview(self):
        df  = self.pdf
        rb  = self.rb['kendall']
        CL  = [COLORS[g] for g in GROUPS]
        ng  = len(GROUPS)

        fig, axes = plt.subplots(1, 3, figsize=(14, 5.5))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.88,
                            bottom=0.14, wspace=0.44)

        ax = axes[0]
        ax.set_facecolor('white')
        rng = np.random.default_rng(42)
        for gi, g in enumerate(GROUPS):
            vals = df[df['group'] == g]['kendall'].dropna().values
            c = COLORS[g]; pos = gi
            if len(vals) >= 3:
                _draw_half_violin(ax, vals, pos + 0.06, c,
                                  side='right', width=0.38, alpha=0.60)
                jit = rng.uniform(-0.055, 0.055, len(vals))
                ax.scatter(pos - 0.20 + jit, vals, s=24, alpha=0.75,
                           color=c, edgecolors='white', linewidths=0.4,
                           zorder=4)
                ax.boxplot(vals, positions=[pos], widths=0.12,
                           patch_artist=True, showfliers=False,
                           showmeans=False, zorder=5,
                           medianprops=dict(color=c, lw=2.4,
                                            solid_capstyle='round'),
                           boxprops=dict(facecolor='white',
                                         edgecolor=c, lw=1.6),
                           whiskerprops=dict(color=c, lw=1.3),
                           capprops=dict(color=c, lw=1.6))
        ax.axhline(rb['mean'], color='#888888', ls='--', lw=1.1,
                   alpha=0.8, label=f"Baseline={rb['mean']:.3f}", zorder=1)
        ax.set_xticks(range(ng))
        ax.set_xticklabels([f"{SHORT[g]}\n(n={self.npg[g]})"
                            for g in GROUPS], fontsize=9)
        ax.set_ylabel('Kendall τ distance', fontsize=10)
        ax.set_title('(A) Raincloud: group distribution',
                     fontweight='bold', pad=8)
        ax.set_xlim(-0.58, ng - 0.30)
        ax.legend(fontsize=8.5, loc='upper right',
                  bbox_to_anchor=(1.0, 1.0), framealpha=0.9)
        _panel_label(ax, 'A')

        ax2 = axes[1]
        ax2.set_facecolor('white')
        rng2 = np.random.default_rng(99)
        for g in GROUPS:
            s = df[df['group'] == g]
            jit = rng2.uniform(-0.12, 0.12, len(s))
            ax2.scatter(s['grank'] + jit, s['kendall'], s=36, alpha=0.75,
                        color=COLORS[g], edgecolors='white', linewidths=0.4,
                        label=SHORT[g], zorder=3)
        m_, b_ = np.polyfit(df['grank'], df['kendall'], 1)
        x_ = np.linspace(0.7, ng + 0.3, 50)
        ax2.plot(x_, m_ * x_ + b_, color='#444444', lw=1.4,
                 ls='--', alpha=0.7)
        ax2.set_xlabel(f'Efficacy rank (1=None → {ng}=High)', fontsize=10)
        ax2.set_ylabel('Kendall τ', fontsize=10)
        ax2.set_title('(B) Rank correlation', fontweight='bold', pad=8)
        ax2.legend(fontsize=8.5, loc='lower right',
                   bbox_to_anchor=(1.0, 0.0), framealpha=0.9)
        ax2.set_xlim(0.5, ng + 0.5)
        _panel_label(ax2, 'B')

        ax3 = axes[2]
        ax3.set_facecolor('white')
        x = np.arange(ng)
        means = [df[df['group'] == g]['kendall'].mean() for g in GROUPS]
        sems  = [df[df['group'] == g]['kendall'].std() /
                 np.sqrt(max(1, self.npg[g])) for g in GROUPS]
        bars = ax3.bar(x, means, yerr=sems, color=CL, alpha=0.78,
                       width=0.54, edgecolor='white', capsize=4.0,
                       error_kw=dict(lw=1.2, capthick=1.2))
        for b_bar, m_val, se_val in zip(bars, means, sems):
            ax3.text(b_bar.get_x() + b_bar.get_width() / 2,
                     m_val + se_val + 0.004, f'{m_val:.4f}',
                     ha='center', fontsize=8.5, fontweight='bold')
        ax3.axhline(rb['mean'], color='#888888', ls='--', lw=1.0)
        ax3.set_xticks(x)
        ax3.set_xticklabels([SHORT[g] for g in GROUPS])
        ax3.set_ylabel('Mean Kendall τ ± SEM', fontsize=10)
        ax3.set_title('(C) Group means ± SEM', fontweight='bold', pad=8)
        ax3.set_ylim(bottom=0.28)
        _panel_label(ax3, 'C')

        fig.suptitle('Kendall τ Distance across Efficacy Groups (D0→D30)',
                     fontsize=11, fontweight='bold', y=0.97)
        _save(fig, 'Fig1_Kendall_3g.png')

    def fig2_multi_violin(self):
        df   = self.pdf
        mets = CORE_METRICS

        fig = plt.figure(figsize=(15, 10.5))
        gs  = gridspec.GridSpec(2, 3, figure=fig, left=0.07, right=0.97,
                                top=0.90, bottom=0.08,
                                hspace=0.60, wspace=0.44)
        rng = np.random.default_rng(42)

        for idx, ((met, lab), letter) in enumerate(zip(mets, 'ABCDE')):
            row, col = divmod(idx, 3)
            ax = fig.add_subplot(gs[row, col])
            ax.set_facecolor('white')

            all_vals_met = df[met].dropna().values
            y_max_auto = (np.percentile(all_vals_met, 97) * 1.18
                          if len(all_vals_met) > 0 else None)

            group_vals_list = []
            for gi, g in enumerate(GROUPS):
                vals = df[df['group'] == g][met].dropna().values
                c = COLORS[g]; pos = gi + 1
                if len(vals) >= 3:
                    _draw_full_bean(ax, vals, pos, c, width=0.34, alpha=0.62)
                    jit = rng.uniform(-0.09, 0.09, len(vals))
                    ax.scatter(pos + jit, vals, s=20, alpha=0.82,
                               color=c, edgecolors='white',
                               linewidths=0.3, zorder=5)
                    ax.boxplot(vals, positions=[pos], widths=0.11,
                               patch_artist=True, showfliers=False,
                               showmeans=True, zorder=6,
                               medianprops=dict(color='white', lw=2.8,
                                                solid_capstyle='round'),
                               meanprops=dict(marker='D', markersize=6,
                                              markerfacecolor='white',
                                              markeredgecolor='white',
                                              markeredgewidth=0.5),
                               boxprops=dict(facecolor=c, edgecolor='white',
                                             lw=1.0, alpha=0.92),
                               whiskerprops=dict(color='#666', lw=1.2),
                               capprops=dict(color='#666', lw=1.4))
                    group_vals_list.append((pos, c, vals))

            if met in self.rb:
                ax.axhline(self.rb[met]['mean'],
                           color='#888888', ls='--', lw=1.1,
                           alpha=0.75, label='Random μ')
                ax.axhspan(self.rb[met]['p5'], self.rb[met]['p95'],
                           alpha=0.07, color='#888888')

            gvals = [df[df['group'] == g][met].dropna().values
                     for g in GROUPS]
            if len(gvals) >= 3 and all(len(v) > 0 for v in gvals):
                _, p01 = mannwhitneyu(gvals[0], gvals[2],
                                      alternative='two-sided')
                if met != 'n_cyc':
                    y_bracket = (y_max_auto or ax.get_ylim()[1]) * 0.94
                    stars = get_sig_stars(p01)
                    if stars != 'ns':
                        ax.annotate('', xy=(3, y_bracket),
                                    xytext=(1, y_bracket),
                                    arrowprops=dict(arrowstyle='-',
                                                    color='#333333', lw=1.2))
                        ax.text(2, y_bracket * 1.01, stars,
                                ha='center', fontsize=9,
                                fontweight='bold', color='#333333')

            ax.set_xticks(range(1, len(GROUPS) + 1))
            ax.set_xticklabels([SHORT[g] for g in GROUPS],
                               fontsize=9, fontweight='bold')
            ax.set_ylabel(lab, fontsize=9.5, fontweight='bold')
            ax.set_title(f'({letter}) {lab}', fontweight='bold',
                         fontsize=10.5, pad=8)
            if met == 'n_cyc' and y_max_auto is not None:
                ax.set_ylim(top=y_max_auto)
            _panel_label(ax, letter, x=-0.14, y=1.10)
            for sp in ['top', 'right']:
                ax.spines[sp].set_visible(False)

            if group_vals_list:
                all_data_maxes = [np.max(vals) for _, _, vals in group_vals_list]
                global_data_max = max(all_data_maxes)
                y_lo_now, y_hi_now = ax.get_ylim()
                y_range_now = y_hi_now - y_lo_now
                label_offset = y_range_now * 0.06
                unified_label_y = global_data_max + label_offset
                required_top = unified_label_y + y_range_now * 0.08
                ax.set_ylim(bottom=y_lo_now,
                            top=max(y_hi_now, required_top))
                for pos, c, vals in group_vals_list:
                    m_val = np.mean(vals)
                    ax.text(pos, unified_label_y,
                            f'μ={m_val:.3f}',
                            ha='center', va='bottom',
                            fontsize=8.0, fontweight='bold',
                            color=c, zorder=8, clip_on=False)

        ax_leg = fig.add_subplot(gs[1, 2])
        ax_leg.axis('off')
        handles = [mpatches.Patch(facecolor=COLORS[g], alpha=0.75,
                                  edgecolor='white', label=SHORT[g])
                   for g in GROUPS]
        handles += [
            Line2D([0], [0], color='#888888', ls='--', lw=1.4,
                   label='Random baseline'),
            Line2D([0], [0], color='white', lw=0, marker='D',
                   markerfacecolor='white', markersize=7,
                   markeredgecolor='#555555', label='Mean (diamond)'),
            Line2D([0], [0], color='white', lw=2.5,
                   solid_capstyle='round', label='Median (white line)'),
        ]
        ax_leg.legend(handles=handles, loc='center', fontsize=9.5,
                      framealpha=0.95, title='Legend', title_fontsize=10,
                      edgecolor='#cccccc')

        fig.suptitle('Five Core Metrics — Bean Chart by Group (D0→D30)',
                     fontsize=12, fontweight='bold', y=0.97)
        _save(fig, 'Fig2_multi_violin_3g.png')

    def fig3_cycles(self):
        n   = len(self.gc)
        pal = plt.cm.tab10(np.linspace(0, 0.9, 10))
        time_panels = [(0, 30, 'D0 → D30')]
        if self.has_day14:
            time_panels = [(0, 14, 'D0 → D14'),
                           (0, 30, 'D0 → D30'),
                           (14, 30, 'D14 → D30')]
        n_panels = len(time_panels)
        for group in GROUPS:
            gname = SHORT[group]
            fig = plt.figure(figsize=(6 * n_panels, 7.0))
            gs_fig = gridspec.GridSpec(1, n_panels, figure=fig,
                                       left=0.03, right=0.99, top=0.86,
                                       bottom=0.06, wspace=0.12)
            for ci, (t1, t2, tl) in enumerate(time_panels):
                ax = fig.add_subplot(gs_fig[ci])
                ax.set_facecolor('white')
                r = self._get_kemeny_result(group, t1, t2)
                if r is None:
                    ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                            transform=ax.transAxes, fontsize=12)
                    ax.set_title(f'({chr(65+ci)}) {tl}',
                                 fontweight='bold', fontsize=10, pad=7)
                    ax.set_xticks([]); ax.set_yticks([]); continue
                pi   = r['pi']
                cycs = r['cycs']
                nf   = r['nf']
                TCI  = r['TCI']
                n_used = r['n_used']

                pos_to_gene = r['pos_to_gene']

                cycs_s = sorted(cycs, key=len); nc = len(cycs_s)
                if nc == 0:
                    ax.text(0.5, 0.5, f'No cycles\n{nf} fixed points',
                            ha='center', va='center', transform=ax.transAxes,
                            fontsize=12)
                    ax.set_title(f'({chr(65+ci)}) {tl}',
                                 fontweight='bold', fontsize=10, pad=7)
                    ax.set_xticks([]); ax.set_yticks([]); continue
                sc = max(0.55, 0.92 - 0.04 * nc)
                br = 0.65 * sc
                sr = 0.35 * sc
                mr = br + (nc - 1) * sr + 0.50
                ax.set_xlim(-mr, mr); ax.set_ylim(-mr, mr)
                ax.set_aspect('equal')
                for ci2, cyc in enumerate(cycs_s):
                    col = pal[ci2 % 10]; nc2 = len(cyc)
                    r2  = br + ci2 * sr
                    ang = np.linspace(0, 2 * np.pi, nc2, endpoint=False)
                    xp  = r2 * np.cos(ang); yp = r2 * np.sin(ang)
                    ax.scatter(xp, yp, s=120, c=[col], alpha=0.88,
                               edgecolors='white', linewidths=0.8, zorder=3)
                    for k in range(nc2):
                        ax.annotate('',
                            xy=(xp[(k+1) % nc2], yp[(k+1) % nc2]),
                            xytext=(xp[k], yp[k]),
                            arrowprops=dict(arrowstyle='->', color=col,
                                lw=1.5, alpha=0.78, shrinkA=8, shrinkB=8,
                                connectionstyle='arc3,rad=0.09'))
                    if ci2 >= nc - 2 or nc2 <= 4:
                        for k in range(min(4, nc2)):

                            gene_label = pos_to_gene.get(cyc[k], str(cyc[k]))
                            ax.text((r2+0.12)*np.cos(ang[k]),
                                    (r2+0.12)*np.sin(ang[k]),
                                    gene_label,
                                    ha='center', va='center',
                                    fontsize=6.0, fontweight='bold',
                                    bbox=dict(boxstyle='round,pad=0.12',
                                              fc='white', ec='#bbbbbb',
                                              alpha=0.90, lw=0.5), zorder=5)
                roman = ['(i)', '(ii)', '(iii)']
                ax.set_title(f'{roman[ci]} {tl}',
                             fontweight='bold', fontsize=16, pad=10)
                ax.text(0.5, -0.12,
                        f'{nc} cycles | {nf} fixed pts | TCI={TCI:.3f} | n={n_used}',
                        ha='center', va='top', transform=ax.transAxes,
                        fontsize=16, color='#444444', fontweight='bold')
                ax.set_xticks([]); ax.set_yticks([])
            fig.suptitle(f'Kemeny Cycle Decomposition — {gname} Group',
                         fontsize=16, fontweight='bold', y=0.92)
            _save(fig, f'Fig3_{clean_fn(group)}_cycles.png')

    def fig4_network(self):
        for group in GROUPS:
            r = self.gr[group]
            G = r['net']
            cycs = r['cycs']
            nm = r['nm']
            ng_ = len(self.gc)
            gname = SHORT[group]

            pos_to_gene = r['pos_to_gene']

            fig, ax = plt.subplots(figsize=(12.0, 11.0))
            fig.subplots_adjust(left=0.02, right=0.80, top=0.88, bottom=0.04)
            ax.set_facecolor('#FAFBFC')

            cycs_s = sorted(cycs, key=len, reverse=True)
            nc_color = ['#D0D0D0'] * ng_
            nc_dark = ['#A0A0A0'] * ng_
            nc_light = ['#E8E8E8'] * ng_
            ns_ = [260] * ng_
            node_cycle_idx = [-1] * ng_

            for ci2, cyc in enumerate(cycs_s):
                main_c, dark_c, light_c = CYCLE_PALETTE[ci2 % len(CYCLE_PALETTE)]
                size = min(920, 460 + len(cyc) * 16)
                for p in cyc:
                    nc_color[p - 1] = main_c
                    nc_dark[p - 1] = dark_c
                    nc_light[p - 1] = light_c
                    ns_[p - 1] = size
                    node_cycle_idx[p - 1] = ci2

            try:
                pos = nx.kamada_kawai_layout(G, scale=2.8)
            except Exception:
                pos = nx.spring_layout(G, k=2.2, iterations=500, seed=42)
            for i in range(ng_):
                if i not in pos:
                    pos[i] = np.random.uniform(-1.5, 1.5, 2)

            all_weights = np.array([d['weight']
                                    for _, _, d in G.edges(data=True)],
                                   dtype=float)
            if len(all_weights) > 0:
                w_p30 = np.percentile(all_weights, 30)
                w_p70 = np.percentile(all_weights, 70)
                w_max = all_weights.max()
                w_min = all_weights.min()
            else:
                w_p30 = w_p70 = w_max = w_min = 1.0

            def _edge_lw(w, lo, hi, lw_lo=0.8, lw_hi=4.5):
                if hi <= lo:
                    return (lw_lo + lw_hi) / 2
                return lw_lo + (lw_hi - lw_lo) * (w - lo) / (hi - lo + 1e-8)

            for u, v, d in G.edges(data=True):
                ci_u = node_cycle_idx[u]
                ci_v = node_cycle_idx[v]
                if ci_u != ci_v:
                    ax.plot([pos[u][0], pos[v][0]],
                            [pos[u][1], pos[v][1]],
                            color='#9DAAB8', alpha=0.35,
                            lw=0.8, zorder=1, solid_capstyle='round')

            for ci2, cyc in enumerate(cycs_s):
                main_c, dark_c, light_c = CYCLE_PALETTE[ci2 % len(CYCLE_PALETTE)]
                cyc_set = set(p - 1 for p in cyc)

                edges_in_cycle = [(u, v, d) for u, v, d in G.edges(data=True)
                                  if u in cyc_set and v in cyc_set]
                if not edges_in_cycle:
                    continue

                for u, v, d in edges_in_cycle:
                    w = d['weight']
                    if w <= w_p30:
                        lw = _edge_lw(w, w_min, w_p30, 0.8, 1.6)
                        ax.plot([pos[u][0], pos[v][0]],
                                [pos[u][1], pos[v][1]],
                                color=light_c, alpha=0.55, lw=lw,  # 原0.38
                                zorder=2, solid_capstyle='round')

                for u, v, d in edges_in_cycle:
                    w = d['weight']
                    if w_p30 < w <= w_p70:
                        lw = _edge_lw(w, w_p30, w_p70, 1.6, 3.0)
                        ax.plot([pos[u][0], pos[v][0]],
                                [pos[u][1], pos[v][1]],
                                color=main_c, alpha=0.72, lw=lw,  # 原0.58
                                zorder=3, solid_capstyle='round')

                for u, v, d in edges_in_cycle:
                    w = d['weight']
                    if w > w_p70:
                        lw = _edge_lw(w, w_p70, w_max, 3.0, 5.5)
                        ax.plot([pos[u][0], pos[v][0]],
                                [pos[u][1], pos[v][1]],
                                color=dark_c, alpha=0.88, lw=lw,
                                zorder=4, solid_capstyle='round')

            fixed_nodes = [i for i in range(ng_) if node_cycle_idx[i] < 0]
            if fixed_nodes:
                fx = [pos[i][0] for i in fixed_nodes]
                fy = [pos[i][1] for i in fixed_nodes]
                ax.scatter(fx, fy, s=520, c='#E0E0E0', marker='D',
                           edgecolors='none', alpha=0.35, zorder=5)
                ax.scatter(fx, fy, s=290, c='#D0D0D0', marker='D',
                           edgecolors='#A0A0A0', linewidths=1.8,
                           alpha=0.92, zorder=6)

            for ci2, cyc in enumerate(cycs_s):
                main_c, dark_c, light_c = CYCLE_PALETTE[ci2 % len(CYCLE_PALETTE)]
                xs = [pos[p - 1][0] for p in cyc]
                ys = [pos[p - 1][1] for p in cyc]
                sizes = [ns_[p - 1] for p in cyc]

                ax.scatter(xs, ys, s=[s * 1.65 for s in sizes],
                           c=light_c, edgecolors='none',
                           alpha=0.22, zorder=7)
                ax.scatter(xs, ys, s=[s * 1.18 for s in sizes],
                           c=main_c, edgecolors='none',
                           alpha=0.18, zorder=8)
                ax.scatter(xs, ys, s=sizes, c=main_c,
                           edgecolors='white', linewidths=2.4,
                           alpha=0.97, zorder=9)

            deg = dict(G.degree())
            labeled = set()

            def _make_label_bgcolor(hex_color, blend=0.10):
                try:
                    rgb = mcolors.to_rgb(hex_color)
                    blended = tuple(1.0 - (1.0 - c_) * blend for c_ in rgb)
                    return blended
                except Exception:
                    return (1.0, 1.0, 1.0)

            if fixed_nodes:
                top_fixed = sorted(fixed_nodes,
                                   key=lambda x: deg.get(x, 0),
                                   reverse=True)[:2]
                for i in top_fixed:
                    labeled.add(i)
                    x_, y_ = pos[i]
                    a_ = np.arctan2(y_, x_) if (x_ != 0 or y_ != 0) else 0
                    offset = 0.60

                    gene_label = pos_to_gene.get(i + 1, str(i + 1))
                    ax.text(x_ + offset * np.cos(a_),
                            y_ + offset * np.sin(a_),
                            gene_label,
                            fontsize=7.8, fontweight='bold',
                            ha='center', va='center', color='#555555',
                            bbox=dict(boxstyle='round,pad=0.20',
                                      fc=(0.96, 0.96, 0.96),
                                      ec='#AAAAAA',
                                      alpha=0.96, lw=0.9), zorder=11)

            for ci2, cyc in enumerate(cycs_s):
                main_c, dark_c, light_c = CYCLE_PALETTE[ci2 % len(CYCLE_PALETTE)]
                idx_list = [p - 1 for p in cyc]
                top_n = min(3, len(idx_list))
                top_nodes = sorted(idx_list,
                                   key=lambda x: deg.get(x, 0),
                                   reverse=True)[:top_n]
                bg_color = _make_label_bgcolor(main_c, blend=0.12)

                for i in top_nodes:
                    if i in labeled:
                        continue
                    labeled.add(i)
                    x_, y_ = pos[i]
                    a_ = np.arctan2(y_, x_) if (x_ != 0 or y_ != 0) else 0
                    offset = 0.68

                    gene_label = pos_to_gene.get(i + 1, str(i + 1))
                    ax.text(x_ + offset * np.cos(a_),
                            y_ + offset * np.sin(a_),
                            gene_label,
                            fontsize=8.5, fontweight='bold',
                            ha='center', va='center',
                            color=dark_c,
                            bbox=dict(boxstyle='round,pad=0.22',
                                      fc=bg_color,
                                      ec=main_c,
                                      alpha=0.97, lw=1.3), zorder=11)

            handles = []
            for ci2, c in enumerate(cycs_s):
                main_c, dark_c, light_c = CYCLE_PALETTE[ci2 % len(CYCLE_PALETTE)]
                handles.append(mpatches.Patch(
                    facecolor=main_c, edgecolor=dark_c,
                    linewidth=1.2, alpha=0.92,
                    label=f'Cycle {ci2 + 1}  ({len(c)} genes)'))
            if r['nf'] > 0:
                handles.append(mpatches.Patch(
                    facecolor='#D0D0D0', edgecolor='#A0A0A0',
                    linewidth=1.2, alpha=0.90,
                    label=f'Fixed points  ({r["nf"]})'))

            legend = ax.legend(
                handles=handles, loc='upper left',
                fontsize=9.5, frameon=True,
                edgecolor='#BBBBBB',
                bbox_to_anchor=(1.01, 1.0),
                framealpha=0.97, borderaxespad=0)
            legend.get_frame().set_linewidth(1.2)

            ax.set_title(
                f'Co-cycle Network — {gname} Group\n'
                f'Density={nm["density"]:.3f}  |  Q={nm["Q"]:.3f}  |  '
                f'TotalKD={r["kemeny_total_kd"]}  |  '
                f'Cycles={r["n_cyc"]}  |  Fixed={r["nf"]}',
                fontsize=11, fontweight='bold', pad=12,
                color='#1A1A2E')

            ax.set_aspect('equal')
            ax.axis('off')
            _save(fig, f'Fig4_{clean_fn(group)}_network.png')

    def fig5_random_ridge(self):
        df = self.pdf
        panels = [('kendall',  'Kendall τ distance',   0.10),
                  ('footrule', 'Footrule distance',     0.10),
                  ('cayley',   'Cayley distance',       0.35)]

        group_gradient_colors = {
            'δAF≥40': ['#1A3A6B', '#1A6FBF', '#6BAED6', '#C6DBEF'],
            '有效组':  ['#1A5C2A', '#2DA84E', '#74C476', '#C7E9C0'],
            'δAF<0':  ['#8B0000', '#D63B2F', '#FC8D59', '#FDCC8A'],
        }

        fig, axes = plt.subplots(1, 3, figsize=(16, 7.0))
        fig.subplots_adjust(left=0.07, right=0.97, top=0.87,
                            bottom=0.10, wspace=0.36)

        for pi_idx, (met, lab, rb_bw) in enumerate(panels):
            ax = axes[pi_idx]
            ax.set_facecolor('white')
            for sp in ['top', 'right', 'left']:
                ax.spines[sp].set_visible(False)
            ax.spines['bottom'].set_linewidth(1.2)

            rb_vals = self.rb[met]['dist']
            all_obs = df[met].dropna().values
            x_lo = min(all_obs.min(), rb_vals.min()) - 0.03
            x_hi = max(all_obs.max(), rb_vals.max()) + 0.03
            x_arr = np.linspace(x_lo, x_hi, 500)

            y_step = 4.2
            curve_order = ['__random__'] + list(reversed(GROUPS))
            y_offsets   = {c: i * y_step for i, c in enumerate(curve_order)}

            for curve_name in curve_order:
                yo = y_offsets[curve_name]
                if curve_name == '__random__':
                    try:
                        kde_rb = gaussian_kde(rb_vals, bw_method=rb_bw)
                        k_rb   = kde_rb(x_arr)
                        k_rb   = k_rb / (k_rb.max() + 1e-12) * (y_step * 0.82)
                        ax.fill_between(x_arr, yo, k_rb + yo,
                                        alpha=0.45, color='#888888',
                                        linewidth=0, zorder=2)
                        ax.fill_between(x_arr, yo, k_rb * 0.5 + yo,
                                        alpha=0.20, color='white',
                                        linewidth=0, zorder=3)
                        ax.plot(x_arr, k_rb + yo, color='#555555',
                                lw=2.2, ls='--', alpha=0.9, zorder=4)
                        pk_idx = k_rb.argmax()
                        pk_x = x_arr[pk_idx]; pk_y = k_rb[pk_idx] + yo
                        ax.scatter(pk_x, pk_y, s=110,
                                   facecolors='white', edgecolors='#555555',
                                   linewidths=2.2, zorder=6)
                        ax.text(pk_x, pk_y + 0.28, f'{pk_x:.3f}',
                                ha='center', fontsize=9.5, color='#444444',
                                fontweight='bold')
                    except Exception:
                        pass
                else:
                    g = curve_name
                    vals = df[df['group'] == g][met].dropna().values
                    c_main = COLORS[g]
                    c_dark = group_gradient_colors[g][0]
                    try:
                        kde_g = gaussian_kde(vals, bw_method='scott')
                        k_g   = kde_g(x_arr)
                        k_g   = k_g / (k_g.max() + 1e-12) * (y_step * 0.82)
                        ax.fill_between(x_arr, yo, k_g + yo,
                                        alpha=0.70, color=c_main,
                                        linewidth=0, zorder=2)
                        ax.fill_between(x_arr, yo, k_g * 0.42 + yo,
                                        alpha=0.22, color='white',
                                        linewidth=0, zorder=3)
                        ax.plot(x_arr, k_g + yo, color=c_dark,
                                lw=2.4, alpha=0.95, zorder=5)
                        ax.plot([x_lo, x_hi], [yo, yo], color=c_dark,
                                lw=0.8, alpha=0.4, zorder=1)
                        pk_idx = k_g.argmax()
                        pk_x = x_arr[pk_idx]; pk_y = k_g[pk_idx] + yo
                        ax.scatter(pk_x, pk_y, s=120,
                                   facecolors='white', edgecolors=c_dark,
                                   linewidths=2.4, zorder=7)
                        ax.text(pk_x, pk_y + 0.30, f'{pk_x:.3f}',
                                ha='center', fontsize=10.0, color=c_dark,
                                fontweight='bold')
                    except Exception:
                        pass

            ytick_names = ['Random'] + [SHORT[g] for g in reversed(GROUPS)]
            ytick_pos   = [y_offsets[c] for c in curve_order]
            ax.set_yticks(ytick_pos)
            ax.set_yticklabels(ytick_names, fontsize=10.5, fontweight='bold')
            ax.set_xlabel(lab, fontsize=10.5, fontweight='bold')
            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(-0.8, (len(GROUPS) + 1) * y_step + 0.6)
            ax.yaxis.set_tick_params(length=0)
            ax.xaxis.set_tick_params(length=4)
            letter = chr(65 + pi_idx)
            ax.set_title(f'({letter}) {lab}', fontweight='bold',
                         pad=9, fontsize=11)
            _panel_label(ax, letter)

        fig.suptitle('Ridge Density Plots — Groups vs Random Baseline',
                     fontsize=12, fontweight='bold', y=0.97)
        _save(fig, 'Fig5_random_ridge_3g.png')

    def fig6_net_summary_radar(self):
        CL = [COLORS[g] for g in GROUPS]; ng = len(GROUPS)
        x = np.arange(ng); bw = 0.54
        fig = plt.figure(figsize=(14, 11.0))
        gs = gridspec.GridSpec(2, 2, figure=fig, left=0.09, right=0.96,
                               top=0.91, bottom=0.08, hspace=0.60, wspace=0.42)

        def _bl(ax, bars, vals, fmt='{:.3f}', off=0.01):
            for b_bar, v_ in zip(bars, vals):
                ax.text(b_bar.get_x() + b_bar.get_width() / 2, v_ + off,
                        fmt.format(v_), ha='center', fontsize=9,
                        fontweight='bold')

        ax = fig.add_subplot(gs[0, 0])
        ax.set_facecolor('white')
        ds = [self.gr[g]['nm']['density'] for g in GROUPS]
        bars = ax.bar(x, ds, color=CL, alpha=0.82, width=bw, edgecolor='white')
        _bl(ax, bars, ds); ax.set_xticks(x)
        ax.set_xticklabels([SHORT[g] for g in GROUPS], fontweight='bold')
        ax.set_ylabel('Density', fontsize=10, fontweight='bold')
        ax.set_ylim(top=max(ds)*1.28)
        ax.set_title('(A) Network density', fontweight='bold', pad=9)
        _panel_label(ax, 'A')

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor('white')
        Qs = [self.gr[g]['nm']['Q'] for g in GROUPS]
        bars2 = ax2.bar(x, Qs, color=CL, alpha=0.82, width=bw, edgecolor='white')
        _bl(ax2, bars2, Qs); ax2.set_xticks(x)
        ax2.set_xticklabels([SHORT[g] for g in GROUPS], fontweight='bold')
        ax2.set_ylabel('Modularity Q', fontsize=10, fontweight='bold')
        ax2.set_ylim(bottom=0, top=max(Qs)*1.32)
        ax2.set_title('(B) Modularity (Louvain)', fontweight='bold', pad=9)
        _panel_label(ax2, 'B')

        ax3 = fig.add_subplot(gs[1, 0])
        ax3.set_facecolor('white')
        w3 = 0.26
        cm_ = [self.gr[g]['nm']['n_comms'] for g in GROUPS]
        cn_ = [len(self.gr[g]['cycs']) for g in GROUPS]
        nf_ = [self.gr[g]['nf'] for g in GROUPS]
        ax3.bar(x-w3, cm_, w3, color=CL, alpha=0.85,
                label='Communities', edgecolor='white')
        ax3.bar(x,    cn_, w3, color=CL, alpha=0.52,
                label='Cycles', edgecolor='white', hatch='///')
        ax3.bar(x+w3, nf_, w3, color=CL, alpha=0.28,
                label='Fixed pts', edgecolor='white', hatch='xxx')
        ax3.set_xticks(x)
        ax3.set_xticklabels([SHORT[g] for g in GROUPS], fontweight='bold')
        ax3.set_ylabel('Count', fontsize=10, fontweight='bold')
        ax3.set_title('(C) Structural element counts', fontweight='bold', pad=9)
        ax3.legend(fontsize=8.0, loc='upper left',
                   bbox_to_anchor=(1.02, 1.0), borderaxespad=0,
                   framealpha=0.95, edgecolor='#cccccc')
        _panel_label(ax3, 'C')

        ax4 = fig.add_subplot(gs[1, 1], projection='polar')
        metrics_radar = ['K', 'cayley', 'TCI', 'density', 'Q']
        labels_radar  = ['Kendall τ', 'Cayley', 'TCI', 'Density', 'Modularity']
        all_vals = {m: [self.gr[g].get(m) if m in ['K', 'cayley', 'TCI']
                        else self.gr[g]['nm'].get(m, 0)
                        for g in GROUPS]
                    for m in metrics_radar}
        norm_vals = {}
        for m, vals in all_vals.items():
            vmin, vmax = min(vals), max(vals)
            if vmax > vmin:
                norm_vals[m] = [(v - vmin) / (vmax - vmin) for v in vals]
            else:
                norm_vals[m] = [0.5] * len(vals)
        angles = np.linspace(0, 2 * np.pi, len(metrics_radar),
                             endpoint=False).tolist()
        angles += angles[:1]
        for r_val in [0.25, 0.5, 0.75, 1.0]:
            ax4.plot(angles, [r_val] * len(angles), color='#CCCCCC',
                     lw=0.8, ls='--', alpha=0.6, zorder=0)
        for gi, g in enumerate(GROUPS):
            values = [norm_vals[m][gi] for m in metrics_radar] + \
                     [norm_vals[metrics_radar[0]][gi]]
            ax4.fill(angles, values, alpha=0.18, color=COLORS[g])
            ax4.plot(angles, values, 'o-', linewidth=2.4,
                    label=SHORT[g], color=COLORS[g], alpha=0.90, zorder=4)
            ax4.scatter(angles, values, s=55, color=COLORS[g],
                        edgecolors='white', linewidths=1.5, zorder=5)
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(labels_radar, fontsize=9.5, fontweight='bold')
        ax4.set_ylim(0, 1)
        ax4.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax4.set_yticklabels(['0.25','0.5','0.75','1.0'],
                            fontsize=7.5, color='#666666')
        ax4.set_title('(D) Topology profile\n(normalized [0,1])',
                      fontweight='bold', pad=18, fontsize=10.5)
        ax4.legend(loc='upper right', bbox_to_anchor=(1.32, 1.14),
                   fontsize=9, framealpha=0.95, edgecolor='#cccccc')
        ax4.grid(False)
        ax4.spines['polar'].set_linewidth(1.2)
        ax4.spines['polar'].set_color('#CCCCCC')
        _panel_label(ax4, 'D', x=-0.25, y=1.12)

        fig.suptitle('Network Topology Metrics of Kemeny Co-cycle Graphs',
                     fontsize=12, fontweight='bold', y=0.97)
        _save(fig, 'Fig6_network_radar_3g.png')

    def fig6b_slope_plot(self):
        compare_mets = [
            ('kendall',  'K',        'Kendall τ'),
            ('footrule', 'footrule', 'Footrule'),
            ('cayley',   'cayley',   'Cayley'),
            ('TCI',      'TCI',      'TCI'),
            ('n_cyc',    'n_cyc',    'Cycle count'),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(15, 11.5))
        fig.subplots_adjust(left=0.08, right=0.96, top=0.90, bottom=0.09,
                            hspace=0.58, wspace=0.42)

        for idx, ((pat_col, grp_col, lab), letter) in enumerate(
                zip(compare_mets, 'ABCDE')):
            row, col = divmod(idx, 3)
            ax = axes[row, col]
            ax.set_facecolor('white')
            pat_means = [self.pdf[self.pdf['group'] == g][pat_col].mean()
                         for g in GROUPS]
            grp_vals  = [self.gr[g].get(grp_col, np.nan) for g in GROUPS]
            all_v = pat_means + [v for v in grp_vals if not np.isnan(v)]
            vmin, vmax = min(all_v), max(all_v)
            margin = (vmax - vmin) * 0.18

            for pm, gv, c in zip(pat_means, grp_vals,
                                  [COLORS[g] for g in GROUPS]):
                if np.isnan(gv): continue
                ax.scatter(0, pm, s=150, color=c, alpha=0.90,
                           edgecolors='white', linewidths=1.4,
                           marker='o', zorder=4)
                ax.scatter(1, gv, s=150, color=c, alpha=0.90,
                           edgecolors='black', linewidths=1.4,
                           marker='s', zorder=4)
                ax.plot([0, 1], [pm, gv], color=c, lw=2.8,
                        alpha=0.55, zorder=2)
                ax.text(-0.09, pm, f'{pm:.3f}', ha='right', va='center',
                        fontsize=8, color=c, fontweight='bold')
                ax.text(1.09, gv, f'{gv:.3f}', ha='left', va='center',
                        fontsize=8, color=c, fontweight='bold')

            ax.set_xlim(-0.30, 1.30)
            ax.set_ylim(vmin - margin, vmax + margin)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Patient\nmean', 'Kemeny\nconsensus'],
                               fontsize=9.5, fontweight='bold')
            ax.set_ylabel(lab, fontsize=10, fontweight='bold')
            ax.set_title(f'({letter}) {lab}', fontweight='bold',
                         fontsize=10.5, pad=8)
            ax.grid(axis='y', alpha=0.22, ls='--', lw=0.7)
            _panel_label(ax, letter, x=-0.20, y=1.10)

        ax_leg = axes[1, 2]; ax_leg.axis('off')
        legend_elements = [
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='#555555', markersize=11,
                   label='Patient mean'),
            Line2D([0], [0], marker='s', color='w',
                   markerfacecolor='#555555', markersize=11,
                   markeredgecolor='black', markeredgewidth=1.2,
                   label='Kemeny consensus'),
        ] + [mpatches.Patch(facecolor=COLORS[g], alpha=0.75, label=SHORT[g])
             for g in GROUPS]
        ax_leg.legend(handles=legend_elements, loc='center',
                      fontsize=10, framealpha=0.95,
                      title='Legend', title_fontsize=10.5,
                      edgecolor='#cccccc')

        fig.suptitle('Patient Means vs. Kemeny Consensus — Slope Plots',
                     fontsize=12, fontweight='bold', y=0.97)
        _save(fig, 'Fig6b_slope_plot_3g.png')

    def fig7_trajectory_facet(self):
        if self.traj_df is None or len(self.traj_df) == 0:
            print("  [跳过 Fig7]"); return
        df = self.traj_df
        CL = [COLORS[g] for g in GROUPS]
        ng = len(GROUPS)

        fig_paired, axes_paired = plt.subplots(1, 3, figsize=(15, 5.8))
        fig_paired.subplots_adjust(left=0.08, right=0.97, top=0.87,
                                   bottom=0.20, wspace=0.38)
        pos_e, pos_l = 0.0, 1.1

        for gi, g in enumerate(GROUPS):
            ax  = axes_paired[gi]
            c   = COLORS[g]
            ax.set_facecolor('white')

            tdf_g = (df[df['group'] == g]
                     .dropna(subset=['K_early', 'K_late']))
            ke    = tdf_g['K_early'].values
            kl    = tdf_g['K_late'].values
            n_pts = len(ke)

            rng   = np.random.default_rng(gi * 17 + 42)
            jit_e = rng.uniform(-0.055, 0.055, n_pts)
            jit_l = rng.uniform(-0.055, 0.055, n_pts)

            for pi_pt in range(n_pts):
                ax.plot([pos_e + jit_e[pi_pt], pos_l + jit_l[pi_pt]],
                        [ke[pi_pt], kl[pi_pt]],
                        color=c, alpha=0.18, lw=0.9, zorder=1)

            if n_pts >= 3:
                _draw_half_violin(ax, ke, pos_e, c,
                                  side='left', width=0.38, alpha=0.62)
                _draw_half_violin(ax, kl, pos_l, c,
                                  side='right', width=0.38, alpha=0.62)

            ax.scatter(pos_e + jit_e, ke, s=28, color=c, alpha=0.82,
                       edgecolors='white', linewidths=0.4, zorder=4)
            ax.scatter(pos_l + jit_l, kl, s=28, color=c, alpha=0.82,
                       edgecolors='white', linewidths=0.4, zorder=4)

            for pos_bp, vals, bp_alpha in [(pos_e, ke, 0.88),
                                           (pos_l, kl, 0.60)]:
                ax.boxplot(vals, positions=[pos_bp], widths=0.11,
                           patch_artist=True, showfliers=False,
                           showmeans=True, zorder=6,
                           medianprops=dict(color='white', lw=2.4,
                                            solid_capstyle='round'),
                           meanprops=dict(marker='*', markersize=11,
                                          markerfacecolor='white',
                                          markeredgecolor='white',
                                          markeredgewidth=0.6),
                           boxprops=dict(facecolor=c, edgecolor='white',
                                         lw=1.1, alpha=bp_alpha),
                           whiskerprops=dict(color='#555555', lw=1.2),
                           capprops=dict(color='#555555', lw=1.4))

            y_top_e = ke.max() if n_pts > 0 else 0.5
            y_top_l = kl.max() if n_pts > 0 else 0.5
            y_bot   = min(ke.min() if n_pts > 0 else 0.2,
                          kl.min() if n_pts > 0 else 0.2)
            y_combined_max = max(y_top_e, y_top_l)
            y_range_local  = max(y_combined_max - y_bot, 0.05)
            mu_offset      = max(y_range_local * 0.08, 0.018)

            cur_lo, cur_hi = ax.get_ylim()
            new_top = y_combined_max + mu_offset * 3.2
            ax.set_ylim(bottom=min(cur_lo, y_bot - mu_offset * 0.5),
                        top=max(cur_hi, new_top))

            ax.text(pos_e, y_top_e + mu_offset,
                    f'μ={ke.mean():.3f}',
                    ha='center', va='bottom', fontsize=8.5,
                    color=c, fontweight='bold', clip_on=False, zorder=8)
            ax.text(pos_l, y_top_l + mu_offset,
                    f'μ={kl.mean():.3f}',
                    ha='center', va='bottom', fontsize=8.5,
                    color=c, fontweight='bold', clip_on=False, zorder=8)

            rb_mean = self.rb['kendall']['mean']
            ax.axhline(rb_mean, color='#888888', ls='--', lw=1.0,
                       alpha=0.65, label=f"Random μ={rb_mean:.3f}")

            ax.set_xticks([pos_e, pos_l])
            ax.set_xticklabels(['D0→D14\n(Early)', 'D14→D30\n(Late)'],
                               fontsize=10, fontweight='bold')
            ax.set_xlim(pos_e - 0.60, pos_l + 0.60)
            ax.set_ylabel('Kendall τ distance' if gi == 0 else '',
                          fontsize=10)
            ax.set_title(f'({chr(65+gi)}) {SHORT[g]}  (n={n_pts})',
                         fontweight='bold', pad=9, color=c, fontsize=11)
            ax.tick_params(bottom=False)

            if gi == 0:
                ax.legend(fontsize=8, loc='lower right',
                          bbox_to_anchor=(1.0, 0.0), framealpha=0.92)
            for sp in ['top', 'right']:
                ax.spines[sp].set_visible(False)
            _panel_label(ax, chr(65 + gi))

        fig_paired.suptitle(
            'Paired Raincloud: Kendall τ — Early vs Late Phase by Group',
            fontsize=11, fontweight='bold', y=0.98)
        _save(fig_paired, 'Fig7A_paired_raincloud_3g.png')


        fig2, axes2 = plt.subplots(1, 2, figsize=(11, 5.5))
        fig2.subplots_adjust(left=0.09, right=0.97, top=0.87,
                             bottom=0.14, wspace=0.42)

        # ── A: Phase dominance ────────────────────────────────────────
        ax_d = axes2[0]
        ax_d.set_facecolor('white')
        rng_b = np.random.default_rng(42)

        bean_summary = []
        for gi, g in enumerate(GROUPS):
            vals = df[df['group']==g]['K_early_ratio'].dropna().values
            c = COLORS[g]; pos = gi+1
            val_max = 0.0
            if len(vals) >= 3:
                _draw_full_bean(ax_d, vals, pos, c, width=0.28, alpha=0.60)
                jit = rng_b.uniform(-0.07, 0.07, len(vals))
                ax_d.scatter(pos+jit, vals, s=22, alpha=0.80, color=c,
                             edgecolors='white', linewidths=0.35, zorder=5)
                val_max = float(np.max(vals))
            elif len(vals) > 0:
                val_max = float(np.max(vals))
            m_val = float(np.mean(vals)) if len(vals) > 0 else 0.5
            arr = '↑Early' if m_val > 0.5 else '↓Late'
            bean_summary.append((pos, c, m_val, arr, val_max))

        ax_d.axhline(0.5, color='#888888', ls='--', lw=1.2, alpha=0.8)
        ax_d.set_xticks(range(1, len(GROUPS)+1))
        ax_d.set_xticklabels([SHORT[g] for g in GROUPS], fontweight='bold')
        ax_d.set_ylabel('Early-phase ratio (R_K)', fontsize=10, fontweight='bold')
        ax_d.set_title('(A) Phase dominance', fontweight='bold', pad=8)
        _panel_label(ax_d, 'A')

        all_maxes_d = [bm[4] for bm in bean_summary]
        global_max_d = max(all_maxes_d) if all_maxes_d else 0.9
        y_lo_d, y_hi_d = ax_d.get_ylim()
        y_range_d = y_hi_d - y_lo_d
        label_offset_d = y_range_d * 0.06
        unified_label_y_d = global_max_d + label_offset_d
        required_top_d = unified_label_y_d + y_range_d * 0.18
        ax_d.set_ylim(bottom=y_lo_d, top=max(y_hi_d, required_top_d))

        for pos, c, m_val, arr, _ in bean_summary:
            ax_d.text(pos, unified_label_y_d,
                      f'{m_val:.3f}\n{arr}',
                      ha='center', va='bottom', fontsize=8.5,
                      color=c, fontweight='bold', clip_on=False, zorder=8)

        # ── B: Early vs late scatter ──────────────────────────────────
        ax_e = axes2[1]
        ax_e.set_facecolor('white')
        for gi, g in enumerate(GROUPS):
            s = df[df['group']==g]
            if len(s) == 0: continue
            ax_e.scatter(s['K_early'].values, s['K_late'].values,
                         s=50, alpha=0.82, color=COLORS[g],
                         edgecolors='white', linewidths=0.5,
                         label=SHORT[g], zorder=3)
            if len(s) >= 4:
                draw_confidence_ellipse(ax_e, s['K_early'].values,
                                        s['K_late'].values,
                                        COLORS[g], alpha=0.18)
        av = df[['K_early','K_late']].values.flatten()
        lim = (max(0.25, av.min()-0.02), av.max()+0.02)
        ax_e.plot(lim, lim, color='#AAAAAA', ls='--', lw=1.2, alpha=0.7)
        ax_e.set_xlim(lim); ax_e.set_ylim(lim)
        ax_e.set_xlabel('K_early (D0→D14)', fontsize=10, fontweight='bold')
        ax_e.set_ylabel('K_late (D14→D30)', fontsize=10, fontweight='bold')
        ax_e.set_title('(B) Early vs late scatter (95% CI ellipses)',
                       fontweight='bold', pad=8)
        ax_e.legend(fontsize=8.5, loc='lower right')
        ax_e.set_aspect('equal', adjustable='box')
        ax_e.grid(alpha=0.20, ls=':', lw=0.7)
        _panel_label(ax_e, 'B')

        fig2.suptitle('Temporal Trajectory — Phase Dominance & Early vs Late Scatter',
                      fontsize=12, fontweight='bold', y=0.99)
        _save(fig2, 'Fig7B_trajectory_stats_3g.png')

    def fig8_group_trajectory_sankey(self):
        if not self.gr_trajectory:
            print("  [跳过 Fig8]"); return

        ng = len(GROUPS)
        tp_keys   = ['0_14', '14_30', '0_30']
        tp_labels = ['D0→D14', 'D14→D30', 'D0→D30']
        tp_short  = ['Early', 'Late', 'Total']
        fig = plt.figure(figsize=(16, 12.5))
        gs = gridspec.GridSpec(2, 2, figure=fig, left=0.09, right=0.97,
                               top=0.91, bottom=0.08, hspace=0.54, wspace=0.40)
        x = np.arange(ng); w = 0.26

        ax = fig.add_subplot(gs[0, 0])
        ax.set_facecolor('white')
        for ti, (tk, tl, ts) in enumerate(zip(tp_keys, tp_labels, tp_short)):
            vals = [self.gr_trajectory.get(g, {}).get(tk, {}).get('K', 0)
                    for g in GROUPS]
            bars = ax.bar(x+(ti-1)*w, vals, w, alpha=0.75,
                          color=TP_COLORS[tl], edgecolor='white', label=ts,
                          linewidth=1.2)
            for b_bar, v_ in zip(bars, vals):
                ax.text(b_bar.get_x()+b_bar.get_width()/2, v_+0.007,
                        f'{v_:.3f}', ha='center', fontsize=7.5,
                        fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[g] for g in GROUPS], fontweight='bold')
        ax.set_ylabel('Kendall τ', fontsize=10, fontweight='bold')
        ax.set_title('(A) Kendall τ across intervals', fontweight='bold', pad=9)
        ax.legend(fontsize=8.0, loc='upper right')
        ax.set_ylim(bottom=0); _panel_label(ax, 'A')

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor('white')
        for ti, (tk, tl, ts) in enumerate(zip(tp_keys, tp_labels, tp_short)):
            vals = [self.gr_trajectory.get(g, {}).get(tk, {}).get('TCI', 0)
                    for g in GROUPS]
            bars2 = ax2.bar(x+(ti-1)*w, vals, w, alpha=0.75,
                            color=TP_COLORS[tl], edgecolor='white', label=ts,
                            linewidth=1.2)
            for b_bar, v_ in zip(bars2, vals):
                ax2.text(b_bar.get_x()+b_bar.get_width()/2, v_+0.020,
                         f'{v_:.3f}', ha='center', fontsize=7.5,
                         fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([SHORT[g] for g in GROUPS], fontweight='bold')
        ax2.set_ylabel('TCI', fontsize=10, fontweight='bold')
        ax2.set_title('(B) TCI across intervals', fontweight='bold', pad=9)
        ax2.legend(fontsize=8.0, loc='upper right')
        ax2.set_ylim(bottom=0); _panel_label(ax2, 'B')

        ax3 = fig.add_subplot(gs[1, :])
        self._draw_improved_sankey_v51(ax3)
        ax3.set_title(
            '(C) Cycle gene flow: Early-only | Shared | Late-only\n'
            '(bar width ∝ gene count; J = Jaccard similarity)',
            fontweight='bold', pad=10, fontsize=10.5)
        _panel_label(ax3, 'C', x=-0.04, y=1.06)

        fig.suptitle('Group-Level Kemeny Trajectory across Temporal Intervals',
                     fontsize=12, fontweight='bold', y=0.97)
        _save(fig, 'Fig8_group_trajectory_sankey_3g.png')

    def _draw_improved_sankey_v51(self, ax):
        ax.set_facecolor('white')
        bar_h = 0.35
        g_y   = {g: i * (bar_h * 3.2) for i, g in enumerate(GROUPS)}
        col_positions = [0.0, 1.5, 3.0]
        col_labels    = ['Early-only\n(D0→D14 only)',
                         'Shared\n(both phases)',
                         'Late-only\n(D14→D30 only)']

        for xi, cl in enumerate(col_labels):
            ax.text(col_positions[xi] + 0.3,
                    max(g_y.values()) + bar_h * 2.6,
                    cl, ha='center', va='bottom', fontsize=10,
                    fontweight='bold', color='#333333')

        for gi, g in enumerate(GROUPS):
            gt = self.gr_trajectory.get(g, {})
            eg = gt.get('0_14',  {}).get('cycle_genes', set())
            lg = gt.get('14_30', {}).get('cycle_genes', set())
            inter  = eg & lg
            only_e = eg - lg
            only_l = lg - eg
            jac    = len(inter) / len(eg | lg) if (eg | lg) else 0
            yc     = g_y[g]; c = COLORS[g]

            counts   = [len(only_e), len(inter), len(only_l)]
            max_cnt  = max(counts + [1])
            bar_ws   = [cnt / max_cnt * 1.0 + 0.15 for cnt in counts]

            for xi, (cnt, cp, bw_) in enumerate(zip(counts, col_positions, bar_ws)):
                alpha_val = 0.80 if xi == 1 else 0.60
                rect = FancyBboxPatch(
                    (cp, yc), bw_, bar_h,
                    boxstyle="round,pad=0.025",
                    facecolor=c, alpha=alpha_val,
                    edgecolor='white', linewidth=2.0, zorder=3)
                ax.add_patch(rect)
                txt_c = 'white' if cnt > 0 else '#888888'
                ax.text(cp + bw_/2, yc + bar_h/2,
                        str(cnt) if cnt > 0 else '0',
                        ha='center', va='center', fontsize=11,
                        fontweight='bold', color=txt_c, zorder=5)

            x_start_0 = col_positions[0] + bar_ws[0]
            x_end_1   = col_positions[1]
            ax.add_patch(FancyArrowPatch(
                (x_start_0, yc + bar_h / 2),
                (x_end_1,   yc + bar_h / 2),
                arrowstyle='->', mutation_scale=18,
                color=c, alpha=0.40, lw=2.2,
                connectionstyle='arc3,rad=0.25', zorder=2))

            x_start_1 = col_positions[1] + bar_ws[1]
            x_end_2   = col_positions[2]
            ax.add_patch(FancyArrowPatch(
                (x_start_1, yc + bar_h / 2),
                (x_end_2,   yc + bar_h / 2),
                arrowstyle='->', mutation_scale=18,
                color=c, alpha=0.40, lw=2.2,
                connectionstyle='arc3,rad=-0.25', zorder=2))

            ax.text(-0.25, yc + bar_h / 2,
                    f'{SHORT[g]}\nJ = {jac:.2f}',
                    ha='right', va='center', fontsize=10.0,
                    fontweight='bold', color=c)

        ax.set_xlim(-0.70, 4.40)
        ax.set_ylim(-0.40, max(g_y.values()) + bar_h * 3.8)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ['left', 'top', 'right', 'bottom']:
            ax.spines[sp].set_visible(False)

    def fig9_heatmap_trajectory(self):
        if not self.gr_trajectory:
            print("  [跳过 Fig9]"); return
        tp_keys  = ['0_14', '14_30', '0_30']
        tp_xlabs = ['D0→D14', 'D14→D30', 'D0→D30']
        metrics_4 = [
            ('density', 'Network Density',  False),
            ('Q',       'Modularity Q',      False),
            ('nf',      'Fixed-Point Count', True),
            ('cayley',  'Cayley Distance',   False),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
        fig.subplots_adjust(left=0.09, right=0.96, top=0.91, bottom=0.08,
                            hspace=0.42, wspace=0.38)

        for pi, ((met_key, ylabel, is_int), letter) in enumerate(
                zip(metrics_4, 'ABCD')):
            ax = axes[pi // 2, pi % 2]
            matrix = []
            for g in GROUPS:
                row = []
                for tk in tp_keys:
                    gt = self.gr_trajectory.get(g, {})
                    if met_key in ('density', 'Q'):
                        val = gt.get(tk, {}).get('nm', {}).get(met_key, np.nan)
                    else:
                        val = gt.get(tk, {}).get(met_key, np.nan)
                    row.append(val if val is not None else np.nan)
                matrix.append(row)
            matrix = np.array(matrix, dtype=float)
            cmap = 'RdYlBu_r' if not is_int else 'YlOrRd'
            vmin = np.nanmin(matrix); vmax = np.nanmax(matrix)
            im = ax.imshow(matrix, cmap=cmap, aspect='auto',
                           interpolation='nearest',
                           vmin=vmin * 0.95, vmax=vmax * 1.05)
            for i in range(len(GROUPS)):
                for j in range(len(tp_keys)):
                    val = matrix[i, j]
                    if np.isnan(val): continue
                    fmt = f'{int(val)}' if is_int else f'{val:.3f}'
                    mid = (vmin + vmax) / 2
                    txt_c = 'white' if val > mid else 'black'
                    ax.text(j, i, fmt, ha='center', va='center',
                            fontsize=10.5, fontweight='bold', color=txt_c)
            ax.set_xticks(range(len(tp_keys)))
            ax.set_xticklabels(tp_xlabs, fontsize=9, fontweight='bold')
            ax.set_yticks(range(len(GROUPS)))
            ax.set_yticklabels([SHORT[g] for g in GROUPS],
                               fontsize=9.5, fontweight='bold')
            ax.set_title(f'({letter}) {ylabel}', fontweight='bold', pad=9)
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=8)
            _panel_label(ax, letter, x=-0.18, y=1.10)

        fig.suptitle('Network Topology Evolution Heatmap',
                     fontsize=12, fontweight='bold', y=0.97)
        _save(fig, 'Fig9_heatmap_trajectory_3g.png')

    def fig10_radar_metrics(self):
        fig = plt.figure(figsize=(14, 11.5))
        gs  = gridspec.GridSpec(2, 2, figure=fig, left=0.07, right=0.96,
                                top=0.90, bottom=0.07, hspace=0.48, wspace=0.36)

        radar_panels = [
            {'letter': 'A', 'title': 'All five permutation metrics',
             'metrics': ['kendall', 'footrule', 'cayley', 'TCI', 'n_cyc'],
             'labels':  ['Kendall τ', 'Footrule', 'Cayley', 'TCI', 'Cycles'],
             'source':  'patient'},
            {'letter': 'B', 'title': 'Perturbation intensity',
             'metrics': ['kendall', 'footrule', 'cayley'],
             'labels':  ['Kendall τ', 'Footrule', 'Cayley'],
             'source':  'patient'},
            {'letter': 'C', 'title': 'Structural complexity',
             'metrics': ['TCI', 'n_cyc', 'max_cyc', 'n_fix'],
             'labels':  ['TCI', 'Cycles', 'Max cycle', 'Fixed pts'],
             'source':  'patient'},
            {'letter': 'D', 'title': 'Kemeny network topology',
             'metrics': ['K', 'cayley', 'TCI', 'density', 'Q'],
             'labels':  ['Kendall τ', 'Cayley', 'TCI', 'Density', 'Modularity'],
             'source':  'kemeny'},
        ]

        for pi, panel in enumerate(radar_panels):
            row, col = divmod(pi, 2)
            ax = fig.add_subplot(gs[row, col], projection='polar')
            mets_p = panel['metrics']; xlabs = panel['labels']
            source = panel['source']; n_m = len(mets_p)
            angles = np.linspace(0, 2*np.pi, n_m, endpoint=False).tolist()
            angles += angles[:1]

            for rv in [0.25, 0.5, 0.75, 1.0]:
                ax.plot(angles, [rv]*len(angles), color='#DDDDDD',
                        lw=0.8, ls='--', alpha=0.7, zorder=0)

            group_vals = {}
            for g in GROUPS:
                row_vals = []
                for m in mets_p:
                    if source == 'patient':
                        sub = self.pdf[self.pdf['group'] == g]
                        row_vals.append(sub[m].mean()
                                        if m in sub.columns else 0.0)
                    else:
                        gr = self.gr.get(g, {})
                        if m in ['K', 'cayley', 'TCI', 'n_cyc']:
                            row_vals.append(gr.get(m, 0.0) or 0.0)
                        else:
                            row_vals.append(
                                gr.get('nm', {}).get(m, 0.0) or 0.0)
                group_vals[g] = np.array(row_vals)

            all_arr = np.array([group_vals[g] for g in GROUPS])
            norm_g  = {}
            for g in GROUPS:
                nv = []
                for i in range(n_m):
                    col_vals = all_arr[:, i]
                    vmin, vmax = col_vals.min(), col_vals.max()
                    if vmax > vmin:
                        nv.append((group_vals[g][i] - vmin)/(vmax - vmin))
                    else:
                        nv.append(0.5)
                norm_g[g] = nv

            for g in GROUPS:
                values = norm_g[g] + norm_g[g][:1]
                ax.fill(angles, values, alpha=0.15, color=COLORS[g])
                ax.plot(angles, values, 'o-', linewidth=2.2,
                        color=COLORS[g], alpha=0.92, zorder=4,
                        label=SHORT[g])
                ax.scatter(angles, values, s=50, color=COLORS[g],
                           edgecolors='white', linewidths=1.8, zorder=5)

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(xlabs, fontsize=9.5, fontweight='bold')
            ax.set_ylim(0, 1)
            ax.set_yticks([0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(['25%','50%','75%','100%'],
                               fontsize=7.5, color='#777777')
            ax.set_rlabel_position(15)
            ax.set_title(f'({panel["letter"]}) {panel["title"]}',
                         fontweight='bold', pad=20, fontsize=10.5)
            ax.grid(False)
            ax.spines['polar'].set_linewidth(1.0)
            ax.spines['polar'].set_color('#CCCCCC')
            if pi == 0:
                ax.legend(loc='upper right', bbox_to_anchor=(1.42, 1.15),
                          fontsize=9.0, framealpha=0.95, edgecolor='#cccccc',
                          title='Efficacy group', title_fontsize=9.5)

        fig.suptitle('Radar Charts — Permutation Metrics by Group',
                     fontsize=12, fontweight='bold', y=0.96)
        _save(fig, 'Fig10_radar_metrics_3g.png')

    def fig11_correlation_heatmap(self):
        mets_c = ['kendall', 'footrule', 'cayley', 'TCI', 'n_cyc']
        xlabs = ['Kendall τ', 'Footrule', 'Cayley', 'TCI', 'Cycles']
        n_m = len(mets_c)

        corr_mat = np.zeros((n_m, n_m))
        pval_mat = np.ones((n_m, n_m))
        for i, m1 in enumerate(mets_c):
            for j, m2 in enumerate(mets_c):
                if i == j:
                    corr_mat[i, j] = 1.0;
                    pval_mat[i, j] = 0.0
                else:
                    rho, pv = spearmanr(self.pdf[m1], self.pdf[m2])
                    corr_mat[i, j] = rho;
                    pval_mat[i, j] = pv

        print("\n  [Fig11] Spearman相关矩阵关键值:")
        for i, m1 in enumerate(mets_c):
            for j, m2 in enumerate(mets_c):
                if j > i:
                    print(f"    {xlabs[i]:12s} vs {xlabs[j]:12s}: "
                          f"rho={corr_mat[i, j]:.3f}  p={pval_mat[i, j]:.4f}")

        cmap_colors = ['#1A5C5C', '#2D9999', '#A8D8D8',
                       '#F5F0E8', '#D4AA7D', '#A0722A', '#5C3A10']
        cmap_corr = LinearSegmentedColormap.from_list(
            'teal_cream_brown', cmap_colors, N=512)

        fig = plt.figure(figsize=(12.5, 11.5))
        fig.subplots_adjust(left=0.18, right=0.84, top=0.88, bottom=0.22)
        ax = fig.add_axes([0.16, 0.20, 0.62, 0.65])
        ax.set_facecolor('white')
        ax.set_aspect('equal')
        ax.axis('off')

        cell_sz = 1.0; pad = 0.07; circ_r = 0.24

        for i in range(n_m):
            for j in range(n_m):
                val = corr_mat[i, j]; pv = pval_mat[i, j]
                norm_val = np.clip((val + 1.0) / 2.0, 0, 1)
                cell_color = cmap_corr(norm_val)
                xc = j * cell_sz; yc = (n_m - 1 - i) * cell_sz

                if i == j:
                    edge_c = '#CC2222'; edge_w = 3.0
                elif pv < 0.001:
                    edge_c = '#111111'; edge_w = 2.8
                elif pv < 0.01:
                    edge_c = '#333333'; edge_w = 2.2
                elif pv < 0.05:
                    edge_c = '#555555'; edge_w = 1.6
                else:
                    edge_c = '#CCCCCC'; edge_w = 0.8

                rect = FancyBboxPatch(
                    (xc - cell_sz / 2 + pad, yc - cell_sz / 2 + pad),
                    cell_sz - 2 * pad, cell_sz - 2 * pad,
                    boxstyle="round,pad=0.06",
                    facecolor=cell_color, edgecolor=edge_c,
                    linewidth=edge_w, zorder=2)
                ax.add_patch(rect)

                circ = Circle((xc, yc), circ_r, facecolor='white',
                              edgecolor='#AAAAAA', linewidth=1.0,
                              alpha=0.92, zorder=3)
                ax.add_patch(circ)

                txt = '1.00' if i == j else f'{val:+.2f}'
                txt_c = '#CC2222' if i == j else '#111111'
                ax.text(xc, yc, txt, ha='center', va='center',
                        fontsize=9.5, fontweight='bold',
                        color=txt_c, zorder=4)

                if i != j:
                    star = ('***' if pv < 0.001 else
                            '**' if pv < 0.01 else
                            '*' if pv < 0.05 else '')
                    if star:
                        ax.text(xc, yc + circ_r + 0.11, star,
                                ha='center', va='bottom', fontsize=9,
                                fontweight='bold', color='#222222', zorder=5)

        for j, lab in enumerate(xlabs):
            ax.text(j * cell_sz, -(cell_sz * 0.62), lab,
                    ha='right', va='top', fontsize=11, fontweight='bold',
                    rotation=38, color='#222222')

        for i, lab in enumerate(xlabs):
            ax.text(-(cell_sz * 0.62), (n_m - 1 - i) * cell_sz, lab,
                    ha='right', va='center', fontsize=11,
                    fontweight='bold', color='#222222')

        ax.set_xlim(-cell_sz * 0.80, (n_m - 0.5) * cell_sz + cell_sz * 0.20)
        ax.set_ylim(-cell_sz * 0.85, (n_m - 0.5) * cell_sz + cell_sz * 0.20)

        cbar_ax = fig.add_axes([0.82, 0.22, 0.025, 0.62])
        sm = plt.cm.ScalarMappable(cmap=cmap_corr,
                                   norm=plt.Normalize(vmin=-1, vmax=1))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Spearman's ρ", rotation=270,
                       labelpad=20, fontsize=12, fontweight='bold')
        cbar.ax.tick_params(labelsize=10)
        cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        cbar.set_ticklabels(['-1.0', '-0.5', '0', '+0.5', '+1.0'])

        ax.set_title(
            'Spearman Correlation Matrix\n'
            '(circle value = ρ  ·  cell color = magnitude  ·  border = significance)',
            fontweight='bold', fontsize=11, pad=14)
        fig.suptitle('Spearman Correlation of Five Core Metrics',
                     fontsize=13, fontweight='bold', y=0.97)
        _save(fig, 'Fig11_correlation_heatmap_3g.png')

    # ==================== 汇总报告与保存 ====================

    def summary(self):
        print("\n" + "=" * 72)
        print("  汇总报告  ")
        print("=" * 72)
        df = self.pdf
        print(f"\n  {'Group':10s}  {'层':>8}  {'K':>7} {'Foot':>7} "
              f"{'Cayley':>7} {'TCI':>7} {'n_cyc':>6}")
        print("  " + "─" * 58)
        for g in self.groups:
            s = df[df['group'] == g]
            print(f"  {SHORT[g]:10s}  {'Patient':>8}  "
                  f"{s['kendall'].mean():>7.3f} "
                  f"{s['footrule'].mean():>7.3f} "
                  f"{s['cayley'].mean():>7.3f} "
                  f"{s['TCI'].mean():>7.3f} "
                  f"{s['n_cyc'].mean():>6.1f}")
            r = self.gr.get(g, {})
            rep_pid = r.get('representative_pid', '?')
            print(f"  {'':10s}  {'Kemeny':>8}  "
                  f"{r.get('K', np.nan):>7.3f} "
                  f"{r.get('footrule', np.nan):>7.3f} "
                  f"{r.get('cayley', np.nan):>7.3f} "
                  f"{r.get('TCI', np.nan):>7.3f} "
                  f"{r.get('n_cyc', np.nan):>6}  (rep_pid={rep_pid})")
            print("  " + "  " * 3 + "─" * 48)

        # 奇偶性汇总
        print(f"\n  [v5.9] 奇偶性汇总 (Kemeny中位数):")
        for row in self.parity_summary.get('kemeny', []):
            print(f"  {row['group_short']:10s} c(π)={row['c_total']}, "
                  f"n-c={row['n_minus_c']}, sgn={row['sign']:+d}, "
                  f"{row['parity']}")

    def save(self):
        out = self.pdf.copy()
        if self.traj_df is not None and len(self.traj_df) > 0:
            tc = ['pid', 'K_early', 'K_late', 'K_total_check',
                  'K_early_ratio', 'F_early', 'F_late', 'F_early_ratio',
                  'Cayley_early', 'Cayley_late', 'K_linearity_gap']
            out = out.merge(self.traj_df[tc], on='pid', how='left')
        out.to_csv('patient_results_3g.csv', index=False, encoding='utf-8-sig')
        self.trend_df.to_csv('trend_results_3g.csv', index=False,
                             encoding='utf-8-sig')
        files = ['patient_results_3g.csv', 'trend_results_3g.csv']

        if self.traj_df is not None and len(self.traj_df) > 0:
            self.traj_df.to_csv('trajectory_patient_3g.csv', index=False,
                                encoding='utf-8-sig')
            files.append('trajectory_patient_3g.csv')

        if self.gr_trajectory:
            rows = []
            for g in self.groups:
                gt = self.gr_trajectory.get(g, {})
                for tk in ['0_14', '14_30', '0_30']:
                    r = gt.get(tk, {})
                    if not r: continue
                    nm = r.get('nm', {})
                    rows.append({
                        'group': g, 'group_short': SHORT[g],
                        'time_pair': tk, 'label': r.get('label', tk),
                        'method': r.get('method', '?'),
                        'n_used': r.get('n_used', 0),
                        'total_kd': r.get('total_kd', 0),
                        'K':        r.get('K',        np.nan),
                        'footrule': r.get('footrule',  np.nan),
                        'cayley':   r.get('cayley',   np.nan),
                        'TCI':      r.get('TCI',      np.nan),
                        'n_cyc':    r.get('n_cyc',    0),
                        'density':  nm.get('density', np.nan),
                        'Q':        nm.get('Q',       np.nan),
                        'representative_pid': r.get('representative_pid', ''),
                    })
            pd.DataFrame(rows).to_csv('trajectory_group_3g.csv',
                                       index=False, encoding='utf-8-sig')
            files.append('trajectory_group_3g.csv')


        parity_rows_all = []
        for g in self.groups:
            s = self.pdf[self.pdf['group'] == g]
            km = self.gr.get(g, {})
            parity_rows_all.append({
                'group': g, 'group_short': SHORT[g],
                'patient_n': len(s),
                'patient_n_even': int((s['sign'] == 1).sum()),
                'patient_n_odd':  int((s['sign'] == -1).sum()),
                'patient_even_pct': float((s['sign'] == 1).mean() * 100),
                'patient_mean_c':   float(s['c_total'].mean()),
                'patient_mean_nc':  float(s['n_minus_c'].mean()),
                'kemeny_sign':      km.get('sign', np.nan),
                'kemeny_c_total':   km.get('c_total', np.nan),
                'kemeny_n_minus_c': km.get('n_minus_c', np.nan),
                'kemeny_parity':    km.get('n_minus_c', 99) % 2,
                'representative_pid': km.get('representative_pid', ''),
            })
        pd.DataFrame(parity_rows_all).to_csv(
            'parity_summary_3g.csv', index=False, encoding='utf-8-sig')
        files.append('parity_summary_3g.csv')


        cycle_gene_rows = []
        for (group, t1, t2), r in self._kemeny_cache.items():
            if r is None:
                continue
            pos_to_gene = r.get('pos_to_gene', {})
            cycs = r.get('cycs', [])

            cycs_sorted = sorted(cycs, key=len, reverse=True)
            time_label = f'D{t1}→D{t2}'
            for ci, cyc in enumerate(cycs_sorted, start=1):
                for pos_idx in cyc:
                    gene_name = pos_to_gene.get(pos_idx, str(pos_idx))
                    cycle_gene_rows.append({
                        'group':        group,
                        'group_short':  SHORT[group],
                        'time_pair':    time_label,
                        't1':           t1,
                        't2':           t2,
                        'cycle_idx':    ci,
                        'cycle_length': len(cyc),
                        'gene':         gene_name,
                    })
        if cycle_gene_rows:
            pd.DataFrame(cycle_gene_rows).to_csv(
                'cycle_genes_all.csv', index=False, encoding='utf-8-sig')
            files.append('cycle_genes_all.csv')
        else:
            print("  [提示] 无非平凡循环基因，未生成 cycle_genes_all.csv")


        pd.DataFrame([{'key': k, 'method': v}
                      for k, v in self.kemeny_methods.items()]).to_csv(
            'kemeny_methods_log.csv', index=False, encoding='utf-8-sig')
        files.append('kemeny_methods_log.csv')

        print(f"\n  已保存:")
        for f in files:
            print(f"    → {f}")

    def run(self):
        self.load()
        self.random_baseline()
        self.patient_perms()
        self.trend_tests()
        self.group_analysis()
        self.parity_analysis()
        self.group_trajectory_analysis()
        self.gene_analysis()
        self.deg_compare()
        self.trajectory_analysis()

        print("\n" + "=" * 72)
        print("  生成图表  ")
        print("=" * 72)
        self.fig1_overview()
        self.fig2_multi_violin()
        self.fig3_cycles()
        self.fig4_network()
        self.fig5_random_ridge()
        self.fig6_net_summary_radar()
        self.fig6b_slope_plot()
        self.fig7_trajectory_facet()
        self.fig8_group_trajectory_sankey()
        self.fig9_heatmap_trajectory()
        self.fig10_radar_metrics()
        self.fig11_correlation_heatmap()

        self.summary()
        self.save()


        print(f"\n  各距离指标随机基线汇总:")
        for key, lab in [('kendall', 'Kendall τ'), ('footrule', 'Footrule'), ('cayley', 'Cayley')]:
            r = self.rb[key]
            print(f"    {lab:12s}: mean={r['mean']:.4f}  SD={r['std']:.4f}  "
                  f"5%={r['p5']:.4f}  95%={r['p95']:.4f}")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(script_dir, "Expression_Matrix_39genes_37patients.txt")
    df = pd.read_csv(file_path, sep='\t')
    ThreeGroupAnalyzer(df).run()
