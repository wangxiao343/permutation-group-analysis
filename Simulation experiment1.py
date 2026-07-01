#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import warnings
from itertools import combinations
import time

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False

warnings.filterwarnings('ignore')
np.random.seed(2026)

# ==================== 配置 ====================
DATA_FILE  = r"D:\wangxiao\wang\群论\原始数据_整理后_准确匹配.xlsx"
OUTPUT_DIR = "."
N_GENES    = 39
SAVE_DPI   = 300

COLORS       = {'High': '#D63B2F', 'Effective': '#2DA84E', 'None': '#1A6FBF'}
COLORS_LIGHT = {'High': '#F4A9A0', 'Effective': '#A8D5BA', 'None': '#8ABCE0'}

NOISE_RATIOS = np.array([0.00, 0.02, 0.05, 0.10, 0.15, 0.20])
N_REPS       = 200

plt.rcParams.update({
    'font.family':       'serif',
    'font.serif':        ['Times New Roman', 'DejaVu Serif'],
    'font.size':         9,
    'axes.titlesize':    10,
    'axes.labelsize':    9,
    'xtick.labelsize':   8,
    'ytick.labelsize':   8,
    'legend.fontsize':   7.5,
    'figure.dpi':        150,
    'savefig.dpi':       SAVE_DPI,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.alpha':        0.25,
    'grid.linestyle':    ':',
    'legend.framealpha': 0.92,
    'legend.edgecolor':  '0.70',
})


# ==================== 数学工具====================

def kendall_dist(p):
    n   = len(p)
    inv = sum(1 for i, j in combinations(range(n), 2) if p[i] > p[j])
    return inv / (n * (n - 1) / 2)


def _total_kd(sigma, pmat):
    n         = len(sigma)
    pmat_cmp  = pmat[:, :, None] > pmat[:, None, :]
    sigma_cmp = sigma[:, None] > sigma[None, :]
    disagree  = sigma_cmp[None, :, :] != pmat_cmp
    mask      = np.triu(np.ones((n, n), dtype=bool), k=1)
    return int(np.sum(disagree[:, mask]))


def _swap_delta(sigma, pmat, i, j):
    si, sj   = sigma[i], sigma[j]
    n        = len(sigma)
    mask     = np.ones(n, dtype=bool); mask[i] = False; mask[j] = False
    s_other  = sigma[mask]
    pi_col_i = pmat[:, i]; pi_col_j = pmat[:, j]; pi_other = pmat[:, mask]

    agree    = ((si > sj) == (pi_col_i > pi_col_j))
    delta_ij = int(np.sum(agree)) - int(np.sum(~agree))

    old_gt = (si > s_other); new_gt = (sj > s_other)
    p_gt_i = (pi_col_i[:, None] > pi_other)
    delta_ik = (int(np.sum(new_gt[None, :] != p_gt_i)) -
                int(np.sum(old_gt[None, :] != p_gt_i)))

    old_gt2 = (sj > s_other); new_gt2 = (si > s_other)
    p_gt_j  = (pi_col_j[:, None] > pi_other)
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
    if not HAS_PULP or n > 60:
        return None, None
    m = pmat.shape[0]
    w = np.zeros((n, n), dtype=int)
    for r in range(m):
        pi = pmat[r]
        for i in range(n):
            for j in range(i + 1, n):
                if pi[i] < pi[j]: w[i][j] += 1
                else:              w[j][i] += 1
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
    if prob.status != 1:
        return None, None
    wins = np.zeros(n, dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            if int(round(pulp.value(x[i, j]))) == 1: wins[i] += 1
            else:                                     wins[j] += 1
    result = rankdata(-wins, method='ordinal').astype(int)
    return result, _total_kd(result, pmat)


def kemeny_median(perms, n, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    if len(perms) == 0:
        return np.arange(1, n + 1), 0, 'empty'
    if len(perms) == 1:
        return np.array(perms[0]), 0, 'single'
    pmat = np.array([np.asarray(p, dtype=int) for p in perms])
    if HAS_PULP and n <= 60:
        try:
            s, kd = _kemeny_ilp(pmat, n)
            if s is not None:
                return s, kd, 'ILP'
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
        if kd < best_kd:
            best_kd = kd; best_s = s.copy()
    return best_s, best_kd, 'Greedy-5'


# ==================== 数据加载与模板提取 ====================

def load_real_perms(filepath):
    df = pd.read_excel(filepath, sheet_name='Sheet1')

    merge_map = {'δAF≥40': 'δAF≥40', 'δAF=20': '有效组',
                 'δAF=10': '有效组', 'δAF<0': 'δAF<0'}
    df['疗效组'] = df['疗效组'].map(merge_map)

    gene_cols = [c for c in df.columns
                 if c not in ['患者ID', '疗效组', '记录天数']]

    base  = df[df['记录天数'] == 0]
    mu    = base[gene_cols].mean().values
    sigma = base[gene_cols].std().values
    sigma[sigma == 0] = 1e-6

    patient_perms = []
    for pid in df['患者ID'].unique():
        sub   = df[df['患者ID'] == pid]
        group = sub['疗效组'].iloc[0]
        if group not in ['δAF≥40', '有效组', 'δAF<0']:
            continue

        d0  = sub[sub['记录天数'] == 0][gene_cols].values
        d30 = sub[sub['记录天数'] == 30][gene_cols].values
        if len(d0) == 0 or len(d30) == 0:
            continue

        z0  = (d0[0]  - mu) / sigma
        z30 = (d30[0] - mu) / sigma
        s0  = rankdata(-z0,  method='ordinal').astype(int)
        s30 = rankdata(-z30, method='ordinal').astype(int)

        inv0 = np.argsort(s0)
        evo  = s30[inv0].astype(int)

        group_short = {'δAF≥40': 'High', '有效组': 'Effective',
                       'δAF<0': 'None'}[group]
        patient_perms.append((pid, group_short, evo))

    return patient_perms


def extract_templates(patient_perms):
    groups        = ['High', 'Effective', 'None']
    templates     = {}
    true_kendalls = {}
    group_sizes   = {}

    print("  提取真实模板（Kemeny中位数）:")
    print("  " + "=" * 50)

    for g in groups:
        perms = [p for pid, grp, p in patient_perms if grp == g]
        group_sizes[g] = len(perms)
        if len(perms) == 0:
            print(f"  {g:12s}: 无患者数据"); continue

        kem, total_kd, method = kemeny_median(perms, N_GENES)
        templates[g]     = kem
        k_tau            = kendall_dist(kem)
        true_kendalls[g] = k_tau
        print(f"  {g:12s}: n={len(perms):2d}, Kendall τ={k_tau:.4f}, method={method}")

    vals = [true_kendalls[g] for g in groups]
    print("  " + "-" * 50)
    print(f"  单调性: High({vals[0]:.4f}) > Effective({vals[1]:.4f}) > None({vals[2]:.4f})")
    print("  " + "=" * 50)
    return templates, true_kendalls, group_sizes


# ==================== 核心模拟 ====================

def add_individual_noise(perm, noise_ratio, rng):
    p       = perm.copy()
    n       = len(p)
    n_swaps = max(0, int(round(noise_ratio * n)))
    for _ in range(n_swaps):
        i       = rng.integers(0, n - 1)
        p[i], p[i + 1] = p[i + 1], p[i]
    return p


def run_one_simulation(templates, group_sizes, noise_ratio, rng):
    groups    = ['High', 'Effective', 'None']
    estimates = {}
    for g in groups:
        template = templates[g]
        m        = group_sizes[g]
        perms    = []
        for _ in range(m):
            baseline     = np.arange(1, N_GENES + 1, dtype=int)
            perturbed    = add_individual_noise(template.copy(), noise_ratio, rng)
            inv_baseline = np.argsort(baseline)
            evo_perm     = perturbed[inv_baseline].astype(int)
            perms.append(evo_perm)
        kem, _, _    = kemeny_median(perms, N_GENES, rng)
        estimates[g] = kendall_dist(kem)
    return estimates


def run_robustness_validation(templates, true_kendalls, group_sizes,
                              noise_ratios, n_reps, seed=42):
    rng     = np.random.default_rng(seed)
    results = []

    print("\n  运行鲁棒性验证模拟:")
    t0 = time.time()
    for noise_idx, noise_r in enumerate(noise_ratios):
        print(f"  噪声={noise_r:.2f}  重复={n_reps}", end='', flush=True)
        for rep in range(n_reps):
            est = run_one_simulation(templates, group_sizes, noise_r, rng)
            for g in ['High', 'Effective', 'None']:
                results.append({'noise': noise_r, 'rep': rep, 'group': g,
                                 'K_kemeny': est[g], 'true_K': true_kendalls[g],
                                 'bias': est[g] - true_kendalls[g]})
        el  = time.time() - t0
        eta = (len(noise_ratios) - noise_idx - 1) * el / (noise_idx + 1)
        print(f"  [完成 {el:.0f}s, ETA {eta:.0f}s]")

    print(f"  总耗时: {(time.time() - t0) / 60:.1f} 分钟")
    return pd.DataFrame(results)


# ==================== 鲁棒性指标计算 ====================

def compute_robustness_metrics(df, true_kendalls):
    metrics_by_noise = {}
    for noise in sorted(df['noise'].unique()):
        sub = df[df['noise'] == noise]

        # 单调性保持率
        mono_count = 0
        for rep in sub['rep'].unique():
            rd   = sub[sub['rep'] == rep]
            vals = {g: float(rd[rd['group'] == g]['K_kemeny'].values[0])
                    for g in ['High', 'Effective', 'None']}
            if vals['High'] >= vals['Effective'] >= vals['None']:
                mono_count += 1
        mono_rate = mono_count / len(sub['rep'].unique())

        # 排序稳定性
        true_ranks  = np.array([3, 2, 1])
        obs_medians = [sub[sub['group'] == g]['K_kemeny'].median()
                       for g in ['High', 'Effective', 'None']]
        obs_ranks   = rankdata(obs_medians)
        rho, _      = spearmanr(true_ranks, obs_ranks)

        # SNR（SD≈0 时标记为无穷）
        tau_span = true_kendalls['High'] - true_kendalls['None']
        sds      = [sub[sub['group'] == g]['K_kemeny'].std()
                    for g in ['High', 'Effective', 'None']]
        avg_sd   = np.mean(sds)
        if avg_sd < 1e-8:
            snr        = np.nan
            snr_is_inf = True
        else:
            snr        = tau_span / avg_sd
            snr_is_inf = False

        # CI 覆盖率
        cov = 0
        for g in ['High', 'Effective', 'None']:
            gd = sub[sub['group'] == g]['K_kemeny'].values
            if np.percentile(gd, 2.5) <= true_kendalls[g] <= np.percentile(gd, 97.5):
                cov += 1
        ci_coverage = cov / 3

        # 相对偏差
        rel_bias = {}
        for g in ['High', 'Effective', 'None']:
            mean_est    = sub[sub['group'] == g]['K_kemeny'].mean()
            rel_bias[g] = (mean_est - true_kendalls[g]) / (true_kendalls[g] + 1e-10)

        metrics_by_noise[noise] = {
            'monotonicity_rate':       mono_rate,
            'ordering_stability_rho':  rho,
            'signal_noise_ratio':      snr,
            'snr_is_inf':              snr_is_inf,
            'ci_coverage':             ci_coverage,
            'relative_bias_High':      rel_bias['High'],
            'relative_bias_Effective': rel_bias['Effective'],
            'relative_bias_None':      rel_bias['None'],
            'mean_K_High':             sub[sub['group'] == 'High']['K_kemeny'].mean(),
            'mean_K_Effective':        sub[sub['group'] == 'Effective']['K_kemeny'].mean(),
            'mean_K_None':             sub[sub['group'] == 'None']['K_kemeny'].mean(),
            'sd_K_High':               sub[sub['group'] == 'High']['K_kemeny'].std(),
            'sd_K_Effective':          sub[sub['group'] == 'Effective']['K_kemeny'].std(),
            'sd_K_None':               sub[sub['group'] == 'None']['K_kemeny'].std(),
        }
    return metrics_by_noise


# ==================== 绘图  ====================

def plot_robustness_results(df, true_kendalls, metrics_dict):
    fig = plt.figure(figsize=(18, 6.2))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.52,
                            left=0.06, right=0.96, top=0.84, bottom=0.20)


    group_order = ['High', 'Effective', 'None']

    # ── Panel A: Boxplots ───────────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])

    noise_vals_sorted = sorted(df['noise'].unique())
    width_box  = 0.22
    group_gap  = 0.25
    noise_gap  = 1.0
    noise_cx   = {nv: i * noise_gap for i, nv in enumerate(noise_vals_sorted)}

    for noise_idx, noise in enumerate(noise_vals_sorted):
        sub_noise = df[df['noise'] == noise]
        cx        = noise_cx[noise]
        for g_idx, g in enumerate(group_order):
            g_data = sub_noise[sub_noise['group'] == g]['K_kemeny'].values
            x_pos  = cx + (g_idx - 1) * group_gap
            ax_a.boxplot(g_data, positions=[x_pos], widths=width_box * 0.85,
                         patch_artist=True, showfliers=False,
                         medianprops=dict(color='white', linewidth=2),
                         boxprops=dict(facecolor=COLORS[g], alpha=0.75),
                         whiskerprops=dict(color='#444', lw=0.8),
                         capprops=dict(color='#444', lw=0.8))
            jit = np.random.RandomState(noise_idx * 10 + g_idx).uniform(
                      -width_box * 0.28, width_box * 0.28, len(g_data))
            ax_a.scatter(x_pos + jit, g_data, s=4, alpha=0.30,
                         color=COLORS[g], edgecolors='none', zorder=3)

    # 真值虚线
    for g in group_order:
        ax_a.axhline(true_kendalls[g], color=COLORS[g],
                     linestyle='--', linewidth=1.2, alpha=0.55)

    ax_a.set_xticks([noise_cx[nv] for nv in noise_vals_sorted])
    ax_a.set_xticklabels([f'{η:.2f}' for η in noise_vals_sorted], fontsize=8)
    ax_a.set_xlabel('Noise ratio η (adjacent swaps / position)',
                    fontsize=9, fontweight='bold')
    ax_a.set_ylabel('Kendall τ distance', fontsize=9, fontweight='bold')
    ax_a.set_title('(A) Distribution of Kendall τ estimates\nby noise level',
                   fontsize=10, fontweight='bold', pad=8)
    ax_a.grid(axis='y', alpha=0.25, linestyle=':')


    legend_elements = [
        Patch(facecolor=COLORS[g], alpha=0.75, label=g) for g in group_order
    ] + [Line2D([0], [0], color='gray', linestyle='--', lw=1.2,
                label='True template τ')]
    ax_a.legend(handles=legend_elements,
                bbox_to_anchor=(0.5, -0.22),
                loc='upper center',
                ncol=4,
                fontsize=7.5, framealpha=0.92,
                borderaxespad=0)

    ax_a.text(-0.16, 1.05, 'A', transform=ax_a.transAxes,
              fontsize=12, fontweight='bold', va='top', ha='left')

    # ── Panel B: 单调性 & 排序稳定性 ────────────────────────────────────
    ax_b   = fig.add_subplot(gs[0, 1])
    ax_b_r = ax_b.twinx()

    noise_x_b  = sorted(metrics_dict.keys())
    mono_rates = [metrics_dict[n]['monotonicity_rate']      for n in noise_x_b]
    rhos       = [metrics_dict[n]['ordering_stability_rho'] for n in noise_x_b]

    l1, = ax_b.plot(noise_x_b, mono_rates, 'o-', color='#E67E22', lw=2.2, ms=7,
                    markerfacecolor='white', markeredgewidth=2, zorder=3,
                    label='Monotonicity rate')
    ax_b.fill_between(noise_x_b, mono_rates, alpha=0.12, color='#E67E22')
    l2, = ax_b_r.plot(noise_x_b, rhos, 's-', color='#3498DB', lw=2.2, ms=7,
                      markerfacecolor='white', markeredgewidth=2, zorder=3,
                      label='Ordering stability ρ')

    ax_b.set_xlabel('Noise ratio η', fontsize=9, fontweight='bold')
    ax_b.set_ylabel('Monotonicity preservation rate', fontsize=9,
                    fontweight='bold', color='#E67E22')
    ax_b_r.set_ylabel('Spearman ρ with true ranking', fontsize=9,
                      fontweight='bold', color='#3498DB')
    ax_b.tick_params(axis='y',  labelcolor='#E67E22')
    ax_b_r.tick_params(axis='y', labelcolor='#3498DB')
    ax_b.set_ylim([-0.05, 1.05])
    ax_b_r.set_ylim([0.80, 1.05])
    ax_b.axhline(0.95, color='#E67E22', ls=':', lw=1, alpha=0.5)
    ax_b.grid(axis='y', alpha=0.2, linestyle=':')
    ax_b.set_title('(B) Monotonicity preservation\n& ordering stability',
                   fontsize=10, fontweight='bold', pad=8)


    lines_b  = [l1, l2]
    labels_b = [l.get_label() for l in lines_b]
    ax_b.legend(lines_b, labels_b,
                bbox_to_anchor=(0.5, -0.18),   # 坐标轴下方
                loc='upper center',
                ncol=2,
                fontsize=8, framealpha=0.92,
                borderaxespad=0)

    ax_b.text(-0.18, 1.05, 'B', transform=ax_b.transAxes,
              fontsize=12, fontweight='bold', va='top', ha='left')

    # ── Panel C: SNR（对数坐标）& CI Coverage ───────────────────────────
    ax_c   = fig.add_subplot(gs[0, 2])
    ax_c_r = ax_c.twinx()

    noise_x_c = sorted(metrics_dict.keys())

    # 分离：有限SNR vs 无穷大（noise=0）
    finite_noises = [n for n in noise_x_c if not metrics_dict[n]['snr_is_inf']]
    finite_snrs   = [metrics_dict[n]['signal_noise_ratio'] for n in finite_noises]
    inf_noises    = [n for n in noise_x_c if metrics_dict[n]['snr_is_inf']]
    all_coverages = [metrics_dict[n]['ci_coverage'] for n in noise_x_c]

    # 条形图（仅有限SNR值）
    if finite_noises and len(finite_noises) > 0:
        if len(finite_noises) > 1:
            bar_w = (max(finite_noises) - min(finite_noises)) / len(finite_noises) * 0.55
        else:
            bar_w = 0.012
        ax_c.bar(finite_noises, finite_snrs,
                 width=bar_w, color='#27AE60', alpha=0.75,
                 edgecolor='#1a7a4a', linewidth=0.8, zorder=2,
                 label='SNR (log scale)')

    # 对数坐标
    ax_c.set_yscale('log')

    # noise=0（SNR=∞）用文字标注
    if inf_noises and finite_snrs:
        y_top = max(finite_snrs) * 3
        for n0 in inf_noises:
            ax_c.annotate('SNR = ∞\n(noise-free)',
                          xy=(n0, max(finite_snrs)),
                          xytext=(n0 + 0.01, y_top * 0.6),
                          fontsize=7, ha='left', color='#27AE60',
                          arrowprops=dict(arrowstyle='->', color='#27AE60', lw=0.8))

    # CI 覆盖率折线
    l3, = ax_c_r.plot(noise_x_c, all_coverages, 'D-', color='#9B59B6',
                      lw=2.2, ms=6, markerfacecolor='white', markeredgewidth=1.8,
                      zorder=3, label='95% CI coverage')
    ax_c_r.axhline(0.95, color='#9B59B6', ls=':', lw=1, alpha=0.5)

    ax_c.set_xlabel('Noise ratio η', fontsize=9, fontweight='bold')
    ax_c.set_ylabel('Signal-to-noise ratio\n(τ span / avg SD, log scale)',
                    fontsize=9, fontweight='bold', color='#27AE60')
    ax_c_r.set_ylabel('95% CI coverage rate', fontsize=9,
                      fontweight='bold', color='#9B59B6')
    ax_c.tick_params(axis='y',  labelcolor='#27AE60')
    ax_c_r.tick_params(axis='y', labelcolor='#9B59B6')
    ax_c_r.set_ylim([0.70, 1.05])
    ax_c.grid(axis='y', alpha=0.2, linestyle=':', which='both')
    ax_c.set_title('(C) Signal-to-noise ratio (log scale)\n& CI coverage',
                   fontsize=10, fontweight='bold', pad=8)


    snr_patch = Patch(facecolor='#27AE60', alpha=0.75, label='SNR (log scale)')
    # 将两个图例元素合并放到坐标轴下方
    ax_c.legend(handles=[snr_patch, l3],
                bbox_to_anchor=(0.5, -0.18),   # 坐标轴下方
                loc='upper center',
                ncol=2,
                fontsize=8, framealpha=0.92,
                borderaxespad=0)

    ax_c.text(-0.18, 1.05, 'C', transform=ax_c.transAxes,
              fontsize=12, fontweight='bold', va='top', ha='left')

    # 总标题
    fig.suptitle(
        'Figure S6. Robustness of group ordering under individual observation noise\n'
        'Virtual patients generated from real-data templates with individual-level perturbations',
        fontsize=11, fontweight='bold', y=0.99)

    plt.savefig('FigS6_robustness_validation.png', dpi=SAVE_DPI, bbox_inches='tight')
    plt.savefig('FigS6_robustness_validation.pdf', dpi=SAVE_DPI, bbox_inches='tight')
    plt.close()
    print("\n已保存: FigS6_robustness_validation.png / .pdf")


# ==================== 发表级表格 ====================

def create_robustness_table(metrics_dict, true_kendalls):
    rows = []
    for noise in sorted(metrics_dict.keys()):
        m       = metrics_dict[noise]
        snr_str = '∞ (noise-free)' if m['snr_is_inf'] else f"{m['signal_noise_ratio']:.2f}"
        rows.append({
            'Noise ratio η':  f"{noise:.2f}",
            'Mono. rate':     f"{m['monotonicity_rate']:.3f}",
            'Stability ρ':    f"{m['ordering_stability_rho']:.3f}",
            'SNR':            snr_str,
            'CI cov.':        f"{m['ci_coverage']:.3f}",
            'τ_High':         f"{m['mean_K_High']:.4f}±{m['sd_K_High']:.4f}",
            'τ_Effective':    f"{m['mean_K_Effective']:.4f}±{m['sd_K_Effective']:.4f}",
            'τ_None':         f"{m['mean_K_None']:.4f}±{m['sd_K_None']:.4f}",
            'Bias_High%':     f"{m['relative_bias_High'] * 100:+.1f}",
            'Bias_Eff%':      f"{m['relative_bias_Effective'] * 100:+.1f}",
            'Bias_None%':     f"{m['relative_bias_None'] * 100:+.1f}",
        })
    df_table = pd.DataFrame(rows)
    df_table.to_csv('TableS6_robustness_metrics.csv', index=False)
    with open('TableS6_robustness_metrics.tex', 'w', encoding='utf-8') as f:
        f.write(df_table.to_latex(index=False, escape=False))
    print("\n已保存: TableS6_robustness_metrics.csv / .tex")
    print("\n表S6:"); print(df_table.to_string())
    return df_table


# ==================== 主程序 ====================

def main():
    print("\n" + "=" * 70)
    print("  补充材料 S6: 个体观察噪声下的鲁棒性验证  v2.3（图例位置全面优化版）")
    print("=" * 70)

    print("\n[步骤1] 加载真实患者数据...")
    patient_perms = load_real_perms(DATA_FILE)
    print(f"  成功加载 {len(patient_perms)} 名患者的演化置换")

    print("\n[步骤2] 提取各组Kemeny模板...")
    templates, true_kendalls, group_sizes = extract_templates(patient_perms)

    print("\n[步骤3] 运行鲁棒性验证模拟...")
    print(f"    噪声水平: η ∈ {list(NOISE_RATIOS)}")
    print(f"    重复次数: N_reps = {N_REPS}")
    print(f"    虚拟患者: High n={group_sizes['High']}, "
          f"Effective n={group_sizes['Effective']}, "
          f"None n={group_sizes['None']}")
    df_results = run_robustness_validation(
        templates, true_kendalls, group_sizes,
        NOISE_RATIOS, N_REPS, seed=2026)

    print("\n[步骤4] 计算鲁棒性指标...")
    metrics_dict = compute_robustness_metrics(df_results, true_kendalls)

    print("\n[步骤5] 生成表格...")
    create_robustness_table(metrics_dict, true_kendalls)

    print("\n[步骤6] 生成发表级图表（v2.3 图例位置全面优化版）...")
    plot_robustness_results(df_results, true_kendalls, metrics_dict)

    df_results.to_csv('robustness_validation_raw_data.csv', index=False)
    print("已保存: robustness_validation_raw_data.csv")

    print("\n" + "=" * 70)
    print("  结果总结")
    print("=" * 70)
    print("\n真实模板的Kendall τ值（参考）:")
    for g in ['High', 'Effective', 'None']:
        print(f"  {g:12s}: τ = {true_kendalls[g]:.4f}")
    m_20 = metrics_dict[0.20]
    print(f"\n  高噪声(η=0.20): 单调性={m_20['monotonicity_rate']:.1%}, "
          f"稳定性ρ={m_20['ordering_stability_rho']:.3f}, "
          f"SNR={m_20['signal_noise_ratio']:.2f}")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()