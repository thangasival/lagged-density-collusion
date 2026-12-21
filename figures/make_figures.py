"""All figures of the article, from code and stored results.

  Figure 1  Method overview and the sigma_L automaton with the lag buffer (diagram; no data)
  Figure 2  Exact forgiveness threshold against the cost lag (closed forms, ldc/thresholds.py)
  Figure 3  Learner against exact best responses and oracle variants (results/learner_gap.json,
            results/async_mechanism.json, results/seed_replication.json)
  Figure 4  WSLS share against batch size (results/seed_replication.json)
  Figure 5  Exact basin of sigma_L on the automaton state against beta, by lag (results/automaton_state_basins.json)
  Figure 6  Robustness of the lag pattern to the cost specification (results/cost_robustness.json)

Each figure is written as a vector PDF (used by the LaTeX source) and a 300-dpi PNG.
Usage: python3 figures/make_figures.py            (all figures)
       python3 figures/make_figures.py 2 5        (selected figures)
Figures 3, 5 and 6 need the JSON files written by experiments 13, 18-21; the repository ships reference copies."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = os.path.join(ROOT, 'figures'); RES = os.path.join(ROOT, 'results')
# Diagram conventions: pastel fills, #1A1A1A text, #444441 connectors, Helvetica (or a metric-compatible substitute).
TXT = '#1A1A1A'; CON = '#444441'; INK2 = '#5F5E5A'; GRID = '#e7e7e7'; AX = '#c2c2c2'
# Figure 1 theme: last-mile delivery (parcel kraft, route navy, road teal) and collusion (high-price gold, price-war crimson).
FILL = {'model': '#F5E9D8', 'state': '#E3EAF4', 'theory': '#DDF0EC', 'basin': '#E6E8F6', 'learn': '#F8E2E5', 'out': '#F1EFE8',
        'collude': '#FBEFCF', 'war': '#F6D9DD', 'deviate': '#F5E9D8'}
EDGE = {'model': '#8A5A2B', 'state': '#1F3A5F', 'theory': '#1E7F74', 'basin': '#3D4E9B', 'learn': '#A3283A', 'out': '#5F5E5A',
        'collude': '#A97A0F', 'war': '#A3283A', 'deviate': '#8A5A2B'}
# Data series: fixed categorical order (validated palette slots 1-4), never cycled.
S = ['#257de0', '#f47230', '#00b894', '#f2a600']
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Liberation Sans', 'Arial', 'DejaVu Sans'],
                     'font.size': 9.5, 'axes.edgecolor': AX, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
    plt.close(fig); print('wrote', name)


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p): raise FileNotFoundError(f'{p} missing: run the experiment that writes it (see README)')
    return json.load(open(p))


# ------------------------------------------------------------------ Figure 1: overview and automaton
def box(ax, x, y, w, h, kind, title, body=None, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012', fc=FILL[kind], ec=EDGE[kind], lw=0.9, clip_on=False))
    ax.text(x + w / 2, y + h - 0.022, title, ha='center', va='top', fontsize=fs, color=TXT, fontweight='bold')
    if body: ax.text(x + w / 2, y + h - 0.062, body, ha='center', va='top', fontsize=fs - 1.1, color=TXT, linespacing=1.35)


def arrow(ax, p, q, rad=0.0, lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=9, color=CON, lw=lw, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1))


def figure1():
    fig = plt.figure(figsize=(7.2, 6.6))
    # (a) pipeline
    ax = fig.add_axes([0, 0.43, 1, 0.57]); ax.set_xlim(-0.012, 1.012); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.0, 0.985, '(a) Method overview', fontsize=10, color=TXT, fontweight='bold', va='top')
    box(ax, 0.00, 0.24, 0.19, 0.58, 'model', 'Model (§3)',
        'Logit duopoly\n$p \\in \\{p_L, p_H\\}$\n\nLagged density cost\n$c_t = c_0 - \\beta\\ln(q_{t-k}/q_{HH})$\n\nStrategy $\\sigma_L$:\npunish $L$ periods,\nthen forgive')
    # last-mile motif: depot, stops and a route at the bottom of the model box
    pts = [(0.035, 0.305), (0.065, 0.340), (0.095, 0.312), (0.125, 0.348), (0.155, 0.318)]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=EDGE['state'], lw=1.0, ls=(0, (2, 1.5)), zorder=3)
    ax.add_patch(Rectangle((0.027, 0.293), 0.016, 0.024, fc=EDGE['model'], ec='none', zorder=4))
    for p in pts[1:]: ax.add_patch(plt.Circle(p, 0.0065, fc=EDGE['war'], ec='white', lw=0.6, zorder=4))
    ax.text(0.095, 0.282, 'denser routes, lower unit cost', ha='center', va='top', fontsize=7.0, color=INK2)
    # lag-buffer motif at the bottom of the state box
    for i, kd in enumerate(['deviate', 'deviate', 'war', 'war']):
        ax.add_patch(Rectangle((0.255 + i * 0.028, 0.300), 0.028, 0.05, fc=FILL[kd], ec=EDGE[kd], lw=0.7, zorder=3))
    ax.add_patch(Rectangle((0.255 + 4 * 0.028 + 0.006, 0.300), 0.026, 0.05, fc='white', ec=CON, lw=0.7, ls='--', zorder=3))
    ax.text(0.33, 0.282, 'buffer of past profiles', ha='center', va='top', fontsize=7.0, color=INK2)
    box(ax, 0.235, 0.24, 0.19, 0.58, 'state', 'Product-automaton\nstate (§4.1)',
        '\npunishment phase\n$j \\in \\{0, \\dots, L\\}$\n×\nlast $k$ action profiles\n(the lag buffer)\n\nall reachable states')
    box(ax, 0.48, 0.73, 0.27, 0.22, 'theory', 'Exact thresholds (§4)',
        '$\\beta \\leq \\min\\{\\beta^*(L,k),\\,\\bar{\\beta}_{\\mathrm{pun}}(L,k)\\}$\nworst histories in closed form\nindependent checker (App. B)')
    box(ax, 0.48, 0.42, 0.27, 0.23, 'basin', 'Exact basins (§5.2, 5.7, 5.8)',
        'best response to every strategy\nsequential dynamics, $g = f \\circ f$\nmemory one, memory two,\nautomaton state')
    box(ax, 0.48, 0.11, 0.27, 0.23, 'learn', 'Batch learners (§5)',
        'model-based Decentralized\nQ-learning, explicit seeds\noracle variants isolate\nestimation and asynchrony')
    box(ax, 0.80, 0.73, 0.20, 0.22, 'out', 'Structure in $k$',
        'peak at $k = L$\ndrop at $k = L+1$\ntrough, recovery\n(§4.3, Fig. 2)')
    box(ax, 0.80, 0.42, 0.20, 0.23, 'out', 'What exists',
        'basins by lag\nmatching $k = L$\n(Fig. 5)')
    box(ax, 0.80, 0.11, 0.20, 0.23, 'out', 'What is learned',
        'WSLS at $k = 1$\nshortfall and\nasynchrony explained\n(Figs. 3, 4)')
    arrow(ax, (0.19, 0.56), (0.235, 0.56))
    for y in (0.84, 0.535, 0.225): arrow(ax, (0.425, 0.56), (0.48, y), rad=0.0)
    for y in (0.84, 0.535, 0.225): arrow(ax, (0.75, y), (0.80, y))
    arrow(ax, (0.615, 0.73), (0.615, 0.65), lw=0.8, ls='--')
    arrow(ax, (0.615, 0.42), (0.615, 0.34), lw=0.8, ls='--')
    ax.text(0.625, 0.69, 'ε-adjusted windows', fontsize=7.6, color=INK2, va='center')
    ax.text(0.625, 0.38, 'benchmark for learners', fontsize=7.6, color=INK2, va='center')
    # (b) automaton
    ax = fig.add_axes([0, 0, 1, 0.42]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.0, 0.99, '(b) $\\sigma_L$ as an automaton ($L = 2$) and the lag buffer ($k = 4$)', fontsize=10, color=TXT, fontweight='bold', va='top')
    cx = {0: 0.10, 2: 0.32, 1: 0.54}; cy = 0.60; r = 0.065
    for j, x in cx.items():
        kind = 'collude' if j == 0 else 'war'
        ax.add_patch(plt.Circle((x, cy), r, fc=FILL[kind], ec=EDGE[kind], lw=1.0, transform=ax.transData))
        ax.text(x, cy + 0.02, f'phase {j}', ha='center', va='center', fontsize=9.0, color=TXT, fontweight='bold')
        ax.text(x, cy - 0.03, 'price $p_H$' if j == 0 else 'price $p_L$', ha='center', va='center', fontsize=8.2, color=TXT)
    arrow(ax, (cx[0] + r, cy + 0.01), (cx[2] - r, cy + 0.01)); ax.text(0.21, cy + 0.04, 'any deviation', ha='center', fontsize=8.0, color=INK2)
    arrow(ax, (cx[2] + r, cy + 0.01), (cx[1] - r, cy + 0.01)); ax.text(0.43, cy + 0.04, '$(p_L,p_L)$', ha='center', fontsize=8.0, color=INK2)
    arrow(ax, (cx[1] - 0.02, cy - r), (cx[0] + 0.02, cy - r), rad=-0.35); ax.text(0.32, cy - 0.30, '$(p_L,p_L)$: forgive', ha='center', fontsize=8.0, color=INK2)
    arrow(ax, (cx[1] - 0.01, cy + r), (cx[2] + 0.01, cy + r), rad=0.55); ax.text(0.47, cy + 0.27, 'any deviation: restart', ha='center', fontsize=8.0, color=INK2)
    ax.annotate('', xy=(cx[0] - 0.035, cy + r - 0.01), xytext=(cx[0] + 0.035, cy + r - 0.01),
                arrowprops=dict(arrowstyle='-|>', color=CON, lw=1.0, connectionstyle='arc3,rad=1.6', mutation_scale=9))
    ax.text(cx[0], cy + 0.22, '$(p_H,p_H)$', ha='center', fontsize=8.0, color=INK2)
    ax.annotate('', xy=(cx[2] - 0.035, cy + r - 0.01), xytext=(cx[2] + 0.005, cy + r),
                arrowprops=dict(arrowstyle='-|>', color=CON, lw=1.0, connectionstyle='arc3,rad=1.6', mutation_scale=9))
    ax.text(cx[2] - 0.075, cy + 0.17, 'any deviation:\nrestart', ha='center', fontsize=8.0, color=INK2)
    # lag buffer tape with the worst cooperative history
    x0, y0, w, h = 0.66, 0.50, 0.062, 0.16
    labels = ['$(p_L,p_H)$', '$(p_L,p_H)$', '$(p_L,p_L)$', '$(p_L,p_L)$']
    kinds = ['deviate', 'deviate', 'war', 'war']
    for i, (lab, kd) in enumerate(zip(labels, kinds)):
        ax.add_patch(Rectangle((x0 + i * w, y0), w, h, fc=FILL[kd], ec=EDGE[kd], lw=0.9))
        ax.text(x0 + i * w + w / 2, y0 + h / 2, lab, ha='center', va='center', fontsize=7.3, color=TXT)
        ax.text(x0 + i * w + w / 2, y0 - 0.05, f'$t-{4 - i}$', ha='center', va='center', fontsize=8.0, color=INK2)
    ax.add_patch(Rectangle((x0 + 4 * w + 0.01, y0), w, h, fc='white', ec=CON, lw=0.9, ls='--'))
    ax.text(x0 + 4.5 * w + 0.01, y0 + h / 2, 'now:\nphase 0', ha='center', va='center', fontsize=7.3, color=TXT)
    ax.text(x0 + 2 * w, y0 + h + 0.06, 'lag buffer: own volumes that set costs in the next $k$ periods', ha='center', fontsize=8.0, color=INK2)
    ax.text(x0, y0 - 0.16, 'Worst cooperative history (Lemma 4.2): the rival priced high during\n'
            'punishment ($p_L, p_H$), then a clean war of length $L$ ended it.\n'
            'The firm enters cooperation carrying a cost advantage, which\n'
            'makes the next undercut most tempting. Histories left by a single\n'
            'deviation from cooperation never contain this buffer for $k \\geq L + 2$.',
            ha='left', va='top', fontsize=7.8, color=TXT, linespacing=1.35)
    save(fig, 'Figure1_overview')


# ------------------------------------------------------------------ Figure 2: threshold against lag
def figure2():
    from ldc.model import Game
    from ldc.thresholds import exact_threshold
    G = Game(); dl = 0.95; KMAX = 12
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for i, L in enumerate((1, 2, 3, 4)):
        ks = list(range(0, KMAX + 1)); th = [exact_threshold(G, L, k, dl) for k in ks]
        ax.plot(ks, th, color=S[i], lw=2, marker='o^vD'[i], ms=4.5, mec='white', mew=1.0, zorder=3)
        ax.plot([L], [th[L]], marker='o', ms=9, mfc='none', mec=TXT, mew=1.2, zorder=4)
        ax.plot([2 * L + 1], [th[2 * L + 1]], marker='s', ms=8, mfc='none', mec=TXT, mew=1.0, zorder=4)
        ax.axhline(th[0], color=S[i], lw=0.8, ls=':', zorder=1)
        ax.text(KMAX + 0.25, th[-1], f'L = {L}', va='center', ha='left', color=TXT, fontsize=9)
    ax.set_xlim(-0.3, KMAX + 1.3); ax.set_xticks(range(KMAX + 1))
    ax.set_xlabel('Cost lag k (periods)'); ax.set_ylabel('Exact forgiveness threshold')
    ax.set_title('Threshold peaks at k = L, bottoms out at k = 2L + 1, then recovers', loc='left', fontsize=10.5, color=TXT)
    ax.text(0, -0.2, 'Base calibration, δ = 0.95. Circles: k = L. Squares: k = 2L + 1. Dotted lines: static threshold (k = 0).',
            transform=ax.transAxes, fontsize=7.5, color=INK2)
    fig.tight_layout(); save(fig, 'Figure2_threshold_vs_lag')


# ------------------------------------------------------------------ Figure 3: learner decomposition
def dot(ax, y, d, color, marker, label=None):
    m = d['mean']; lo, hi = d['ci_seed']
    ax.errorbar([m], [y], xerr=[[max(0, m - lo)], [max(0, hi - m)]], fmt=marker, color=color, ms=6, mec='white', mew=1.0,
                capsize=2.5, elinewidth=1.1, label=label, zorder=3)


def figure3():
    gap = load('learner_gap.json'); asy = load('async_mechanism.json')
    cals = [(0.25, 2.0), (0.15, 2.0), (0.25, 2.5)]; names = ['μ = 0.25, a = 2.0', 'μ = 0.15, a = 2.0', 'μ = 0.25, a = 2.5']
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={'width_ratios': [1, 1.15]})
    # (a) between the thresholds, lagged costs, synchronized
    ax = axs[0]; rows = [('Learner', 0), ('Neutral prior', 2), ('Exact best responses', 1)]
    for i, (c, nm) in enumerate(zip(cals, names)):
        for j, (lab, m) in enumerate(rows):
            dot(ax, j + (i - 1) * 0.22, gap[f'mu{c[0]}_a{c[1]}_mode{m}']['wsls'], S[i], 'os^'[i], nm if j == 0 else None)
    ax.axvline(0.125, color=TXT, lw=0.9, ls='--', zorder=1); ax.text(0.127, -0.45, 'exact basin 0.125', fontsize=7.2, color=TXT, va='center')
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.6, 2.6); ax.grid(axis='y', visible=False)
    ax.set_xlim(0.0, 0.16); ax.set_xlabel('Share of runs learning WSLS')
    ax.set_title('(a) Between the thresholds, lagged costs', loc='left', fontsize=9.5, color=TXT)
    # (b) control cells, static costs, asynchronous batches
    ax = axs[1]
    rows = [('Learner', 1, 0), ('BR to visit-weighted play', 1, 3), ('BR to time-weighted play', 1, 2),
            ('BR to current policy', 1, 1), ('Synchronized, exact BR', 0, 2)]
    for i, (c, nm) in enumerate(zip(cals, names)):
        for j, (lab, a, m) in enumerate(rows):
            dot(ax, j + (i - 1) * 0.2, asy[f'mu{c[0]}_a{c[1]}_lag0_async{a}_mode{m}'], S[i], 'os^'[i])
    ax.axvline(0.125, color=TXT, lw=0.9, ls='--', zorder=1)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.6, len(rows) - 0.4); ax.invert_yaxis()
    ax.grid(axis='y', visible=False); ax.set_xlim(0.0, 0.35); ax.set_xlabel('Share of runs learning WSLS')
    ax.set_title('(b) Control cells, static costs, jitter 0.3', loc='left', fontsize=9.5, color=TXT)
    axs[0].invert_yaxis()
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.01, -0.12, 'Oracles keep the learner\'s random draws, timing, keep rule and inertia and replace only the estimated greedy policy. '
             'Means over 10 seeds (a) or 5 seeds (b) × 600 runs;\nbars are 95% t-intervals across seeds. BR = exact ε-best response.',
             fontsize=7.2, color=INK2)
    fig.tight_layout(); save(fig, 'Figure3_learner_decomposition')


# ------------------------------------------------------------------ Figure 4: batch size
def figure4():
    K = [500, 2000, 5000, 20000, 100000]
    lab = {0.25: 'μ = 0.25, a = 2.0', 0.15: 'μ = 0.15, a = 2.0'}
    data = {v: {'Lagged': [None] * 5, 'Static': [None] * 5} for v in lab.values()}
    err = {v: {'Lagged': [None] * 5, 'Static': [None] * 5} for v in lab.values()}
    for r in load('seed_replication.json'):
        if r['table'] == 'T7':
            m = 'Lagged' if r['cost'] == 'lagged' else 'Static'; i = K.index(r['K'])
            data[lab[r['mu']]][m][i] = r['mean']; err[lab[r['mu']]][m][i] = r['ci_seed']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
    for ax, (cal, d) in zip(axs, data.items()):
        for nm, col, mk in (('Lagged', S[0], 'o'), ('Static', S[1], 's')):
            y = np.array(d[nm]); e = err[cal][nm]
            yerr = np.array([[max(0, v - lo) for v, (lo, hi) in zip(y, e)], [hi - v for v, (lo, hi) in zip(y, e)]])
            ax.errorbar(K, y, yerr=yerr, color=col, lw=2, marker=mk, ms=5, mec='white', mew=1.2, capsize=2.5, elinewidth=1, label=nm, zorder=3)
            ax.text(K[-1] * 1.25, y[-1], nm, va='center', fontsize=8.5, color=TXT)
        ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks(K); ax.set_xticklabels(['500', '2k', '5k', '20k', '100k'])
        ax.set_title(cal, loc='left', fontsize=9.5, color=TXT); ax.set_xlabel('Batch size K (log scale)')
        ax.set_ylim(-0.005, 0.115); ax.set_xlim(350, 250000)
    axs[0].set_ylabel('Share of runs learning WSLS')
    fig.suptitle('Lagged density keeps forgiving collusion learnable once batches resolve the margin', x=0.02, ha='left', fontsize=10.5, color=TXT)
    fig.text(0.02, -0.04, 'β midway between static and lagged WSLS thresholds (ε = 0.05). Means over 5 independent seeds × 600 runs; bars are 95% t-intervals across seeds.',
             fontsize=7.5, color=INK2)
    fig.tight_layout(); save(fig, 'Figure4_batch_size')


# ------------------------------------------------------------------ Figure 5: basins by lag on the automaton state
def figure5():
    d = load('automaton_state_basins.json'); cells = d['cells']; thr = d['thresholds']
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=False)
    for p, L in enumerate((1, 2, 3)):
        ax = axs[p]
        for k in (0, 1, 2):
            pts = sorted((float(key.split('_b')[1]), v['basin_sigma']) for key, v in cells.items()
                         if key.startswith(f'L{L}_B2_k{k}_b'))
            b = [x for x, _ in pts]; y = [v * 100 for _, v in pts]
            ax.plot(b, y, color=S[k], lw=1.8, marker='o^s'[k], ms=3.8, mec='white', mew=0.8, label=f'k = {k}', zorder=3)
            t = thr[str(L)]['eps005'][k] if str(L) in thr else thr[L]['eps005'][k]
            ax.axvline(t, color=S[k], lw=0.8, ls=':', zorder=1)
        ax.set_title(f'L = {L}', loc='left', fontsize=9.5, color=TXT); ax.set_xlabel('Density elasticity β')
        ax.set_xlim(0, 0.36); ax.set_ylim(bottom=0)
        if L == 2:
            v = cells['L2_B2_k2_b0.2365']['basin_sigma'] * 100
            ax.annotate('only k = 2\nsupports σ₂', xy=(0.2365, v), xytext=(0.255, 1.6), fontsize=7, color=TXT,
                        arrowprops=dict(arrowstyle='-', color=CON, lw=0.7))
    axs[0].set_ylabel('Basin of $(\\sigma_L, \\sigma_L)$, % of initial pairs')
    axs[2].legend(frameon=False, fontsize=8, loc='upper right')
    fig.suptitle('Lags extend where $\\sigma_L$ has a basin, widest at k = L, but do not enlarge it', x=0.02, ha='left', fontsize=10.5, color=TXT)
    fig.text(0.02, -0.06, 'Exact sequential best-response basins over all strategies on the product-automaton state (phase × last two profiles), '
             'base calibration, δ = 0.95, ε = 0.05.\nDotted lines: ε-adjusted thresholds of σ_L for each lag.', fontsize=7.2, color=INK2)
    fig.tight_layout(); save(fig, 'Figure5_basins_by_lag')


# ------------------------------------------------------------------ Figure 6: robustness
def figure6():
    d = load('cost_robustness.json')
    specs = [('log-HH', 'Baseline (log, normalized at $q_{HH}$)'), ('log-LL', 'Log, normalized at $q_{LL}$'),
             ('linear', 'Linear density cost'), ('regrid', 'Re-solved low price')]
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.8), sharey=False)
    for ax, (sp, title) in zip(axs, specs):
        for i, L in enumerate((1, 2, 3)):
            ks = range(0, 2 * L + 2 if L < 3 else 6)
            y = [d[f'0.25|2.0|0.95|{sp}|{L}|{k}'] for k in ks]
            ax.plot(list(ks), y, color=S[i], lw=1.8, marker='o^v'[i], ms=3.8, mec='white', mew=0.8, label=f'L = {L}', zorder=3)
            ax.plot([L], [y[L]], marker='o', ms=7.5, mfc='none', mec=TXT, mew=1.0, zorder=4)
        ax.set_title(title, loc='left', fontsize=8.2, color=TXT); ax.set_xlabel('Cost lag k'); ax.set_xticks(range(6))
    axs[0].set_ylabel('Exact threshold')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper right', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle('The rise to k = L and the drop at k = L + 1 survive each cost specification', x=0.02, ha='left', fontsize=10.5, color=TXT)
    fig.text(0.02, -0.07, 'Automaton checker, base calibration, δ = 0.95. Circles: k = L. Values in Table 16.', fontsize=7.2, color=INK2)
    fig.tight_layout(); save(fig, 'Figure6_robustness')


FIGS = {1: figure1, 2: figure2, 3: figure3, 4: figure4, 5: figure5, 6: figure6}
if __name__ == '__main__':
    sel = [int(a) for a in sys.argv[1:]] or list(FIGS)
    for i in sel: FIGS[i]()
