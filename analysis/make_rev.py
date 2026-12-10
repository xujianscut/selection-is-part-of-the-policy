"""Figures and tables added in the revision.

  diag    revised Figure (calibration from best-N and from N=256 start states, state shift, on-trajectory critic value)
  temp    soft-selection temperature sweeps (OGBench at N in {16,64,256}; D4RL at N=500)
  gen     other generator classes (Gaussian, DDPM) with the fixed IQL critic
  latency per-step inference latency vs N

usage: python analysis/make_rev.py diag temp temp_d4rl gen latency
Every part asserts that its inputs are complete.
"""
import json, glob, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'; OUT = ROOT / 'paper_assets'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'legend.frameon': False, 'pdf.fonttype': 42})
C = dict(argmax='#2a78d6', lcb='#eb6834', xfit='#1baf7a', soft='#eda100', ref='#8a8a85', large='#c0392b')
MK = dict(argmax='o', lcb='s', xfit='^', soft='D')
TASKS = [('cube-single', 'cube-single-play-singletask-v0', 16), ('cube-double', 'cube-double-play-singletask-v0', 4),
         ('scene', 'scene-play-singletask-v0', 2)]
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
pm = lambda v: f"{np.mean(v):.2f}{{\\scriptsize$\\pm${se(v):.2f}}}"
pm1 = lambda v: f"{np.mean(v):.1f}{{\\scriptsize$\\pm${se(v):.1f}}}"
NUM = {}


def calib_rows(files):
    D = [json.load(open(f)) for f in files]
    us = sorted({float(u) for d in D for u in d['calib']})
    by = defaultdict(dict)
    for si, d in enumerate(D):
        for r in d['rows']:
            by[(si, r['episode'], r['anchor'])][r['u']] = r
    return D, us, by


def part_diag():
    fig, axs = plt.subplots(3, 3, figsize=(6.75, 5.3))
    for j, (short, env, Nc) in enumerate(TASKS):
        ax = axs[0, j]
        for lab, pat, col, mk in [('start states from best $N$', f'ogbench_diag/diag_{env}_s*.json', C['argmax'], 'o'),
                                  ('start states from $N{=}256$', f'ogbench_diag_largeN/diag_{env}_s*_Na256_Nc{Nc}.json', C['large'], 's')]:
            fs = sorted(glob.glob(str(RES / pat))); assert len(fs) == 3, (pat, fs)
            D, us, by = calib_rows(fs)
            assert all(d['Nc'] == Nc and d['k'] == 20 for d in D)
            m = [np.mean([v[u]['success'] for v in by.values()]) for u in us]
            s = [se([v[u]['success'] for v in by.values()]) for u in us]
            diff = np.array([v[1.0]['success'] - v[0.5]['success'] for v in by.values()])
            key = 'best' if 'Na256' not in pat else 'n256'
            rec = dict(top1_minus_median=float(diff.mean()), se=se(diff), anchors=len(diff),
                       success={str(u): float(x) for u, x in zip(us, m)},
                       qpred={str(u): float(np.mean([v[u]['qpred'] for v in by.values()])) for u in us})
            if key == 'n256':
                rec['anchor_nn'] = float(np.mean([d['anchor_nn'] for d in D]))
                rec['anchor_nn_se'] = se([d['anchor_nn'] for d in D])
            NUM[f'calib_{key}_{short}'] = rec
            x = np.arange(len(us))
            ax.errorbar(x, m, yerr=s, color=col, lw=1.5, marker=mk, ms=3.0, capsize=1.5, label=lab)
            ax.set_xticks(x); ax.set_xticklabels([f'{u:g}' for u in us], fontsize=6.5)
        ax.set_title(short, fontsize=8.5); ax.grid(axis='y', lw=0.4, color='#e4e3df')
        ax.set_xlabel('followed critic quantile $u$', fontsize=7)
        if j == 0:
            ax.set_ylim(0.34, 0.88); ax.legend(loc='lower left', fontsize=6.3)
        # state shift (diag.py runs from the original diagnostics)
        ax = axs[1, j]
        fs = sorted(glob.glob(str(RES / 'ogbench_diag' / f'diag_{env}_s*.json'))); assert len(fs) == 3
        D = [json.load(open(f)) for f in fs]
        for rule, key, lab in [('argmax', 'argmax', 'argmax'), ('soft1', 'soft', 'soft ($T{=}1$)')]:
            Ns = [1, 4, 16, 64, 256] if rule == 'argmax' else [4, 16, 64, 256]
            mm = [np.mean([d['shift'][f'{rule}_{N}']['nn_mean'] for d in D]) for N in Ns]
            ss = [se([d['shift'][f'{rule}_{N}']['nn_mean'] for d in D]) for N in Ns]
            ax.errorbar(Ns, mm, yerr=ss, color=C[key], lw=1.5, marker=MK[key], ms=3.0, capsize=1.5, label=lab)
        ax.set_xscale('log', base=2); ax.set_xticks([1, 4, 16, 64, 256]); ax.set_xticklabels(['1', '4', '16', '64', '256'])
        ax.set_xlabel('candidates $N$', fontsize=7); ax.grid(axis='y', lw=0.4, color='#e4e3df')
        # on-trajectory critic value of the executed candidate (main OGBench runs, 5 seeds)
        ax = axs[2, j]
        A = defaultdict(dict)
        for f in glob.glob(str(RES / 'ogbench' / f'{env}_s*_eval_*.json')):
            for r in json.load(open(f)):
                A[(r['rule'], r['N'])][r['seed']] = r['q_selected']
        for rule, key, lab in [('mean', 'argmax', 'argmax'), ('soft1', 'soft', 'soft ($T{=}1$)')]:
            vals = []
            for N in NS:
                d = A[(rule if N > 1 else 'mean', N)]; assert sorted(d) == [0, 1, 2, 3, 4], (env, rule, N)
                vals.append(np.array([d[s] for s in range(5)]))
            m = np.array([v.mean() for v in vals]); s = np.array([se(v) for v in vals])
            NUM[f'qtraj_{short}_{rule}'] = {str(N): float(x) for N, x in zip(NS, m)}
            ax.plot(NS, m, color=C[key], lw=1.5, marker=MK[key], ms=3.0, label=lab)
            ax.fill_between(NS, m - s, m + s, color=C[key], alpha=0.15, lw=0)
        ax.set_xscale('log', base=2); ax.set_xticks(NS[::2]); ax.set_xticklabels([str(n) for n in NS[::2]])
        ax.set_xlabel('candidates $N$', fontsize=7); ax.grid(axis='y', lw=0.4, color='#e4e3df')
    axs[0, 0].set_ylabel('success rate'); axs[1, 0].set_ylabel('distance to nearest\ndataset state')
    axs[2, 0].set_ylabel('critic value of executed\ncandidate (own trajectory)')
    axs[1, 0].legend(loc='upper left', fontsize=6.3); axs[2, 0].legend(loc='lower right', fontsize=6.3)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(OUT / 'fig_diag.pdf', bbox_inches='tight'); fig.savefig(OUT / 'fig_diag.png', dpi=200, bbox_inches='tight')


def part_temp():
    # OGBench: N in {16, 64, 256}, three seeds (checkpoints of the diagnostics), argmax and T in {0.3,...,5}
    A = defaultdict(dict)
    files = glob.glob(str(RES / 'ogbench_T' / '*_eval_mean-soft0.3-soft0.5-soft1-soft2-soft5.json')); assert len(files) == 9, files
    for f in files:
        for r in json.load(open(f)):
            A[(r['env'], r['rule'], r['N'])][r['seed']] = r['success']
    rules = [('mean', 'argmax'), ('soft0.3', 'soft, $T{=}0.3$'), ('soft0.5', 'soft, $T{=}0.5$'), ('soft1', 'soft, $T{=}1$'),
             ('soft2', 'soft, $T{=}2$'), ('soft5', 'soft, $T{=}5$')]
    Ns = [16, 64, 256]
    L = ["\\begin{tabular}{l ccc ccc ccc}", "\\toprule",
         " & \\multicolumn{3}{c}{cube-single} & \\multicolumn{3}{c}{cube-double} & \\multicolumn{3}{c}{scene} \\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
         "Rule & " + " & ".join([f"$N{{=}}{n}$" for n in Ns] * 3) + " \\\\", "\\midrule"]
    for rule, lab in rules:
        cells = []
        for short, env, _ in TASKS:
            for N in Ns:
                d = A[(env, rule, N)]; assert sorted(d) == [0, 1, 2], (env, rule, N, sorted(d))
                v = [d[s] for s in range(3)]; cells.append(pm(v))
                NUM[f'T_og_{short}_{rule}_{N}'] = dict(m=float(np.mean(v)), se=se(v))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / 'tab_temp_og.tex', 'w').write("\n".join(L) + "\n")


def part_temp_d4rl():
    # D4RL: N=500, five seeds, T in {0.25, 0.5, 1, 2} and argmax
    rows = []
    for f in glob.glob(str(RES / 'd4rl' / 'sweep*.jsonl')):
        rows += [json.loads(l) for l in open(f)]
    S = defaultdict(dict)
    for r in rows:
        if r['N'] == 500:
            S[(r['env'], r['rule'] if r['rule'] == 'argmax' else f"soft{float(r['T']):g}")][r['seed']] = r['ret']
    envs = [('antmaze-medium-play-v2', 'antmaze-medium-play'), ('kitchen-partial-v0', 'kitchen-partial')]
    L = ["\\begin{tabular}{l cc}", "\\toprule", "Rule ($N{=}500$) & " + " & ".join(s for _, s in envs) + " \\\\", "\\midrule"]
    for key, lab in [('argmax', 'argmax'), ('soft0.25', 'soft, $T{=}0.25$'), ('soft0.5', 'soft, $T{=}0.5$'),
                     ('soft1', 'soft, $T{=}1$'), ('soft2', 'soft, $T{=}2$')]:
        cells = []
        for env, short in envs:
            d = S[(env, key)]; assert sorted(d) == [0, 1, 2, 3, 4], (env, key, sorted(d))
            v = [d[s] for s in range(5)]; cells.append(pm1(v))
            NUM[f'T_d4rl_{short}_{key}'] = dict(m=float(np.mean(v)), se=se(v))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / 'tab_temp_d4rl.tex', 'w').write("\n".join(L) + "\n")


def part_gen():
    A = defaultdict(dict)
    files = glob.glob(str(RES / 'ogbench_gen' / '*_eval_mean-lcb2-min-xfit-soft1.json')); assert len(files) == 18, len(files)
    for f in files:
        g = 'gauss' if '_gengauss_' in f else 'ddpm'
        for r in json.load(open(f)):
            A[(g, r['env'], r['rule'], r['N'])][r['seed']] = r['success']
    def curve(g, env, rule):
        out = []
        for N in NS:
            d = A[(g, env, rule if N > 1 else 'mean', N)]; assert sorted(d) == [0, 1, 2], (g, env, rule, N, sorted(d))
            out.append(np.array([d[s] for s in range(3)]))
        return out
    gens = [('gauss', 'Gaussian policy'), ('ddpm', 'DDPM policy')]
    rules = [('mean', 'argmax', 'argmax $\\bar Q$'), ('lcb2', 'lcb', 'LCB ($\\rho{=}2$)'), ('xfit', 'xfit', 'cross-fit heads'),
             ('soft1', 'soft', 'soft ($T{=}1$)')]
    fig, axs = plt.subplots(2, 3, figsize=(6.75, 3.6))
    for i, (g, gl) in enumerate(gens):
        for j, (short, env, _) in enumerate(TASKS):
            ax = axs[i, j]
            for rule, key, lab in rules:
                c = curve(g, env, rule); m = np.array([x.mean() for x in c]); s = np.array([se(x) for x in c])
                ax.plot(NS, m, color=C[key], lw=1.5, marker=MK[key], ms=3.0, label=lab)
                ax.fill_between(NS, m - s, m + s, color=C[key], alpha=0.15, lw=0)
            ax.set_xscale('log', base=2); ax.set_xticks(NS[::2]); ax.set_xticklabels([str(n) for n in NS[::2]])
            ax.set_title(f'{short}, {gl}', fontsize=8); ax.grid(axis='y', lw=0.4, color='#e4e3df')
            if i == 1:
                ax.set_xlabel('candidates $N$')
        axs[i, 0].set_ylabel('success rate')
    axs[0, 0].legend(loc='lower left', fontsize=6.0, handlelength=1.6)
    fig.tight_layout(pad=0.3, h_pad=1.2)
    fig.savefig(OUT / 'fig_gen.pdf', bbox_inches='tight'); fig.savefig(OUT / 'fig_gen.png', dpi=200, bbox_inches='tight')
    rules_t = [('mean', 'argmax $\\bar Q$'), ('lcb2', 'LCB, $\\rho{=}2$'), ('min', 'min over heads'), ('xfit', 'cross-fit heads'), ('soft1', 'soft, $T{=}1$')]
    L = ["\\begin{tabular}{ll ccc ccc ccc}", "\\toprule",
         " & & \\multicolumn{3}{c}{cube-single} & \\multicolumn{3}{c}{cube-double} & \\multicolumn{3}{c}{scene} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
         "Generator & Rule & peak ($N^\\ast$) & $N{=}256$ & worst$_{N\\ge 8}$ & peak ($N^\\ast$) & $N{=}256$ & worst$_{N\\ge 8}$ & peak ($N^\\ast$) & $N{=}256$ & worst$_{N\\ge 8}$ \\\\"]
    for g, gl in gens:
        L.append("\\midrule")
        for rule, lab in rules_t:
            cells = []
            for short, env, _ in TASKS:
                c = curve(g, env, rule); n1 = c[0]; c = c[1:]; means = [x.mean() for x in c]
                k = int(np.argmax(means)); w = 2 + int(np.argmin(means[2:]))
                cells += [f"{pm(c[k])}\\,({NS[1:][k]})", pm(c[-1]), pm(c[w])]
                NUM[f'gen_{g}_{short}_{rule}'] = dict(n1=float(n1.mean()), peak=float(means[k]), peak_se=se(c[k]), peakN=NS[1:][k],
                                                     n256=float(means[-1]), n256_se=se(c[-1]), worst8=float(means[w]))
            L.append((gl if rule == 'mean' else '') + " & " + lab + " & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / 'tab_gen.tex', 'w').write("\n".join(L) + "\n")


def part_latency():
    """Median per-decision latency (ms) on one RTX A6000 of a shared server; one block per model."""
    rows = []
    for f in sorted(glob.glob(str(RES / 'latency' / '*.jsonl'))):
        rows += [json.loads(l) for l in open(f)]
    assert rows
    T = defaultdict(dict)
    for r in rows:
        T[(r['model'], r['rule'])][r['N']] = r['ms_median']
    order = ['DV$^\\star$ planner (antmaze-medium-play)', 'DV$^\\star$ planner (kitchen-partial)', 'flow policy (OGBench)']
    models = sorted({r['model'] for r in rows}, key=order.index)
    width = max(len(T[(m, 'argmax')]) for m in models)
    L = ["\\begin{tabular}{l " + "r" * width + "}", "\\toprule"]
    for k, mdl in enumerate(models):
        Ns = sorted(T[(mdl, 'argmax')]); assert Ns == sorted(T[(mdl, 'soft')]), mdl
        pad = " & " * (width - len(Ns))
        if k: L.append("\\midrule")
        L.append(f"\\multicolumn{{{width + 1}}}{{l}}{{\\textit{{{mdl}}}}} \\\\")
        L.append("$N$ & " + " & ".join(str(n) for n in Ns) + pad + " \\\\")
        for rule, lab in [('argmax', 'argmax (ms)'), ('soft', 'soft (ms)')]:
            L.append(lab + " & " + " & ".join(f"{T[(mdl, rule)][n]:.1f}" for n in Ns) + pad + " \\\\")
            NUM[f'lat_{mdl}_{rule}'] = {str(n): T[(mdl, rule)][n] for n in Ns}
    L += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / 'tab_latency.tex', 'w').write("\n".join(L) + "\n")


if __name__ == '__main__':
    parts = sys.argv[1:] or ['diag', 'temp', 'temp_d4rl', 'gen', 'latency']
    for p in parts:
        globals()[f'part_{p}']()
    f = RES / 'rev_numbers.json'
    old = json.load(open(f)) if f.exists() else {}
    old.update(NUM)
    json.dump(old, open(f, 'w'), indent=1, default=float)
    for k, v in NUM.items():
        print(k, v)
