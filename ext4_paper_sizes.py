"""
Extension 4: Paper Size Universality — Peak = arctan(W/H) for Any Paper
========================================================================
Uses the closed-form formula from Extension 1 (θ* = arctan(x/y) interior,
etc.) to compute histograms for 7 paper sizes instantly — no grid search.

Key insight: All An papers have W/H = 1/√2, so they ALL peak at arctan(1/√2)
= 35.26°. US Letter, Legal, and Square paper peak at different angles.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_angles_analytical(W, H):
    """
    Compute all optimal angles using closed-form formulas per zone.
    No grid search needed — runs in milliseconds.

    Interior    (x < W/2, y < H/2):  θ* = arctan(x/y)
    x-boundary  (x ≥ W/2, y < H/2):  θ* = arctan((W-x)/y)
    y-boundary  (x < W/2, y ≥ H/2):  θ* = arctan(x/(H-y))
    Corner zone: both constraints active — no simple closed form; skip.
    """
    angles = []
    for y in range(1, H):
        for x in range(1, W):
            if x < W/2 and y < H/2:
                # Interior: unconstrained optimum fits on paper
                angles.append(np.degrees(np.arctan(x / y)))
            elif x >= W/2 and y < H/2:
                # x-boundary: staple line hits x=W boundary
                angles.append(np.degrees(np.arctan((W - x) / y)))
            elif x < W/2 and y >= H/2:
                # y-boundary: staple line hits y=H boundary
                angles.append(np.degrees(np.arctan(x / (H - y))))
            # Corner zone: skip (both constraints simultaneously active,
            # no valid angle exists for most corner positions)
    return np.array(angles)


paper_sizes = {
    'A3\n(297×420mm)':   (297, 420),
    'A4\n(210×297mm)':   (210, 297),
    'A5\n(148×210mm)':   (148, 210),
    'US Letter\n(216×279mm)': (216, 279),
    'US Legal\n(216×356mm)':  (216, 356),
    'B4\n(250×353mm)':   (250, 353),
    'Square\n(210×210mm)':    (210, 210),
}

print("Computing angle distributions for all paper sizes ...")
results = {}
for name, (W, H) in paper_sizes.items():
    angles = compute_angles_analytical(W, H)
    peak_predicted = np.degrees(np.arctan(W / H))
    results[name] = dict(W=W, H=H, angles=angles, peak=peak_predicted)
    # Find empirical peak bin
    hist, edges = np.histogram(angles, bins=90, range=(0, 90))
    centers = (edges[:-1] + edges[1:]) / 2
    peak_empirical = centers[np.argmax(hist)]
    label = name.replace('\n', ' ')
    print(f"  {label:30s}  predicted={peak_predicted:.2f}°  "
          f"empirical={peak_empirical:.2f}°  N={len(angles)}")

# ── Figure ────────────────────────────────────────────────────────────────────
BG = '#EBE5C1'

# Color A-series differently to highlight their identical peaks
an_series = {'A3\n(297×420mm)', 'A4\n(210×297mm)', 'A5\n(148×210mm)'}

fig, axes = plt.subplots(2, 4, figsize=(22, 10))
fig.patch.set_facecolor(BG)
axes_flat = list(axes.flat)
for ax in axes_flat:
    ax.set_facecolor(BG)

for idx, (name, data) in enumerate(results.items()):
    ax    = axes_flat[idx]
    W, H  = data['W'], data['H']
    angles = data['angles']
    peak  = data['peak']
    is_an = name in an_series

    bar_color = '#0B5FCB' if is_an else '#074388'
    peak_color = '#FFD700' if is_an else '#E3B441'

    ax.hist(angles, bins=90, range=(0, 90),
            color=bar_color, edgecolor='#7F9384', alpha=0.85)

    ax.axvline(peak, color=peak_color, lw=2.5)

    ratio = W / H
    ax.text(0.60, 0.88,
            f'W/H = {ratio:.4f}\npeak = {peak:.2f}°',
            transform=ax.transAxes, fontsize=9, color=peak_color,
            bbox=dict(boxstyle='round', facecolor='#1A1A2A', alpha=0.6))

    if is_an:
        ax.text(0.05, 0.88, 'An paper\n(1/√2)',
                transform=ax.transAxes, fontsize=8, color='#00DDAA',
                bbox=dict(boxstyle='round', facecolor='#1A1A2A', alpha=0.5))

    ax.set_title(name, fontsize=9.5, fontweight='bold')
    ax.set_xlabel('Optimal Angle (°)', fontsize=9)
    ax.set_ylabel('Frequency', fontsize=9)
    ax.set_xticks(range(0, 91, 15))

# Last subplot: summary scatter of W/H vs peak
ax = axes_flat[7]
ax.set_facecolor(BG)

wh_ratios   = [d['W'] / d['H'] for d in results.values()]
peaks       = [d['peak'] for d in results.values()]
short_names = [n.split('\n')[0] for n in results.keys()]

# Theoretical curve: arctan(r) for r in [0.1, 1.5]
r_vals = np.linspace(0.05, 1.0, 300)
ax.plot(r_vals, np.degrees(np.arctan(r_vals)), '#E3B441', lw=2, ls='--',
        label='arctan(W/H) — theory')

for r, p, nm in zip(wh_ratios, peaks, short_names):
    col = '#0B5FCB' if nm in {'A3', 'A4', 'A5'} else '#FF6B6B'
    ax.scatter(r, p, c=col, s=80, zorder=5)
    ax.annotate(nm, (r, p), textcoords='offset points', xytext=(4, 4),
                fontsize=7.5, color=col)

ax.set_xlabel('W/H ratio', fontsize=10)
ax.set_ylabel('Predicted peak angle (°)', fontsize=10)
ax.set_title('Peak = arctan(W/H)\nUniversal law for all paper sizes', fontsize=9.5, fontweight='bold')
ax.legend(fontsize=8)

fig.suptitle('Extension 4: Paper Size Universality  —  Peak Always = arctan(W/H)\n'
             'All A-series papers share peak = 35.26° because W/H = 1/√2 always;\n'
             'only non-√2 formats (US Letter, Legal, B4, Square) differ',
             fontsize=12, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig('/home/user/stapler/ext4_paper_sizes.png', dpi=160, bbox_inches='tight')
print("Saved: ext4_paper_sizes.png")
