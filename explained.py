
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from tqdm import tqdm
from joblib import Parallel, delayed

# ─── Recompute with granularity=0.001 (fast, precise enough) ──────────────────
def _calc(x, y, g=0.001):
    angles = np.arange(g, (np.pi/2) - g, g)
    t = np.tan(angles)
    tx = x + y * t
    ty = y + x / t
    mask = (tx < 210) & (ty < 297)
    if not np.any(mask):
        return None
    areas = (tx[mask] * ty[mask]) / 2
    i = np.argmin(areas)
    return dict(x=x, y=y, angle=np.degrees(angles[mask][i]),
                tx=tx[mask][i], ty=ty[mask][i], area=areas[i])

print("Computing optimal angles (granularity=0.001) ...")
raw = Parallel(n_jobs=3)(
    delayed(_calc)(x, y)
    for y in tqdm(range(1, 296))
    for x in range(1, 209)
)
raw = [r for r in raw if r is not None]

ex   = np.array([r['x']     for r in raw])
ey   = np.array([r['y']     for r in raw])
ed   = np.array([r['angle'] for r in raw])
ea   = np.array([r['area']  for r in raw])
print(f"Done — {len(raw)} valid positions.")

# ─── Derived masks ─────────────────────────────────────────────────────────────
m_low  = ed < 5
m_hi   = ed > 85
m_45   = (ed > 43) & (ed < 47)

# Constraint zones
m_int  = (ex < 105) & (ey < 149)
m_xb   = (ex >= 105) & (ey < 149)
m_yb   = (ex < 105) & (ey >= 149)

# ─── Color helper ──────────────────────────────────────────────────────────────
def angle_color(d):
    if   d < 18: return '#FF5555'
    elif d < 36: return '#C44E65'
    elif d < 54: return '#894875'
    elif d < 72: return '#4E4184'
    else:        return '#133A94'

BG      = '#EBE5C1'
ALL_COL = [angle_color(d) for d in ed]

# ─── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(24, 18))
fig.patch.set_facecolor(BG)

gs = gridspec.GridSpec(3, 3, figure=fig,
                       hspace=0.45, wspace=0.35,
                       left=0.06, right=0.97,
                       top=0.93, bottom=0.05)

ax_map  = fig.add_subplot(gs[0:2, 0])
ax_hist = fig.add_subplot(gs[0:2, 1:])
ax_45   = fig.add_subplot(gs[2, 0])
ax_lo   = fig.add_subplot(gs[2, 1])
ax_hi   = fig.add_subplot(gs[2, 2])

for ax in [ax_map, ax_hist, ax_45, ax_lo, ax_hi]:
    ax.set_facecolor(BG)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 1 — Full heatmap with zone boundaries
# ══════════════════════════════════════════════════════════════════════════════
ax_map.scatter(ex, ey, c=ALL_COL, s=1.5)
ax_map.axvline(105, color='white',   lw=1.5, ls='--', alpha=0.85)
ax_map.axhline(149, color='#FFE066', lw=1.5, ls='--', alpha=0.85)

kw = dict(fontsize=7.5, ha='center', fontstyle='italic')
ax_map.text(52,  75,  'INTERIOR\n(θ = arctan x/y)',    color='white', **kw)
ax_map.text(157, 75,  'x-boundary\n(angle clamped ↓)', color='white', **kw)
ax_map.text(52,  230, 'y-boundary\n(angle clamped ↑)', color='white', **kw)
ax_map.text(157, 230, 'corner\n(both active)',          color='white', **kw)

ax_map.set_xlim(0, 210); ax_map.set_ylim(0, 297); ax_map.invert_yaxis()
ax_map.set_xlabel('x (mm)'); ax_map.set_ylabel('y (mm)')
ax_map.set_title('A4 Optimal-Angle Heatmap\nwith Constraint Zone Boundaries',
                 fontsize=10, fontweight='bold')

leg_els = [
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#FF5555', ms=7, label='< 18°'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#C44E65', ms=7, label='18–35°'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#894875', ms=7, label='36–53°'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#4E4184', ms=7, label='54–72°'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#133A94', ms=7, label='72–90°'),
    Line2D([0],[0], color='white',   lw=1.5, ls='--', label='x = 105 (x-boundary)'),
    Line2D([0],[0], color='#FFE066', lw=1.5, ls='--', label='y = 149 (y-boundary)'),
]
ax_map.legend(handles=leg_els, fontsize=6.5, loc='lower right',
              facecolor='#2A2A2A', labelcolor='white', framealpha=0.8)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 2 — Histogram with sec²/csc² theoretical overlay
# ══════════════════════════════════════════════════════════════════════════════
hist_vals, bins, _ = ax_hist.hist(
    ed, bins=90, edgecolor='#7F9384', color='#074388', alpha=0.85, label='Observed counts')

H = hist_vals.max()

theta_l = np.linspace(0.5, 35.27, 300)
theta_r = np.linspace(35.27, 89.5, 300)
sec2 = 1 / np.cos(np.radians(theta_l))**2
csc2 = 1 / np.sin(np.radians(theta_r))**2

ax_hist.plot(theta_l, sec2 * (H / sec2.max()), color='#E3B441', lw=2.5, ls='--', zorder=5,
             label='sec²(θ) — theoretical density (θ < 35.27°)')
ax_hist.plot(theta_r, csc2 * (H / csc2.max()), color='#E37841', lw=2.5, ls='--', zorder=5,
             label='csc²(θ) — theoretical density (θ > 35.27°)')

ax_hist.axvline(35.27, color='#E3B441', lw=2, alpha=0.9)
ax_hist.text(35.9, H * 0.97, '35.27°\n(sec²↔csc² phase\ntransition, A4 √2)',
             color='#E3B441', fontsize=8.5)

ax_hist.axvline(45, color='#FF5555', lw=1.8, ls=':', alpha=0.95)
ax_hist.text(45.6, H * 0.70,
             '45° spike\ntan=1 → three\nlattice lines:\n  x = y\n  x+y=210\n  x+y=297',
             color='#FF5555', fontsize=8)

ax_hist.annotate('0–5° elevated\n(many positions\nwith tiny x)',
                 xy=(2.5, hist_vals[0]), xytext=(11, hist_vals[0] + 45),
                 arrowprops=dict(arrowstyle='->', color='#888'), fontsize=8, color='#444')

ax_hist.annotate('85–90° elevated\n(many positions\nwith tiny y)',
                 xy=(87, hist_vals[-2]), xytext=(74, hist_vals[-2] + 45),
                 arrowprops=dict(arrowstyle='->', color='#888'), fontsize=8, color='#444', ha='center')

ax_hist.set_xlabel('Optimal Angle (degrees)', fontsize=11)
ax_hist.set_ylabel('Frequency', fontsize=11)
ax_hist.set_title('Histogram of Optimal Angles with Theoretical Density Overlay\n'
                  'sec²(θ) / csc²(θ) come from the area of (x,y) space where arctan(x/y) < θ',
                  fontsize=10, fontweight='bold')
ax_hist.set_xticks(range(0, 91, 5))
ax_hist.legend(fontsize=8.5, loc='upper left', framealpha=0.7)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 3 — 45° spike: the three lattice lines
# ══════════════════════════════════════════════════════════════════════════════
ax_45.set_facecolor('#1A1A2E')
ax_45.scatter(ex, ey, c='#3A3A5C', s=1, alpha=0.5)
ax_45.scatter(ex[m_45], ey[m_45], c='#FF5555', s=8, zorder=5,
              label=f'43–47°  ({m_45.sum()} pts)')

xs = np.linspace(1, 209, 500)
ax_45.plot(xs, xs,         color='#FFE066', lw=2, label='x = y  (interior, ~104 pts)')
ax_45.plot(xs, 210 - xs,   color='#00EEFF', lw=2, label='x+y = 210  (x-boundary, ~105 pts)')
ax_45.plot(xs, 297 - xs,   color='#FF88FF', lw=2, label='x+y = 297  (y-boundary, ~104 pts)')
ax_45.axvline(105, color='white', lw=1, ls=':', alpha=0.35)
ax_45.axhline(149, color='white', lw=1, ls=':', alpha=0.35)

ax_45.set_xlim(0, 210); ax_45.set_ylim(0, 297); ax_45.invert_yaxis()
ax_45.set_xlabel('x (mm)'); ax_45.set_ylabel('y (mm)')
ax_45.set_title('45° Spike — Three Exact Lattice Lines\n'
                'tan(45°)=1 → many integer (x,y) pairs hit this angle exactly',
                fontsize=9, fontweight='bold')
ax_45.legend(fontsize=7, loc='lower right',
             facecolor='#2A2A2A', labelcolor='white', framealpha=0.85)

# ══════════════════════════════════════════════════════════════════════════════
# Panel 4 — 0-5° positions
# ══════════════════════════════════════════════════════════════════════════════
ax_lo.scatter(ex, ey, c='#CCCCCC', s=1, alpha=0.15)
ax_lo.scatter(ex[m_low], ey[m_low], c='#FF3300', s=6, zorder=5,
              label=f'0–5°  ({m_low.sum()} pts)')
ax_lo.axvline(15, color='#FFE066', lw=2, ls='--', alpha=0.9, label='x = 15 (approx edge of cluster)')
ax_lo.fill_betweenx([0, 297], 0, 15, color='#FF3300', alpha=0.10)

pct_small_x = (m_low & (ex < 15)).sum() / m_low.sum() * 100
ax_lo.text(100, 150, f'{pct_small_x:.0f}% of 0–5°\npositions have x < 15\narctan(x/y) → 0° when x is tiny',
           color='#CC2200', fontsize=8, ha='center',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.75))

ax_lo.set_xlim(0, 210); ax_lo.set_ylim(0, 297); ax_lo.invert_yaxis()
ax_lo.set_xlabel('x (mm)'); ax_lo.set_ylabel('y (mm)')
ax_lo.set_title('0–5° Positions\nSmall x → arctan(x/y) ≈ 0° naturally,\nacross all y values',
                fontsize=9, fontweight='bold')
ax_lo.legend(fontsize=8, loc='lower right')

# ══════════════════════════════════════════════════════════════════════════════
# Panel 5 — 85-90° positions
# ══════════════════════════════════════════════════════════════════════════════
ax_hi.scatter(ex, ey, c='#CCCCCC', s=1, alpha=0.15)
ax_hi.scatter(ex[m_hi], ey[m_hi], c='#3399FF', s=6, zorder=5,
              label=f'85–90°  ({m_hi.sum()} pts)')
ax_hi.axhline(15, color='#FFE066', lw=2, ls='--', alpha=0.9, label='y = 15 (approx edge of cluster)')
ax_hi.fill_between([0, 210], 0, 15, color='#3399FF', alpha=0.10)

pct2 = (m_hi & (ey < 15)).sum() / m_hi.sum() * 100
ax_hi.text(105, 150, f'{pct2:.0f}% of 85–90°\npositions have y < 15\narctan(x/y) → 90° when y is tiny',
           color='#1166CC', fontsize=8, ha='center',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.75))

ax_hi.set_xlim(0, 210); ax_hi.set_ylim(0, 297); ax_hi.invert_yaxis()
ax_hi.set_xlabel('x (mm)'); ax_hi.set_ylabel('y (mm)')
ax_hi.set_title('85–90° Positions\nSmall y → arctan(x/y) ≈ 90° naturally,\nacross all x values',
                fontsize=9, fontweight='bold')
ax_hi.legend(fontsize=8, loc='lower right')

# ─── Main title ────────────────────────────────────────────────────────────────
fig.suptitle('Anatomy of the Degree Histogram — What Causes Each Pattern',
             fontsize=15, fontweight='bold', y=0.97)

plt.savefig('/home/user/stapler/explained.png', dpi=200, bbox_inches='tight')
print("Saved: explained.png")
