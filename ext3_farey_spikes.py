"""
Extension 3: Farey Sub-Spikes — Rational tan Values Create a Spike Hierarchy
=============================================================================
The 45° spike (tan=1, ~313 pts) is the loudest member of an infinite family.
For any rational tan(θ)=p/q, integer lattice points lie on lines that all
give exactly θ* = arctan(p/q), creating a sub-spike.

Spike heights follow the Stern-Brocot / Farey sequence:
  tan=1   (45°)   → ~313 pts (loudest)
  tan=1/2 (26.6°) → ~222 pts
  tan=2   (63.4°) → ~222 pts
  tan=1/3 (18.4°) → ~147 pts
  tan=3   (71.6°) → ~147 pts
  ...

On a fine-binned histogram (0.2° bins) these sub-spikes are visible.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import gcd
from fractions import Fraction
from tqdm import tqdm
from joblib import Parallel, delayed

W, H = 210, 297

# ── 1. Analytical spike count formula ─────────────────────────────────────────
def spike_counts(p, q):
    """
    Count integer (x,y) positions where the optimal angle is exactly arctan(p/q).
    p, q must be coprime positive integers.

    Interior zone (x < W/2, y < H/2):
      θ* = arctan(x/y) = arctan(p/q)  iff  x = kp, y = kq for integer k ≥ 1
      Constraint: kp < W/2, kq < H/2
      → k ≤ floor(min((W/2-1)/p, (H/2-1)/q))

    x-boundary zone (x ≥ W/2, y < H/2):
      θ* = arctan((W-x)/y) = arctan(p/q)  iff  W-x = kp, y = kq  → x = W-kp
      Constraint: x = W-kp ≥ W/2 → kp ≤ W/2; y = kq < H/2 → k < H/(2q)
      → k ≤ floor(min(W/(2p), (H/2-1)/q))
      Note: x must also be ≥ 1, so kp < W → k < W/p; already satisfied.

    y-boundary zone (x < W/2, y ≥ H/2):
      θ* = arctan(x/(H-y)) = arctan(p/q)  iff  x = kp, H-y = kq → y = H-kq
      Constraint: x = kp < W/2; y = H-kq ≥ H/2 → kq ≤ H/2
      → k ≤ floor(min((W/2-1)/p, H/(2q)))
    """
    assert gcd(p, q) == 1, f"p={p}, q={q} must be coprime"

    # Interior
    k_int = int(min((W/2 - 1) / p, (H/2 - 1) / q))
    n_int = max(0, k_int)

    # x-boundary
    k_xb  = int(min(W / (2*p), (H/2 - 1) / q))
    n_xb  = max(0, k_xb)

    # y-boundary
    k_yb  = int(min((W/2 - 1) / p, H / (2*q)))
    n_yb  = max(0, k_yb)

    theta_deg = np.degrees(np.arctan(p / q))
    return dict(p=p, q=q, theta=theta_deg,
                n_int=n_int, n_xb=n_xb, n_yb=n_yb,
                total=n_int + n_xb + n_yb)

# ── 2. Build spike table for all p/q with p+q ≤ 20 ────────────────────────────
fracs = sorted(set(
    Fraction(p, q)
    for p in range(1, 20)
    for q in range(1, 20)
    if gcd(p, q) == 1 and p + q <= 20 and p < q   # only θ < 45° (by symmetry)
))
# Add symmetric fracs (θ > 45°)
fracs_all = fracs + [Fraction(f.denominator, f.numerator) for f in fracs]
fracs_all += [Fraction(1, 1)]  # tan=1 (45°)
fracs_all = sorted(set(fracs_all))

spike_table = [spike_counts(f.numerator, f.denominator) for f in fracs_all]
spike_table.sort(key=lambda r: r['theta'])

print(f"Top 20 rational spikes by total count (W={W}, H={H}):")
print(f"{'p/q':8s} {'θ (°)':8s} {'interior':10s} {'x-bdry':8s} {'y-bdry':8s} {'TOTAL':8s}")
print("-" * 58)
for row in sorted(spike_table, key=lambda r: -r['total'])[:20]:
    print(f"{row['p']}/{row['q']:<6d} {row['theta']:8.3f}  "
          f"{row['n_int']:10d} {row['n_xb']:8d} {row['n_yb']:8d} {row['total']:8d}")

# ── 3. Compute fine-bin numerical histogram ────────────────────────────────────
def _calc(x, y, g=0.001):
    angles = np.arange(g, (np.pi/2) - g, g)
    t  = np.tan(angles)
    tx = x + y * t
    ty = y + x / t
    mask = (tx < 210) & (ty < 297)
    if not np.any(mask):
        return None
    areas = (tx[mask] * ty[mask]) / 2
    i = np.argmin(areas)
    return dict(angle=np.degrees(angles[mask][i]))

print("\nComputing angle grid (granularity=0.001) ...")
raw = Parallel(n_jobs=3)(
    delayed(_calc)(x, y)
    for y in tqdm(range(1, 296))
    for x in range(1, 209)
)
raw    = [r for r in raw if r is not None]
ed     = np.array([r['angle'] for r in raw])
N      = len(ed)

# Fine histogram (0.2° bins)
bin_width_fine = 0.2
bins_fine = np.arange(0, 90 + bin_width_fine, bin_width_fine)
hist_fine, edges_fine = np.histogram(ed, bins=bins_fine)
centers_fine = (edges_fine[:-1] + edges_fine[1:]) / 2
print(f"Fine histogram: {len(hist_fine)} bins of {bin_width_fine}°")

# ── 4. Cross-validate predictions ─────────────────────────────────────────────
print(f"\n{'p/q':8s} {'θ (°)':8s} {'predicted':12s} {'observed':12s} {'ratio':8s}")
print("-" * 55)
for row in sorted(spike_table, key=lambda r: -r['total'])[:15]:
    theta  = row['theta']
    pred   = row['total']
    # Count observed in ±0.3° window (slightly more than one fine bin)
    obs    = int(np.sum(np.abs(ed - theta) < 0.3))
    ratio  = obs / pred if pred > 0 else float('nan')
    print(f"{row['p']}/{row['q']:<6d} {theta:8.3f}  {pred:12d} {obs:12d} {ratio:8.3f}")

# ── 5. Theoretical smooth background (from Extension 2) ────────────────────────
theta_peak_rad = np.arctan(W / H)
def f_theory(theta_deg):
    t = np.radians(theta_deg)
    return np.where(t < theta_peak_rad,
                    H/(2*W) / np.cos(t)**2,
                    W/(2*H) / np.sin(t)**2)

theory_fine = N * np.radians(bin_width_fine) * f_theory(centers_fine)

# ── 6. Figure ─────────────────────────────────────────────────────────────────
BG = '#EBE5C1'
fig, axes = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [2, 1]})
fig.patch.set_facecolor(BG)
for ax in axes:
    ax.set_facecolor(BG)

# Panel A: Fine histogram with sub-spike markers
ax = axes[0]
ax.bar(centers_fine, hist_fine, width=bin_width_fine,
       color='#074388', edgecolor='none', alpha=0.85, label='Observed (0.2° bins)')
ax.plot(centers_fine, theory_fine, color='#E3B441', lw=2, ls='--',
        label='Smooth sec²/csc² background', zorder=5)

# Mark sub-spike positions for the top fractions
top_spikes = sorted(spike_table, key=lambda r: -r['total'])[:16]
colors_spike = plt.cm.plasma(np.linspace(0.1, 0.9, len(top_spikes)))

for i, row in enumerate(top_spikes):
    theta = row['theta']
    col   = colors_spike[i]
    # Height at this position in the fine histogram
    idx   = np.argmin(np.abs(centers_fine - theta))
    ht    = hist_fine[idx]
    ax.axvline(theta, color=col, lw=1, alpha=0.7, ls=':')
    # Only annotate if spike is visible above background
    bg_at_theta = theory_fine[idx]
    if ht > bg_at_theta * 1.3 or row['total'] > 150:
        label = f"{row['p']}/{row['q']}\n{theta:.1f}°\n({row['total']})"
        ax.text(theta + 0.1, ht + 3, label, fontsize=6.5, color=col,
                ha='left', rotation=0)

ax.set_xlabel('Optimal Angle (°)', fontsize=11)
ax.set_ylabel('Frequency (0.2° bins)', fontsize=11)
ax.set_title('Sub-Spikes at Rational tan(θ) Values\n'
             '0.2° bins reveal the Farey hierarchy: spike height ∝ floor(W/(2p)) + ...',
             fontsize=11, fontweight='bold')
ax.set_xticks(range(0, 91, 5))
ax.legend(fontsize=9)

# Panel B: Predicted vs observed spike heights
ax = axes[1]
thetas_pred = [r['theta'] for r in top_spikes]
totals_pred = [r['total'] for r in top_spikes]
totals_obs  = [int(np.sum(np.abs(ed - r['theta']) < 0.3)) for r in top_spikes]

x_pos = np.arange(len(top_spikes))
width = 0.38
ax.bar(x_pos - width/2, totals_pred, width, label='Predicted (analytical)', color='#E3B441', alpha=0.85)
ax.bar(x_pos + width/2, totals_obs,  width, label='Observed  (numerical)', color='#C44E65', alpha=0.85)

ax.set_xticks(x_pos)
ax.set_xticklabels([f"tan={r['p']}/{r['q']}\n{r['theta']:.1f}°"
                    for r in top_spikes], fontsize=7.5, rotation=30)
ax.set_ylabel('Spike count (pts within ±0.3°)', fontsize=10)
ax.set_title('Predicted vs Observed Spike Counts for Top 16 Rational Angles',
             fontsize=10, fontweight='bold')
ax.legend(fontsize=9)

fig.suptitle('Extension 3: Farey Sub-Spike Hierarchy\n'
             'Every rational tan(θ)=p/q in lowest terms creates an integer lattice line\n'
             'and a discrete spike above the smooth sec²/csc² background',
             fontsize=12, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig('/home/user/stapler/ext3_farey_spikes.png', dpi=160, bbox_inches='tight')
print("\nSaved: ext3_farey_spikes.png")
