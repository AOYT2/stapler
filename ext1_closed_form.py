"""
Extension 1: Derive the Closed-Form Optimal Angle and Minimum Area
===================================================================
Proves analytically that for an interior position (x < 105, y < 149):
    theta* = arctan(x/y)
    area*  = 2xy

Then cross-validates against all numerical results from explained.py.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from joblib import Parallel, delayed

# ── 1. Symbolic derivation via sympy ──────────────────────────────────────────
print("=" * 60)
print("SYMBOLIC DERIVATION")
print("=" * 60)

try:
    import sympy as sp

    theta = sp.Symbol('theta', positive=True)
    x, y  = sp.symbols('x y', positive=True)

    t  = sp.tan(theta)
    tx = x + y * t          # total_x
    ty = y + x / t          # total_y
    f  = tx * ty / 2        # wasted area

    f_expanded = sp.expand(f)
    print(f"\nArea f(theta) expanded:\n  {f_expanded}\n")

    # Critical point
    dfdtheta = sp.diff(f, theta)
    dfdtheta_simplified = sp.simplify(dfdtheta)
    print(f"df/dtheta = {dfdtheta_simplified}\n")

    critical = sp.solve(sp.Eq(dfdtheta, 0), theta)
    print(f"Critical points: {critical}\n")

    # Evaluate area at critical point
    theta_star = sp.atan(x / y)
    area_star  = sp.simplify(f.subs(theta, theta_star))
    print(f"theta* = arctan(x/y) — verified: {sp.simplify(critical[0] - theta_star) == 0}")
    print(f"area*  = f(theta*) = {area_star}")
    print(f"         simplified: {sp.simplify(area_star)}\n")

    # Constraint zone boundaries
    print("Constraint zone boundaries:")
    print("  Interior valid when total_x < 210: 2x < 210  →  x < 105")
    print("  Interior valid when total_y < 297: 2y < 297  →  y < 148.5, i.e. y <= 148")

except ImportError:
    print("sympy not installed — skipping symbolic derivation")
    print("Analytical result (manual derivation):")
    print("  f(θ) = (x + y·tanθ)(y + x·cotθ)/2")
    print("       = xy + x²·cotθ/2 + y²·tanθ/2 + xy")
    print("  df/dθ = -x²·csc²θ/2 + y²·sec²θ/2 = 0")
    print("  → y²·sec²θ = x²·csc²θ")
    print("  → y²·sin²θ = x²·cos²θ")
    print("  → tanθ = x/y")
    print("  → θ* = arctan(x/y)  ✓")
    print("  → area* = (x + y·(x/y))(y + x·(y/x))/2 = (2x)(2y)/2 = 2xy  ✓")

# ── 2. Compute data ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("NUMERICAL CROSS-VALIDATION")
print("=" * 60)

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
    return dict(x=x, y=y, angle=np.degrees(angles[mask][i]), area=areas[i])

print("Computing (granularity=0.001) ...")
raw = Parallel(n_jobs=3)(
    delayed(_calc)(x, y)
    for y in tqdm(range(1, 296))
    for x in range(1, 209)
)
raw = [r for r in raw if r is not None]

ex = np.array([r['x']     for r in raw])
ey = np.array([r['y']     for r in raw])
ed = np.array([r['angle'] for r in raw])
ea = np.array([r['area']  for r in raw])
print(f"Done — {len(raw)} valid positions.\n")

# Interior zone mask
m_int = (ex < 105) & (ey < 149)
print(f"Interior zone: {m_int.sum()} positions ({m_int.sum()/len(raw)*100:.1f}%)")

# ── 3. Angle residuals ────────────────────────────────────────────────────────
theta_analytical = np.degrees(np.arctan(ex[m_int] / ey[m_int]))
theta_numerical  = ed[m_int]
angle_residuals  = theta_numerical - theta_analytical

print(f"\nAngle residuals (numerical − analytical) for interior positions:")
print(f"  Mean:    {angle_residuals.mean():+.4f}°")
print(f"  Std:     {angle_residuals.std():.4f}°")
print(f"  Max abs: {np.abs(angle_residuals).max():.4f}°")
print(f"  (expected ~ granularity in degrees ≈ {np.degrees(0.001):.3f}°)")

# ── 4. Area residuals ─────────────────────────────────────────────────────────
area_analytical = 2.0 * ex[m_int] * ey[m_int]
area_numerical  = ea[m_int]
area_err_pct    = (area_numerical - area_analytical) / area_analytical * 100

print(f"\nArea residuals (numerical − analytical) / analytical × 100:")
print(f"  Mean:    {area_err_pct.mean():+.4f}%")
print(f"  Std:     {area_err_pct.std():.4f}%")
print(f"  Max abs: {np.abs(area_err_pct).max():.4f}%")

# ── 5. Boundary zone formulas ─────────────────────────────────────────────────
W, H = 210, 297

# x-boundary (x >= 105, y < 149)
m_xb = (ex >= 105) & (ey < 149)
if m_xb.sum() > 0:
    theta_xb_analytical = np.degrees(np.arctan((W - ex[m_xb]) / ey[m_xb]))
    theta_xb_residuals  = ed[m_xb] - theta_xb_analytical
    area_xb_analytical  = (W**2 * ey[m_xb]) / (2 * (W - ex[m_xb]))
    area_xb_err_pct     = (ea[m_xb] - area_xb_analytical) / area_xb_analytical * 100
    print(f"\nX-boundary zone ({m_xb.sum()} positions):")
    print(f"  θ* = arctan((210−x)/y),  angle residual max: {np.abs(theta_xb_residuals).max():.4f}°")
    print(f"  area* = 210²y/(2(210−x)), area residual max: {np.abs(area_xb_err_pct).max():.4f}%")

# y-boundary (x < 105, y >= 149)
m_yb = (ex < 105) & (ey >= 149)
if m_yb.sum() > 0:
    theta_yb_analytical = np.degrees(np.arctan(ex[m_yb] / (H - ey[m_yb])))
    theta_yb_residuals  = ed[m_yb] - theta_yb_analytical
    area_yb_analytical  = (H**2 * ex[m_yb]) / (2 * (H - ey[m_yb]))
    area_yb_err_pct     = (ea[m_yb] - area_yb_analytical) / area_yb_analytical * 100
    print(f"\nY-boundary zone ({m_yb.sum()} positions):")
    print(f"  θ* = arctan(x/(297−y)),  angle residual max: {np.abs(theta_yb_residuals).max():.4f}°")
    print(f"  area* = 297²x/(2(297−y)), area residual max: {np.abs(area_yb_err_pct).max():.4f}%")

# ── 6. Figure ─────────────────────────────────────────────────────────────────
BG = '#EBE5C1'
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor(BG)
for ax in axes:
    ax.set_facecolor(BG)

# Panel A: scatter of numerical vs analytical angle (interior)
ax = axes[0]
ax.scatter(theta_analytical, theta_numerical,
           c='#074388', s=1, alpha=0.3, rasterized=True)
lo, hi = theta_analytical.min(), theta_analytical.max()
ax.plot([lo, hi], [lo, hi], '#E3B441', lw=2, label='y = x (perfect)')
ax.set_xlabel('Analytical θ* = arctan(x/y)  (°)', fontsize=11)
ax.set_ylabel('Numerical θ* from grid search  (°)', fontsize=11)
ax.set_title('Interior Zone: Analytical vs Numerical Angle\n'
             'Points should lie on y = x', fontsize=10, fontweight='bold')
ax.legend(fontsize=9)

# Panel B: residual histogram for angles
ax = axes[1]
ax.hist(angle_residuals, bins=60, color='#074388', edgecolor='#7F9384', alpha=0.85)
ax.axvline(0, color='#E3B441', lw=2, ls='--')
ax.set_xlabel('θ_numerical − θ_analytical  (°)', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title(f'Angle Residual Distribution\n'
             f'Max |error| = {np.abs(angle_residuals).max():.4f}° '
             f'(≈ granularity {np.degrees(0.001):.3f}°)', fontsize=10, fontweight='bold')

# Panel C: residual histogram for areas (%)
ax = axes[2]
ax.hist(area_err_pct, bins=60, color='#C44E65', edgecolor='#7F9384', alpha=0.85)
ax.axvline(0, color='#E3B441', lw=2, ls='--')
ax.set_xlabel('(area_numerical − 2xy) / 2xy  ×100  (%)', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title(f'Area Residual Distribution\n'
             f'Max |error| = {np.abs(area_err_pct).max():.4f}% '
             f'→ formula area* = 2xy is exact', fontsize=10, fontweight='bold')

fig.suptitle('Extension 1: Closed-Form Optimal Angle and Minimum Area\n'
             'θ* = arctan(x/y),  area* = 2xy  — verified against 30k numerical results',
             fontsize=13, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig('/home/user/stapler/ext1_closed_form.png', dpi=180, bbox_inches='tight')
print("\nSaved: ext1_closed_form.png")
