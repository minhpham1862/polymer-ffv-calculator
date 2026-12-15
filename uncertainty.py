"""Error propagation for FFV = 1 - 1.3 * rho * Vw / MW   (first-order, Gaussian).

Inputs that carry an uncertainty
  rho   density            sigma_rho  (your measurement; g/cm^3)
  x     copolymer fraction sigma_x    (composition; 0 if exactly known)
  Vw    van der Waals vol. sigma_Vw   (from the Wu group-volume sigmas, Table 3)
MW is treated as exact.  Overlap volumes (Table 4) carry no sigma in the paper,
so they add nothing.  The same group appearing in both units is the SAME
number, so its error is fully correlated and added before squaring.

  var(FFV) = (1.3*Vw/MW * s_rho)^2 + (1.3*rho/MW * s_Vw)^2 + (dFFV/dx * s_x)^2
"""
import math

from wu_groups import WU_GROUPS
from image_to_units import combine


def vw_sigma(units, fractions):
    """sigma of Vw from group-volume sigmas, fractions-weighted group counts."""
    counts = {}
    for u, f in zip(units, fractions):
        for g, n in u["groups"].items():
            counts[g] = counts.get(g, 0.0) + f * n
    return math.sqrt(sum((n * WU_GROUPS[g]["sigma"]) ** 2 for g, n in counts.items()))


def ffv_with_error(units, x, density, sigma_density=0.0, sigma_x=0.0):
    fr = [1.0] if len(units) == 1 else [x, 1 - x]
    c = combine(units, fr, density)
    vw, mw = c["vdw_volume"], c["molecular_weight"]
    s_vw = vw_sigma(units, fr)

    t_rho = 1.3 * vw / mw * sigma_density
    t_vw = 1.3 * density / mw * s_vw
    t_x = 0.0
    if sigma_x and len(units) == 2:
        h = 1e-4
        hi = combine(units, [x + h, 1 - x - h], density)["ffv"]
        lo = combine(units, [x - h, 1 - x + h], density)["ffv"]
        t_x = (hi - lo) / (2 * h) * sigma_x
    s_ffv = math.sqrt(t_rho ** 2 + t_vw ** 2 + t_x ** 2)
    return {**c, "sigma_Vw": s_vw, "sigma_FFV": s_ffv,
            "from_density": abs(t_rho), "from_Vw": t_vw, "from_x": abs(t_x)}
