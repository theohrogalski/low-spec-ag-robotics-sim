"""Crop (cultivar) presets: fruit size, mass, peduncle, detachment & bruising.

All values are *representative* figures compiled from the horticultural /
harvest-engineering literature (see docs/teams/world.md, "Sources"); they are
meant to give realistic magnitudes and spreads, not cultivar-exact data.

Units: metres, kilograms, newtons, N*m.

Fields
------
diam_mean, diam_sd   fruit equatorial diameter (m), normal
density              flesh bulk density (kg/m^3); mass = density * sphere volume
stem_mean, stem_sd   peduncle (stem) length (m), normal, clipped >= 3 mm
detach_mean, detach_cv
                     axial (tensile, along-stem) fruit-stem separation force (N)
                     at ripeness 0.5, lognormal with coefficient of variation cv
ripe_force_slope     F_detach = F_base * (1 + slope * (0.5 - ripeness)) :
                     riper fruit separates more easily (abscission layer forms)
bend_factor          F_bend / F_axial (force needed when pulling at 90 deg to
                     the stem, i.e. bending the abscission joint); < 1 means
                     bending/tilting detaches with less force (Li et al. 2016)
twist_arm            T_req = twist_arm * F_axial  (N*m) torque to twist off
ripeness_a, ripeness_b  Beta(a, b) ripeness distribution at harvest time
bruise_sens          multiplier on bruise volume per absorbed impact energy
grip_safe            grip force (N) below which finger pressure does not bruise
bruise_cm3_per_J     bruise volume per J absorbed impact energy above threshold
bruise_E0            impact energy threshold (J) below which no bruise
"""
from __future__ import annotations

CROPS: dict[str, dict] = {
    # Apple (e.g. 'Gala'/'Fuji'/'Honeycrisp'): 70-80 mm, ~180-220 g,
    # stem-fruit separation ~15-30 N axial (order of magnitude per Li et al. 2016 and
    # robotic-harvester field studies, e.g. Silwal et al. 2017),
    # bending/twisting needs markedly less. Bruise threshold drop ~ a few cm on
    # hard surfaces (Van Zeebroeck et al. 2007; Mohsenin 1986).
    "apple": dict(diam_mean=0.075, diam_sd=0.006, density=840.0,
                  stem_mean=0.022, stem_sd=0.006,
                  detach_mean=21.0, detach_cv=0.22, ripe_force_slope=0.5,
                  bend_factor=0.50, twist_arm=0.010,
                  ripeness_a=7.0, ripeness_b=2.5,
                  bruise_sens=1.0, grip_safe=25.0,
                  bruise_cm3_per_J=6.0, bruise_E0=0.02,
                  color=(0.75, 0.1, 0.1)),
    # Peach: 60-75 mm, ~150 g, ripe separation ~10-25 N, very bruise prone.
    "peach": dict(diam_mean=0.068, diam_sd=0.006, density=960.0,
                  stem_mean=0.006, stem_sd=0.002,
                  detach_mean=17.0, detach_cv=0.30, ripe_force_slope=0.8,
                  bend_factor=0.60, twist_arm=0.008,
                  ripeness_a=6.0, ripeness_b=2.5,
                  bruise_sens=1.6, grip_safe=15.0,
                  bruise_cm3_per_J=8.0, bruise_E0=0.01,
                  color=(0.95, 0.55, 0.25)),
    # Pear (e.g. 'Bartlett'): ~70 mm, ~200 g (modelled as sphere), long stem
    # (30-40 mm); 'lift and tilt' (bending) detaches easily.
    "pear": dict(diam_mean=0.070, diam_sd=0.006, density=1000.0,
                 stem_mean=0.033, stem_sd=0.007,
                 detach_mean=24.0, detach_cv=0.25, ripe_force_slope=0.5,
                 bend_factor=0.40, twist_arm=0.012,
                 ripeness_a=6.0, ripeness_b=3.0,
                 bruise_sens=1.2, grip_safe=22.0,
                 bruise_cm3_per_J=6.0, bruise_E0=0.02,
                 color=(0.6, 0.75, 0.2)),
    # Citrus (sweet orange, 'Valencia'): 70-80 mm, ~200 g, very short stem,
    # high separation force ~60-100 N without abscission agents
    # (Whitney et al.), firm rind => low bruise sensitivity; twist effective.
    "citrus": dict(diam_mean=0.075, diam_sd=0.007, density=870.0,
                   stem_mean=0.008, stem_sd=0.003,
                   detach_mean=75.0, detach_cv=0.25, ripe_force_slope=0.3,
                   bend_factor=0.55, twist_arm=0.006,
                   ripeness_a=8.0, ripeness_b=2.0,
                   bruise_sens=0.4, grip_safe=40.0,
                   bruise_cm3_per_J=3.0, bruise_E0=0.05,
                   color=(1.0, 0.55, 0.0)),
}


def crop_preset(name: str, overrides: dict | None = None) -> dict:
    if name not in CROPS:
        raise KeyError(f"unknown crop {name!r}; available {sorted(CROPS)}")
    p = dict(CROPS[name])
    if overrides:
        p.update(overrides)
    return p
