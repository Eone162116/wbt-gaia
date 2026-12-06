"""v0.9.21 — find_links par sous-lots bornés : résultat identique (mêmes liens, même ordre) à l'algorithme de la v0.9.20,
quel que soit le budget. Lancer depuis la racine : python tests/test_find_links_budget.py"""
import os, sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from wbt_pipeline import find_links, ARCSEC_PER_RAD

def find_links_v0920(df, snr_main=40.0, plx_main=6.4, rmax_au=1e5, chunk=40000):
    """Copie conforme de wbt_pipeline.find_links au tag gel-interne-v0.9.20 (référence)."""
    xyz = df[["x", "y", "z"]].values
    tree = cKDTree(xyz)
    main = np.where((df.snr.values > snr_main) & (df.parallax.values > plx_main))[0]
    plx, eplx = df.parallax.values, df.parallax_error.values
    pmra, pmde = df.pmra.values, df.pmdec.values
    epa, epd = df.pmra_error.values, df.pmdec_error.values
    I, J = [], []
    for c0 in range(0, len(main), chunk):
        idx = main[c0:c0+chunk]
        theta = rmax_au / (1000.0 / plx[idx]) / ARCSEC_PER_RAD
        r = 2*np.sin(theta/2)
        lists = tree.query_ball_point(xyz[idx], r=r)
        n = np.fromiter((len(l) for l in lists), int, len(lists))
        ii = np.repeat(idx, n); jj = np.concatenate([np.asarray(l, int) for l in lists])
        keep = ii != jj
        ii, jj = ii[keep], jj[keep]
        dot = np.clip((xyz[ii]*xyz[jj]).sum(1), -1, 1)
        th_as = np.arccos(dot) * ARCSEC_PER_RAD
        s_au = th_as * 1000.0 / plx[ii]
        ok = s_au < rmax_au
        ok &= np.abs(plx[ii]-plx[jj]) < 3*np.hypot(eplx[ii], eplx[jj])
        dmu = np.hypot(pmra[ii]-pmra[jj], pmde[ii]-pmde[jj])
        sdmu = np.sqrt(epa[ii]**2+epa[jj]**2+epd[ii]**2+epd[jj]**2)
        ok &= dmu < 0.44*plx[ii]**1.5*np.maximum(th_as, 1e-3)**-0.5 + 2*sdmu
        I.append(ii[ok]); J.append(jj[ok])
    return np.concatenate(I), np.concatenate(J)

rng = np.random.default_rng(42); N = 20000
# ciel concentré (amas de champ dense) + binaires co-mouvantes + quelques sources à très grande parallaxe
ra = np.r_[rng.uniform(0, 360, N//2), rng.normal(266, 1.5, N//2)] % 360
dec = np.clip(np.r_[np.degrees(np.arcsin(rng.uniform(-1, 1, N//2))), rng.normal(-29, 1.5, N//2)], -89.9, 89.9)
plx = np.r_[rng.uniform(5, 40, N - 300), rng.uniform(100, 300, 300)]
df = pd.DataFrame(dict(ra=ra, dec=dec, parallax=plx, parallax_error=plx/rng.uniform(20, 200, N),
                       pmra=rng.normal(0, 30, N), pmdec=rng.normal(0, 30, N), pmra_error=0.05, pmdec_error=0.05))
k = rng.choice(N - 300, 1500, replace=False)       # compagnons co-mouvants proches
df.loc[k, ["pmra", "pmdec"]] = df.loc[(k + 1) % N, ["pmra", "pmdec"]].values + rng.normal(0, 0.1, (1500, 2))
df.loc[k, "parallax"] = df.loc[(k + 1) % N, "parallax"].values
df.loc[k, "ra"] = df.loc[(k + 1) % N, "ra"].values + rng.normal(0, 0.002, 1500); df.loc[k, "dec"] = df.loc[(k + 1) % N, "dec"].values
df["snr"] = df.parallax / df.parallax_error
r, d = np.radians(df.ra.values), np.radians(df.dec.values)
df["x"], df["y"], df["z"] = np.cos(d)*np.cos(r), np.cos(d)*np.sin(r), np.sin(d)

I0, J0 = find_links_v0920(df, chunk=7000)
assert len(I0) > 500, f"jeu de test trop pauvre ({len(I0)} liens)"
for budget in (10**12, 500_000, 20_000, 500, 1):   # du lot unique au sous-lot d'une seule principale
    I1, J1 = find_links(df, chunk=7000, budget=budget)
    assert np.array_equal(I0, I1) and np.array_equal(J0, J1), f"résultat différent avec budget={budget}"
print(f"test_find_links_budget : {len(I0)} liens identiques pour 5 budgets (1 à 1e12) — OK")
