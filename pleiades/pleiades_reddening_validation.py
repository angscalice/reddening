# PLEIADES REDDENING VALIDATION PIPELINE
# Objectives: Test whether the first principal component (PC1) of the mean-centered PCA of the
#   Pleiades measured interstellar reddening or the stellar temperature sequence, and measure
#   the cluster's small star-to-star (differential) reddening once the temperature sequence
#   is removed. Attribute PC1 to temperature and dust with Shapley values (SHAP). Measure the
#   cluster's uniform reddening with an SVD of isochrone residuals and test how much shared dust
#   that SVD needs to recover the reddening direction. Compare an unsupervised (HDBSCAN) and a
#   supervised (random forest) membership model, each tuned, on one held-out test set.
# Data supplied by Brandner et al. (2023, VizieR J/A+A/677/A162), Gaia DR3 (with its 2MASS
#   and AllWISE cross-matches and GSP-Phot parameters), the Edenhofer et al. (2024) 3D dust
#   map and PARSEC isochrones.
# DATA MINING PROJECT
# Code by Angelina Scalice.

### IMPORTS
import getpass
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from statsmodels.nonparametric.smoothers_lowess import lowess

from sklearn.cluster import HDBSCAN
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, KFold, ParameterGrid, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import StandardScaler
import shap

import matplotlib
matplotlib.use("Agg")                   # save figures without opening windows
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import plotly.graph_objects as go

from astroquery.vizier import Vizier
from astroquery.gaia import Gaia

# NOTE: RUNNING THIS SCRIPT will create an output folder of CSV tables, figures and summary.txt.
#   View these for full data tables. The data folder must hold the two PARSEC isochrone files
#   and dust_map_values.csv (made by pleiades_dustmap_colab.ipynb). The first run needs a Gaia
#   archive login; later runs re-use the saved downloads in data/.
# Install once: pip install numpy pandas scipy statsmodels scikit-learn shap matplotlib plotly astropy astroquery


### SETTINGS
# Define folders:
root_dir = Path(__file__).resolve().parent
data_dir = root_dir / "data"
out_dir = root_dir / "output"
fig_dir = out_dir / "figures"

# Run control
run_validation = True
reuse_downloads = True          # re-use the VizieR / Gaia tables already saved in data/
gaia_poll_s = 20                #s , how often the Gaia job phase is checked
gaia_timeout_s = 7200           #s , give up on one Gaia job after this long (logged-in limit)

# Brandner et al. (2023) member table (input to the mean-centered PCA)
vizier_catalog = "J/A+A/677/A162"
expected_members = 910

# Gaia DR3 cone around the Pleiades (unlabelled pool for membership mining)
credentials_file = data_dir / "gaia_credentials.txt"
cone_centre_deg = (56.75, 24.12)        #deg , (RA, Dec)
cone_radius_deg = 5.0                   #deg
parallax_window_mas = (5.0, 10.0)       #mas , Pleiades ~7.3 mas
ruwe_max = 1.4                  # renormalised unit weight error limit
excess_nsigma = 3.0             # |C*| < N sigma_C* (Riello et al. 2021)
mag_err_floor = 0.02            #mag , replaces zero or missing magnitude errors

# Independent extinction: Edenhofer et al. (2024) map values from the Colab notebook
dust_file = data_dir / "dust_map_values.csv"
dust_column = "dust_edenhofer"  # or "dust_bayestar"

# Literature values for the Pleiades
literature = {
    "ebv": 0.04,                #mag , E(B-V), check source before reporting
    "rv": 3.1,
    "age_myr": 125.0,           #Myr , lithium-depletion age (Stauffer et al. 1998), check
    "pm_plx": (20.0, -45.5, 7.36),  #mas/yr, mas/yr, mas , (pmRA, pmDec, parallax), check
}
a0_lit = literature["rv"] * literature["ebv"]   #mag , uniform A0 (~0.12)

# PARSEC isochrones (A_V = 0, one age)
iso_gaia_file = data_dir / "parsec_gaiaedr3.dat"
iso_ir_file = data_dir / "parsec_2mass_wise.dat"
iso_max_label = 1               # keep PMS(0), MS(1)

# Membership mining
hdbscan_min_cluster = 50
hdbscan_min_samples = 10
membership_zoom_pct = 1.0       # % , figure zooms to the Brandner members' 1-99 percentile proper motions
membership_zoom_pad = 1.0       # padding on each side, as a fraction of that range

# Membership comparison: HDBSCAN (unsupervised) vs random forest (supervised), same inputs
member_features = ["pmra", "pmdec", "parallax"]
member_test_frac = 0.30         # held-out share of the pool (stratified), scored once at the end
hdbscan_grid = {"min_cluster_size": [25, 50, 100, 200], "min_samples": [5, 10, 20]}
member_rf_grid = {"n_estimators": [100, 300], "max_depth": [None, 10, 5], "min_samples_leaf": [1, 3, 10],
                  "class_weight": [None, "balanced"]}

# Differential reddening (sequence subtraction)
lowess_frac = 0.3               # fraction of stars in each LOWESS window
outlier_nsigma = 3.0

# SVD of isochrone residuals (uniform reddening)
svd_a0_tol = 0.001              #mag , convergence tolerance
svd_max_iter = 50
svd_clip_nsigma = 3.0           # outlier boundary for the cluster mean
fgk_mg_max = 6.0                #mag , FGK subset: M_G brighter than this (where PARSEC fits best)
svd_inject_a0 = [0.0, 0.2, 0.5, 1.0]    #mag , uniform A0 added to the real stars

# Tests
rng_seed = 305
n_permutations = 2000           # shuffled realisations for permutation p-values
n_null = 1000                   # dust-free synthetic clusters
n_pca_noise = 300               # noise-only realisations: reference for the differential PCA
spatial_k = 10                  # spatial coherence: neighbours averaged per star
spatial_k_scales = [5, 10, 20]  # ...and the scales reported
uniform_inject_a0 = 0.5         #mag , uniform dust added to show mean-centering removes it
inject_rms = [0.0, 0.01, 0.02, 0.05, 0.10]  #mag , injected differential-A0 rms levels
n_inject = 10                   # realisations per injected level
inject_field_k = 20             # neighbours used to smooth the injected dust field
n_permutations_inject = 500     # shuffles per injection realisation (kept small for speed)
n_bootstrap = 1000

# Shapley analysis (SHAP)
shap_n_trees = 300              # random-forest size (default, before tuning)
pc1_rf_grid = {"n_estimators": [100, 300], "max_depth": [None, 10, 5], "min_samples_leaf": [1, 3, 10]}
shap_min_r2 = 0.10              # below this cross-validated R^2 a model has no skill: SHAP not interpreted
cv_folds = 5


### CONSTANTS
# Bands (blue to red) and adjacent-band colours
BANDS = ["BP", "G", "RP", "J", "H", "Ks", "W1", "W2"]
BAND_LABELS = {"BP": "BP", "G": "G", "RP": "RP", "J": "J", "H": "H",
               "Ks": "Ks", "W1": "W1", "W2": "W2"}

# Mean-centered PCA colour basis and theory vector (constant coefficients, as originally used;
# BP-G = 1.083 - 0.789 = 0.294)
PCA_COLOURS = [("BP", "RP"), ("BP", "G"), ("G", "RP")]
PCA_THEORY = np.array([0.449, 0.294, 0.155])

# Gaia EDR3 extinction law (Fitzpatrick 2019 curve, main-sequence fit, X = (BP-RP)0).
# Source: ESA Gaia, "Gaia EDR3 extinction law", file Fitz19_EDR3_MainSequence.csv
#   https://www.cosmos.esa.int/web/gaia/edr3-extinction-law
# k = a1 + a2 X + a3 X^2 + a4 X^3 + a5 A0 + a6 A0^2 + a7 A0^3 + a8 A0 X + a9 A0 X^2 + a10 X A0^2
EDR3_LAW_BPRP = {
    "G": [0.995969721536602, -0.159726460302015, 0.0122380738156057, 0.00090726555099859,
          -0.0377160263914123, 0.00151347495244888, -2.52364537395142e-05,
          0.0114522658102451, -0.000936914989014318, -0.000260296774134201],
    "BP": [1.15363197483424, -0.0814012991657388, -0.036013023976704, 0.0192143585568966,
           -0.022397548243016, 0.000840562680547171, -1.31018008013549e-05,
           0.00660124080271006, -0.000882247501989453, -0.000111215755291684],
    "RP": [0.66320787941067, -0.0179847164933981, 0.000493769449961458, -0.00267994405695751,
           -0.00651422146709376, 3.30179903473159e-05, 1.57894227641527e-06,
           -7.9800898337247e-05, 0.000255679812110045, 1.10476584967393e-05],
}
LAW_X_RANGE = (-0.06, 2.5)        #mag , validity of the law in (BP-RP)0 (redder stars are clipped)
LAW_A0_RANGE = (0.01, 20.0)       #mag , validity of the law in A0

# Infrared extinction, A_lambda/A_V from Wang & Chen (2019, ApJ 877, 116, Table 3)
WANG_CHEN_2019 = {"J": 0.243, "H": 0.131, "Ks": 0.078, "W1": 0.039, "W2": 0.026}   # check Table 3

# VizieR column -> name used here
BRANDNER_COLUMNS = {
    "GaiaDR3": "source_id", "RA_ICRS": "ra", "DE_ICRS": "dec", "dpgeo": "dist_brandner",
    "Gmag": "G", "e_Gmag": "e_G", "BPmag": "BP", "e_BPmag": "e_BP", "RPmag": "RP", "e_RPmag": "e_RP",
}

# Gaia archive queries: the main cone (gaia_source + GSP-Phot + distances); the 2MASS and AllWISE
# matches run as separate queries so no single job is too slow
CONE_WHERE = """
WHERE 1 = CONTAINS(POINT('ICRS', g.ra, g.dec), CIRCLE('ICRS', {ra:.4f}, {dec:.4f}, {r:.4f}))
  AND g.parallax BETWEEN {pmin} AND {pmax}"""
GAIA_QUERIES = {
    "main": """
SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.pmra, g.pmdec, g.ruwe,
       g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag,
       g.phot_bp_rp_excess_factor, g.non_single_star,
       ap.teff_gspphot, ap.azero_gspphot, d.r_med_geo
FROM gaiadr3.gaia_source AS g
LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON ap.source_id = g.source_id
LEFT OUTER JOIN external.gaiaedr3_distance AS d ON d.source_id = g.source_id""",
    "2mass": """
SELECT g.source_id, tm.j_m, tm.j_msigcom, tm.h_m, tm.h_msigcom, tm.ks_m, tm.ks_msigcom, tm.ph_qual
FROM gaiadr3.gaia_source AS g
JOIN gaiadr3.tmass_psc_xsc_best_neighbour AS tx ON tx.source_id = g.source_id
JOIN gaiadr3.tmass_psc_xsc_join AS tj ON tj.clean_tmass_psc_xsc_oid = tx.clean_tmass_psc_xsc_oid
JOIN gaiadr1.tmass_original_valid AS tm ON tm.designation = tj.original_psc_source_id""",
    "allwise": """
SELECT g.source_id, aw.w1mpro, aw.w1mpro_error, aw.w2mpro, aw.w2mpro_error, aw.cc_flags
FROM gaiadr3.gaia_source AS g
JOIN gaiadr3.allwise_best_neighbour AS ax ON ax.source_id = g.source_id
JOIN gaiadr1.allwise_original_valid AS aw ON aw.allwise_oid = ax.allwise_oid""",
}
GAIA_FINAL_PHASES = ("COMPLETED", "ERROR", "ABORTED")
GAIA_COLUMNS = {
    "phot_g_mean_mag": "G", "phot_bp_mean_mag": "BP", "phot_rp_mean_mag": "RP",
    "phot_bp_rp_excess_factor": "bp_rp_excess", "teff_gspphot": "teff", "azero_gspphot": "a0_gspphot",
    "j_m": "J", "j_msigcom": "e_J", "h_m": "H", "h_msigcom": "e_H", "ks_m": "Ks", "ks_msigcom": "e_Ks",
    "w1mpro": "W1", "w1mpro_error": "e_W1", "w2mpro": "W2", "w2mpro_error": "e_W2",
    "r_med_geo": "dist_bj",
}

# Gaia photometry constants
GAIA_ZP_ERR = {"G": 0.0027553202, "BP": 0.0027901700, "RP": 0.0037793818}  #mag , Riello+2021
# Riello et al. (2021) corrected BP/RP flux excess C* = C - f(BP-RP) and its scatter
EXCESS_BLUE = (1.154360, 0.033772, 0.032277)                 # BP-RP < 0.5
EXCESS_MID = (1.162004, 0.011464, 0.049255, -0.005879)       # 0.5 <= BP-RP < 4
EXCESS_RED = (1.057572, 0.140537)                            # BP-RP >= 4
EXCESS_SIGMA = (0.0059898, 8.817481e-12, 7.618399)           # a + b G^c

# Statistics and numerics
MAD_TO_SIGMA = 1.4826
SLOPE_STEP_MAG = 0.02            #mag , step for the sequence slope dx0/dM_G
PCA_ALIGN_MAX_DEG = 20.0         #deg , residual PC1 counts as the dust direction only within this angle
SPATIAL_WINSOR_NSIGMA = 3.0      # cap differential A0 at this many robust sigma
DETECT_P = 0.01                  # injection counts as detected when the spatial p-value is below this
SVD_ANGLE_TOL_DEG = 5.0          #deg , SVD direction counts as recovered within this angle of the law

# Figure colours
COLOURS = {
    "temperature": "#2166ac",
    "dust": "#b2182b",
    "shap_temperature": "#4292c6",
    "shap_dust": "#ef3b2c",
    "all": "#01857a",
    "fgk": "#d7301f",
    "law": "0.3",
    "arrow": "tab:green",
    "recovery": "#01857a",
    "mined": "#9ecae1",
    "brandner": "#08519c",
    "data": "0.15",
    "reference": "0.55",
    "outlier": "#d7301f",
    "observed": "#c2185b",
    "hdbscan": "#08519c",
    "forest": "#e08214",
}

# PARSEC (CMD) column patterns
ISO_BAND_PATTERNS = {
    "G": [r"^gmag$"],
    "BP": [r"^gbpmag$", r"^bpmag$", r"^gbpftmag$"],
    "RP": [r"^grpmag$", r"^rpmag$"],
    "J": [r"^jmag$"],
    "H": [r"^hmag$"],
    "Ks": [r"^ksmag$", r"^kmag$"],
    "W1": [r"^w1mag$", r"^w1$"],
    "W2": [r"^w2mag$", r"^w2$"],
}

# Create the output folders
for folder in (data_dir, out_dir, fig_dir):
    folder.mkdir(parents=True, exist_ok=True)

print('Pleiades reddening validation pipeline')


### BANDS, COLOURS AND EXTINCTION LAW
# Helper functions, used by every test below

def colour_names(bands):
    return [f"{BAND_LABELS[a]}-{BAND_LABELS[b]}" for a, b in zip(bands[:-1], bands[1:])]


def difference_matrix(nb):
    # D (nb-1 x nb) so that colours = D @ mags for adjacent-band colours
    D = np.zeros((nb - 1, nb))
    for j in range(nb - 1):
        D[j, j], D[j, j + 1] = 1.0, -1.0
    return D


def colour_matrix(mags):
    # (n, nb) magnitudes to (n, nb-1) adjacent colours
    m = np.asarray(mags, float)
    return m[:, :-1] - m[:, 1:]


def pca_colour_matrix(df):
    # Mean-centered PCA basis: (BP-RP, BP-G, G-RP); rank 2 because BP-RP = (BP-G) + (G-RP)
    return np.column_stack([df[a].to_numpy(float) - df[b].to_numpy(float) for a, b in PCA_COLOURS])


def gaia_k(band, a0, bprp0):
    # k_band = A_band / A0 from the Gaia EDR3 law (inputs clipped to the valid range)
    a = EDR3_LAW_BPRP[band]
    X = np.clip(np.asarray(bprp0, float), *LAW_X_RANGE)
    A = np.clip(np.asarray(a0, float), *LAW_A0_RANGE)
    return (a[0] + a[1] * X + a[2] * X ** 2 + a[3] * X ** 3
            + a[4] * A + a[5] * A ** 2 + a[6] * A ** 3
            + a[7] * A * X + a[8] * A * X ** 2 + a[9] * X * A ** 2)


def band_k(a0, bprp0, bands):
    # (n, nb) array of A_band / A0 for every star (law evaluated at each star's (BP-RP)0)
    x = np.atleast_1d(np.asarray(bprp0, float))
    a = np.broadcast_to(np.asarray(a0, float), x.shape)
    out = np.empty((x.size, len(bands)))
    for j, b in enumerate(bands):
        out[:, j] = gaia_k(b, a, x) if b in EDR3_LAW_BPRP else WANG_CHEN_2019[b]
    return out


def theory_vectors(a0, bprp0, bands):
    # e_i: colour excess per unit A0 for each star, (n, nb-1)
    k = band_k(a0, bprp0, bands)
    return k[:, :-1] - k[:, 1:]


def unit(v):
    w = np.asarray(v, float)
    return w / np.linalg.norm(w)


def angle_deg(a, b):
    c = float(np.clip(unit(a) @ unit(b), -1, 1))
    return float(np.degrees(np.arccos(c)))


def compare_vectors(empirical, theory):
    # Cosine, angle, L2 / Linf distance and per-component % difference between two
    # directions (both normalised first)
    a, b = unit(empirical), unit(theory)
    cos = float(np.clip(a @ b, -1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = 100.0 * (a - b) / np.abs(b)
    return {"cosine": cos, "angle_deg": float(np.degrees(np.arccos(cos))),
            "L2": float(np.linalg.norm(a - b)), "Linf": float(np.max(np.abs(a - b))),
            "pct_diff": pct}


def robust_z(x):
    # (x - median) / (1.4826 MAD)
    med = np.nanmedian(x)
    mad = MAD_TO_SIGMA * np.nanmedian(np.abs(x - med))
    return (x - med) / mad if mad > 0 else np.zeros_like(x)


def dist_modulus(d_pc):
    return 5.0 * np.log10(d_pc) - 5.0


def finite_rows(*arrays):
    # True where every array is finite
    m = np.ones(len(arrays[0]), bool)
    for a in arrays:
        m &= np.isfinite(np.asarray(a, float))
    return m


### DATA PREPARATION
# Load the Brandner et al. (2023) member table from VizieR (or saved copy): the mean-centered PCA's input.
# Load the Gaia DR3 cone around the Pleiades (or saved copy) with GSP-Phot parameters,
#   Bailer-Jones distances and the 2MASS and AllWISE cross-matches.
# Attach the independent dust-map extinction (Edenhofer et al. 2024).
# Remove stars with poor astrometry (RUWE), bad BP/RP photometry (flux excess) or poor infrared
#   photometry; floor zero or missing magnitude errors.

def gaia_login():
    # Log in to the Gaia archive: environment variables, credentials file, or prompt
    user = os.environ.get("GAIA_USER")
    pw = os.environ.get("GAIA_PASSWORD")
    if not (user and pw) and credentials_file.exists():
        lines = [l.strip() for l in credentials_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(lines) >= 2:
            user, pw = lines[0], lines[1]
            print('    credentials read from %s' % credentials_file.name)
    if not (user and pw):
        print('    no credentials found (looked for environment variables and %s)' % credentials_file)
        print('Gaia archive login')
        user = input('  Gaia username: ').strip()
        pw = getpass.getpass('  Gaia password: ')
    Gaia.login(user=user, password=pw)
    print('    logged in to the Gaia archive as %s' % user)


def run_gaia_job(query, label):
    # Submit one query as a background job and log each phase change until it ends
    t0 = time.time()
    job = Gaia.launch_job_async(query, background=True, verbose=False)
    jobid = getattr(job, "jobid", "?")
    last_phase = None
    print("    %s: job %s submitted (also listed under 'Jobs' on the Gaia archive website)" % (label, jobid))
    while True:
        try:
            phase = str(job.get_phase(update=True)).upper()
        except Exception as exc:              # keep polling through a network blip
            phase = f"UNKNOWN ({exc.__class__.__name__})"
        if phase != last_phase:
            print('    %s: job phase %s (%.0f s)' % (label, phase, time.time() - t0))
            last_phase = phase
        if phase in GAIA_FINAL_PHASES:
            break
        if time.time() - t0 > gaia_timeout_s:
            raise TimeoutError(f"{label}: Gaia job {jobid} still {phase} after {gaia_timeout_s} s")
        time.sleep(gaia_poll_s)
    if phase != "COMPLETED":
        raise RuntimeError(f"{label}: Gaia job {jobid} ended in phase {phase}")
    out = job.get_results().to_pandas()
    out.columns = [c.lower() for c in out.columns]
    print('    %s: %d rows in %.0f s' % (label, len(out), time.time() - t0))
    return out


def corrected_excess(C, bp_rp, G):
    # Riello et al. (2021) corrected flux excess C* and its 1-sigma scatter
    x = np.asarray(bp_rp, float)
    b, m, r = EXCESS_BLUE, EXCESS_MID, EXCESS_RED
    a, bb, c = EXCESS_SIGMA
    f = np.where(x < 0.5, b[0] + b[1] * x + b[2] * x ** 2,
                 np.where(x < 4.0, m[0] + m[1] * x + m[2] * x ** 2 + m[3] * x ** 3,
                          r[0] + r[1] * x))
    sig = a + bb * np.asarray(G, float) ** c
    return np.asarray(C, float) - f, sig


print('\nData Preparation:')

# Brandner member table (VizieR, or the saved copy)
raw_csv = data_dir / "brandner_raw.csv"
if reuse_downloads and raw_csv.exists():
    print('Members: re-using %s (set reuse_downloads = False to re-query)' % raw_csv.name)
    raw = pd.read_csv(raw_csv)
else:
    print('Members: querying VizieR %s (row_limit = -1)' % vizier_catalog)
    tables = Vizier(columns=["**"], row_limit=-1).get_catalogs(vizier_catalog)
    if len(tables) == 0:
        raise RuntimeError(f"VizieR returned no tables for {vizier_catalog}")
    best = next((t for t in tables if len(t) == expected_members), None)
    raw = (best if best is not None else max(tables, key=len)).to_pandas()
    raw.to_csv(raw_csv, index=False)
    print('    saved raw table unchanged as %s' % raw_csv.name)
missing = [c for c in BRANDNER_COLUMNS if c not in raw.columns]
if missing:
    raise KeyError(f"Brandner columns not found: {missing}. Available: {list(raw.columns)}")
brandner = raw.rename(columns=BRANDNER_COLUMNS)[list(BRANDNER_COLUMNS.values())].copy()
brandner["source_id"] = brandner["source_id"].astype("int64")
for b in ("G", "BP", "RP"):                       # add the Gaia zero-point error in quadrature
    brandner[f"e_{b}"] = np.sqrt(brandner[f"e_{b}"].fillna(0.0) ** 2 + GAIA_ZP_ERR[b] ** 2)
if len(brandner) != expected_members:
    print('WARNING: expected %d members, got %d' % (expected_members, len(brandner)))
else:
    print('Members: confirmed %d rows' % len(brandner))

# Gaia DR3 cone (or the saved copy; parts are saved as they finish)
cone_csv = data_dir / "gaia_cone_raw.csv"
if reuse_downloads and cone_csv.exists():
    print('Gaia cone: re-using %s' % cone_csv.name)
    cone_raw = pd.read_csv(cone_csv, dtype={"ph_qual": str, "cc_flags": str})
else:
    where = CONE_WHERE.format(ra=cone_centre_deg[0], dec=cone_centre_deg[1], r=cone_radius_deg,
                              pmin=parallax_window_mas[0], pmax=parallax_window_mas[1])
    print('Gaia cone: radius %.1f deg, parallax %.1f-%.1f mas, in %d queries'
          % (cone_radius_deg, *parallax_window_mas, len(GAIA_QUERIES)))
    parts = {}
    logged_in = False
    try:
        for name, q in GAIA_QUERIES.items():
            part_csv = data_dir / f"gaia_{name}.csv"
            if reuse_downloads and part_csv.exists():
                parts[name] = pd.read_csv(part_csv, dtype={"ph_qual": str, "cc_flags": str})
                print('    %s: re-using %s' % (name, part_csv.name))
                continue
            if not logged_in:
                gaia_login()
                logged_in = True
            parts[name] = run_gaia_job(q.strip() + where, name)
            parts[name].to_csv(part_csv, index=False)
    finally:
        if logged_in:
            try:
                Gaia.logout()
            except Exception:
                pass
    cone_raw = parts["main"]
    for name in ("2mass", "allwise"):
        cone_raw = cone_raw.merge(parts[name].drop_duplicates("source_id"), on="source_id", how="left")
    cone_raw.to_csv(cone_csv, index=False)
    print('    saved %s (%d sources)' % (cone_csv.name, len(cone_raw)))
cone = cone_raw.rename(columns=GAIA_COLUMNS)
cone["source_id"] = cone["source_id"].astype("int64")
cone["in_brandner"] = cone["source_id"].isin(set(brandner["source_id"]))
print('    %d sources; %d of %d Brandner members inside the cone'
      % (len(cone), cone["in_brandner"].sum(), len(brandner)))

# Independent extinction from the dust map
if not dust_file.exists():
    raise FileNotFoundError(f"{dust_file} not found. Run pleiades_dustmap_colab.ipynb on "
                            f"{cone_csv.name} and put its output in {data_dir}.")
dust_tbl = pd.read_csv(dust_file)[["source_id", dust_column]].rename(columns={dust_column: "dust"})
cone = cone.merge(dust_tbl.drop_duplicates("source_id"), on="source_id", how="left")
print('Dust map: %s values for %d of %d sources' % (dust_column, cone["dust"].notna().sum(), len(cone)))

# Members take Brandner's distances (as in the original analysis) and Gaia magnitude errors
cone = cone.merge(brandner[["source_id", "dist_brandner", "e_G", "e_BP", "e_RP"]], on="source_id", how="left")
cone["dist_pc"] = cone["dist_brandner"].fillna(cone["dist_bj"])
cone["Cstar"], cone["sig_Cstar"] = corrected_excess(cone["bp_rp_excess"], cone["BP"] - cone["RP"], cone["G"])
cc = cone["cc_flags"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(4)

# Quality cuts, logged one by one
cut_rows = []
keep = pd.Series(True, index=cone.index)
cuts = [("astrometry", "finite proper motion, parallax and G/BP/RP",
         cone[["pmra", "pmdec", "parallax", "G", "BP", "RP"]].notna().all(axis=1)),
        ("ruwe", f"RUWE < {ruwe_max}", cone["ruwe"] < ruwe_max),
        ("flux_excess", f"|C*| < {excess_nsigma:g} sigma (normal BP/RP flux excess)",
         np.abs(cone["Cstar"]) < excess_nsigma * cone["sig_Cstar"]),
        ("tmass", "2MASS ph_qual = AAA", cone["ph_qual"].astype(str).str.strip() == "AAA"),
        ("wise_present", "AllWISE W1 and W2 present", cone[["W1", "W2"]].notna().all(axis=1)),
        ("wise_clean", "AllWISE cc_flags clean in W1, W2", cc.str[:2] == "00")]
for name, desc, passed in cuts:
    new = keep & passed
    cut_rows.append({"name": name, "cut": desc, "n_before": int(keep.sum()),
                     "n_removed": int(keep.sum() - new.sum()), "n_after": int(new.sum())})
    keep = new
    if name == "astrometry":
        cone["in_astrometry"] = keep
    if name == "flux_excess":
        cone["in_clean"] = keep
cone["in_ir"] = keep

# Replace zero or missing magnitude errors with the error floor (members only: the field stars'
# errors are never used)
n_replaced = 0
for b in BANDS:
    bad = cone["in_brandner"] & cone["in_clean"] & cone[b].notna() & (cone[f"e_{b}"].isna() | (cone[f"e_{b}"] <= 0))
    n_replaced += int(bad.sum())
    cone.loc[bad, f"e_{b}"] = mag_err_floor

# Analysis samples
cone["in_S"] = cone["in_brandner"] & cone["in_clean"]
cone["in_S_ir"] = cone["in_S"] & cone["in_ir"] & cone["dust"].notna() & cone["dist_pc"].notna()
for name, desc, col in [("sample_S", "Brandner members passing the Gaia cuts", "in_S"),
                        ("sample_S_ir", "...and the infrared cuts, with a dust-map value", "in_S_ir")]:
    cut_rows.append({"name": name, "cut": desc, "n_before": np.nan, "n_removed": np.nan,
                     "n_after": int(cone[col].sum())})
cut_log = pd.DataFrame(cut_rows)
cut_log.to_csv(out_dir / "data_validation_cuts.csv", index=False)
for r in cut_rows:
    print('    %-55s %s -> %4d' % (r["cut"], "    " if pd.isna(r["n_before"]) else "%4d" % r["n_before"], r["n_after"]))
print('    %d zero/missing band-errors set to %.2f mag' % (n_replaced, mag_err_floor))
cone["MG"] = cone["G"] - dist_modulus(cone["dist_pc"])
S = cone[cone["in_S"]].reset_index(drop=True)
S_ir = cone[cone["in_S_ir"]].reset_index(drop=True)


### MEMBERSHIP MINING
# Recover the cluster from astrometry alone with HDBSCAN on standardised (pmRA, pmDec, parallax)
#   before the RUWE and photometry cuts (so binaries can be found).
# The cluster is the HDBSCAN group whose mean astrometry is closest to the literature values.
# Score against Brandner: Brandner removed binaries, so mined members Brandner lacks are
#   checked against binary indicators (RUWE, non_single_star) rather than counted as errors.
# Output: set M (mined members), used to check that the results hold beyond Brandner's list.
# Comparison: HDBSCAN vs a random-forest classifier on the same task (member or field) and inputs,
#   scored once on a held-out, stratified test set. HDBSCAN is unsupervised: it is fitted to the
#   whole pool without labels, and the training labels only choose its parameters (F1). The random
#   forest is supervised: it learns from the training labels, tuned by cross-validated F1 (GridSearchCV).
#   Members are ~15% of the pool, so precision, recall, F1, Kappa and AUC are reported, not accuracy alone.
# M keeps the default HDBSCAN parameters: its job is to include the binaries Brandner removed (high
#   recall). F (forest members, out-of-fold predictions) is the high-precision set for the same check.

def hdbscan_members(df, min_cluster_size=None, min_samples=None):
    # Cluster mask, membership score (HDBSCAN probability inside the cluster, 0 outside), number of groups
    X = StandardScaler().fit_transform(df[member_features].to_numpy(float))
    hdb = HDBSCAN(min_cluster_size=min_cluster_size or hdbscan_min_cluster,
                  min_samples=min_samples or hdbscan_min_samples, copy=True).fit(X)
    labels = hdb.labels_
    ids = np.unique(labels[labels >= 0])
    if ids.size == 0:
        raise RuntimeError("HDBSCAN found no cluster; lower hdbscan_min_cluster.")
    astro = df[member_features].to_numpy(float)
    gap = [np.linalg.norm(astro[labels == i].mean(axis=0) - np.array(literature["pm_plx"])) for i in ids]
    inside = labels == ids[int(np.argmin(gap))]
    return inside, np.where(inside, hdb.probabilities_, 0.0), ids.size


def classification_metrics(y, pred, score):
    # Test-set metrics for one membership model (member = positive class)
    tn, fp_, fn_, tp_ = confusion_matrix(y, pred, labels=[False, True]).ravel()
    return {"tn": int(tn), "fp": int(fp_), "fn": int(fn_), "tp": int(tp_),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "kappa": float(cohen_kappa_score(y, pred)), "auc": float(roc_auc_score(y, score)),
            "accuracy": float(np.mean(y == pred))}


print('\nMembership Mining:')
pool = cone[cone["in_astrometry"]].reset_index(drop=True)
mined, _, n_groups = hdbscan_members(pool)
truth = pool["in_brandner"].to_numpy()
pool["binary_flag"] = (pool["ruwe"] > ruwe_max) | (pool["non_single_star"].fillna(0) > 0)
tp, fp, fn = int(np.sum(mined & truth)), int(np.sum(mined & ~truth)), int(np.sum(~mined & truth))
extra = mined & ~truth
memb = {"n_pool": len(pool), "n_groups": int(n_groups), "n_mined": int(mined.sum()),
        "tp": tp, "fp": fp, "fn": fn, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "extra_binary_flag": int(np.sum(extra & pool["binary_flag"]))}
memb["f1"] = 2 * memb["precision"] * memb["recall"] / max(memb["precision"] + memb["recall"], 1e-12)
pool["mined"] = mined
M = pool[mined].reset_index(drop=True)
print('HDBSCAN: %d groups in %d sources; cluster has %d members' % (n_groups, len(pool), mined.sum()))
print('    vs Brandner: precision %.3f, recall %.3f, F1 %.3f; %d of %d extra members carry a binary flag'
      % (memb["precision"], memb["recall"], memb["f1"], memb["extra_binary_flag"], int(extra.sum())))

# Held-out test set (stratified: same member share in both parts)
Xm = pool[member_features].to_numpy(float)
idx_train, idx_test = train_test_split(np.arange(len(pool)), test_size=member_test_frac, stratify=truth,
                                       random_state=rng_seed)
y_train, y_test = truth[idx_train], truth[idx_test]
cv_strat = StratifiedKFold(cv_folds, shuffle=True, random_state=rng_seed)
print('Comparison: %d training / %d test sources (%.1f%% members)' % (len(idx_train), len(idx_test), 100 * truth.mean()))

# Tuning rounds. HDBSCAN: every grid point, scored by F1 on the training labels.
# Random forest: round 0 is the default forest, then GridSearchCV (cross-validated F1 on the training set).
tune_rows = []
for params in ParameterGrid(hdbscan_grid):
    inside, _, _ = hdbscan_members(pool, params["min_cluster_size"], params["min_samples"])
    tune_rows.append({"model": "HDBSCAN", "params": params, "train_f1": float(f1_score(y_train, inside[idx_train])),
                      "default": params == {"min_cluster_size": hdbscan_min_cluster, "min_samples": hdbscan_min_samples}})
hdb_rows = [r for r in tune_rows if r["model"] == "HDBSCAN"]
hdb_best = max(hdb_rows, key=lambda r: r["train_f1"])["params"]
rf_default = RandomForestClassifier(n_estimators=shap_n_trees, random_state=rng_seed, n_jobs=-1)
tune_rows.append({"model": "Random forest", "params": {"n_estimators": shap_n_trees}, "default": True,
                  "train_f1": float(cross_val_score(rf_default, Xm[idx_train], y_train, cv=cv_strat, scoring="f1").mean())})
rf_search = GridSearchCV(RandomForestClassifier(random_state=rng_seed, n_jobs=1), member_rf_grid, scoring="f1",
                         cv=cv_strat, n_jobs=-1).fit(Xm[idx_train], y_train)
for params, score in zip(rf_search.cv_results_["params"], rf_search.cv_results_["mean_test_score"]):
    tune_rows.append({"model": "Random forest", "params": params, "train_f1": float(score), "default": False})
rf_member = rf_search.best_estimator_
member_tuning = pd.DataFrame(tune_rows)
member_tuning.to_csv(out_dir / "membership_tuning.csv", index=False)
for model, best in (("HDBSCAN", hdb_best), ("Random forest", rf_search.best_params_)):
    rows = member_tuning[member_tuning["model"] == model]
    print('    %-13s default F1 %.3f -> tuned F1 %.3f over %d settings; best %s'
          % (model, rows.loc[rows["default"], "train_f1"].iloc[0], rows["train_f1"].max(), len(rows), best))

# Test-set scores (scored once, after tuning)
hdb_mask, hdb_score, _ = hdbscan_members(pool, hdb_best["min_cluster_size"], hdb_best["min_samples"])
rf_prob = rf_member.predict_proba(Xm[idx_test])[:, 1]
member_scores = {"HDBSCAN": (hdb_mask[idx_test], hdb_score[idx_test]),
                 "Random forest": (rf_prob >= 0.5, rf_prob)}
member_cmp = {}
for model, (pred, score) in member_scores.items():
    member_cmp[model] = classification_metrics(y_test, pred, score)
    member_cmp[model]["fp_binary_flag"] = int(np.sum(pred & ~y_test & pool["binary_flag"].to_numpy()[idx_test]))
    member_cmp[model]["roc"] = roc_curve(y_test, score)
    m = member_cmp[model]
    print('    %-13s test: precision %.3f, recall %.3f, F1 %.3f, Kappa %.3f, AUC %.3f (TP %d, FP %d, FN %d; '
          '%d FP carry a binary flag)' % (model, m["precision"], m["recall"], m["f1"], m["kappa"], m["auc"],
                                          m["tp"], m["fp"], m["fn"], m["fp_binary_flag"]))
pd.DataFrame({k: {c: v for c, v in d.items() if c != "roc"} for k, d in member_cmp.items()}).T.to_csv(
    out_dir / "membership_comparison.csv")

# Forest members for every source from out-of-fold predictions (each star predicted by a forest that
# did not train on it): the high-precision member set F
rf_oof = RandomForestClassifier(**rf_search.best_params_, random_state=rng_seed, n_jobs=-1)
pool["rf_member"] = cross_val_predict(rf_oof, Xm, truth, cv=cv_strat)
F = pool[pool["rf_member"]].reset_index(drop=True)


### PARSEC ISOCHRONE
# Read the two CMD tables (Gaia EDR3; 2MASS + Spitzer + WISE), both made at A_V = 0.
# Merge them row by row on (age, initial mass) and keep the grid age nearest the literature age.
# An isochrone is a dict: "mags" (n_pts, 8) absolute magnitudes in BANDS order (sorted by mass),
#   "label" (PARSEC evolutionary label), "logage" and "mh" ([M/H]).

def norm_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_col(df, patterns):
    normed = {norm_name(c): c for c in df.columns}
    for p in patterns:
        for n, c in normed.items():
            if re.search(p, n):
                return c
    return None


def read_cmd_file(path):
    # Read a CMD (PARSEC) isochrone table into a DataFrame using its header line
    p = Path(path)
    header = None
    if not p.exists():
        raise FileNotFoundError(f"Isochrone file not found: {p}\nDownload it from the CMD web form.")
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("#"):
                toks = s.lstrip("#").split()
                normed = [norm_name(t) for t in toks]
                if "mini" in normed and any("logage" in t for t in normed):
                    header = toks
            elif s:
                break
    if header is None:
        raise ValueError(f"Could not find the column header line in {p}. "
                         "Is this a CMD isochrone table ('isochrone tables' output)?")
    df = pd.read_csv(p, sep=r"\s+", comment="#", header=None, names=header,
                     engine="python", on_bad_lines="skip")
    return df.apply(pd.to_numeric, errors="coerce").dropna(how="all")


def iso_band(iso, b):
    return iso["mags"][:, BANDS.index(b)]


def interpolate_at_MG(iso, MG, bprp_guess, branch_dcolour=0.05):
    # Intrinsic magnitudes at each star's absolute G. Where several branches overlap
    # (pre-main sequence vs main sequence) the candidate closest to the star in (BP-RP)0 is
    # chosen. Returns mags (n, 8) [NaN outside the isochrone] and the number of branches.
    mags = iso["mags"]
    mg = np.atleast_1d(np.asarray(MG, float))
    guess = np.atleast_1d(np.asarray(bprp_guess, float))
    g = iso_band(iso, "G")
    lo, hi = g[:-1], g[1:]
    ok_seg = np.isfinite(lo) & np.isfinite(hi) & (lo != hi)
    iBP, iRP = BANDS.index("BP"), BANDS.index("RP")
    out = np.full((mg.size, mags.shape[1]), np.nan)
    nbr = np.zeros(mg.size, int)
    for i, m in enumerate(mg):
        if not np.isfinite(m):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (m - lo) / (hi - lo)
        seg = np.where(ok_seg & (t >= 0) & (t <= 1))[0]
        if seg.size == 0:
            continue
        cand = mags[seg] + t[seg][:, None] * (mags[seg + 1] - mags[seg])
        cbprp = cand[:, iBP] - cand[:, iRP]
        nbr[i] = 1 + int(np.sum(np.diff(np.sort(cbprp)) > branch_dcolour))
        gi = guess[i] if np.isfinite(guess[i]) else np.nanmedian(cbprp)
        out[i] = cand[int(np.argmin(np.abs(cbprp - gi)))]
    return out, nbr


print('\nPARSEC isochrone:')
iso_gaia = read_cmd_file(iso_gaia_file)
iso_ir = read_cmd_file(iso_ir_file)
age_g, mini_g, label_g, mh_g = (find_col(iso_gaia, [r"^logage"]), find_col(iso_gaia, [r"^mini$"]),
                                find_col(iso_gaia, [r"^label$", r"^stage$"]), find_col(iso_gaia, [r"^mh$", r"^feh$"]))
age_i, mini_i = find_col(iso_ir, [r"^logage"]), find_col(iso_ir, [r"^mini$"])
if None in (age_g, mini_g, age_i, mini_i):
    raise ValueError("Isochrone files lack logAge / Mini columns.")
iso_gaia = iso_gaia.assign(_age=iso_gaia[age_g].round(4), _mini=iso_gaia[mini_g].round(7))
iso_ir = iso_ir.assign(_age=iso_ir[age_i].round(4), _mini=iso_ir[mini_i].round(7))

# Find each band's column (Gaia bands in the first file, 2MASS and WISE in the second)
iso_cols = {}
for b in BANDS:
    src = iso_gaia if b in ("G", "BP", "RP") else iso_ir
    iso_cols[b] = find_col(src, ISO_BAND_PATTERNS[b])
    if iso_cols[b] is None:
        raise ValueError(f"Isochrone file has no {b} column. Columns: {list(src.columns)}")

# Merge the two tables and keep the grid age nearest the target
iso_merged = iso_gaia.merge(iso_ir[["_age", "_mini"] + [iso_cols[b] for b in ("J", "H", "Ks", "W1", "W2")]],
                            on=["_age", "_mini"], how="inner", suffixes=("", "_ir"))
if len(iso_merged) < 0.9 * min(len(iso_gaia), len(iso_ir)):
    print('WARNING: Only %d of %d/%d isochrone rows matched between the two CMD files; '
          'make sure both were made with the same ages, metallicity and settings.'
          % (len(iso_merged), len(iso_gaia), len(iso_ir)))
ages = np.unique(iso_merged["_age"].values)
age_target = np.log10(literature["age_myr"] * 1e6)
age = ages[np.argmin(np.abs(ages - age_target))]
iso_sel = iso_merged[iso_merged["_age"] == age]
if label_g is not None:
    iso_sel = iso_sel[iso_sel[label_g] <= iso_max_label]
iso_sel = iso_sel.sort_values("_mini")
iso = {"mags": np.column_stack([iso_sel[iso_cols[b]].values for b in BANDS]),
       "label": iso_sel[label_g].values.astype(int) if label_g is not None else np.ones(len(iso_sel), int),
       "logage": float(age), "mh": float(iso_sel[mh_g].iloc[0]) if mh_g is not None else 0.0}
print('PARSEC isochrone: logAge = %.3f (target %.3f), [M/H] = %.2f, %d points, M_G %.1f to %.1f'
      % (age, age_target, iso["mh"], len(iso_sel), np.nanmin(iso_band(iso, "G")), np.nanmax(iso_band(iso, "G"))))


### MEAN-CENTERED PCA
# Reproduce the original result exactly: mean-centered SVD of the (BP-RP, BP-G, G-RP) matrix of the Brandner
#   members, PC1 compared with the constant-coefficient theory vector.
# The principal components are the COLUMNS of V; the variances are sigma^2 / (n-1).
# Every later test reads each star's PC1 score t_i = (x_i - mu) . v1 from this fit.

def pca_svd(X):
    # Mean-centered PCA via SVD; PC1 sign-matched to the theory vector
    mu = X.mean(axis=0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    V = Vt.T.copy()
    if V[:, 0] @ PCA_THEORY < 0:
        V[:, 0] *= -1
    return {"mean": mu, "V": V, "s": s, "var": s ** 2 / (len(X) - 1)}


def pc_scores(df, p):
    # Project stars onto a fitted PCA (same mean and components)
    return (pca_colour_matrix(df) - p["mean"]) @ p["V"]


print('\nMean-centered PCA:')
mc = pca_svd(pca_colour_matrix(brandner))
mc_cmp = compare_vectors(mc["V"][:, 0], PCA_THEORY)
print('PC1 angle to theory = %.3f deg (cos %.6f, L2 %.4f, Linf %.4f)'
      % (mc_cmp["angle_deg"], mc_cmp["cosine"], mc_cmp["L2"], mc_cmp["Linf"]))
print('    variances %s (original: 1.452, 6.501e-3, ~0)' % np.array2string(mc["var"], precision=6))
print('    PCs (columns of V): %s' % "; ".join(np.array2string(mc["V"][:, i], precision=3) for i in range(3)))
for df in (S, S_ir, M, F):
    sc = pc_scores(df, mc)
    df["t"], df["t2"] = sc[:, 0], sc[:, 1]


### ATTRIBUTION
# Does PC1 track temperature or dust? Spearman correlations of each star's PC1 score with
#   GSP-Phot Teff and with the independent dust map, then partial correlations (each controlled
#   for the other) with permutation p-values.
# GSP-Phot A0 is not used: it is fitted from the same BP/RP spectra as Teff and follows it.

def partial_spearman(x, y, z):
    # Spearman correlation of x and y after removing the (rank) effect of z
    rx, ry, rz = (stats.rankdata(a) for a in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    res_x = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    res_y = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(res_x, res_y)[0, 1]), res_x, res_y


def permutation_p(x, y, observed, rng, n_perm=None):
    # Two-sided p-value of a correlation from shuffling y
    n_perm = n_perm or n_permutations
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    return float((1 + np.sum(np.abs(null) >= abs(observed))) / (1 + n_perm))


def attribution(t, teff, dust, rng):
    m = finite_rows(t, teff, dust)
    t, teff, dust = (np.asarray(a, float)[m] for a in (t, teff, dust))
    r_te, rx1, ry1 = partial_spearman(t, teff, dust)
    r_du, rx2, ry2 = partial_spearman(t, dust, teff)
    return {"n": int(m.sum()),
            "rho_teff": float(stats.spearmanr(t, teff)[0]), "rho_dust": float(stats.spearmanr(t, dust)[0]),
            "rho_teff_dust": float(stats.spearmanr(teff, dust)[0]),
            "partial_teff": r_te, "p_teff": permutation_p(rx1, ry1, r_te, rng),
            "partial_dust": r_du, "p_dust": permutation_p(rx2, ry2, r_du, rng)}


print('\nAttribution:')
attr = attribution(S["t"], S["teff"], S["dust"], np.random.default_rng(rng_seed + 1))
print('%d stars: rho(PC1, Teff) = %+.3f, rho(PC1, dust) = %+.3f (Teff vs dust: %+.3f)'
      % (attr["n"], attr["rho_teff"], attr["rho_dust"], attr["rho_teff_dust"]))
print('    partial rho: Teff | dust = %+.3f (p = %.4f); dust | Teff = %+.3f (p = %.4f)'
      % (attr["partial_teff"], attr["p_teff"], attr["partial_dust"], attr["p_dust"]))


### DEGENERACY GEOMETRY
# Why PCA cannot tell them apart: the angle between the direction of the temperature sequence
#   (the isochrone's tangent, point to point in mass order) and the reddening direction at the
#   same (BP-RP)0, in Gaia-only colours and in all seven colours, over the members' M_G range.

def sequence_vs_reddening(iso, mg_range, bands):
    idx = [BANDS.index(b) for b in bands]
    g = iso_band(iso, "G")
    inside = (g >= mg_range[0]) & (g <= mg_range[1])
    both = inside[1:] & inside[:-1]
    tangent = np.diff(colour_matrix(iso["mags"][:, idx]), axis=0)[both]
    bprp0 = (iso_band(iso, "BP") - iso_band(iso, "RP"))[1:][both]
    E = theory_vectors(a0_lit, bprp0, bands)
    ang = np.array([min(angle_deg(tv, e), 180 - angle_deg(tv, e))
                    for tv, e in zip(tangent, E) if np.linalg.norm(tv) > 0])
    return {"median_deg": float(np.median(ang)), "p16_p84_deg": np.percentile(ang, [16, 84]).tolist(),
            "n_points": int(ang.size)}


print('\nDegeneracy Geometry:')
mg_members = (np.nanmin(S["MG"]), np.nanmax(S["MG"]))
degen = {"gaia_only": sequence_vs_reddening(iso, mg_members, ["BP", "G", "RP"]),
         "all_bands": sequence_vs_reddening(iso, mg_members, BANDS)}
for k, v in degen.items():
    print('Temperature sequence vs reddening (%s): median %.1f deg (16-84%%: %.1f-%.1f)'
          % (k, v["median_deg"], *v["p16_p84_deg"]))


### NULL TEST
# Dust-free synthetic clusters: the isochrone's intrinsic magnitudes at each Brandner member's
#   absolute G (branch chosen by its colour), plus noise drawn from real members' error rows.
# The exact mean-centered PCA on each gives the angle that temperature alone produces.

print('\nNull Test:')
rng_null = np.random.default_rng(rng_seed)
k_lit = band_k(a0_lit, brandner["BP"] - brandner["RP"], ["BP", "G", "RP"])
mg_b = brandner["G"] - dist_modulus(brandner["dist_brandner"]) - k_lit[:, 1] * a0_lit
bprp0_b = brandner["BP"] - brandner["RP"] - (k_lit[:, 0] - k_lit[:, 2]) * a0_lit
template, _ = interpolate_at_MG(iso, mg_b, bprp0_b)
ok = finite_rows(*template[:, :3].T)
template = pd.DataFrame(template[ok][:, :3], columns=["BP", "G", "RP"])
err_rows = brandner[["e_BP", "e_G", "e_RP"]].dropna().to_numpy(float)
null_angles = np.empty(n_null)
for i in range(n_null):
    errs = err_rows[rng_null.integers(len(err_rows), size=len(template))]
    syn = template + rng_null.normal(0.0, errs)
    null_angles[i] = angle_deg(pca_svd(pca_colour_matrix(syn))["V"][:, 0], PCA_THEORY)
null = {"n_stars": int(ok.sum()), "median_deg": float(np.median(null_angles)),
        "p2_5_p97_5_deg": np.percentile(null_angles, [2.5, 97.5]).tolist(),
        "frac_at_or_below_observed": float(np.mean(null_angles <= mc_cmp["angle_deg"]))}
print('%d dust-free clusters of %d stars: angle median %.3f deg (95%%: %.3f-%.3f); observed %.3f deg'
      % (n_null, null["n_stars"], null["median_deg"], *null["p2_5_p97_5_deg"], mc_cmp["angle_deg"]))


### DIFFERENTIAL REDDENING
# Remove the temperature sequence empirically: fit each of the seven adjacent colours against
#   M_G with LOWESS; the residuals R = X - x0(M_G) hold how stars differ (the uniform dust is
#   absorbed by the fit, so this measures star-to-star dust only).
# Extra dust on one star also makes it look fainter, so the fit reads its sequence colour lower
#   down: the residual moves along e_eff,i = e_i - k_G,i * (dx0/dM_G)_i, not along e_i.
# Colour covariances include the shared bands (tridiagonal) and the G-error term through M_G.
# Residual PCA (mean-centered PCA of R) against a noise-only reference; per-star differential A0 along e_eff,i;
#   compared with the independent dust map; outliers flagged.

def sequence_residuals(df, a0):
    # Residuals from the empirical (LOWESS) sequence, its slope, the theory vectors and covariances
    mags = df[BANDS].to_numpy(float)
    errs = df[[f"e_{b}" for b in BANDS]].to_numpy(float)
    X = colour_matrix(mags)
    MG = mags[:, BANDS.index("G")] - dist_modulus(df["dist_pc"].to_numpy(float))
    x0, slope = np.empty_like(X), np.empty_like(X)
    h = SLOPE_STEP_MAG
    for j in range(X.shape[1]):
        curve = lowess(X[:, j], MG, frac=lowess_frac, return_sorted=True)
        cx, first = np.unique(curve[:, 0], return_index=True)
        cy = curve[first, 1]
        x0[:, j] = np.interp(MG, cx, cy)
        slope[:, j] = (np.interp(MG + h, cx, cy) - np.interp(MG - h, cx, cy)) / (2 * h)
    bprp_obs = mags[:, BANDS.index("BP")] - mags[:, BANDS.index("RP")]
    k0 = band_k(a0, bprp_obs, ["BP", "RP"])
    bprp0 = bprp_obs - (k0[:, 0] - k0[:, 1]) * a0
    E = theory_vectors(a0, bprp0, BANDS)
    kG = band_k(a0, bprp0, ["G"])[:, 0]
    D = difference_matrix(len(BANDS))
    J = np.broadcast_to(D, (len(X),) + D.shape).copy()
    J[:, :, BANDS.index("G")] -= slope                   # G noise also moves x0 along the sequence
    cov = np.einsum("nij,nj,nkj->nik", J, errs ** 2, J)
    return {"X": X, "x0": x0, "R": X - x0, "MG": MG, "slope": slope, "E": E,
            "E_eff": E - kG[:, None] * slope, "cov": cov, "bprp0": bprp0}


def centered_pca(R, E_eff, cov, rng, n_noise):
    # Residual PCA: mean-centered PCA of the residuals. Find what PC1 is, and how much differential reddening
    # there is, compared with what the photometric errors alone produce.
    Rc = R - R.mean(axis=0)
    reference = E_eff.mean(axis=0)
    L = np.linalg.cholesky(cov)
    ee = np.einsum("ij,ij->i", E_eff, E_eff)
    noise_var = float(np.mean(np.trace(cov, axis1=1, axis2=2)))          # per-star variance from errors
    dA0_noise_var = np.einsum("ij,ijk,ik->i", E_eff, cov, E_eff) / ee ** 2  # per-star noise on delta A0
    cos_noise, frac_noise = [], []
    _, s, Vt = np.linalg.svd(Rc, full_matrices=False)
    w1 = Vt[0] if Vt[0] @ reference >= 0 else -Vt[0]
    var_frac = s ** 2 / np.sum(s ** 2)
    cmp = compare_vectors(w1, reference)
    for _ in range(n_noise):
        noise = np.einsum("nij,nj->ni", L, rng.normal(size=(cov.shape[0], cov.shape[1])))
        noise = noise - noise.mean(axis=0)
        _, s_n, Vt_n = np.linalg.svd(noise, full_matrices=False)
        cos_noise.append(abs(float(unit(Vt_n[0]) @ unit(reference))))
        frac_noise.append(float(s_n[0] ** 2 / np.sum(s_n ** 2)))
    # Direction test only: the infrared errors are much larger than Gaia's, so noise alone already
    # gives PC1 a large variance share; that share is reported, not tested
    aligned = bool(cmp["angle_deg"] < PCA_ALIGN_MAX_DEG and abs(cmp["cosine"]) > np.percentile(cos_noise, 95))
    dA0 = np.einsum("ij,ij->i", E_eff, Rc) / ee
    excess = float(np.var(dA0) - np.mean(dA0_noise_var))
    return {"w1": w1, "s": s, "var_frac": var_frac, "cosine": cmp["cosine"], "angle_deg": cmp["angle_deg"],
            "aligned": aligned, "abs_cos_noise_95pct": float(np.percentile(cos_noise, 95)),
            "var_frac1_noise_95pct": float(np.percentile(frac_noise, 95)),
            "scatter_over_noise": float(np.sum(s ** 2) / Rc.shape[0] / noise_var),
            "dA0_spread_over_noise": float(np.var(dA0) / np.mean(dA0_noise_var)),
            "sigma_differential_A0": float(np.sqrt(max(excess, 0.0))), "differential_A0": dA0}


print('\nDifferential Reddening:')
seq = sequence_residuals(S_ir, a0_lit)
cpca = centered_pca(seq["R"], seq["E_eff"], seq["cov"], np.random.default_rng(rng_seed + 11), n_pca_noise)
dA0 = cpca["differential_A0"]
rank_dA0, rank_dust = stats.rankdata(dA0), stats.rankdata(S_ir["dust"])
rho_dA0_dust = float(np.corrcoef(rank_dA0, rank_dust)[0, 1])
p_dA0_dust = permutation_p(rank_dA0, rank_dust, rho_dA0_dust, np.random.default_rng(rng_seed + 12))
angle_e_vs_eff = angle_deg(seq["E"].mean(axis=0), seq["E_eff"].mean(axis=0))
resid_norm = np.linalg.norm(seq["R"] - seq["R"].mean(axis=0), axis=1)
S_ir["differential_A0"] = dA0
S_ir["outlier"] = (np.abs(robust_z(dA0)) > outlier_nsigma) | (robust_z(resid_norm) > outlier_nsigma)
S_ir["ir_excess_candidate"] = robust_z(seq["R"][:, colour_names(BANDS).index("Ks-W1")]) > outlier_nsigma
print('%d stars; star-to-star scatter is %.1fx what the photometric errors alone give'
      % (len(S_ir), cpca["scatter_over_noise"]))
print('    PC1 holds %.1f%% of that variance (noise alone: up to %.1f%%); angle to the '
      'differential-reddening direction e_eff %.1f deg (cos %.3f; noise alone |cos| up to %.3f)'
      % (100 * cpca["var_frac"][0], 100 * cpca["var_frac1_noise_95pct"], cpca["angle_deg"],
         cpca["cosine"], cpca["abs_cos_noise_95pct"]))
print('    (e_eff differs from the plain theory vector e by %.1f deg)' % angle_e_vs_eff)
if cpca["aligned"]:
    print('    -> PC1 is the dust direction: the star-to-star variation is mainly differential reddening')
else:
    print('    -> PC1 is NOT the dust direction: the star-to-star variation is dominated by something else '
          '(e.g. binaries, noise, IR excess)')
print('    per-star differential A0: spread %.1fx photometric noise -> rms differential A0 = %.3f mag'
      % (cpca["dA0_spread_over_noise"], cpca["sigma_differential_A0"]))
print('    differential A0 vs dust map: rho = %+.3f (p = %.4f)' % (rho_dA0_dust, p_dA0_dust))
print('    outliers flagged: %d; IR-excess candidates: %d'
      % (S_ir["outlier"].sum(), S_ir["ir_excess_candidate"].sum()))


### SPATIAL COHERENCE
# Does the differential A0 follow position on the sky (patchy dust) or is it random from star
#   to star (binaries, noise)? For each star, correlate its value with the mean of its k nearest
#   neighbours; the p-value comes from shuffling the values among the positions. The coherent
#   fraction converts that correlation into the share (and rms) of the variance that is smooth.
# The neighbour-smoothed differential A0 is compared with the dust map.

def coherent_fraction(r, k):
    # Fraction f of the variance that is spatially coherent, from the correlation r between a
    # star's value and the mean of its k neighbours, for a smooth field plus independent scatter:
    #   r = f / sqrt(f + (1 - f)/k).
    a = 1.0 - 1.0 / k
    rr = max(float(r), 0.0) ** 2
    return float(min((rr * a + np.sqrt(rr ** 2 * a ** 2 + 4.0 * rr / k)) / 2.0, 1.0))


def neighbour_corr(v, idx):
    # Pearson correlation between each value and the mean of its neighbours
    return float(np.corrcoef(v, v[idx].mean(axis=1))[0, 1])


def sky_xy(df):
    # Tangent-plane offsets in arcmin from the median position
    ra0, dec0 = float(np.median(df["ra"])), float(np.median(df["dec"]))
    return np.column_stack([(df["ra"].values - ra0) * np.cos(np.radians(dec0)) * 60.0,
                            (df["dec"].values - dec0) * 60.0])


def winsorise(v):
    # Cap values at SPATIAL_WINSOR_NSIGMA robust sigma from the median
    med = float(np.median(v))
    sig = MAD_TO_SIGMA * float(np.median(np.abs(v - med)))
    return np.clip(v, med - SPATIAL_WINSOR_NSIGMA * sig, med + SPATIAL_WINSOR_NSIGMA * sig)


def spatial_coherence(values, tree, ks, n_perm, rng):
    v = winsorise(np.asarray(values, float))
    total_rms = float(np.std(v))
    scales = []
    for k in ks:
        nb_dist, nb_idx = tree.query(tree.data, k=k + 1)
        nb_dist, nb_idx = nb_dist[:, 1:], nb_idx[:, 1:]                   # drop the star itself
        r_obs = neighbour_corr(v, nb_idx)
        r_perm = np.array([neighbour_corr(rng.permutation(v), nb_idx) for _ in range(n_perm)])
        r_adj = r_obs - float(np.mean(r_perm))                            # remove the small no-signal bias
        f = coherent_fraction(r_adj, k)
        f_lim = coherent_fraction(float(np.percentile(r_perm, 95)) - float(np.mean(r_perm)), k)
        scales.append({"k": int(k), "scale_arcmin": float(np.median(nb_dist[:, -1])), "r": r_obs,
                       "r_null_mean": float(np.mean(r_perm)), "r_null_95pct": float(np.percentile(r_perm, 95)),
                       "p_value": float((1 + np.sum(r_perm >= r_obs)) / (1 + n_perm)),
                       "coherent_fraction": f, "coherent_rms": float(np.sqrt(f) * total_rms),
                       # smallest coherent signal the test could detect (95%): upper limit if p >= 0.01
                       "coherent_rms_limit95": float(np.sqrt(max(f, f_lim)) * total_rms),
                       "smoothed": v[nb_idx].mean(axis=1)})
    return scales


print('\nSpatial Coherence:')
xy = sky_xy(S_ir)
tree = cKDTree(xy)
spatial = spatial_coherence(dA0, tree, spatial_k_scales, n_permutations, np.random.default_rng(rng_seed + 13))
spatial_main = next(sc for sc in spatial if sc["k"] == spatial_k)
S_ir["neighbour_mean_differential_A0"] = spatial_main["smoothed"]
rho_smooth_dust = float(stats.spearmanr(spatial_main["smoothed"], S_ir["dust"])[0])
print('Differential A0 vs position (%d shuffles of the positions)' % n_permutations)
for sm in spatial:
    print('    k = %2d neighbours (~%.0f arcmin): r = %+.3f (shuffled: %+.3f, 95%% up to %+.3f), '
          'p = %.4f -> coherent share %.0f%%, coherent rms %.3f mag'
          % (sm["k"], sm["scale_arcmin"], sm["r"], sm["r_null_mean"], sm["r_null_95pct"], sm["p_value"],
             100 * sm["coherent_fraction"], sm["coherent_rms"]))
print('    neighbour-smoothed differential A0 vs dust map: rho = %+.3f' % rho_smooth_dust)
sm = spatial_main
if sm["p_value"] < DETECT_P:
    print('    -> spatially coherent at p = %.4f: about %.0f%% of the differential A0 (rms ~%.3f mag) '
          'varies smoothly across the field, as patchy dust does'
          % (sm["p_value"], 100 * sm["coherent_fraction"], sm["coherent_rms"]))
else:
    print('    -> not spatially coherent: coherent differential A0 < %.3f mag rms (95%%) on ~%.0f arcmin scales'
          % (sm["coherent_rms_limit95"], sm["scale_arcmin"]))


### SVD
# Measure the uniform (cluster-wide) reddening: subtract each star's isochrone colours instead of
#   a fitted sequence, so the dust shared by all members stays in the residuals.
# Absolute magnitudes M_G = G - DM_i - k_G A0 (per-star distances); intrinsic colours x0_i read
#   from the A_V = 0 isochrone at M_G; residuals R = X - X0; theory vectors e_i from the Gaia law
#   at each star's (BP-RP)0 plus the infrared ratios.
# Least squares per star: A0_i = e_i.r_i / e_i.e_i ; cluster A0 = error-weighted mean with an
#   intrinsic scatter, outliers clipped. Repeat until A0 changes by less than svd_a0_tol.
# SVD of R WITHOUT mean-centering: v1 is the empirical reddening direction, compared with the law.
# Run on all S_ir stars and on the FGK stars only (M_G < fgk_mg_max), where PARSEC fits best.
# The Pleiades' A0 (~0.12 mag) is small next to the isochrone mismatch of its cool dwarfs, so the
#   uniform-dust injection in VALIDATION tests how much shared dust this SVD needs.

def weighted_mean_with_scatter(xs, vs, s2):
    w = 1.0 / (vs + s2)
    return np.sum(w * xs) / np.sum(w), w


def chi2_excess(s2, xs, vs):
    # chi^2 - (n-1) of the weighted mean with intrinsic scatter s2 (root = sigma_int^2)
    m, w = weighted_mean_with_scatter(xs, vs, s2)
    return np.sum(w * (xs - m) ** 2) - (xs.size - 1)


def fit_mean_and_scatter(x, v, keep):
    xs, vs = x[keep], v[keep]
    s2 = 0.0
    if xs.size > 2 and chi2_excess(0.0, xs, vs) > 0:
        hi = max(np.var(xs), 1e-12) * 10 + 1e-6
        while chi2_excess(hi, xs, vs) > 0:
            hi *= 10
        s2 = brentq(chi2_excess, 0.0, hi, args=(xs, vs))
    m, w = weighted_mean_with_scatter(xs, vs, s2)
    return m, w, s2


def robust_weighted_mean(values, variances, clip=3.0):
    # Cluster mean of per-star estimates. Robust clip: drop |x - median| > clip * 1.4826 * MAD.
    # Add an intrinsic scatter sigma_int to each variance so that the reduced chi2 of the kept
    # stars equals 1. Error-normalised clip: drop |x - mean| / sqrt(var + sigma_int^2) > clip, refit.
    x = np.asarray(values, float)
    v = np.asarray(variances, float)
    keep = np.isfinite(x) & np.isfinite(v) & (v > 0)
    if clip and keep.sum() > 5:
        for _ in range(10):
            med = np.median(x[keep])
            mad = MAD_TO_SIGMA * np.median(np.abs(x[keep] - med))
            if mad <= 0:
                break
            new = keep & (np.abs(x - med) <= clip * mad)
            if new.sum() == keep.sum():
                break
            keep = new
    if keep.sum() == 0:
        return {"mean": np.nan, "err": np.nan, "sigma_int": np.nan, "keep": keep, "n": 0, "err_scatter": np.nan}
    m, w, s2 = fit_mean_and_scatter(x, v, keep)
    if clip:
        for _ in range(20):
            new = keep & (np.abs(x - m) / np.sqrt(v + s2) <= clip)
            if new.sum() == keep.sum() or new.sum() < 3:
                break
            keep = new
            m, w, s2 = fit_mean_and_scatter(x, v, keep)
    xs = x[keep]
    n = xs.size
    return {"mean": float(m), "err": float(1.0 / np.sqrt(np.sum(w))), "sigma_int": float(np.sqrt(s2)),
            "keep": keep, "n": int(n), "err_scatter": float(np.std(xs, ddof=1) / np.sqrt(n)) if n > 1 else np.nan}


def isochrone_residuals(df, a0, bprp0):
    # Residuals from the isochrone at a given A0 and (BP-RP)0 estimate, with the theory vectors,
    # colour covariances and per-star A0
    mags = df[BANDS].to_numpy(float)
    errs = df[[f"e_{b}" for b in BANDS]].to_numpy(float)
    X = colour_matrix(mags)
    iBP, iG, iRP = BANDS.index("BP"), BANDS.index("G"), BANDS.index("RP")
    kk = band_k(a0, bprp0, ["BP", "G", "RP"])
    MG = mags[:, iG] - dist_modulus(df["dist_pc"].to_numpy(float)) - kk[:, 1] * a0
    guess = mags[:, iBP] - mags[:, iRP] - (kk[:, 0] - kk[:, 2]) * a0
    iso_mags, nbr = interpolate_at_MG(iso, MG, guess)
    x0 = colour_matrix(iso_mags)
    bprp0_new = iso_mags[:, iBP] - iso_mags[:, iRP]
    bprp0_new = np.where(np.isfinite(bprp0_new), bprp0_new, guess)
    # G noise also moves M_G and hence x0 along the isochrone: dr/dm = D - s (x) u_G,
    # with s = dx0/dM_G the local isochrone slope on the same branch
    h = SLOPE_STEP_MAG
    xp = colour_matrix(interpolate_at_MG(iso, MG + h, bprp0_new)[0])
    xm = colour_matrix(interpolate_at_MG(iso, MG - h, bprp0_new)[0])
    slope = np.where(np.isfinite(xp) & np.isfinite(xm), (xp - xm) / (2 * h),
                     np.where(np.isfinite(xp), (xp - x0) / h,
                              np.where(np.isfinite(xm), (x0 - xm) / h, 0.0)))
    D = difference_matrix(len(BANDS))
    J = np.broadcast_to(D, (len(X),) + D.shape).copy()
    J[:, :, iG] -= slope
    cov = np.einsum("nij,nj,nkj->nik", J, errs ** 2, J)
    R = X - x0
    E = theory_vectors(a0, bprp0_new, BANDS)
    ee = np.einsum("ij,ij->i", E, E)
    a0_i = np.einsum("ij,ij->i", E, R) / ee
    var_i = np.einsum("ij,ijk,ik->i", E, cov, E) / ee ** 2
    a0_i = np.where(np.isfinite(var_i), a0_i, np.nan)
    return {"R": R, "E": E, "a0_i": a0_i, "var_i": var_i, "bprp0": bprp0_new, "MG": MG,
            "n_branches": nbr, "wm": robust_weighted_mean(a0_i, var_i, svd_clip_nsigma)}


def svd_direction(R, reference):
    # SVD of R without mean-centering (rows = stars); v1 is sign-matched to `reference`
    _, s, Vt = np.linalg.svd(R, full_matrices=False)
    v1 = Vt[0] if Vt[0] @ reference >= 0 else -Vt[0]
    return {"v1": v1, "s": s, "s1_over_s2": float(s[0] / s[1]) if s.size > 1 and s[1] > 0 else np.inf}


def svd_solve(df, a0_start):
    # Iterate A0 to convergence, then the SVD of the residuals of the stars kept in the mean
    bprp_obs = (df["BP"] - df["RP"]).to_numpy(float)
    k0 = band_k(a0_start, bprp_obs, ["BP", "RP"])
    a0, bprp0 = a0_start, bprp_obs - (k0[:, 0] - k0[:, 1]) * a0_start
    history, converged = [], False
    for it in range(1, svd_max_iter + 1):
        ev = isochrone_residuals(df, a0, bprp0)
        a0_new = ev["wm"]["mean"]
        history.append({"iteration": it, "A0_in": a0, "A0_out": a0_new, "A0_err": ev["wm"]["err"]})
        if not np.isfinite(a0_new):
            break
        delta = abs(a0_new - a0)
        a0, bprp0 = a0_new, ev["bprp0"]
        if delta < svd_a0_tol:
            converged = True
            break
    ev = isochrone_residuals(df, a0, bprp0)
    wm, use = ev["wm"], ev["wm"]["keep"]
    ebar = ev["E"][use].mean(axis=0)
    sv = svd_direction(ev["R"][use], ebar)
    cmp = compare_vectors(sv["v1"], ebar)
    return {"A0": wm["mean"], "A0_err": wm["err"], "A0_err_scatter": wm["err_scatter"],
            "sigma_int": wm["sigma_int"], "n_used": wm["n"], "n_total": len(df),
            "n_outside_isochrone": int((~np.isfinite(ev["a0_i"])).sum()), "converged": converged,
            "iterations": len(history), "history": pd.DataFrame(history), "v1": sv["v1"], "ebar": ebar,
            "s": sv["s"], "s1_over_s2": sv["s1_over_s2"], "angle_deg": cmp["angle_deg"], "cosine": cmp["cosine"],
            "pct_diff": cmp["pct_diff"], "a0_i": ev["a0_i"], "var_i": ev["var_i"], "R_all": ev["R"], "E_all": ev["E"]}


print('\nSVD:')
fgk = (S_ir["MG"] < fgk_mg_max).to_numpy()
svd_samples = {"all": S_ir, "fgk": S_ir[fgk].reset_index(drop=True)}
svd_labels = {"all": "all S_ir stars", "fgk": f"FGK stars (M_G < {fgk_mg_max:g})"}
svd_runs = {name: svd_solve(df, a0_lit) for name, df in svd_samples.items()}
for name, r in svd_runs.items():
    print('%s: A0 = %.4f +/- %.4f mag (scatter-based err %.4f; sigma_int %.3f; %d of %d stars used, '
          '%d outside the isochrone; %s after %d iterations)'
          % (svd_labels[name], r["A0"], r["A0_err"], r["A0_err_scatter"], r["sigma_int"], r["n_used"], r["n_total"],
             r["n_outside_isochrone"], "converged" if r["converged"] else "NOT converged", r["iterations"]))
    print('    singular values %s ; s1/s2 = %.2f' % (np.array2string(r["s"], precision=3), r["s1_over_s2"]))
    print('    v1 vs law: angle %.2f deg (cos %.4f); %% difference %s'
          % (r["angle_deg"], r["cosine"], ", ".join(f"{c}: {p:+.0f}%" for c, p in zip(colour_names(BANDS), r["pct_diff"]))))
print('    literature A0 = %.2f mag (E(B-V) = %.2f, R_V = %.1f)' % (a0_lit, literature["ebv"], literature["rv"]))
for name, r in svd_runs.items():
    r["history"].to_csv(out_dir / f"svd_A0_convergence_{name}.csv", index=False)


### SHAPLEY ANALYSIS
# Shapley values (SHAP) share a model's prediction for each star among its inputs, so that
#   prediction = base value + sum of the star's Shapley values (TreeSHAP, Lundberg et al. 2020).
# PC1 model: PC1 score from log Teff, the dust map and a pure-noise control feature. The Shapley
#   values split each star's PC1 score into a temperature part and a dust part; a real effect
#   must beat the noise control. Teff and dust are nearly uncorrelated here, which is when SHAP
#   attributions are easiest to trust.
# Colour models: which colours carry temperature (raw colours), and which carry dust (raw
#   colours, then sequence-subtracted colours). A model whose cross-validated R^2 is below
#   shap_min_r2 has no skill: its R^2 is reported, its Shapley values are not interpreted.
# Tuning: the PC1 forest is tuned (GridSearchCV, cross-validated R^2) before SHAP explains it; the
#   default forest is round 0. The tuned score is slightly optimistic (chosen on the same folds).
# SHAP is not a third model to rank: it explains a trained one. Its checks are additivity (values
#   sum to each prediction), dust vs the noise control, the skill gate, and agreement in sign with
#   the partial correlation of PC1 and dust.
# Membership model: SHAP on the tuned membership forest (test set) ranks the three astrometric inputs.

def shap_forest(X, y, names, params=None):
    # Random forest, its cross-validated R^2, and exact TreeSHAP values (if the model has skill)
    cv = KFold(cv_folds, shuffle=True, random_state=rng_seed)
    params = params or {"n_estimators": shap_n_trees, "min_samples_leaf": 3}
    rf = RandomForestRegressor(**params, random_state=rng_seed, n_jobs=-1)
    r2 = cross_val_score(rf, X, y, cv=cv, scoring="r2")
    out = {"n": int(len(y)), "cv_r2": float(r2.mean()), "cv_r2_std": float(r2.std()),
           "skill": bool(r2.mean() >= shap_min_r2)}
    if not out["skill"]:
        return out, None, None
    rf.fit(X, y)
    expl = shap.TreeExplainer(rf)(pd.DataFrame(X, columns=names))
    phi = expl.values
    pred = rf.predict(X)
    mean_abs = np.abs(phi).mean(axis=0)
    out["mean_abs_shap"] = dict(zip(names, mean_abs.tolist()))
    out["share_mean_abs"] = dict(zip(names, (mean_abs / mean_abs.sum()).tolist()))
    out["share_variance"] = dict(zip(names, (phi.var(axis=0, ddof=1) / np.var(pred, ddof=1)).tolist()))
    out["additivity_max_error"] = float(np.max(np.abs(phi.sum(axis=1) + np.ravel(expl.base_values)[0] - pred)))
    return out, expl, rf


print('\nShapley Analysis:')
rng_shap = np.random.default_rng(rng_seed + 17)
m8 = finite_rows(S["t"], S["teff"], S["dust"])
names8 = ["log10 Teff", "dust", "noise (control)"]
X8 = np.column_stack([np.log10(S.loc[m8, "teff"]), S.loc[m8, "dust"], rng_shap.normal(size=m8.sum())])
y8 = S.loc[m8, "t"].to_numpy(float)
kf = KFold(cv_folds, shuffle=True, random_state=rng_seed)
pc1_search = GridSearchCV(RandomForestRegressor(random_state=rng_seed, n_jobs=1), pc1_rf_grid, scoring="r2",
                          cv=kf, n_jobs=-1).fit(X8, y8)
pc1_default_r2 = float(cross_val_score(RandomForestRegressor(n_estimators=shap_n_trees, min_samples_leaf=3,
                                                             random_state=rng_seed, n_jobs=-1),
                                       X8, y8, cv=kf, scoring="r2").mean())
pc1_tuning = pd.DataFrame([{"params": {"n_estimators": shap_n_trees, "min_samples_leaf": 3}, "cv_r2": pc1_default_r2,
                            "default": True}]
                          + [{"params": p_, "cv_r2": float(r_), "default": False}
                             for p_, r_ in zip(pc1_search.cv_results_["params"], pc1_search.cv_results_["mean_test_score"])])
pc1_tuning.to_csv(out_dir / "pc1_forest_tuning.csv", index=False)
print('PC1 forest tuning: default CV R^2 %.4f -> tuned %.4f over %d settings; best %s'
      % (pc1_default_r2, pc1_search.best_score_, len(pc1_tuning) - 1, pc1_search.best_params_))
shap_pc1, expl_pc1, rf_pc1 = shap_forest(X8, y8, names8, pc1_search.best_params_)
if rf_pc1 is None:
    print('PC1 model: CV R^2 = %.3f (no skill)' % shap_pc1["cv_r2"])
else:
    inter = shap.TreeExplainer(rf_pc1).shap_interaction_values(X8)
    shap_pc1["mean_abs_interaction_teff_dust"] = float(np.abs(2 * inter[:, 0, 1]).mean())
    shap_pc1["dust_beats_noise"] = bool(shap_pc1["mean_abs_shap"]["dust"] > 1.5 * shap_pc1["mean_abs_shap"]["noise (control)"])
    print('PC1 model (%d stars): CV R^2 = %.3f; Teff x dust interaction %.4f'
          % (shap_pc1["n"], shap_pc1["cv_r2"], shap_pc1["mean_abs_interaction_teff_dust"]))
    print('    variance share: %s' % ", ".join(f"{k} {100 * v:.2f}%" for k, v in shap_pc1["share_variance"].items()))
    print('    mean |SHAP| share: %s' % ", ".join(f"{k} {100 * v:.1f}%" for k, v in shap_pc1["share_mean_abs"].items()))
    print('    -> dust %s the noise control' % ("beats" if shap_pc1["dust_beats_noise"] else "does not clearly beat"))
    shap_pc1["dust_noise_ratio"] = shap_pc1["mean_abs_shap"]["dust"] / max(shap_pc1["mean_abs_shap"]["noise (control)"], 1e-12)
    shap_pc1["rho_dust_shap"] = float(stats.spearmanr(expl_pc1.data[:, 1], expl_pc1.values[:, 1])[0])
    print('    checks: additivity max error %.1e; dust / noise mean |SHAP| %.1f; rho(dust, dust SHAP) %+.3f '
          '(partial rho dust | Teff %+.3f: %s sign)'
          % (shap_pc1["additivity_max_error"], shap_pc1["dust_noise_ratio"], shap_pc1["rho_dust_shap"],
             attr["partial_dust"], "same" if np.sign(shap_pc1["rho_dust_shap"]) == np.sign(attr["partial_dust"]) else "opposite"))
    pd.DataFrame(np.column_stack([S.loc[m8, "source_id"], expl_pc1.values]),
                 columns=["source_id"] + [f"shap_{n}" for n in names8]).to_csv(out_dir / "shap_pc1_per_star.csv", index=False)

cnames = colour_names(BANDS)
shap_models = {}
for key, X, y, label in [("teff_raw", seq["X"], S_ir["teff"].to_numpy(float), "Teff from raw colours"),
                         ("dust_raw", seq["X"], S_ir["dust"].to_numpy(float), "dust from raw colours"),
                         ("dust_residual", seq["R"], S_ir["dust"].to_numpy(float), "dust from sequence-subtracted colours")]:
    m = finite_rows(y, *X.T)
    out, expl, _ = shap_forest(X[m], y[m], cnames)
    shap_models[key] = {"result": out, "expl": expl, "label": label}
    top = max(out["share_mean_abs"], key=out["share_mean_abs"].get) if out["skill"] else None
    print('%-40s CV R^2 = %+.3f +/- %.3f%s' % (label, out["cv_r2"], out["cv_r2_std"],
                                              f"; top colour {top}" if top else "  (no skill: SHAP not interpreted)"))

# Membership forest: which astrometric input decides membership (SHAP for the member class, test set)
expl_memb = shap.TreeExplainer(rf_member)(pd.DataFrame(Xm[idx_test], columns=member_features))
if expl_memb.values.ndim == 3:
    expl_memb = expl_memb[:, :, 1]
memb_share = np.abs(expl_memb.values).mean(axis=0)
memb_share = dict(zip(member_features, memb_share / memb_share.sum()))
print('Membership forest: mean |SHAP| share %s'
      % ", ".join(f"{k} {100 * v:.1f}%" for k, v in sorted(memb_share.items(), key=lambda kv: -kv[1])))


### VALIDATION
# Uniform dust: add the same A0 to every Brandner member (per-star law) and redo the mean-centered PCA:
#   mean-centering removes shared dust, so PC1 barely moves.
# Injection-recovery: add a smooth, patchy differential-A0 field of known rms to the S_ir stars
#   and rerun the differential and spatial analyses: how much patchy dust could this data detect?
# Uniform-dust injection for the SVD: add a known uniform A0 to the real stars (keeping their real
#   isochrone mismatch) and rerun the SVD: how much shared dust does it need to find the direction?
# Bootstrap: resample the stars ~1000 times for 68 / 95% intervals.
# Robustness: repeat the attribution on the mined members M (high recall, binaries included) and on
#   the forest members F (high precision): does the choice of member set change the answer?

def smooth_field(xy, k, rng):
    # Patchy field: white noise averaged over each star's k nearest neighbours, unit rms
    idx = cKDTree(xy).query(xy, k=k + 1)[1]
    f = rng.normal(size=len(xy))[idx].mean(axis=1)
    return (f - f.mean()) / f.std()


def inject_dust(df, dA0_true, a0):
    # Redden each star by its extra A0 along its own law in every band (so it also looks fainter)
    out = df.copy()
    bprp = out["BP"] - out["RP"]
    k0 = band_k(a0, bprp, ["BP", "RP"])
    k = band_k(a0, bprp - (k0[:, 0] - k0[:, 1]) * a0, BANDS)
    for j, b in enumerate(BANDS):
        out[b] = out[b] + k[:, j] * dA0_true
    return out


def interval(x):
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    return {"median": float(q[2]), "68": (float(q[1]), float(q[3])), "95": (float(q[0]), float(q[4]))}


val = {}
if run_validation:
    print('\nValidation:')
    rng = np.random.default_rng(rng_seed + 21)

    # Uniform dust
    k_u = band_k(uniform_inject_a0, brandner["BP"] - brandner["RP"], ["BP", "G", "RP"])
    reddened = brandner.copy()
    for j, b in enumerate(["BP", "G", "RP"]):
        reddened[b] = reddened[b] + k_u[:, j] * uniform_inject_a0
    mc_u = pca_svd(pca_colour_matrix(reddened))
    val["uniform"] = {"A0": uniform_inject_a0, "pc1_shift_deg": angle_deg(mc_u["V"][:, 0], mc["V"][:, 0]),
                      "var1_ratio": float(mc_u["var"][0] / mc["var"][0])}
    print('Uniform A0 = %.2f mag added: PC1 moves %.3f deg, PC1 variance x%.3f -> mean-centering removes the shared '
          'dust; only the law\'s dependence on colour survives' % (uniform_inject_a0, val["uniform"]["pc1_shift_deg"],
                                                               val["uniform"]["var1_ratio"]))

    # Injection-recovery of patchy differential dust
    inj_rows = []
    for level in inject_rms:
        for _ in range(n_inject):
            truth_dA0 = level * smooth_field(xy, inject_field_k, rng)
            sq = sequence_residuals(inject_dust(S_ir, truth_dA0, a0_lit), a0_lit)
            cp = centered_pca(sq["R"], sq["E_eff"], sq["cov"], rng, 30)
            sp = spatial_coherence(cp["differential_A0"], tree, [spatial_k], n_permutations_inject, rng)[0]
            inj_rows.append({"injected_rms": level, "recovered_sigma": cp["sigma_differential_A0"],
                             "corr_with_injected": float(np.corrcoef(cp["differential_A0"], truth_dA0)[0, 1])
                             if level > 0 else np.nan,
                             "spatial_p": sp["p_value"], "coherent_rms": sp["coherent_rms"],
                             "angle_to_e_eff_deg": cp["angle_deg"]})
    inj_runs = pd.DataFrame(inj_rows)
    inj = inj_runs.groupby("injected_rms").agg(
        recovered_sigma=("recovered_sigma", "median"), corr_with_injected=("corr_with_injected", "median"),
        detected_frac=("spatial_p", lambda p: float(np.mean(p < DETECT_P))),
        coherent_rms=("coherent_rms", "median"), angle_deg=("angle_to_e_eff_deg", "median")).reset_index()
    detected = inj[(inj["injected_rms"] > 0) & (inj["detected_frac"] >= 0.9)]["injected_rms"]
    val["injection"] = inj
    val["detection_limit"] = float(detected.min()) if len(detected) else np.nan
    for _, row in inj.iterrows():
        print('Injected rms %.2f mag: recovered sigma %.3f, corr with truth %s, detected %3.0f%%, '
              'residual PC1 %.1f deg from e_eff'
              % (row["injected_rms"], row["recovered_sigma"],
                 "  -  " if np.isnan(row["corr_with_injected"]) else "%.2f" % row["corr_with_injected"],
                 100 * row["detected_frac"], row["angle_deg"]))
    print('    -> patchy dust is detected (>= 90%% of runs) from rms %s mag'
          % ("%.2f" % val["detection_limit"] if np.isfinite(val["detection_limit"]) else "> %.2f" % max(inject_rms)))
    inj_runs.to_csv(out_dir / "validation_injection.csv", index=False)

    # Uniform-dust injection for the SVD
    svd_inj_rows = []
    for name, df_s in svd_samples.items():
        base = svd_runs[name]
        for add in svd_inject_a0:
            r = base if add == 0 else svd_solve(inject_dust(df_s, np.full(len(df_s), add), a0_lit + add), a0_lit + add)
            svd_inj_rows.append({"sample": name, "A0_added": add, "A0_total": r["A0"],
                                 "A0_recovered_added": r["A0"] - base["A0"], "A0_err": r["A0_err"],
                                 "angle_deg": r["angle_deg"], "s1_over_s2": r["s1_over_s2"]})
    svd_inj = pd.DataFrame(svd_inj_rows)
    val["svd_injection"] = svd_inj
    val["svd_direction_from"] = {}
    for name in svd_samples:
        rows = svd_inj[svd_inj["sample"] == name]
        ok = rows[rows["angle_deg"] < SVD_ANGLE_TOL_DEG]
        val["svd_direction_from"][name] = float(ok["A0_total"].min()) if len(ok) else np.nan
        for _, row in rows.iterrows():
            print('SVD, %s: A0 added %.2f -> total %.3f (recovered added %+.3f), angle to law %.2f deg, s1/s2 %.2f'
                  % (svd_labels[name], row["A0_added"], row["A0_total"], row["A0_recovered_added"],
                     row["angle_deg"], row["s1_over_s2"]))
        lim = val["svd_direction_from"][name]
        print('    -> %s: direction within %.0f deg of the law %s'
              % (svd_labels[name], SVD_ANGLE_TOL_DEG,
                 "from total A0 = %.2f mag" % lim if np.isfinite(lim) else "at none of the tested levels"))
    svd_inj.to_csv(out_dir / "validation_svd_injection.csv", index=False)

    # Bootstrap
    boot = {"mc_angle_deg": [], "rho_pc1_dust": [], "rho_dA0_dust": [],
            "svd_A0_all": [], "svd_angle_all": [], "svd_A0_fgk": [], "svd_angle_fgk": []}
    mS = finite_rows(S["t"], S["dust"])
    tS, dS = S.loc[mS, "t"].to_numpy(), S.loc[mS, "dust"].to_numpy()
    dust_ir = S_ir["dust"].to_numpy()
    Xb = pca_colour_matrix(brandner)
    for _ in range(n_bootstrap):
        ib = rng.integers(len(Xb), size=len(Xb))
        boot["mc_angle_deg"].append(angle_deg(pca_svd(Xb[ib])["V"][:, 0], PCA_THEORY))
        js = rng.integers(len(tS), size=len(tS))
        boot["rho_pc1_dust"].append(stats.spearmanr(tS[js], dS[js])[0])
        jr = rng.integers(len(dA0), size=len(dA0))
        boot["rho_dA0_dust"].append(stats.spearmanr(dA0[jr], dust_ir[jr])[0])
        for name, r in svd_runs.items():
            valid = np.where(np.isfinite(r["a0_i"]))[0]
            ik = rng.choice(valid, size=valid.size, replace=True)
            wm = robust_weighted_mean(r["a0_i"][ik], r["var_i"][ik], svd_clip_nsigma)
            Rb, Eb = r["R_all"][ik][wm["keep"]], r["E_all"][ik][wm["keep"]]
            boot[f"svd_A0_{name}"].append(wm["mean"])
            boot[f"svd_angle_{name}"].append(compare_vectors(svd_direction(Rb, Eb.mean(axis=0))["v1"],
                                                             Eb.mean(axis=0))["angle_deg"])
    val["bootstrap"] = {k: interval(v) for k, v in boot.items()}
    for k, b in val["bootstrap"].items():
        print('Bootstrap %-14s median %+.4f  68%% [%+.4f, %+.4f]  95%% [%+.4f, %+.4f]'
              % (k, b["median"], *b["68"], *b["95"]))
    pd.DataFrame(boot).to_csv(out_dir / "validation_bootstrap.csv", index=False)

    # Robustness on the mined (high-recall) and forest (high-precision) member sets
    for key, df_m, label in (("mined", M, "Mined members (HDBSCAN, high recall)"),
                             ("forest", F, "Forest members (high precision)")):
        mk = finite_rows(df_m["t"], df_m["teff"], df_m["dust"])
        val[key] = {"n": int(mk.sum()),
                    "rho_teff": float(stats.spearmanr(df_m.loc[mk, "t"], df_m.loc[mk, "teff"])[0]),
                    "rho_dust": float(stats.spearmanr(df_m.loc[mk, "t"], df_m.loc[mk, "dust"])[0])}
        print('%s, %d stars: rho(PC1, Teff) = %+.3f, rho(PC1, dust) = %+.3f (Brandner: %+.3f, %+.3f)'
              % (label, val[key]["n"], val[key]["rho_teff"], val[key]["rho_dust"], attr["rho_teff"], attr["rho_dust"]))


### FIGURES
# Membership in proper-motion space; HDBSCAN vs random forest (ROC curves and test-set confusion
# matrices) with SHAP for the membership forest; Gaia and 2MASS CMDs with the isochrone (A0 = 0, literature
# A0 and SVD A0) and a reddening vector; the CMD coloured by PC1 score; PC1 against Teff and dust;
# the null-test distribution; differential reddening on the sky with the dust map; SHAP
# (beeswarm, dependence, colours); injection-recovery; the SVD reddening direction; and an
# interactive 3D plot of the mean-centered PCA colour space with the dust-free temperature sequence.
# Colours are set in COLOURS (CONSTANTS); legends sit below the axes.

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "legend.fontsize": 10})


def save_figure(fig, name):
    fig.savefig(fig_dir / name, dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / Path(name).with_suffix(".pdf"), dpi=600, bbox_inches="tight")    # vector copy
    plt.close(fig)


def legend_below(ax, ncol=1, offset=-0.17):
    # Legend centred under the axes (outside the plotting box)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, offset), ncol=ncol, frameon=False)


C = COLOURS
print('\nFigures and summary:')

# Membership (zoomed on the Brandner members' proper motions: stars far outside are cut).
# HDBSCAN members (the wider cloud) in light blue, Brandner members (the tight core) in dark blue on top.
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.scatter(pool.loc[~pool["mined"], "pmra"], pool.loc[~pool["mined"], "pmdec"], s=3, c="0.8", label="Field")
ax.scatter(pool.loc[pool["mined"], "pmra"], pool.loc[pool["mined"], "pmdec"], s=14,
           facecolors=C["mined"], edgecolors="k", lw=0.35, label="HDBSCAN members")
ax.scatter(pool.loc[pool["in_brandner"], "pmra"], pool.loc[pool["in_brandner"], "pmdec"], s=14,
           facecolors=C["brandner"], edgecolors="k", lw=0.35, label="Brandner members")
pm_lims = []
for col in ("pmra", "pmdec"):
    lo, hi = np.nanpercentile(pool.loc[pool["in_brandner"], col], [membership_zoom_pct, 100 - membership_zoom_pct])
    pad = membership_zoom_pad * (hi - lo)
    pm_lims.append((lo - pad, hi + pad))
ax.set_xlim(*pm_lims[0]); ax.set_ylim(*pm_lims[1])
ax.set_xlabel("pmRA [mas/yr]"); ax.set_ylabel("pmDec [mas/yr]")
ax.set_title(f"Membership mining (precision {memb['precision']:.2f}, recall {memb['recall']:.2f})")
legend_below(ax, ncol=3, offset=-0.12)
save_figure(fig, "membership.png")

# Membership comparison: ROC curves and test-set confusion matrices for the two tuned models
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.2, 1, 1]})
member_style = {"HDBSCAN": C["hdbscan"], "Random forest": C["forest"]}
for model, m in member_cmp.items():
    fpr, tpr, _ = m["roc"]
    axes[0].plot(fpr, tpr, color=member_style[model], lw=2, label=f"{model} (AUC {m['auc']:.3f})")
axes[0].plot([0, 1], [0, 1], "--", color=C["reference"], lw=1, label="Chance")
axes[0].set_xlabel("False-positive rate"); axes[0].set_ylabel("True-positive rate (recall)")
axes[0].set_title("ROC curves, test set")
legend_below(axes[0], offset=-0.17)
for ax, (model, m) in zip(axes[1:], member_cmp.items()):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(cm, cmap="Blues")
    for (i, j), n in np.ndenumerate(cm):
        ax.text(j, i, f"{n:d}", ha="center", va="center", fontsize=13, color="white" if n > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Field", "Member"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Field", "Member"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Brandner label")
    ax.set_title(f"{model}\nprecision {m['precision']:.2f}, recall {m['recall']:.2f}, Kappa {m['kappa']:.2f}")
fig.tight_layout(w_pad=3)
save_figure(fig, "membership_comparison.png")

# SHAP for the membership forest: which astrometric input decides membership
plt.figure()
shap.plots.beeswarm(expl_memb, show=False, color_bar_label="Feature value")
plt.title("SHAP: contributions to each source's member probability")
save_figure(plt.gcf(), "shap_membership.png")

# Colour-magnitude diagrams: Gaia and 2MASS, with the isochrone at A0 = 0, at the literature A0
# and at the SVD A0 (FGK stars), and the direction a star moves for the given A0
def add_reddening_arrow(ax, dx, dy, label):
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = sorted(ax.get_ylim())
    x0 = x_lo + 0.08 * (x_hi - x_lo)
    y0 = y_hi - 0.10 * (y_hi - y_lo) - dy
    ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=C["arrow"], lw=2, mutation_scale=15))
    ax.text(x0, y0 - 0.03 * (y_hi - y_lo), label, color=C["arrow"], fontsize=10, va="bottom")


iso_bprp0 = iso_band(iso, "BP") - iso_band(iso, "RP")
iso_lines = [(0.0, "--", C["reference"], "Isochrone, $A_0 = 0$"),
             (a0_lit, "-", C["temperature"], f"Isochrone, literature $A_0 = {a0_lit:.2f}$"),
             (svd_runs["fgk"]["A0"], "-", C["fgk"], f"Isochrone, SVD $A_0 = {svd_runs['fgk']['A0']:.2f}$ (FGK)")]
mk_ir = S_ir["Ks"] - dist_modulus(S_ir["dist_pc"])
fig, axes = plt.subplots(1, 2, figsize=(13, 7))
for ax, x, y, iso_x0, iso_y0, bx, by in (
        (axes[0], S_ir["BP"] - S_ir["RP"], S_ir["MG"], iso_bprp0, iso_band(iso, "G"), ("BP", "RP"), "G"),
        (axes[1], S_ir["J"] - S_ir["Ks"], mk_ir, iso_band(iso, "J") - iso_band(iso, "Ks"), iso_band(iso, "Ks"), ("J", "Ks"), "Ks")):
    for a0, ls, colour, label in iso_lines:
        k = band_k(max(a0, 0.01), iso_bprp0, [bx[0], bx[1], by])
        ax.plot(iso_x0 + (k[:, 0] - k[:, 1]) * a0, iso_y0 + k[:, 2] * a0, ls, c=colour, lw=1.6, zorder=3, label=label)
    ax.scatter(x, y, s=16, facecolors=(0.85, 0.85, 0.85, 0.3), edgecolors=(0.45, 0.45, 0.45, 0.6), linewidths=0.35,
               zorder=1, label="Members (sample S_ir)")        # light, drawn under everything else
    out = S_ir["outlier"].to_numpy()
    ax.scatter(x[out], y[out], s=45, marker="x", c=C["outlier"], lw=1.4, zorder=4, label="Outlier")
    ax.set_xlim(np.nanmin(x) - 0.15, np.nanmax(x) + 0.15)
    ax.set_ylim(np.nanmax(y) + 0.6, np.nanmin(y) - 0.6)
kv = band_k(0.5, np.nanpercentile(S_ir["BP"] - S_ir["RP"], 10), ["BP", "G", "RP"])[0]
add_reddening_arrow(axes[0], (kv[0] - kv[2]) * 0.5, kv[1] * 0.5, "$A_0 = 0.5$ mag")
kj, kk_ = band_k(0.5, 0.5, ["J", "Ks"])[0]
add_reddening_arrow(axes[1], (kj - kk_) * 2.0, kk_ * 2.0, "$A_0 = 2$ mag")
axes[0].set_xlabel(r"$G_\mathrm{BP} - G_\mathrm{RP}$ [mag]"); axes[0].set_ylabel("$M_G$ [mag]")
axes[0].set_title("Pleiades Gaia CMD")
axes[1].set_xlabel(r"$J - K_\mathrm{s}$ [mag]"); axes[1].set_ylabel(r"$M_{K_\mathrm{s}}$ [mag]")
axes[1].set_title("Pleiades 2MASS CMD")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False)
fig.tight_layout(w_pad=4)
save_figure(fig, "cmd.png")

# CMD coloured by PC1 score
fig, ax = plt.subplots(figsize=(6.5, 7))
lim = np.nanpercentile(np.abs(S["t"]), 98)
sc = ax.scatter(S["BP"] - S["RP"], S["MG"], c=S["t"], cmap="PuOr", vmin=-lim, vmax=lim, s=8)
ax.plot(iso_band(iso, "BP") - iso_band(iso, "RP"), iso_band(iso, "G"), c=C["temperature"], lw=1.2,
        label="Isochrone, $A_0 = 0$ (temperature sequence)")
ax.set_xlim(np.nanmin(S["BP"] - S["RP"]) - 0.15, np.nanmax(S["BP"] - S["RP"]) + 0.15)
ax.set_ylim(np.nanmax(S["MG"]) + 0.6, np.nanmin(S["MG"]) - 0.6)
fig.colorbar(sc, ax=ax, label="Mean-centered PCA: PC1 score")
ax.set_xlabel(r"$G_\mathrm{BP} - G_\mathrm{RP}$ [mag]"); ax.set_ylabel("$M_G$ [mag]")
ax.set_title("Mean-centered PC1 score across the Pleiades CMD")
legend_below(ax, offset=-0.1)
save_figure(fig, "cmd_pc1.png")

# PC1 against Teff and dust
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
axes[0].scatter(S["teff"], S["t"], s=6, c=C["temperature"])
axes[0].set_xlabel(r"$T_\mathrm{eff}$, GSP-Phot [K]"); axes[0].set_ylabel("Mean-centered PC1 score")
axes[0].set_title(f"Temperature: Spearman $\\rho$ = {attr['rho_teff']:+.2f}")
axes[1].scatter(S["dust"], S["t"], s=6, c=C["dust"])
axes[1].set_xlabel(f"Dust map ({dust_column}) [map units]")
axes[1].set_title(f"Dust: Spearman $\\rho$ = {attr['rho_dust']:+.2f}")
fig.tight_layout(w_pad=3)
save_figure(fig, "pc1_vs_teff_and_dust.png")

# Null test
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(null_angles, bins=40, color=C["reference"], edgecolor="white", label="Dust-free synthetic clusters")
ax.axvline(mc_cmp["angle_deg"], color=C["observed"], lw=2.5, label=f"Observed {mc_cmp['angle_deg']:.3f}°")
ax.set_xlabel("Angle between PC1 and the reddening vector [°]"); ax.set_ylabel("Synthetic clusters")
ax.set_title("Null test: the angle temperature alone produces")
legend_below(ax, ncol=2)
save_figure(fig, "null_test.png")

# Differential reddening on the sky, the dust map and the residual-PCA spectrum
fig, axes = plt.subplots(2, 2, figsize=(14, 12.5), layout="constrained")
vlim = np.nanpercentile(np.abs(dA0), 95)
panels = [(axes[0, 0], S_ir["differential_A0"], "RdBu_r", (-vlim, vlim), "Differential $A_0$ [mag]",
           f"Differential $A_0$ per star\nRMS {cpca['sigma_differential_A0']:.3f} mag"),
          (axes[0, 1], S_ir["neighbour_mean_differential_A0"], "RdBu_r", (-vlim / 2, vlim / 2),
           f"Mean of {spatial_k} nearest neighbours [mag]",
           f"Smoothed over {spatial_k} nearest neighbours\n$r$ = {spatial_main['r']:+.2f}, $p$ = {spatial_main['p_value']:.3g}"),
          (axes[1, 0], S_ir["dust"], "Blues", (None, None), "Dust map [map units]",
           f"Edenhofer et al. (2024) dust map\n$\\rho$(smoothed differential $A_0$, dust) = {rho_smooth_dust:+.2f}")]
for ax, col, cmap, (lo, hi), cbar, title in panels:
    sc = ax.scatter(S_ir["ra"], S_ir["dec"], c=col, cmap=cmap, vmin=lo, vmax=hi, s=18, edgecolors="0.4", linewidths=0.3)
    fig.colorbar(sc, ax=ax, label=cbar, shrink=0.85)
    ax.set_title(title); ax.invert_xaxis()
    ax.set_xlabel("RA [°]"); ax.set_ylabel("Dec [°]")
    ax.set_aspect(1.0 / np.cos(np.radians(np.median(S_ir["dec"]))), adjustable="datalim")
ax = axes[1, 1]
pcs = np.arange(1, cpca["var_frac"].size + 1)
ax.bar(pcs, 100 * cpca["var_frac"], color="0.55", width=0.7, label="Observed residuals")
ax.axhline(100 * cpca["var_frac1_noise_95pct"], color="tab:red", ls="--", lw=1.2,
           label="PC1 share from noise alone (95th percentile)")
ax.set_xticks(pcs); ax.set_xlabel("Principal component (sequence-subtracted residuals)")
ax.set_ylabel("Share of star-to-star variance [%]")
ax.set_title(f"Residual PCA spectrum\nPC1 is {cpca['angle_deg']:.0f}° from the dust direction")
legend_below(ax, offset=-0.12)
save_figure(fig, "differential_reddening.png")

# SHAP: beeswarm and dependence for the PC1 model
if expl_pc1 is not None:
    plt.figure()
    shap.plots.beeswarm(expl_pc1, show=False, color_bar_label="Feature value")
    plt.title("SHAP: contributions to each star's mean-centered PC1 score")
    save_figure(plt.gcf(), "shap_pc1_beeswarm.png")

    # Each panel has its own y-axis: dust's contributions are about 100x smaller than temperature's,
    # so a shared axis would flatten them into a line
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, j, colour in [(axes[0], 0, C["shap_temperature"]), (axes[1], 1, C["shap_dust"])]:
        ax.scatter(expl_pc1.data[:, j], expl_pc1.values[:, j], s=8, c=colour, edgecolors="0.2", linewidths=0.2)
        ax.axhline(0, color=C["reference"], lw=0.8)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        ax.set_xlabel(names8[j]); ax.set_ylabel("Contribution to PC1 score")
        ax.set_title(f"SHAP value for {names8[j]}")
    fig.tight_layout(w_pad=4)
    save_figure(fig, "shap_pc1_dependence.png")

# SHAP: which colours carry temperature and dust (only models with skill get a panel; a model
# without skill is reported in the summary instead)
panels = [(key, colour, unit_label) for key, colour, unit_label in
          [("teff_raw", C["temperature"], "K"), ("dust_raw", C["dust"], "map units"),
           ("dust_residual", C["dust"], "map units")] if shap_models[key]["expl"] is not None]
if panels:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (key, colour, unit_label) in zip(axes, panels):
        out, expl, label = shap_models[key]["result"], shap_models[key]["expl"], shap_models[key]["label"]
        ax.barh(cnames, np.abs(expl.values).mean(axis=0), color=colour, height=0.6)
        ax.set_xlabel(f"Mean |SHAP value| [{unit_label}]")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 4), useMathText=True)
        ax.set_title(f"{label[0].upper() + label[1:]}\nCV $R^2$ = {out['cv_r2']:.2f}")
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2)
    save_figure(fig, "shap_colours.png")
else:
    print('    no colour model has skill: shap_colours.png not made')

# Injection-recovery
if val:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(inj["injected_rms"], 100 * inj["detected_frac"], "o-", color=C["recovery"], label="Detection rate")
    axes[0].axhline(90, color=C["reference"], ls="--", lw=1.2, label="90% detection")
    axes[0].set_xlabel("Injected differential $A_0$ rms [mag]"); axes[0].set_ylabel(f"Runs detected (p < {DETECT_P}) [%]")
    axes[0].set_title("Spatial detection")
    legend_below(axes[0], ncol=2)
    axes[1].plot(inj["injected_rms"], inj["recovered_sigma"], "o-", color=C["recovery"], label="Recovered rms")
    axes[1].plot(inj["injected_rms"], inj["injected_rms"], "--", color=C["data"], lw=1, label="Injected rms")
    axes[1].set_xlabel("Injected differential $A_0$ rms [mag]"); axes[1].set_ylabel("rms differential $A_0$ [mag]")
    axes[1].set_title("Recovered amount, including existing differential dust")
    legend_below(axes[1], ncol=2)
    fig.suptitle("Injection-recovery of patchy dust")
    fig.tight_layout(w_pad=4)
    save_figure(fig, "injection_recovery.png")

# SVD: empirical reddening direction vs the law, and the uniform-dust injection
svd_style = {"all": ("o", C["all"]), "fgk": ("s", C["fgk"])}
n_panels = 3 if val else 1
fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.8), squeeze=False)
axes = axes[0]
cx = np.arange(len(cnames))
ax = axes[0]
ax.plot(cx, unit(svd_runs["all"]["ebar"]), "-", marker="_", ms=14, color=C["law"], lw=1.5, label="Gaia EDR3 + IR law")
for name, r in svd_runs.items():
    mk, colour = svd_style[name]
    ax.plot(cx + (-0.1 if name == "all" else 0.1), r["v1"], mk, color=colour, mfc="none" if name == "fgk" else colour,
            label=f"SVD $\\mathbf{{v}}_1$, {svd_labels[name]} ({r['angle_deg']:.1f}°)")
ax.set_xticks(cx); ax.set_xticklabels(cnames, rotation=45)
ax.set_ylabel("Unit-vector component"); ax.set_title("Reddening direction from the SVD")
legend_below(ax, offset=-0.28)
if val:
    for name in svd_runs:
        mk, colour = svd_style[name]
        rows = svd_inj[svd_inj["sample"] == name]
        axes[1].errorbar(rows["A0_added"], rows["A0_recovered_added"], yerr=rows["A0_err"], fmt=mk + "-",
                         color=colour, capsize=3, label=svd_labels[name])
        axes[2].plot(rows["A0_total"], rows["angle_deg"], mk + "-", color=colour, label=svd_labels[name])
    lim_add = [0, max(svd_inject_a0) * 1.05]
    axes[1].plot(lim_add, lim_add, "--", color=C["data"], lw=1, label="Perfect recovery")
    axes[1].set_xlabel("Uniform $A_0$ added [mag]"); axes[1].set_ylabel("Recovered increase in $A_0$ [mag]")
    axes[1].set_title("Amount")
    legend_below(axes[1], offset=-0.2)
    axes[2].axhline(SVD_ANGLE_TOL_DEG, color=C["reference"], ls="--", lw=1.2, label=f"{SVD_ANGLE_TOL_DEG:.0f}° limit")
    axes[2].set_xlabel("Total cluster $A_0$ [mag]"); axes[2].set_ylabel("Angle between $\\mathbf{v}_1$ and the law [°]")
    axes[2].set_title("Direction")
    legend_below(axes[2], offset=-0.2)
fig.tight_layout(w_pad=3)
save_figure(fig, "svd_reddening.png")

# Interactive 3D plot of the mean-centered PCA colour space. The dust-free isochrone (temperature alone)
# and a dust-free synthetic cluster from the null test run along the same line as PC1 and the
# reddening vector: that is why PC1's alignment does not show that reddening was recovered.
X3 = pca_colour_matrix(S)
fig3d = go.Figure(go.Scatter3d(x=X3[:, 0], y=X3[:, 1], z=X3[:, 2], mode="markers", name="Brandner members",
                               marker=dict(size=2.5, color=S["teff"], colorscale="RdYlBu",
                                           colorbar=dict(title="T<sub>eff</sub> [K]", len=0.7, thickness=15,
                                                         x=1.0, xanchor="left", y=0.5))))
g_iso = iso_band(iso, "G")
on_seq = (g_iso >= mg_members[0]) & (g_iso <= mg_members[1])
k_iso = band_k(a0_lit, iso_bprp0[on_seq], ["BP", "G", "RP"])
iso_df = pd.DataFrame({b: iso_band(iso, b)[on_seq] + k_iso[:, j] * a0_lit for j, b in enumerate(["BP", "G", "RP"])})
Xi = pca_colour_matrix(iso_df)
fig3d.add_trace(go.Scatter3d(x=Xi[:, 0], y=Xi[:, 1], z=Xi[:, 2], mode="lines", line=dict(width=5, color=C["temperature"]),
                             name="Isochrone: temperature sequence, no dust spread"))
Xs = pca_colour_matrix(syn) + (mc["mean"] - pca_colour_matrix(syn).mean(axis=0))   # last null-test cluster, same centre
fig3d.add_trace(go.Scatter3d(x=Xs[:, 0], y=Xs[:, 1], z=Xs[:, 2], mode="markers", visible="legendonly",
                             marker=dict(size=2, color="grey"), name="Dust-free synthetic cluster (null test)"))
span = np.ptp(X3[:, 0]) / 2
for vec, name, colour, dash in [(mc["V"][:, 0], "PC1 (mean-centered PCA)", "black", "solid"),
                                (PCA_THEORY, "Reddening vector (Gaia law)", C["dust"], "dash")]:
    a, b = mc["mean"] - span * unit(vec), mc["mean"] + span * unit(vec)
    fig3d.add_trace(go.Scatter3d(x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]], mode="lines",
                                 line=dict(width=6, color=colour, dash=dash), name=name))
fig3d.update_layout(
    title=dict(text="Mean-centered PCA: PC1 follows the temperature sequence", x=0.5),
    scene=dict(xaxis_title="BP-RP [mag]", yaxis_title="BP-G [mag]", zaxis_title="G-RP [mag]"),
    legend=dict(x=0.0, xanchor="left", y=0.92, yanchor="top", bgcolor="rgba(255,255,255,0.85)"),
    margin=dict(l=0, r=80, t=70, b=120), height=820,
    annotations=[dict(
        text=(f"PC1 is {mc_cmp['angle_deg']:.2f}° from the reddening vector (red), but the dust-free isochrone (blue) runs along "
              f"the same line:<br>in these colours, cooler and dustier move a star almost the same way. Dust-free "
              f"synthetic clusters (click in the legend)<br>give PC1 within {null['p2_5_p97_5_deg'][0]:.2f}°-"
              f"{null['p2_5_p97_5_deg'][1]:.2f}° of the reddening vector, so the alignment does not require dust."),
        xref="paper", yref="paper", x=0.0, y=-0.02, xanchor="left", yanchor="top",
        align="left", showarrow=False, font=dict(size=12))])
fig3d.write_html(fig_dir / "colour_space_3d.html", include_plotlyjs="cdn")

# Per-star tables
S_ir.to_csv(out_dir / "differential_A0_per_star.csv", index=False)
S[["source_id", "ra", "dec", "G", "BP", "RP", "MG", "teff", "dust", "t", "t2"]].to_csv(
    out_dir / "pc1_scores_per_star.csv", index=False)
pool["hdbscan_tuned"], pool["test_set"] = hdb_mask, np.isin(np.arange(len(pool)), idx_test)
pool[["source_id", "pmra", "pmdec", "parallax", "ruwe", "binary_flag", "in_brandner", "mined", "hdbscan_tuned",
      "rf_member", "test_set"]].to_csv(
    out_dir / "membership.csv", index=False)


### SUMMARY
# Plain-text summary of every headline number, printed and saved as output/summary.txt.

def fmt(x, spec=".3f", missing="-"):
    # Format number, or `missing` for None / NaN
    try:
        return missing if x is None or not np.isfinite(float(x)) else format(float(x), spec)
    except (TypeError, ValueError):
        return missing


def add_heading(lines, title):
    lines.extend(["", title, "-" * len(title)])


def add_line(lines, label, text, unit=""):
    lines.append(f"  {label:<40}{text}" + (f" {unit}" if unit else ""))


def boot68(key, spec="+.3f"):
    # Bootstrap 68% interval of `key`, or "-" if the validation was not run
    b = val.get("bootstrap", {}).get(key)
    return f"{fmt(b['68'][0], spec)} to {fmt(b['68'][1], spec)}" if b else "-"


n_after = cut_log.set_index("name")["n_after"]
summary = ["PLEIADES REDDENING VALIDATION - SUMMARY"]

add_heading(summary, "Data")
add_line(summary, "Brandner members (PCA input)", len(brandner))
add_line(summary, "Gaia DR3 cone sources", len(cone))
add_line(summary, "after RUWE and flux-excess cuts", n_after.get("flux_excess", "-"))
add_line(summary, "after infrared cuts", n_after.get("wise_clean", "-"))
add_line(summary, "sample S (members, Gaia-clean)", n_after.get("sample_S", "-"))
add_line(summary, "sample S_ir (+ infrared, dust map)", n_after.get("sample_S_ir", "-"))

add_heading(summary, "Membership mining (HDBSCAN)")
add_line(summary, "mined members", memb["n_mined"])
add_line(summary, "precision / recall vs Brandner", f"{fmt(memb['precision'])} / {fmt(memb['recall'])}")
add_line(summary, "extra members with a binary flag", f"{memb['extra_binary_flag']} of {memb['fp']}")

add_heading(summary, "Membership: HDBSCAN vs random forest (test set)")
for model, m in member_cmp.items():
    add_line(summary, f"{model} precision / recall / F1", f"{fmt(m['precision'])} / {fmt(m['recall'])} / {fmt(m['f1'])}")
    add_line(summary, "  Kappa / AUC", f"{fmt(m['kappa'])} / {fmt(m['auc'])}")
    add_line(summary, "  false positives with a binary flag", f"{m['fp_binary_flag']} of {m['fp']}")
add_line(summary, "HDBSCAN tuned parameters", ", ".join(f"{k} = {v}" for k, v in hdb_best.items()))
add_line(summary, "forest tuned parameters", ", ".join(f"{k} = {v}" for k, v in rf_search.best_params_.items()))
add_line(summary, "top membership input (SHAP)", max(memb_share, key=memb_share.get))

add_heading(summary, "Mean-centered PCA")
add_line(summary, "PC1 angle to reddening vector", fmt(mc_cmp["angle_deg"]), "deg")
add_line(summary, "  bootstrap 68%", boot68("mc_angle_deg", ".3f"), "deg")
add_line(summary, "variances (covariance eigenvalues)", ", ".join(fmt(v, ".4g") for v in mc["var"]))

add_heading(summary, "What does PC1 measure?")
add_line(summary, "rho(PC1, Teff)", fmt(attr["rho_teff"], "+.3f"))
add_line(summary, "rho(PC1, dust map)", fmt(attr["rho_dust"], "+.3f"))
add_line(summary, "  bootstrap 68%", boot68("rho_pc1_dust"))
add_line(summary, "partial rho dust | Teff", f"{fmt(attr['partial_dust'], '+.3f')} (p = {fmt(attr['p_dust'], '.4f')})")
if rf_pc1 is not None:
    for name in names8:
        add_line(summary, f"SHAP variance share: {name}", fmt(100 * shap_pc1["share_variance"][name], ".2f"), "%")
    add_line(summary, "dust beats the noise control", "yes" if shap_pc1["dust_beats_noise"] else "no")
    add_line(summary, "PC1 model CV R^2 (default / tuned)", f"{fmt(pc1_default_r2, '.4f')} / {fmt(shap_pc1['cv_r2'], '.4f')}")
    add_line(summary, "SHAP additivity max error", fmt(shap_pc1["additivity_max_error"], ".1e"))
add_line(summary, "null test: dust-free angle (95%)", f"{fmt(null['p2_5_p97_5_deg'][0])} - {fmt(null['p2_5_p97_5_deg'][1])}", "deg")
add_line(summary, "  null runs at or below observed", fmt(100 * null["frac_at_or_below_observed"], ".1f"), "%")
add_line(summary, "temperature vs reddening, Gaia only", fmt(degen["gaia_only"]["median_deg"], ".1f"), "deg")
add_line(summary, "temperature vs reddening, all bands", fmt(degen["all_bands"]["median_deg"], ".1f"), "deg")

add_heading(summary, "Which colours carry each signal (SHAP)")
for key in ("teff_raw", "dust_raw", "dust_residual"):
    out = shap_models[key]["result"]
    top = max(out["share_mean_abs"], key=out["share_mean_abs"].get) if out["skill"] else "none (no skill)"
    add_line(summary, shap_models[key]["label"], f"CV R^2 = {fmt(out['cv_r2'], '+.3f')}; top colour {top}")

add_heading(summary, "Differential reddening (temperature sequence removed)")
add_line(summary, "residual PC1 angle to dust direction", fmt(cpca["angle_deg"], ".1f"), "deg")
add_line(summary, "  dust direction? (vs noise)", "yes" if cpca["aligned"] else "no")
add_line(summary, "rms differential A0", fmt(cpca["sigma_differential_A0"]), "mag")
add_line(summary, "rho(differential A0, dust map)", f"{fmt(rho_dA0_dust, '+.3f')} (p = {fmt(p_dA0_dust, '.4f')})")
add_line(summary, "  bootstrap 68%", boot68("rho_dA0_dust"))
add_line(summary, f"spatial coherence r (k = {spatial_k})",
         f"{fmt(spatial_main['r'], '+.3f')} (p = {fmt(spatial_main['p_value'], '.4f')})")
add_line(summary, "coherent (patchy-dust) rms", fmt(spatial_main["coherent_rms"]) if spatial_main["p_value"] < DETECT_P
         else "< " + fmt(spatial_main["coherent_rms_limit95"]), "mag")
add_line(summary, "smoothed differential A0 vs dust map", fmt(rho_smooth_dust, "+.3f"))

add_heading(summary, "SVD of isochrone residuals (uniform reddening)")
for name, r in svd_runs.items():
    add_line(summary, f"A0, {svd_labels[name]}", f"{fmt(r['A0'], '.4f')} +/- {fmt(r['A0_err'], '.4f')}", "mag")
    add_line(summary, "  bootstrap 68%", boot68(f"svd_A0_{name}", ".4f"), "mag")
    add_line(summary, "  angle v1 to law", fmt(r["angle_deg"], ".2f"), "deg")
    add_line(summary, "  bootstrap 68%", boot68(f"svd_angle_{name}", ".2f"), "deg")
    add_line(summary, "  s1/s2 / stars used", f"{fmt(r['s1_over_s2'], '.2f')} / {r['n_used']} of {r['n_total']}")
add_line(summary, "literature A0", fmt(a0_lit, ".2f"), "mag")
if val:
    for name in svd_runs:
        lim = val["svd_direction_from"][name]
        add_line(summary, f"direction recovered ({name}) from A0", fmt(lim, ".2f") if np.isfinite(lim)
                 else f"> {svd_runs[name]['A0'] + max(svd_inject_a0):.2f}", f"mag (within {SVD_ANGLE_TOL_DEG:.0f} deg)")

add_heading(summary, "Validation")
if not val:
    summary.append("  not run (run_validation = False)")
else:
    add_line(summary, f"uniform A0 = {uniform_inject_a0}: PC1 shift", fmt(val["uniform"]["pc1_shift_deg"]), "deg")
    add_line(summary, "patchy-dust detection limit (90%)", fmt(val["detection_limit"], ".2f")
             if np.isfinite(val["detection_limit"]) else f"> {max(inject_rms):.2f}", "mag rms")
    add_line(summary, "mined members rho(PC1, Teff / dust)",
             f"{fmt(val['mined']['rho_teff'], '+.3f')} / {fmt(val['mined']['rho_dust'], '+.3f')}")
    add_line(summary, "forest members rho(PC1, Teff / dust)",
             f"{fmt(val['forest']['rho_teff'], '+.3f')} / {fmt(val['forest']['rho_dust'], '+.3f')}")

add_heading(summary, "Notes")
summary.append("  * Dust-map values are in the map's own units; correlations and SHAP shares do not depend on them.")
summary.append("  * The Gaia law is clipped at (BP-RP)0 = 2.5; redder members use the edge value.")
summary.append("  * The differential analysis uses an empirical (LOWESS) sequence, so isochrone mismatch for")
summary.append("    the Pleiades' young K/M dwarfs does not enter; the uniform A0 is measured by the SVD instead.")
summary.append("  * SHAP values are interpreted only for models with cross-validated R^2 >= %.2f." % shap_min_r2)
summary.append("  * Brandner's list leaves out binaries, so some membership 'false positives' are real members.")

(out_dir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
print('')
for line in summary:
    print(line)