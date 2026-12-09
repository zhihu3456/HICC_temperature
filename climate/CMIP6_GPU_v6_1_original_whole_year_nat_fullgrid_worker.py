

# ==============================================================================# ============================================================
# CACHE / TEMP ON NETWORK DRIVE
# Must be set before importing cupy/matplotlib.
# ============================================================

import os
from pathlib import Path

# Use an explicitly supplied writable cache directory when available.
# Otherwise default to a project-local cache under the current working
# directory. The launcher starts workers with cwd=PROJECT_ROOT.
CACHE_ROOT = Path(
    os.environ.get(
        "BASD_CACHE_ROOT",
        str(Path.cwd() / "_python_cache")
    )
).resolve()

CACHE_WORKER_TAG = os.environ.get(
    "BASD_WORKER_TAG",
    "main"
)

CACHE_DIRS = {
    "cupy": CACHE_ROOT / "cupy" / CACHE_WORKER_TAG,
    "xdg": CACHE_ROOT / "xdg" / CACHE_WORKER_TAG,
    "tmp": CACHE_ROOT / "tmp" / CACHE_WORKER_TAG,
    "matplotlib": CACHE_ROOT / "matplotlib" / CACHE_WORKER_TAG,
    "numba": CACHE_ROOT / "numba" / CACHE_WORKER_TAG,
    "joblib": CACHE_ROOT / "joblib" / CACHE_WORKER_TAG,
}

for d in CACHE_DIRS.values():
    d.mkdir(
        parents=True,
        exist_ok=True
    )

os.environ["CUPY_CACHE_DIR"] = str(
    CACHE_DIRS["cupy"]
)

os.environ["XDG_CACHE_HOME"] = str(
    CACHE_DIRS["xdg"]
)

os.environ["TMPDIR"] = str(
    CACHE_DIRS["tmp"]
)

os.environ["TEMP"] = str(
    CACHE_DIRS["tmp"]
)

os.environ["TMP"] = str(
    CACHE_DIRS["tmp"]
)

os.environ["MPLCONFIGDIR"] = str(
    CACHE_DIRS["matplotlib"]
)

os.environ["NUMBA_CACHE_DIR"] = str(
    CACHE_DIRS["numba"]
)

os.environ["JOBLIB_TEMP_FOLDER"] = str(
    CACHE_DIRS["joblib"]
)

print("Cache root:", CACHE_ROOT)

# ============================================================
# IMPORTS
# ============================================================

import gc
import json
import re
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import scipy.stats

from netCDF4 import Dataset, num2date

import cupy as cp

try:
    import cupyx.scipy.special as cpspecial
    HAVE_CUPYX_SPECIAL = True
except Exception as e:
    HAVE_CUPYX_SPECIAL = False
    print(
        "cupyx.scipy.special unavailable:",
        e
    )

from ibicus.debias import ISIMIP
from ibicus.utils import (
    RunningWindowOverDaysOfYear,
    get_mask_for_unique_subarray,
)

print("Imports complete.")

# ============================================================
# USER SETTINGS
# ============================================================

ROOT = Path(".")

ERA5_DIR = (
    ROOT
    / "era5_0.5deg"
)

CMIP_BASE = (
    ROOT
    / "tas_1980_2100"
)

OUTPUT_ROOT=Path(os.environ.get('BASD_OUTPUT_ROOT',str(CMIP_BASE/'_BASD_v6_1_whole_year_nat_fullgrid'))).resolve()

COMMON_CACHE = (
    CMIP_BASE
    / "_bias_adjustment_common_gpu_v3"
)

PROGRESS_DIR = (
    OUTPUT_ROOT
    / "_progress"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

COMMON_CACHE.mkdir(
    parents=True,
    exist_ok=True
)

PROGRESS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# Ten models
# ------------------------------------------------------------

ALL_MODELS = [
    "ACCESS-CM2",
    "FGOALS-g3",
    "ACCESS-ESM1-5",
    "CanESM5",
    "MRI-ESM2-0",
    "IPSL-CM6A-LR",
    "MIROC6",
    "GFDL-ESM4",
    "NorESM2-LM",
    "BCC-CSM2-MR",
]

_model_env = os.environ.get("BASD_MODELS", "").strip()

if 'BASD_MODELS' in os.environ and not _model_env:
    raise ValueError('Empty model group must not launch a worker')
if _model_env:
    MODELS = [
        x.strip()
        for x in _model_env.split(",")
        if x.strip()
    ]
else:
    MODELS = ALL_MODELS.copy()

unknown_models = sorted(
    set(MODELS) - set(ALL_MODELS)
)

if unknown_models:
    raise ValueError(
        f"Unknown BASD_MODELS: {unknown_models}"
    )

SCENARIOS = [
    "ssp126",
    "ssp245",
    "ssp370",
]


# ------------------------------------------------------------
# Training and application periods
# ------------------------------------------------------------

TRAIN_START = 2000
TRAIN_END = 2014

HISTNAT_START = 2000
HISTNAT_END = 2020

# One continuous SSP application; no 2044/2073 keep boundaries.
PSEUDO_YEAR_SEED=int(os.environ.get('BASD_PSEUDO_YEAR_SEED','20260923'))
MAX_ENCODING_ERROR_C=0.001
QC_SAMPLE_CELLS=int(os.environ.get('BASD_QC_SAMPLE_CELLS','128'))



# ------------------------------------------------------------
# GPU
# ------------------------------------------------------------

# Each worker is launched with CUDA_VISIBLE_DEVICES=<physical GPU>.
# Therefore the selected physical GPU is local device 0 inside the worker.
GPU_ID = 0

PHYSICAL_GPU_ID = os.environ.get(
    "BASD_PHYSICAL_GPU",
    os.environ.get("CUDA_VISIBLE_DEVICES", "0")
)

WORKER_TAG = os.environ.get(
    "BASD_WORKER_TAG",
    f"gpu{PHYSICAL_GPU_ID}"
)

# Requested global latitude block.
LAT_BLOCK = int(
    os.environ.get(
        "BASD_LAT_BLOCK",
        "30"
    )
)

# Internal column batching prevents a full 360-row block from exceeding
# A40 memory during 36-year float64 BASD application windows.
GPU_CELL_BATCH = int(
    os.environ.get(
        "BASD_GPU_CELL_BATCH",
        "2048"
    )
)

# Keep float64 because this is what was validated against ibicus.
GPU_DTYPE = cp.float64

PREPARE_CACHE_ONLY = (
    os.environ.get(
        "BASD_PREPARE_CACHE_ONLY",
        "0"
    )
    == "1"
)

WRITE_PSEUDO_NAT = True

PSEUDO_NAT_START = 2021

# Do not touch ERA5-missing cells.
ONLY_ERA5_VALID = True

# Resume from .done blocks.
RESUME = True

# If True, deletes one model's existing GPU output before re-running.
RESET_MODEL_OUTPUT = False


# ------------------------------------------------------------
# GPU init
# ------------------------------------------------------------

# ERA5 cache preparation is CPU-only.  Do not create a CUDA
# context or compile CuPy kernels in prepare-only mode.
if PREPARE_CACHE_ONLY:
    print("Prepare-only mode: skipping CUDA device initialization.")
    print("Physical GPU env:", PHYSICAL_GPU_ID)
    print("Worker tag:", WORKER_TAG)
    print("Models:", MODELS)
    print("LAT_BLOCK:", LAT_BLOCK)
    print("GPU_CELL_BATCH:", GPU_CELL_BATCH)
else:
    cp.cuda.Device(
        GPU_ID
    ).use()

    props = cp.cuda.runtime.getDeviceProperties(
        GPU_ID
    )

    gpu_name = props["name"]

    if isinstance(
        gpu_name,
        bytes
    ):
        gpu_name = gpu_name.decode()

    print("GPU:", gpu_name)
    print(
        "GPU memory GiB:",
        props["totalGlobalMem"] / 1024**3
    )
    print("Physical GPU:", PHYSICAL_GPU_ID)
    print("Worker tag:", WORKER_TAG)
    print("Models:", MODELS)
    print("LAT_BLOCK:", LAT_BLOCK)
    print("GPU_CELL_BATCH:", GPU_CELL_BATCH)

    x_test = cp.arange(
        1000,
        dtype=cp.float32
    )

    print(
        "GPU warmup:",
        float(
            x_test.sum().get()
        )
    )

REF = ISIMIP.from_variable(
    "tas",
    running_window_mode=True,
    running_window_length=31,
    running_window_step_length=1,
    event_likelihood_adjustment=False,
)

print(
    "trend_preservation_method:",
    REF.trend_preservation_method
)

print(
    "detrending:",
    REF.detrending
)

print(
    "detrending_with_significance_test:",
    REF.detrending_with_significance_test
)

print(
    "KS:",
    REF.ks_test_for_goodness_of_cdf_fit
)

print(
    "KS threshold:",
    REF.ks_fit_threshold
)

print(
    "ECDF:",
    REF.ecdf_method
)

print(
    "IECDF:",
    REF.iecdf_method
)

# ============================================================
# STEP 3
# ============================================================

def gpu_two_sided_t_pvalue(
    tstat,
    df
):
    if (
        HAVE_CUPYX_SPECIAL
        and
        hasattr(
            cpspecial,
            "stdtr"
        )
    ):
        return (
            2.0
            *
            cpspecial.stdtr(
                df,
                -cp.abs(
                    tstat
                )
            )
        )

    # Fallback transfers only one p-value per cell,
    # not the daily matrix.
    t_cpu = cp.asnumpy(
        tstat
    )

    p_cpu = (
        2.0
        *
        scipy.stats.t.sf(
            np.abs(
                t_cpu
            ),
            df
        )
    )

    return cp.asarray(
        p_cpu
    )


def detrend_significance_gpu(
    x,
    years,
    significance_test=True
):
    unique_years = np.unique(
        years
    ).astype(
        np.float64
    )

    n_year = len(
        unique_years
    )

    if n_year < 2:
        return (
            x.copy(),
            cp.zeros_like(
                x
            )
        )

    annual = []

    for y in unique_years:
        idx = np.where(
            years
            ==
            int(
                y
            )
        )[0]

        annual.append(
            cp.mean(
                x[
                    idx,
                    :
                ],
                axis=0
            )
        )

    annual = cp.stack(
        annual,
        axis=0
    )

    xyear = cp.asarray(
        unique_years,
        dtype=x.dtype
    )

    xbar = cp.mean(
        xyear
    )

    ybar = cp.mean(
        annual,
        axis=0
    )

    dx = (
        xyear
        -
        xbar
    )[
        :,
        None
    ]

    dy = (
        annual
        -
        ybar[
            None,
            :
        ]
    )

    ssx = cp.sum(
        dx ** 2,
        axis=0
    )

    ssy = cp.sum(
        dy ** 2,
        axis=0
    )

    ssxy = cp.sum(
        dx
        *
        dy,
        axis=0
    )

    slope = (
        ssxy
        /
        ssx
    )

    denom_r = cp.sqrt(
        ssx
        *
        ssy
    )

    r = cp.where(
        denom_r > 0,
        ssxy
        /
        denom_r,
        0.0
    )

    r = cp.clip(
        r,
        -1.0,
        1.0
    )

    df = (
        n_year
        -
        2
    )

    if df > 0:
        one_minus_r2 = cp.maximum(
            1.0
            -
            r ** 2,
            cp.finfo(
                x.dtype
            ).tiny
        )

        tstat = (
            r
            *
            cp.sqrt(
                df
                /
                one_minus_r2
            )
        )

        pvalue = gpu_two_sided_t_pvalue(
            tstat,
            df
        )

    else:
        pvalue = cp.ones(
            x.shape[1],
            dtype=x.dtype
        )

    if significance_test:
        significant = (
            pvalue
            <
            0.05
        )

    else:
        # Matches the installed ibicus source behavior.
        significant = cp.zeros(
            x.shape[1],
            dtype=bool
        )

    annual_trend = (
        slope[
            None,
            :
        ]
        *
        (
            xyear
            -
            xbar
        )[
            :,
            None
        ]
    )

    annual_trend = cp.where(
        significant[
            None,
            :
        ],
        annual_trend,
        0.0
    )

    trend = cp.zeros_like(
        x
    )

    for j, y in enumerate(
        unique_years.astype(
            int
        )
    ):
        idx = np.where(
            years
            ==
            y
        )[0]

        trend[
            idx,
            :
        ] = annual_trend[
            j,
            :
        ][
            None,
            :
        ]

    return (
        x
        -
        trend,
        trend
    )


# ============================================================
# STEP 5
# ============================================================

def empirical_p_continuous_gpu(
    x
):
    n = x.shape[0]

    if n <= 1:
        return cp.zeros_like(
            x
        )

    order = cp.argsort(
        x,
        axis=0
    )

    ranks = cp.argsort(
        order,
        axis=0
    )

    return (
        ranks.astype(
            x.dtype
        )
        /
        (
            n
            -
            1
        )
    )


def quantile_linear_gpu(
    x,
    p
):
    xs = cp.sort(
        x,
        axis=0
    )

    n = xs.shape[0]

    if n <= 1:
        return cp.broadcast_to(
            xs[
                0:1,
                :
            ],
            p.shape
        ).copy()

    pos = (
        cp.clip(
            p,
            0.0,
            1.0
        )
        *
        (
            n
            -
            1
        )
    )

    lo = cp.floor(
        pos
    ).astype(
        cp.int64
    )

    hi = cp.minimum(
        lo
        +
        1,
        n
        -
        1
    )

    w = (
        pos
        -
        lo.astype(
            pos.dtype
        )
    )

    x0 = cp.take_along_axis(
        xs,
        lo,
        axis=0
    )

    x1 = cp.take_along_axis(
        xs,
        hi,
        axis=0
    )

    return (
        x0
        +
        w
        *
        (
            x1
            -
            x0
        )
    )


def step5_additive_gpu(
    obs_hist,
    cm_hist,
    cm_future
):
    p = empirical_p_continuous_gpu(
        obs_hist
    )

    q_cm_future = quantile_linear_gpu(
        cm_future,
        p
    )

    q_cm_hist = quantile_linear_gpu(
        cm_hist,
        p
    )

    return (
        obs_hist
        +
        q_cm_future
        -
        q_cm_hist
    )


# ============================================================
# STEP 6
# ============================================================

def normal_fit_gpu(
    x
):
    mu = cp.mean(
        x,
        axis=0
    )

    sd = cp.sqrt(
        cp.mean(
            (
                x
                -
                mu[
                    None,
                    :
                ]
            ) ** 2,
            axis=0
        )
    )

    return (
        mu,
        sd
    )


def norm_cdf_gpu(
    z
):
    if (
        HAVE_CUPYX_SPECIAL
        and
        hasattr(
            cpspecial,
            "ndtr"
        )
    ):
        return cpspecial.ndtr(
            z
        )

    return (
        0.5
        *
        (
            1.0
            +
            cp.erf(
                z
                /
                cp.sqrt(
                    2.0
                )
            )
        )
    )


def ks_stat_normal_gpu(
    x_sorted,
    mu,
    sd
):
    n = x_sorted.shape[0]

    sd_safe = cp.where(
        sd > 0,
        sd,
        1.0
    )

    z = (
        x_sorted
        -
        mu[
            None,
            :
        ]
    ) / sd_safe[
        None,
        :
    ]

    F = norm_cdf_gpu(
        z
    )

    i = cp.arange(
        1,
        n + 1,
        dtype=x_sorted.dtype
    )[
        :,
        None
    ]

    d_plus = cp.max(
        i / n
        -
        F,
        axis=0
    )

    d_minus = cp.max(
        F
        -
        (
            i
            -
            1
        ) / n,
        axis=0
    )

    D = cp.maximum(
        d_plus,
        d_minus
    )

    D = cp.where(
        sd > 0,
        D,
        cp.inf
    )

    return D


def nonparametric_qm_sorted_gpu(
    x_sorted,
    y_sorted
):
    n = x_sorted.shape[0]

    ncell = x_sorted.shape[1]

    p1 = cp.linspace(
        0.0,
        1.0,
        n,
        dtype=x_sorted.dtype
    )

    p = cp.broadcast_to(
        p1[
            :,
            None
        ],
        (
            n,
            ncell
        )
    )

    return quantile_linear_gpu(
        y_sorted,
        p
    )


def step6_gpu(
    obs_future,
    cm_future,
    ks_threshold,
    use_ks=True
):
    argsort_future = cp.argsort(
        cm_future,
        axis=0
    )

    cm_sorted = cp.take_along_axis(
        cm_future,
        argsort_future,
        axis=0
    )

    obsf_sorted = cp.sort(
        obs_future,
        axis=0
    )

    mu_cm, sd_cm = normal_fit_gpu(
        cm_sorted
    )

    mu_obs, sd_obs = normal_fit_gpu(
        obsf_sorted
    )

    if use_ks:
        ks_cm = ks_stat_normal_gpu(
            cm_sorted,
            mu_cm,
            sd_cm
        )

        ks_obs = ks_stat_normal_gpu(
            obsf_sorted,
            mu_obs,
            sd_obs
        )

        use_nonparam = (
            (
                ks_cm
                >
                ks_threshold
            )
            |
            (
                ks_obs
                >
                ks_threshold
            )
            |
            (
                ~cp.isfinite(
                    ks_cm
                )
            )
            |
            (
                ~cp.isfinite(
                    ks_obs
                )
            )
        )

    else:
        ks_cm = cp.zeros_like(
            mu_cm
        )

        ks_obs = cp.zeros_like(
            mu_obs
        )

        use_nonparam = cp.zeros(
            cm_future.shape[1],
            dtype=bool
        )

    sd_cm_safe = cp.where(
        sd_cm > 0,
        sd_cm,
        1.0
    )

    mapped_param = (
        mu_obs[
            None,
            :
        ]
        +
        (
            cm_sorted
            -
            mu_cm[
                None,
                :
            ]
        )
        *
        (
            sd_obs
            /
            sd_cm_safe
        )[
            None,
            :
        ]
    )

    if bool(
        cp.any(
            use_nonparam
        ).get()
    ):
        mapped_nonparam = (
            nonparametric_qm_sorted_gpu(
                cm_sorted,
                obsf_sorted
            )
        )

        mapped_sorted = cp.where(
            use_nonparam[
                None,
                :
            ],
            mapped_nonparam,
            mapped_param
        )

    else:
        mapped_sorted = (
            mapped_param
        )

    reverse = cp.argsort(
        argsort_future,
        axis=0
    )

    mapped = cp.take_along_axis(
        mapped_sorted,
        reverse,
        axis=0
    )

    return (
        mapped,
        use_nonparam,
        ks_cm,
        ks_obs
    )

# ============================================================
# FULL GPU ISIMIP APPLICATION
# ============================================================

def gpu_apply_window(
    obs_w,
    hist_w,
    fut_w,
    years_o,
    years_h,
    years_f,
    ref=REF
):
    og = cp.asarray(
        obs_w,
        dtype=GPU_DTYPE
    )

    hg = cp.asarray(
        hist_w,
        dtype=GPU_DTYPE
    )

    fg = cp.asarray(
        fut_w,
        dtype=GPU_DTYPE
    )

    if ref.detrending:
        o3, _ = detrend_significance_gpu(
            og,
            years_o,
            significance_test=
                ref.detrending_with_significance_test
        )

        h3, _ = detrend_significance_gpu(
            hg,
            years_h,
            significance_test=
                ref.detrending_with_significance_test
        )

        f3, ftrend = detrend_significance_gpu(
            fg,
            years_f,
            significance_test=
                ref.detrending_with_significance_test
        )

    else:
        o3 = og
        h3 = hg
        f3 = fg

        ftrend = cp.zeros_like(
            fg
        )

    obs_future = step5_additive_gpu(
        o3,
        h3,
        f3
    )

    mapped, fallback, ks_cm, ks_obs = (
        step6_gpu(
            obs_future,
            f3,
            ks_threshold=
                ref.ks_fit_threshold,
            use_ks=
                ref.ks_test_for_goodness_of_cdf_fit
        )
    )

    if ref.detrending:
        mapped = (
            mapped
            +
            ftrend
        )

    return (
        mapped,
        fallback,
        ks_cm,
        ks_obs
    )


def gpu_apply_full_numeric(
    obs,
    hist,
    future,
    years_obs,
    doy_obs,
    years_hist,
    doy_hist,
    years_future,
    doy_future,
    ref=REF
):
    """
    Arrays:
      obs     (time_obs, cell)
      hist    (time_hist, cell)
      future  (time_future, cell)

    Returns:
      corrected np.ndarray float64
      diagnostics dict
    """

    rw = ref.running_window

    og_all = cp.asarray(
        obs,
        dtype=GPU_DTYPE
    )

    hg_all = cp.asarray(
        hist,
        dtype=GPU_DTYPE
    )

    fg_all = cp.asarray(
        future,
        dtype=GPU_DTYPE
    )

    out = cp.empty_like(
        fg_all
    )

    fallback_fractions = []

    plan = list(
        rw.use(
            doy_future
        )
    )

    for center, corrected_idx in plan:
        io = (
            rw
            .get_indices_vals_in_window(
                doy_obs,
                center
            )
        )

        ih = (
            rw
            .get_indices_vals_in_window(
                doy_hist,
                center
            )
        )

        iff = (
            rw
            .get_indices_vals_in_window(
                doy_future,
                center
            )
        )

        select_mask = np.logical_and(
            np.isin(
                iff,
                corrected_idx
            ),
            get_mask_for_unique_subarray(
                iff
            )
        )

        mapped_g, fb_g, _, _ = (
            gpu_apply_window(
                og_all[
                    io,
                    :
                ],
                hg_all[
                    ih,
                    :
                ],
                fg_all[
                    iff,
                    :
                ],
                years_obs[
                    io
                ],
                years_hist[
                    ih
                ],
                years_future[
                    iff
                ],
                ref=ref
            )
        )

        selected_vals = mapped_g[
            cp.asarray(
                select_mask
            ),
            :
        ]

        if (
            selected_vals.shape[0]
            !=
            len(
                corrected_idx
            )
        ):
            raise RuntimeError(
                f"Window {center}: "
                f"{selected_vals.shape[0]} values "
                f"but {len(corrected_idx)} expected."
            )

        out[
            cp.asarray(
                corrected_idx
            ),
            :
        ] = selected_vals

        fallback_fractions.append(
            float(
                cp.mean(
                    fb_g.astype(
                        cp.float64
                    )
                ).get()
            )
        )

        del (
            mapped_g,
            fb_g,
            selected_vals
        )

    cp.cuda.Stream.null.synchronize()

    result = cp.asnumpy(
        out
    )

    diagnostics = {
        "mean_ks_fallback_fraction":
            float(
                np.mean(
                    fallback_fractions
                )
            ),
        "max_ks_fallback_fraction":
            float(
                np.max(
                    fallback_fractions
                )
            )
    }

    del (
        og_all,
        hg_all,
        fg_all,
        out
    )

    cp.get_default_memory_pool().free_all_blocks()

    return (
        result,
        diagnostics
    )


def gpu_apply_batched_numeric(
    obs,
    hist,
    future,
    years_obs,
    doy_obs,
    years_hist,
    doy_hist,
    years_future,
    doy_future,
    ref=REF,
    cell_batch=GPU_CELL_BATCH
):
    """
    Full BASD correction with internal spatial batching.

    LAT_BLOCK can therefore be 360 while each GPU only holds
    `cell_batch` columns at a time.

    All arrays are CPU NumPy arrays with shape (time, cell).
    """
    ncell = future.shape[1]

    if (
        obs.shape[1] != ncell
        or hist.shape[1] != ncell
    ):
        raise ValueError(
            "obs/hist/future cell dimensions differ."
        )

    result = np.empty_like(
        future,
        dtype=np.float64
    )

    diag_rows = []

    for c0 in range(
        0,
        ncell,
        cell_batch
    ):
        c1 = min(
            c0 + cell_batch,
            ncell
        )

        print(
            f"      GPU cells "
            f"{c0:,}:{c1:,} / {ncell:,}",
            flush=True
        )

        out_b, diag_b = gpu_apply_full_numeric(
            obs[:, c0:c1],
            hist[:, c0:c1],
            future[:, c0:c1],
            years_obs,
            doy_obs,
            years_hist,
            doy_hist,
            years_future,
            doy_future,
            ref=ref
        )

        result[
            :,
            c0:c1
        ] = out_b

        diag_rows.append(
            (
                c1 - c0,
                diag_b
            )
        )

        del out_b

        cp.get_default_memory_pool().free_all_blocks()
        gc.collect()

    total = sum(
        n
        for n, _
        in diag_rows
    )

    if total > 0:
        mean_fb = sum(
            n
            *
            d[
                "mean_ks_fallback_fraction"
            ]
            for n, d
            in diag_rows
        ) / total

        max_fb = max(
            d[
                "max_ks_fallback_fraction"
            ]
            for _, d
            in diag_rows
        )
    else:
        mean_fb = float("nan")
        max_fb = float("nan")

    diagnostics = {
        "mean_ks_fallback_fraction":
            float(mean_fb),
        "max_ks_fallback_fraction":
            float(max_fb),
        "gpu_cell_batch":
            int(cell_batch),
        "n_cells":
            int(ncell)
    }

    return (
        result,
        diagnostics
    )




DATE_RANGE_RE = re.compile(
    r"_(\d{8})-(\d{8})"
)






def find_coord_name(
    ds,
    candidates
):
    for name in candidates:
        if name in ds.variables:
            return name

    raise KeyError(
        f"None of {candidates} found."
    )


def get_nc_names(
    ds
):
    lat_name = find_coord_name(
        ds,
        [
            "lat",
            "latitude"
        ]
    )

    lon_name = find_coord_name(
        ds,
        [
            "lon",
            "longitude"
        ]
    )

    time_name = find_coord_name(
        ds,
        [
            "time"
        ]
    )

    if "tas" not in ds.variables:
        raise KeyError(
            "tas variable not found."
        )

    return (
        lat_name,
        lon_name,
        time_name,
        "tas"
    )


def read_grid(
    ncfile
):
    with Dataset(
        ncfile
    ) as ds:
        lat_name, lon_name, _, _ = (
            get_nc_names(
                ds
            )
        )

        lat = np.asarray(
            ds.variables[
                lat_name
            ][:]
        ).astype(
            float
        )

        lon = np.asarray(
            ds.variables[
                lon_name
            ][:]
        ).astype(
            float
        )

    return (
        lat,
        lon
    )


def assert_standard_grid(
    ncfile,
    target_lat,
    target_lon,
    atol=1e-6
):
    lat, lon = read_grid(
        ncfile
    )

    if (
        lat.shape
        !=
        target_lat.shape
        or
        lon.shape
        !=
        target_lon.shape
    ):
        raise ValueError(
            f"Grid shape mismatch: {ncfile}"
        )

    if not np.allclose(
        lat,
        target_lat,
        atol=atol,
        rtol=0
    ):
        raise ValueError(
            f"Latitude mismatch: {ncfile}"
        )

    if not np.allclose(
        lon,
        target_lon,
        atol=atol,
        rtol=0
    ):
        raise ValueError(
            f"Longitude mismatch: {ncfile}"
        )


def year_from_filename(
    path
):
    m = DATE_RANGE_RE.search(
        path.name
    )

    if m is None:
        return None

    return int(
        m.group(
            1
        )[
            :4
        ]
    )


def build_year_file_map(
    model,
    experiment
):
    d = (
        CMIP_BASE
        / model
        / f"{experiment}_0.5deg"
    )

    if not d.exists():
        raise FileNotFoundError(
            d
        )

    files = sorted(
        [
            f
            for f
            in d.glob(
                "*.nc"
            )
            if "tas" in f.name
        ]
    )

    result = {}

    for f in files:
        y = year_from_filename(
            f
        )

        if y is None:
            continue

        if y in result:
            raise ValueError(
                f"Multiple files for "
                f"{model} {experiment} {y}"
            )

        result[
            y
        ] = f

    if not result:
        raise FileNotFoundError(
            f"No annual tas files in {d}"
        )

    return result


def require_years(
    fmap,
    y0,
    y1,
    label
):
    missing = [
        y
        for y
        in range(
            y0,
            y1 + 1
        )
        if y not in fmap
    ]

    if missing:
        raise FileNotFoundError(
            f"{label}: missing years "
            f"{missing[:10]}"
        )


def day_of_year_from_date(
    d
):
    if hasattr(
        d,
        "dayofyr"
    ):
        return int(
            d.dayofyr
        )

    if hasattr(
        d,
        "timetuple"
    ):
        return int(
            d.timetuple().tm_yday
        )

    raise TypeError(
        f"Cannot get day-of-year from {type(d)}"
    )


def read_time_year_doy(
    ncfile
):
    with Dataset(
        ncfile
    ) as ds:
        _, _, time_name, _ = (
            get_nc_names(
                ds
            )
        )

        tv = ds.variables[
            time_name
        ]

        units = getattr(
            tv,
            "units",
            None
        )

        calendar = getattr(
            tv,
            "calendar",
            "standard"
        )

        if units is None:
            raise ValueError(
                f"time units missing: {ncfile}"
            )

        dates = num2date(
            tv[:],
            units=units,
            calendar=calendar,
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=False
        )

    years = np.array(
        [
            int(
                d.year
            )
            for d
            in dates
        ],
        dtype=np.int32
    )

    doy = np.array(
        [
            day_of_year_from_date(
                d
            )
            for d
            in dates
        ],
        dtype=np.int16
    )

    validate_year_axis(years,doy,calendar=calendar)
    return (
        years,
        doy
    )


def filled_array(
    x,
    dtype=np.float64
):
    if np.ma.isMaskedArray(
        x
    ):
        x = x.filled(
            np.nan
        )

    return np.asarray(
        x,
        dtype=dtype
    )


def check_cmip_kelvin(
    x,
    label
):
    med = np.nanmedian(
        x
    )

    if med < 100:
        raise ValueError(
            f"{label}: CMIP tas looks like Celsius "
            f"(median={med:.2f}). Expected Kelvin."
        )


def validate_year_axis(years,doy,expected_year=None,calendar=None):
    if len(years)!=len(doy) or not len(years):raise ValueError('Invalid time axis')
    if expected_year is not None and not np.all(years==expected_year):raise ValueError('Wrong year in annual file')
    if np.any(np.diff(years)<0):raise ValueError('Unordered years')
    for y in np.unique(years):
        ix=np.flatnonzero(years==y);n=len(ix)
        if calendar is not None:
            import cftime
            expected=(cftime.datetime(int(y)+1,1,1,calendar=calendar)-cftime.datetime(int(y),1,1,calendar=calendar)).days
            if n!=expected:raise ValueError(f'{y}: {n} days but calendar {calendar} requires {expected}')
        if n not in (360,365,366) or not np.array_equal(doy[ix],np.arange(1,n+1)):
            raise ValueError(f'{y}: incomplete, repeated or unordered daily dates')

def read_valid_series(
    year_map,
    y0,
    y1,
    lat_start,
    lat_end,
    valid_local
):
    """
    Read annual files, select one latitude block,
    flatten space, and keep ERA5-valid local cells only.
    """

    values = []
    years_all = []
    doy_all = []
    slices = {}

    offset = 0

    for y in range(
        y0,
        y1 + 1
    ):
        f = year_map[
            y
        ]

        with Dataset(
            f
        ) as ds:
            _, _, _, tas_name = (
                get_nc_names(
                    ds
                )
            )

            block = filled_array(
                ds.variables[
                    tas_name
                ][
                    :,
                    lat_start:lat_end,
                    :
                ],
                dtype=np.float64
            )

        ntime = block.shape[
            0
        ]

        flat = block.reshape(
            ntime,
            -1
        )

        vals = flat[
            :,
            valid_local
        ]

        yy, dd = read_time_year_doy(
            f
        )
        validate_year_axis(yy,dd,expected_year=y)

        if len(
            yy
        ) != ntime:
            raise ValueError(
                f"Time/data mismatch: {f}"
            )

        values.append(
            vals
        )

        years_all.append(
            yy
        )

        doy_all.append(
            dd
        )

        slices[
            y
        ] = slice(
            offset,
            offset
            +
            ntime
        )

        offset += ntime

        del (
            block,
            flat,
            vals
        )

    out = np.concatenate(
        values,
        axis=0
    )

    check_cmip_kelvin(
        out,
        f"{y0}-{y1}"
    )

    return (
        out,
        np.concatenate(
            years_all
        ),
        np.concatenate(
            doy_all
        ),
        slices
    )

def exact_subset_indices(
    source,
    target,
    decimals=6
):
    lookup = {
        float(
            np.round(
                v,
                decimals
            )
        ): i
        for i, v
        in enumerate(
            target
        )
    }

    out = []

    for v in source:
        key = float(
            np.round(
                v,
                decimals
            )
        )

        if key not in lookup:
            raise ValueError(
                f"Coordinate {v} does not "
                "exist on target grid."
            )

        out.append(
            lookup[
                key
            ]
        )

    return np.asarray(
        out,
        dtype=int
    )


def era5_to_kelvin(
    x
):
    med = np.nanmedian(
        x[
            :,
            ::max(
                1,
                x.shape[
                    1
                ] // 20
            ),
            ::max(
                1,
                x.shape[
                    2
                ] // 20
            )
        ]
    )

    if med < 100:
        x = (
            x
            +
            np.float32(
                273.15
            )
        )

    return x


def era5_cache_paths():
    annual_dir = (
        COMMON_CACHE
        / "era5_aligned_2000_2014"
    )

    annual_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return {
        "annual_dir":
            annual_dir,
        "valid_mask":
            COMMON_CACHE
            /
            "era5_valid_mask_2000_2014.npy",
        "lat":
            COMMON_CACHE
            /
            "target_lat.npy",
        "lon":
            COMMON_CACHE
            /
            "target_lon.npy",
        "complete":
            COMMON_CACHE
            /
            "era5_cache_complete.json"
    }


def prepare_era5_cache(
    target_lat,
    target_lon,
    force=False
):
    paths = era5_cache_paths()

    expected_year_files = [
        paths[
            "annual_dir"
        ]
        /
        f"era5_{y}_aligned.npy"
        for y
        in range(
            TRAIN_START,
            TRAIN_END + 1
        )
    ]

    cache_ok = (
        paths[
            "complete"
        ].exists()
        and
        paths[
            "valid_mask"
        ].exists()
        and
        paths[
            "lat"
        ].exists()
        and
        paths[
            "lon"
        ].exists()
        and
        all(
            p.exists()
            for p
            in expected_year_files
        )
    )

    if (
        cache_ok
        and
        not force
    ):
        cached_lat = np.load(
            paths[
                "lat"
            ]
        )

        cached_lon = np.load(
            paths[
                "lon"
            ]
        )

        if (
            np.array_equal(
                cached_lat,
                target_lat
            )
            and
            np.array_equal(
                cached_lon,
                target_lon
            )
        ):
            print(
                "Using existing ERA5 aligned cache."
            )

            return np.load(
                paths[
                    "valid_mask"
                ]
            )

        print(
            "Existing ERA5 cache grid differs; rebuilding."
        )

    valid_mask = None

    for y in range(
        TRAIN_START,
        TRAIN_END + 1
    ):
        tif = (
            ERA5_DIR
            /
            f"{y}.tif"
        )

        if not tif.exists():
            raise FileNotFoundError(
                tif
            )

        print(
            "Preparing ERA5:",
            y
        )

        with rasterio.open(
            tif
        ) as src:
            arr = (
                src.read(
                    masked=True
                )
                .filled(
                    np.nan
                )
                .astype(
                    np.float32
                )
            )

            lon = np.array(
                [
                    src.xy(
                        0,
                        c
                    )[0]
                    for c
                    in range(
                        src.width
                    )
                ],
                dtype=float
            )

            lat = np.array(
                [
                    src.xy(
                        r,
                        0
                    )[1]
                    for r
                    in range(
                        src.height
                    )
                ],
                dtype=float
            )

        lat_order = np.argsort(
            lat
        )

        lat = lat[
            lat_order
        ]

        arr = arr[
            :,
            lat_order,
            :
        ]

        lon = np.mod(
            lon,
            360.0
        )

        lon_order = np.argsort(
            lon
        )

        lon = lon[
            lon_order
        ]

        arr = arr[
            :,
            :,
            lon_order
        ]

        lat_idx = exact_subset_indices(
            lat,
            target_lat
        )

        lon_idx = exact_subset_indices(
            lon,
            target_lon
        )

        if not np.array_equal(
            lon_idx,
            np.arange(
                len(
                    target_lon
                )
            )
        ):
            raise ValueError(
                "ERA5 does not map to all "
                "target longitudes in order."
            )

        arr = era5_to_kelvin(
            arr
        )

        aligned = np.full(
            (
                arr.shape[
                    0
                ],
                len(
                    target_lat
                ),
                len(
                    target_lon
                )
            ),
            np.nan,
            dtype=np.float32
        )

        aligned[
            :,
            lat_idx,
            :
        ] = arr

        valid_y = (
            np.isfinite(
                aligned
            )
            .all(
                axis=0
            )
        )

        if valid_mask is None:
            valid_mask = valid_y

        else:
            valid_mask &= valid_y

        outfile = (
            paths[
                "annual_dir"
            ]
            /
            f"era5_{y}_aligned.npy"
        )

        tmp = Path(
            str(
                outfile
            )
            +
            ".tmp.npy"
        )

        np.save(
            tmp,
            aligned
        )

        os.replace(
            tmp,
            outfile
        )

        del (
            arr,
            aligned,
            valid_y
        )

        gc.collect()

    np.save(
        paths[
            "valid_mask"
        ],
        valid_mask
    )

    np.save(
        paths[
            "lat"
        ],
        target_lat
    )

    np.save(
        paths[
            "lon"
        ],
        target_lon
    )

    paths[
        "complete"
    ].write_text(
        json.dumps(
            {
                "complete":
                    True,
                "years":
                    [
                        TRAIN_START,
                        TRAIN_END
                    ],
                "shape":
                    [
                        int(
                            len(
                                target_lat
                            )
                        ),
                        int(
                            len(
                                target_lon
                            )
                        )
                    ]
            },
            indent=2
        )
    )

    print(
        "ERA5 cache complete."
    )

    return valid_mask


def read_era5_valid_series(
    lat_start,
    lat_end,
    valid_local
):
    paths = era5_cache_paths()

    values = []
    years_all = []
    doy_all = []

    for y in range(
        TRAIN_START,
        TRAIN_END + 1
    ):
        f = (
            paths[
                "annual_dir"
            ]
            /
            f"era5_{y}_aligned.npy"
        )

        arr = np.load(
            f,
            mmap_mode="r"
        )

        block = np.asarray(
            arr[
                :,
                lat_start:lat_end,
                :
            ],
            dtype=np.float64
        )

        flat = block.reshape(
            block.shape[
                0
            ],
            -1
        )

        values.append(
            flat[
                :,
                valid_local
            ]
        )

        n = block.shape[
            0
        ]

        years_all.append(
            np.full(
                n,
                y,
                dtype=np.int32
            )
        )

        # ERA5 Gregorian annual TIFFs are chronological.
        doy_all.append(
            np.arange(
                1,
                n + 1,
                dtype=np.int16
            )
        )

        del (
            block,
            flat
        )

    obs = np.concatenate(
        values,
        axis=0
    )

    if not np.isfinite(
        obs
    ).all():
        raise ValueError(
            "ERA5 valid-series unexpectedly contains NA."
        )

    check_cmip_kelvin(
        obs,
        "ERA5 aligned"
    )

    return (
        obs,
        np.concatenate(
            years_all
        ),
        np.concatenate(
            doy_all
        )
    )

def output_dir(
    model,
    experiment
):
    d = (
        OUTPUT_ROOT
        /
        model
        /
        experiment
    )

    d.mkdir(
        parents=True,
        exist_ok=True
    )

    return d


def corrected_output_path(
    model,
    experiment,
    source_file
):
    stem = source_file.stem

    return (
        output_dir(
            model,
            experiment
        )
        /
        f"{stem}_ISIMIP3BASD_GPU.nc"
    )


def pseudo_output_path(
    model,
    scenario,
    source_file
):
    exp = (
        "pseudo-histnat-"
        +
        scenario
    )

    stem = source_file.stem

    return (
        output_dir(
            model,
            exp
        )
        /
        f"{stem}_pseudo_histnat_GPU.nc"
    )


def ensure_temperature_output(source, target, global_attrs=None, pseudo=False, natural_source=None):
    """Create an atomic, unpacked Celsius file with only tas and its 1-D coordinates.

    Factual files start with the raw source in Celsius (including unadjusted cells).
    Pseudo files start with the sampled raw hist-nat year over the full grid;
    the writer replaces ERA5-valid cells with corrected values from that same year.
    Internal correction arrays remain Kelvin. Existing Celsius files are never shifted again.
    """
    import tempfile
    source,target=Path(source),Path(target)
    if pseudo and natural_source is None:
        raise ValueError('Pseudo output requires its sampled raw hist-nat source year')
    if target.exists():
        with Dataset(target) as ds:
            lat,lon,time,tas=get_nc_names(ds)
            if set(ds.variables)!={lat,lon,time,tas} or ds.variables[tas].getncattr('units')!='degrees_Celsius':
                raise RuntimeError(f'Existing output is not temperature-only Celsius: {target}. Use a new OUTPUT_ROOT.')
            if getattr(ds,'basd_export_schema','')!='tas_only_celsius_v1':
                raise RuntimeError(f'Output schema mismatch: {target}. Use a new OUTPUT_ROOT.')
            if pseudo and getattr(ds,'counterfactual_unadjusted_policy','')!='sampled_raw_histnat_year_v1':
                raise RuntimeError(f'Old masked counterfactual output: {target}. Use a new OUTPUT_ROOT.')
            expected_role='pseudo' if pseudo else 'factual'
            if getattr(ds,'basd_export_role','')!=expected_role:
                raise RuntimeError(f'Output role mismatch: {target}')
        return target
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,temp_name=tempfile.mkstemp(prefix=target.name+'.',suffix='.partial',dir=target.parent)
    os.close(fd)
    temp=Path(temp_name)
    try:
        with Dataset(source) as src, Dataset(temp,'w',format='NETCDF4') as dst:
            lat,lon,time,tas=get_nc_names(src)
            tv=src.variables[tas]
            coordinates=[time,lat,lon]
            if any(src.variables[k].ndim!=1 for k in coordinates):
                raise ValueError('Expected one-dimensional time, latitude and longitude coordinates')
            dims=tuple(src.variables[k].dimensions[0] for k in coordinates)
            if tuple(tv.dimensions)!=dims:
                raise ValueError(f'Expected tas ordered time/latitude/longitude: {source}')
            # Coordinate values are decoded before writing; do not copy packing or dangling links.
            skip={'_FillValue','missing_value','scale_factor','add_offset','_Unsigned',
                  'bounds','climatology','coordinates','ancillary_variables','grid_mapping','cell_measures'}
            for k,dim in zip(coordinates,dims):
                cv=src.variables[k]
                dst.createDimension(dim,len(src.dimensions[dim]))
                out=dst.createVariable(k,'f8',(dim,),fill_value=False)
                out[:]=cv[:]
                for name in cv.ncattrs():
                    if name not in skip:out.setncattr(name,cv.getncattr(name))
            out=dst.createVariable('tas','f4',dims,fill_value=np.float32(np.nan),
                zlib=True,complevel=1,shuffle=True,
                chunksizes=(1,min(30,tv.shape[1]),min(180,tv.shape[2])))
            out.setncatts({'standard_name':'air_temperature','long_name':'Near-Surface Air Temperature',
                          'units':'degrees_Celsius'})
            for name in ['cell_methods','comment']:
                if name in tv.ncattrs():out.setncattr(name,tv.getncattr(name))
            # Keep useful source provenance without auxiliary-variable references or stale ranges.
            for name in ['Conventions','source_id','experiment_id','variant_label','institution_id',
                         'grid_label','frequency','table_id','activity_id']:
                if name in src.ncattrs():dst.setncattr(name,src.getncattr(name))
            if global_attrs:
                for name,value in global_attrs.items():dst.setncattr(name,value)
            dst.setncattr('basd_export_schema','tas_only_celsius_v1')
            dst.setncattr('basd_export_role','pseudo' if pseudo else 'factual')
            dst.setncattr('temperature_conversion','Internal Kelvin values converted once on export: degC = K - 273.15')
            dst.setncattr('correction_domain',
                'ERA5-valid cells only; outside domain '+('sampled raw hist-nat source year retained in Celsius' if pseudo else 'raw source temperature retained in Celsius'))
            if not pseudo:
                unit=str(getattr(tv,'units','')).strip().lower().replace(' ','_')
                if unit not in {'k','kelvin','kelvins','degree_kelvin','degrees_kelvin'}:
                    raise ValueError(f'Raw factual input must be Kelvin, got {unit!r}: {source}')
                # Bound host memory even when the user selects LAT_BLOCK=360.
                for day in range(tv.shape[0]):
                    out[day,:,:]=filled_array(tv[day,:,:],dtype=np.float64)-273.15
            else:
                # Coordinates/time use the future template; temperatures use the sampled natural year.
                with Dataset(natural_source) as natural:
                    nla,nlo,nt,ntas=get_nc_names(natural);nv=natural.variables[ntas]
                    ndims=tuple(natural.variables[k].dimensions[0] for k in [nt,nla,nlo])
                    if nv.shape!=tv.shape or nv.dimensions!=ndims:
                        raise ValueError(f'Natural year shape/dimensions mismatch: {natural_source}')
                    for nk,sk in [(nla,lat),(nlo,lon)]:
                        if not np.allclose(natural.variables[nk][:],src.variables[sk][:],rtol=0,atol=1e-6):
                            raise ValueError(f'Natural source grid mismatch: {natural_source}')
                    ny,nd=read_time_year_doy(natural_source);fy,fdoy=read_time_year_doy(source)
                    if len(np.unique(ny))!=1 or len(np.unique(fy))!=1 or not np.array_equal(nd,fdoy):
                        raise ValueError('Natural source must be a complete year matching the future daily calendar')
                    if calendar_of(natural_source)!=calendar_of(source):
                        raise ValueError('Natural source/future calendar mismatch')
                    if int(ny[0])!=int((global_attrs or {}).get('source_histnat_year',-1)):
                        raise ValueError('Sampled source year does not match natural input file')
                    unit=str(getattr(nv,'units','')).strip().lower().replace(' ','_')
                    if unit not in {'k','kelvin','kelvins','degree_kelvin','degrees_kelvin'}:
                        raise ValueError(f'Raw natural input must be Kelvin, got {unit!r}: {natural_source}')
                    for day in range(nv.shape[0]):
                        out[day,:,:]=filled_array(nv[day,:,:],dtype=np.float64)-273.15
                    dst.setncattr('counterfactual_unadjusted_policy','sampled_raw_histnat_year_v1')
                    dst.setncattr('counterfactual_raw_source',Path(natural_source).name)
                    dst.setncattr('counterfactual_missing_values','Missing in the sampled raw natural year remains missing outside the correction domain')
            dst.sync()
        os.replace(temp,target)
    finally:
        if temp.exists():temp.unlink()
    return target


def write_corrected_block(corrected,year_slices,source_map,years_to_write,model,experiment,lat_start,lat_end,valid_local):
    result={}
    for y in years_to_write:
        source=source_map[y];target=corrected_output_path(model,experiment,source)
        ensure_temperature_output(source,target,global_attrs={
            'bias_adjustment':'Original v4.2 seasonal tas algorithm; SSP one 2015-2100 application',
            'bias_adjustment_reference_period':'ERA5 and model historical 2000-2014',
            'bias_adjustment_method':'ISIMIP-derived 31-day window, significance detrending, normal/empirical fallback',
            'ssp_application_period':'2015-2100; no 36-year segmentation',
            'additional_quantile_projection':'none',
            'gpu_dtype':'float64','gpu_worker':str(WORKER_TAG),'lat_block':LAT_BLOCK,'gpu_cell_batch':GPU_CELL_BATCH})
        write_temperature_values(target,corrected[year_slices[y]],lat_start,lat_end,valid_local)
        result[y]=target
    return result


def write_pseudo_block(nat_corrected,source_slices,factual_source_map,years_to_write,model,scenario,lat_start,lat_end,valid_local,source_years,natural_source_map):
    """Copy one corrected natural year at a time; never allocate a full-domain 80-year pseudo array."""
    result={}
    for y in years_to_write:
        source=factual_source_map[y];target=pseudo_output_path(model,scenario,source)
        ensure_temperature_output(source,target,pseudo=True,global_attrs={
            'experiment_id':'pseudo-histnat-'+scenario,'counterfactual':'resampled historical natural years; corrected within ERA5-valid domain',
            'counterfactual_reference':'real hist-nat 2000-2020; bias-adjusted where ERA5 is valid, raw elsewhere',
            'counterfactual_mapping':'calendar-length-stratified balanced complete-year sampling; common schedule across SSPs',
            'counterfactual_seed':int(PSEUDO_YEAR_SEED),'source_histnat_year':int(source_years[y]),
            'counterfactual_note':'Within-year order retained; between-year weather continuity and exactly zero sampled trend are not imposed'},
            natural_source=natural_source_map[source_years[y]])
        with Dataset(target) as ds:
            if int(ds.getncattr('source_histnat_year'))!=source_years[y]:raise RuntimeError('Existing pseudo file uses another source year')
        write_temperature_values(target,nat_corrected[source_slices[y]],lat_start,lat_end,valid_local)
        result[y]=target
    return result


def factual_output_map(
    model,
    scenario,
    source_map,
    years
):
    result = {}

    for y in years:
        result[
            y
        ] = corrected_output_path(
            model,
            scenario,
            source_map[
                y
            ]
        )

    return result

def model_progress_dir(
    model
):
    d = (
        PROGRESS_DIR
        /
        model
    )

    d.mkdir(
        parents=True,
        exist_ok=True
    )

    return d


def block_marker(
    model,
    lat_start,
    lat_end
):
    return (
        model_progress_dir(
            model
        )
        /
        (
            f"lat_"
            f"{lat_start:03d}_"
            f"{lat_end:03d}.done"
        )
    )


def mark_block_done(model,lat_start,lat_end,info):
    target=block_marker(model,lat_start,lat_end);tmp=target.with_suffix('.partial')
    tmp.write_text(json.dumps(info,indent=2),encoding='utf8');os.replace(tmp,target)


def reset_model(
    model
):
    d = (
        OUTPUT_ROOT
        /
        model
    )

    p = (
        PROGRESS_DIR
        /
        model
    )

    if d.exists():
        shutil.rmtree(
            d
        )

    if p.exists():
        shutil.rmtree(
            p
        )

    print(
        "Reset output:",
        model
    )

"""Quantile constraints and chronological stationary pseudo-NAT for v5.

The quantile projection is a project extension, not an official ISIMIP3b option.
"""
import numpy as np
import gc










def quantile_check(obs, hist, raw, corrected, model, experiment, columns, quantiles=None):
    """Final data-based relation error on the specified pooled period."""
    if quantiles is None:quantiles=np.unique(np.r_[0,.001,.005,np.arange(.01,1,.01),.995,.999,1])
    qo=np.quantile(obs[:,columns],quantiles,axis=0)
    qh=np.quantile(hist[:,columns],quantiles,axis=0)
    qx=np.quantile(raw[:,columns],quantiles,axis=0)
    qy=np.quantile(corrected[:,columns],quantiles,axis=0)
    target=qo+qx-qh
    return [dict(model=model,experiment=experiment,cell_column=int(k),p=float(p),
                 obs_quantile_K=float(qo[i,j]),hist_quantile_K=float(qh[i,j]),
                 raw_quantile_K=float(qx[i,j]),corrected_quantile_K=float(qy[i,j]),
                 target_quantile_K=float(target[i,j]),error_K=float(qy[i,j]-target[i,j]))
            for j,k in enumerate(columns) for i,p in enumerate(quantiles)]






def verify_run_manifest():
    import hashlib,importlib.metadata
    config=dict(counterfactual_unadjusted_policy='sampled_raw_histnat_year_v1',export_schema='tas_only_celsius_v1',output_units='degrees_Celsius',algorithm='v4.2_whole_ssp_year_sample_v6',
        worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_root=str(ROOT.resolve()),
        lat_block=LAT_BLOCK,gpu_cell_batch=GPU_CELL_BATCH,pseudo_year_seed=PSEUDO_YEAR_SEED,qc_cells=QC_SAMPLE_CELLS,
        train=[TRAIN_START,TRAIN_END],nat=[HISTNAT_START,HISTNAT_END],ssp=[2015,2100],
        versions={m:importlib.metadata.version(m) for m in ['numpy','ibicus','netCDF4']},cupy_version=cp.__version__)
    p=OUTPUT_ROOT/'run_config.json';lock=OUTPUT_ROOT/'.run_config.lock';deadline=time.monotonic()+60
    while True:
        if p.exists():
            if json.loads(p.read_text(encoding='utf8'))!=config:raise RuntimeError('Code/settings changed: choose a new OUTPUT_ROOT')
            return
        try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:
            if time.monotonic()>deadline:raise RuntimeError('Timed out waiting for run manifest lock; inspect other workers')
            time.sleep(.2);continue
        try:
            os.close(fd)
            if p.exists():continue
            tmp=OUTPUT_ROOT/f'.run_config.{os.getpid()}.partial';tmp.write_text(json.dumps(config,indent=2),encoding='utf8');os.replace(tmp,p)
            return
        finally:lock.unlink(missing_ok=True)
def sampling_schedule(years_nat, doy_nat, years_future, doy_future, seed, calendar_nat=None, calendar_future=None):
    """One balanced whole-year schedule per calendar, shared across cells/SSPs.

    Native 360/365/366-day years must be complete. No interpolation/deletion.
    Returns target year -> historical source year, and corresponding source slices.
    """
    validate_year_axis(years_nat,doy_nat,calendar=calendar_nat);validate_year_axis(years_future,doy_future,calendar=calendar_future)
    if not np.array_equal(np.unique(years_nat),np.arange(HISTNAT_START,HISTNAT_END+1)):
        raise ValueError('Natural reference must contain every year 2000-2020')
    if not np.array_equal(np.unique(years_future),np.arange(PSEUDO_NAT_START,2101)):
        raise ValueError('Future natural baseline must contain every year 2021-2100')
    source={int(y):np.flatnonzero(years_nat==y) for y in np.unique(years_nat)}
    target={int(y):np.flatnonzero(years_future==y) for y in np.unique(years_future)}
    rng=np.random.default_rng(seed);schedule={};slices={}
    for length in sorted({len(v) for v in target.values()}):
        ty=[y for y,idx in target.items() if len(idx)==length]
        sy=np.array([y for y,idx in source.items() if len(idx)==length],dtype=int)
        if not len(sy):raise ValueError(f'No complete hist-nat year matching {length}-day target calendar')
        repeat,extra=divmod(len(ty),len(sy))
        draw=np.r_[np.tile(sy,repeat),rng.permutation(sy)[:extra]];rng.shuffle(draw)
        for y,ref in zip(ty,draw):
            ix=source[int(ref)]
            if not np.array_equal(doy_nat[ix],doy_future[target[y]]):raise ValueError('Source/target daily calendar mismatch')
            schedule[y]=int(ref);slices[y]=slice(int(ix[0]),int(ix[-1])+1)
    return dict(sorted(schedule.items())),slices

def persist_sampling_schedule(model,schedule,years_future):
    qdir=OUTPUT_ROOT/'_qc'/model;qdir.mkdir(parents=True,exist_ok=True)
    rows=[dict(target_year=y,source_histnat_year=ref,n_days=int(np.sum(years_future==y)),seed=PSEUDO_YEAR_SEED)
          for y,ref in schedule.items()]
    p=qdir/'histnat_year_sampling.csv';table=pd.DataFrame(rows)
    if p.exists():
        if not pd.read_csv(p).equals(table):raise RuntimeError('Sampling schedule changed between scenarios/blocks; use a new output root')
    else:
        tmp=p.with_suffix('.csv.partial');table.to_csv(tmp,index=False);os.replace(tmp,p)

def write_temperature_values(target,kelvin,lat_start,lat_end,valid_local):
    """Bounded latitude writes, Celsius conversion once, with actual readback."""
    if not np.isfinite(kelvin).all():raise ValueError('Nonfinite corrected values cannot be exported')
    with Dataset(target,'r+') as ds:
        _,_,_,tas=get_nc_names(ds);v=ds.variables[tas];nlon=v.shape[2]
        if v.shape[0]!=kelvin.shape[0] or kelvin.shape[1]!=len(valid_local):raise ValueError(f'Output dimensions disagree: {target}')
        for a in range(lat_start,lat_end,30):
            b=min(a+30,lat_end);lo=(a-lat_start)*nlon;hi=(b-lat_start)*nlon
            cols=np.flatnonzero((valid_local>=lo)&(valid_local<hi))
            if not len(cols):continue
            positions=valid_local[cols]-lo
            block=filled_array(v[:,a:b,:],dtype=np.float64)
            flat=block.reshape(len(kelvin),-1);values=kelvin[:,cols]-273.15
            flat[:,positions]=values;v[:,a:b,:]=flat.reshape(block.shape);ds.sync()
            actual=filled_array(v[:,a:b,:],dtype=np.float64).reshape(len(kelvin),-1)[:,positions]
            error=float(np.max(np.abs(actual-values)))
            if not np.isfinite(actual).all() or error>MAX_ENCODING_ERROR_C:
                raise RuntimeError(f'Celsius readback error {error} in {target}')

def temperature_qa(obs,hist,raw,corrected,diag,model,experiment,a,b,valid):
    """Fail numerical corruption; report scientific distribution error without altering it."""
    if corrected.shape!=raw.shape or not np.isfinite(corrected).all():raise RuntimeError(f'{model} {experiment}: nonfinite/wrong-shaped result')
    cols=np.linspace(0,len(valid)-1,min(QC_SAMPLE_CELLS,len(valid)),dtype=int)
    qdir=OUTPUT_ROOT/'_qc'/model;qdir.mkdir(parents=True,exist_ok=True)
    stem=f'{experiment}_lat_{a:03d}_{b:03d}'
    rows=quantile_check(obs,hist,raw,corrected,model,experiment,cols)
    pd.DataFrame(rows).to_csv(qdir/(stem+'_quantiles.csv'),index=False)
    summary=dict(model=model,experiment=experiment,n_valid=int(len(valid)),finite_values=True,
        max_sample_quantile_target_error_K=float(max(abs(r['error_K']) for r in rows)),
        gpu_diagnostics=diag,interpretation='Distribution diagnostics only; no hard equality of empirical quantiles is claimed')
    (qdir/(stem+'_qa_status.json')).write_text(json.dumps(summary,indent=2),encoding='utf8')
    return cols

def annual_map_axes(source_map, first, last):
    years=[];doys=[];slices={};offset=0
    for year in range(first,last+1):
        yy,dd=read_time_year_doy(source_map[year])
        validate_year_axis(yy,dd,expected_year=year,calendar=calendar_of(source_map[year]))
        years.append(yy);doys.append(dd);slices[year]=slice(offset,offset+len(yy));offset+=len(yy)
    return np.concatenate(years),np.concatenate(doys),slices


def initialize_unadjusted_block(model,hist_map,nat_map,ssp_maps,a,b):
    """Export even entirely uncalibrated latitude blocks or models without running the GPU."""
    print(f'{model} lat {a}:{b}: no ERA5-valid cells; retaining raw temperatures and sampled natural years',flush=True)
    valid=np.empty(0,dtype=int)
    for experiment,mp,start,end in [('historical',hist_map,TRAIN_START,TRAIN_END),('hist-nat',nat_map,HISTNAT_START,HISTNAT_END)]:
        yy,dd,ss=annual_map_axes(mp,start,end)
        write_corrected_block(np.empty((len(yy),0)),ss,mp,range(start,end+1),model,experiment,a,b,valid)
        if experiment=='hist-nat':yn,dn=yy,dd
    canonical_axes=None
    for scenario,smap in ssp_maps.items():
        yf,df,fs=annual_map_axes(smap,2015,2100)
        fmap=write_corrected_block(np.empty((len(yf),0)),fs,smap,range(2015,2101),model,scenario,a,b,valid)
        keep=yf>=PSEUDO_NAT_START;py,pdoy=yf[keep],df[keep]
        if canonical_axes is None:canonical_axes=(py,pdoy)
        elif not (np.array_equal(py,canonical_axes[0]) and np.array_equal(pdoy,canonical_axes[1])):
            raise RuntimeError('SSP calendars differ: cannot guarantee identical daily natural baseline')
        schedule,slices=sampling_schedule(yn,dn,py,pdoy,PSEUDO_YEAR_SEED,calendar_of(nat_map[HISTNAT_START]),calendar_of(smap[2015]))
        persist_sampling_schedule(model,schedule,py)
        write_pseudo_block(np.empty((len(yn),0)),slices,fmap,range(PSEUDO_NAT_START,2101),model,scenario,a,b,valid,schedule,nat_map)


def process_model_whole(model):
    hist_map=build_year_file_map(model,'historical');nat_map=build_year_file_map(model,'hist-nat')
    ssp_maps={s:build_year_file_map(model,s) for s in SCENARIOS}
    require_years(hist_map,TRAIN_START,TRAIN_END,'historical');require_years(nat_map,HISTNAT_START,HISTNAT_END,'hist-nat')
    for s,mp in ssp_maps.items():require_years(mp,2015,2100,s)
    for mp,y in [(hist_map,TRAIN_START),(nat_map,HISTNAT_START)]+[(mp,2015) for mp in ssp_maps.values()]:assert_standard_grid(mp[y],TARGET_LAT,TARGET_LON)
    stats=[]
    for a in range(0,len(TARGET_LAT),LAT_BLOCK):
        b=min(a+LAT_BLOCK,len(TARGET_LAT));marker=block_marker(model,a,b)
        if RESUME and marker.exists():print(f'{model} skip completed lat {a}:{b}',flush=True);continue
        valid=np.flatnonzero(ERA5_VALID_MASK[a:b,:].ravel())
        if not len(valid):
            initialize_unadjusted_block(model,hist_map,nat_map,ssp_maps,a,b)
            mark_block_done(model,a,b,{'status':'complete_unadjusted','n_valid':0,'pseudo':'sampled raw hist-nat year retained'})
            stats.append({'lat_start':a,'lat_end':b,'n_valid':0});continue
        print(f'{model} lat {a}:{b}: {len(valid)} valid cells',flush=True)
        obs,yo,do=read_era5_valid_series(a,b,valid)
        hist,yh,dh,hs=read_valid_series(hist_map,TRAIN_START,TRAIN_END,a,b,valid)
        hc,hd=gpu_apply_batched_numeric(obs,hist,hist,yo,do,yh,dh,yh,dh)
        cols=temperature_qa(obs,hist,hist,hc,hd,model,'historical',a,b,valid)
        write_corrected_block(hc,hs,hist_map,range(TRAIN_START,TRAIN_END+1),model,'historical',a,b,valid)
        hist_sample=hist[:,cols].copy();hc_sample=hc[:,cols].copy();del hc
        nat,yn,dn,ns=read_valid_series(nat_map,HISTNAT_START,HISTNAT_END,a,b,valid)
        nc,nd=gpu_apply_batched_numeric(obs,hist,nat,yo,do,yh,dh,yn,dn)
        temperature_qa(obs,hist,nat,nc,nd,model,'hist-nat',a,b,valid)
        write_corrected_block(nc,ns,nat_map,range(HISTNAT_START,HISTNAT_END+1),model,'hist-nat',a,b,valid)
        nat_sample=nat[:,cols].copy();del nat
        qdir=OUTPUT_ROOT/'_qc'/model;canonical_axes=None
        for scenario,smap in ssp_maps.items():
            print(f'{scenario}: original algorithm, whole 2015-2100; no extra quantile projection',flush=True)
            raw,yf,df,fs=read_valid_series(smap,2015,2100,a,b,valid)
            corrected,sd=gpu_apply_batched_numeric(obs,hist,raw,yo,do,yh,dh,yf,df)
            temperature_qa(obs,hist,raw,corrected,sd,model,scenario,a,b,valid)
            fmap=write_corrected_block(corrected,fs,smap,range(2015,2101),model,scenario,a,b,valid)
            keep=yf>=PSEUDO_NAT_START;py,pdoy=yf[keep],df[keep]
            if canonical_axes is None:canonical_axes=(py.copy(),pdoy.copy())
            elif not (np.array_equal(py,canonical_axes[0]) and np.array_equal(pdoy,canonical_axes[1])):
                raise RuntimeError('SSP calendars differ: cannot guarantee identical daily natural baseline')
            schedule,source_slices=sampling_schedule(yn,dn,py,pdoy,PSEUDO_YEAR_SEED,calendar_of(nat_map[HISTNAT_START]),calendar_of(smap[2015]))
            persist_sampling_schedule(model,schedule,py)
            write_pseudo_block(nc,source_slices,fmap,range(PSEUDO_NAT_START,2101),model,scenario,a,b,valid,schedule,nat_map)
            indices=np.concatenate([np.arange(source_slices[y].start,source_slices[y].stop) for y in range(PSEUDO_NAT_START,2101)])
            natural_sample=nc[:,cols];pseudo_sample=natural_sample[indices]
            pq=np.quantile(pseudo_sample,[.01,.05,.5,.95,.99],axis=0)-np.quantile(natural_sample,[.01,.05,.5,.95,.99],axis=0)
            status=dict(model=model,scenario=scenario,whole_year_copy=True,shared_schedule=True,seed=PSEUDO_YEAR_SEED,
                max_sample_key_quantile_error_K=float(np.max(abs(pq))),
                note='Finite resampling error is reported, not forced to zero; see histnat_year_sampling.csv')
            (qdir/f'{scenario}_lat_{a:03d}_{b:03d}_sampling_qa.json').write_text(json.dumps(status,indent=2),encoding='utf8')
            # Small chronological QC samples, all stored in Celsius, separate from NetCDF products.
            np.savez_compressed(qdir/f'{scenario}_lat_{a:03d}_{b:03d}_daily_samples.npz',
                raw=(raw[:,cols]-273.15).astype(np.float32),adjusted=(corrected[:,cols]-273.15).astype(np.float32),
                pseudo=(pseudo_sample-273.15).astype(np.float32),years=yf,doy=df,
                hist=(hist_sample-273.15).astype(np.float32),hist_adjusted=(hc_sample-273.15).astype(np.float32),
                hist_years=yh,hist_doy=dh,obs=(obs[:,cols]-273.15).astype(np.float32),obs_years=yo,obs_doy=do,
                histnat_raw=(nat_sample-273.15).astype(np.float32),histnat=(natural_sample-273.15).astype(np.float32),
                nat_years=yn,nat_doy=dn,cells=a*len(TARGET_LON)+valid[cols],units=np.array('degrees_Celsius'),
                pseudo_target_years=np.array(list(schedule)),pseudo_source_years=np.array(list(schedule.values())))
            del raw,corrected,pseudo_sample;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        mark_block_done(model,a,b,{'status':'complete','n_valid':int(len(valid)),'algorithm':'v4.2 whole SSP','pseudo':'whole-year sampling',
            'scientific_validation':'not implied by completion; review quantile and annual diagnostics'})
        stats.append({'lat_start':a,'lat_end':b})
        del obs,hist,nc;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    return stats

def calendar_of(path):
    with Dataset(path) as ds:
        _,_,t,_=get_nc_names(ds)
        cal=str(getattr(ds.variables[t],'calendar','standard')).lower()
    return {'standard':'gregorian','365_day':'noleap','366_day':'all_leap'}.get(cal,cal)

verify_run_manifest()

# Use first model's historical 2000 file as target grid.
_first_hist_map = build_year_file_map(
    MODELS[
        0
    ],
    "historical"
)

require_years(
    _first_hist_map,
    TRAIN_START,
    TRAIN_END,
    "first model historical"
)

TARGET_LAT, TARGET_LON = read_grid(
    _first_hist_map[
        TRAIN_START
    ]
)

print(
    "Target grid:",
    len(
        TARGET_LAT
    ),
    "lat x",
    len(
        TARGET_LON
    ),
    "lon"
)

print(
    "Latitude:",
    TARGET_LAT[
        0
    ],
    "to",
    TARGET_LAT[
        -1
    ]
)

print(
    "Longitude:",
    TARGET_LON[
        0
    ],
    "to",
    TARGET_LON[
        -1
    ]
)

if not np.all(
    np.diff(
        TARGET_LAT
    )
    >
    0
):
    raise ValueError(
        "Target latitude must be ascending."
    )

if not np.all(
    np.diff(
        TARGET_LON
    )
    >
    0
):
    raise ValueError(
        "Target longitude must be ascending."
    )

ERA5_VALID_MASK = prepare_era5_cache(
    TARGET_LAT,
    TARGET_LON
)

print(
    "ERA5 valid cells:",
    int(
        ERA5_VALID_MASK.sum()
    ),
    "/",
    ERA5_VALID_MASK.size
)

if PREPARE_CACHE_ONLY:
    print(
        "ERA5 cache preparation complete; exiting prepare-only worker."
    )
    raise SystemExit(0)


RUN_ALL_MODELS = True

all_stats = {}

failures = []

if RUN_ALL_MODELS:
    for model in MODELS:
        try:
            stats = process_model_whole(
                model
            )

            all_stats[
                model
            ] = stats

        except Exception as e:
            print(
                "\nFAILED MODEL:",
                model
            )

            traceback.print_exc()

            failures.append(
                {
                    "model":
                        model,
                    "error":
                        repr(
                            e
                        )
                }
            )

            fail_log = (
                PROGRESS_DIR
                /
                f"run_failures_{WORKER_TAG}.log"
            )

            with open(
                fail_log,
                "a",
                encoding="utf-8"
            ) as f:
                f.write(
                    "\n"
                    +
                    "=" * 80
                    +
                    "\n"
                )

                f.write(
                    f"MODEL: {model}\n"
                )

                f.write(
                    traceback.format_exc()
                )

                f.write(
                    "\n"
                )

    print(
        "\n"
        +
        "=" * 80
    )

    print(
        "RUN SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        "Completed computation (scientific validation still requires QC review):",
        [
            m
            for m
            in MODELS
            if m
            not in [
                x[
                    "model"
                ]
                for x
                in failures
            ]
        ]
    )

    print(
        "Failed:",
        failures
    )

def progress_summary():
    rows = []

    total_blocks = int(
        np.ceil(
            len(
                TARGET_LAT
            )
            /
            LAT_BLOCK
        )
    )

    for model in MODELS:
        pdir = (
            PROGRESS_DIR
            /
            model
        )

        done = (
            list(
                pdir.glob(
                    "*.done"
                )
            )
            if pdir.exists()
            else
            []
        )

        rows.append(
            {
                "model":
                    model,
                "done_blocks":
                    len(
                        done
                    ),
                "total_blocks":
                    total_blocks,
                "percent":
                    100
                    *
                    len(
                        done
                    )
                    /
                    total_blocks
            }
        )

    return pd.DataFrame(
        rows
    )


progress_summary()
if failures:
    raise SystemExit(1)
