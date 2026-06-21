"""
tools.py
Analysis functions the agent can call against deeponet_experiments.pkl.

Each function operates on the already-loaded `EXPERIMENTS` list (see
data_loader.py) and returns a JSON-serializable dict — this is what gets
fed back to the LLM as a tool result.

DATA SHAPE REMINDER (confirmed from the actual uploaded file)
---------------------------------------------------------------
EXPERIMENTS is a list of 10 dicts, each with:
  exp_id      str    - description of the run
  T_C, T_K    float  - temperature
  t_min       array  - time points (minutes)
  rh_frac     array  - set RH as a fraction (0-1)
  rh_meas     array  - measured RH as a fraction (0-1)
  mass_mg     array  - sample mass over time
  Nw          array  - normalized moisture uptake (key target variable)
  m_dry       float  - dry mass reference
  seg_bounds  list    - [(start_idx, end_idx, rh_value_percent), ...]
  rh_steps    list    - RH value sequence (percent, e.g. 11.0 not 0.11)
"""

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit


def _get_exp(experiments, exp_index: int):
    if exp_index < 0 or exp_index >= len(experiments):
        raise ValueError(f"exp_index must be between 0 and {len(experiments) - 1}")
    return experiments[exp_index]


# ---------------------------------------------------------------------------
# Tool: list_experiments
# ---------------------------------------------------------------------------
def list_experiments(experiments) -> dict:
    """Summarize every experiment: index, temperature, length, RH range."""
    summary = []
    for i, e in enumerate(experiments):
        summary.append({
            "exp_index": i,
            "exp_id": e["exp_id"],
            "T_C": e["T_C"],
            "n_points": len(e["t_min"]),
            "n_segments": len(e["seg_bounds"]),
            "t_max_min": float(e["t_min"][-1]),
            "rh_min_pct": float(min(e["rh_steps"])),
            "rh_max_pct": float(max(e["rh_steps"])),
            "Nw_max": float(np.nanmax(e["Nw"])),
        })
    return {"experiments": summary}


# ---------------------------------------------------------------------------
# Tool: get_experiment_stats
# ---------------------------------------------------------------------------
def get_experiment_stats(experiments, exp_index: int) -> dict:
    """Descriptive statistics for one experiment's Nw (moisture uptake) and mass."""
    e = _get_exp(experiments, exp_index)
    nw = e["Nw"]
    mass = e["mass_mg"]
    return {
        "exp_index": exp_index,
        "exp_id": e["exp_id"],
        "T_C": e["T_C"],
        "n_points": len(e["t_min"]),
        "Nw_stats": {
            "min": float(np.nanmin(nw)),
            "max": float(np.nanmax(nw)),
            "mean": float(np.nanmean(nw)),
            "std": float(np.nanstd(nw)),
        },
        "mass_mg_stats": {
            "min": float(np.nanmin(mass)),
            "max": float(np.nanmax(mass)),
            "mean": float(np.nanmean(mass)),
        },
        "m_dry": float(e["m_dry"]),
        "rh_steps_pct": e["rh_steps"],
    }


# ---------------------------------------------------------------------------
# Tool: get_segment_stats
# ---------------------------------------------------------------------------
def get_segment_stats(experiments, exp_index: int) -> dict:
    """Per-RH-segment statistics: how much moisture uptake/loss happened in
    each RH step, and how fast (rate of change)."""
    e = _get_exp(experiments, exp_index)
    nw = e["Nw"]
    t = e["t_min"]

    segments = []
    for seg_idx, (i0, i1, rh) in enumerate(e["seg_bounds"]):
        if i1 <= i0 or i1 > len(nw):
            continue
        nw_seg = nw[i0:i1]
        t_seg = t[i0:i1]
        delta_nw = float(nw_seg[-1] - nw_seg[0])
        delta_t = float(t_seg[-1] - t_seg[0]) if len(t_seg) > 1 else 0.0
        rate = delta_nw / delta_t if delta_t > 0 else None
        segments.append({
            "segment_index": seg_idx,
            "rh_pct": rh,
            "start_idx": i0,
            "end_idx": i1,
            "n_points": i1 - i0,
            "duration_min": delta_t,
            "Nw_start": float(nw_seg[0]),
            "Nw_end": float(nw_seg[-1]),
            "delta_Nw": delta_nw,
            "uptake_rate_per_min": rate,
        })

    return {"exp_index": exp_index, "T_C": e["T_C"], "segments": segments}


# ---------------------------------------------------------------------------
# Tool: detect_outlier_segments
# ---------------------------------------------------------------------------
def detect_outlier_segments(experiments, exp_index: int, z_threshold: float = 2.0) -> dict:
    """Flag RH segments whose uptake rate is a statistical outlier relative
    to other segments in the SAME experiment (z-score on uptake_rate_per_min)."""
    seg_data = get_segment_stats(experiments, exp_index)["segments"]
    rates = [s["uptake_rate_per_min"] for s in seg_data if s["uptake_rate_per_min"] is not None]

    if len(rates) < 3:
        return {"exp_index": exp_index, "outliers": [], "note": "Not enough segments with valid rates to compute outliers."}

    rates_arr = np.array(rates)
    z_scores = np.abs(stats.zscore(rates_arr))

    outliers = []
    rate_i = 0
    for s in seg_data:
        if s["uptake_rate_per_min"] is None:
            continue
        z = float(z_scores[rate_i])
        if z >= z_threshold:
            outliers.append({**s, "z_score": z})
        rate_i += 1

    return {"exp_index": exp_index, "z_threshold": z_threshold, "outliers": outliers}


# ---------------------------------------------------------------------------
# Tool: compare_experiments
# ---------------------------------------------------------------------------
def compare_experiments(experiments, exp_indices: list) -> dict:
    """Compare summary stats (max Nw, mean uptake rate, duration) across
    multiple experiments, e.g. to see how temperature affects uptake."""
    comparisons = []
    for idx in exp_indices:
        e = _get_exp(experiments, idx)
        nw = e["Nw"]
        t = e["t_min"]
        overall_rate = float((nw[-1] - nw[0]) / (t[-1] - t[0])) if t[-1] > t[0] else None
        comparisons.append({
            "exp_index": idx,
            "exp_id": e["exp_id"],
            "T_C": e["T_C"],
            "Nw_max": float(np.nanmax(nw)),
            "duration_min": float(t[-1]),
            "overall_avg_rate_per_min": overall_rate,
            "n_segments": len(e["seg_bounds"]),
            "rh_range_pct": [float(min(e["rh_steps"])), float(max(e["rh_steps"]))],
        })
    return {"compared_experiments": comparisons}


# ---------------------------------------------------------------------------
# Tool: fit_gab_isotherm
# ---------------------------------------------------------------------------
def _gab_model(rh, m0, c, k):
    """GAB (Guggenheim-Anderson-de Boer) sorption isotherm model.
    rh in fraction (0-1). Returns equilibrium moisture content."""
    return (m0 * c * k * rh) / ((1 - k * rh) * (1 - k * rh + c * k * rh))


def fit_gab_isotherm(experiments, exp_index: int) -> dict:
    """Fit the GAB isotherm model to the equilibrium Nw value at the END of
    each RH segment (approximating equilibrium moisture content vs RH).
    This is a standard model in your research domain (GAB isotherm)."""
    e = _get_exp(experiments, exp_index)
    seg_data = get_segment_stats(experiments, exp_index)["segments"]

    # Use only the "up" portion (ascending RH) for a cleaner equilibrium curve,
    # since desorption can show hysteresis.
    rh_vals = []
    nw_eq = []
    seen_rh = set()
    for s in seg_data:
        rh = s["rh_pct"] / 100.0  # convert to fraction
        if rh in seen_rh:
            continue  # skip repeated RH values from the descending leg
        seen_rh.add(rh)
        rh_vals.append(rh)
        nw_eq.append(s["Nw_end"])

    rh_arr = np.array(rh_vals)
    nw_arr = np.array(nw_eq)

    if len(rh_arr) < 4:
        return {"exp_index": exp_index, "fit_success": False,
                "note": "Not enough distinct RH points to fit GAB (need >= 4)."}

    try:
        popt, pcov = curve_fit(
            _gab_model, rh_arr, nw_arr,
            p0=[0.05, 10.0, 0.8],
            bounds=([0, 0, 0], [1, 100, 1]),
            maxfev=5000,
        )
        m0, c, k = popt
        residuals = nw_arr - _gab_model(rh_arr, *popt)
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((nw_arr - np.mean(nw_arr)) ** 2))
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else None

        return {
            "exp_index": exp_index,
            "T_C": e["T_C"],
            "fit_success": True,
            "gab_params": {"m0": float(m0), "C": float(c), "K": float(k)},
            "r_squared": r_squared,
            "n_points_used": len(rh_arr),
            "rh_values_used_pct": (rh_arr * 100).tolist(),
        }
    except Exception as ex:
        return {"exp_index": exp_index, "fit_success": False, "error": str(ex)}


# ---------------------------------------------------------------------------
# Tool registry - maps tool name (as exposed to the LLM) to the function
# ---------------------------------------------------------------------------
TOOL_FUNCTIONS = {
    "list_experiments": list_experiments,
    "get_experiment_stats": get_experiment_stats,
    "get_segment_stats": get_segment_stats,
    "detect_outlier_segments": detect_outlier_segments,
    "compare_experiments": compare_experiments,
    "fit_gab_isotherm": fit_gab_isotherm,
}
