import os
import json
import numpy as np
import pandas as pd
import streamlit as st
from typing import List, Tuple

# =============================================================================
# Dist-O-Meter — Streamlit UI
# - Geometric distance via law of sines
# - FORTUNA model prediction (params read from JSON)
# - Reported uncertainty = |FORTUNA - Geometric| with a small floor
#
# Notes:
# * Units: angles in degrees [°], baseline & distance in meters [m]
# * Widget formatting: angles one decimal (0.5° steps), baseline integer meters,
#   outputs two decimals.
# =============================================================================

# ---------------------------
# Tunable UI / model constants
# ---------------------------
UNCERT_REL_MIN = 0.01    # ≥ 1% of distance as a lower bound on Δ
UNCERT_ABS_MIN = 0.05    # ≥ 5 cm as absolute floor on Δ
UNCERT_INFO = 0.20       # 20% of distance → "moderate"
UNCERT_WARN = 0.50       # 50% of distance → "high"
DEVICE_MIN_RANGE = 10.0  # [m] used in guidance only
DEVICE_MAX_RANGE = 500.0 # [m] used in guidance only
AVAILABLE_BASES: List[int] = [2, 3, 6, 8, 10, 12, 15, 20]  # recommended sizes

# ---------------------------
# Page / App config
# ---------------------------
st.set_page_config(
    page_title="Dist-O-Meter",
    page_icon=":material/distance:",
    layout="wide"
)

st.header(":material/measuring_tape: Dist-O-Meter", divider=True,
          help=(
              "This app computes the geometric distance and shows an uncertainty "
              "derived from the disagreement with the FORTUNA model. "
              "Tip: Use the quick validation to compare with your own rough estimate."
          ))

# ---------------------------
# Paths & model params
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
PARAM_PATH = os.path.join(DATA_DIR, "model_params.json")

@st.cache_resource(show_spinner=False)
def load_params(path: str):
    """
    Read model parameters saved by fortuna.py from JSON.
    Expected keys: {a, c, m, n, mse} or {a, c, m, n, rmse}.
    """
    with open(path, "r", encoding="utf-8") as f:
        P = json.load(f)
    a, c, m, n = P["a"], P["c"], P["m"], P["n"]
    rmse = float(P.get("rmse", np.sqrt(P.get("mse", 0.0))))  # support either key
    mse = float(P.get("mse", rmse**2))
    return {"a": a, "c": c, "m": m, "n": n, "rmse": rmse, "mse": mse}

PARAMS = load_params(PARAM_PATH)
A, C, M, N, RMSE, MSE = (
    PARAMS["a"], PARAMS["c"], PARAMS["m"], PARAMS["n"], PARAMS["rmse"], PARAMS["mse"]
)

# ---------------------------
# Core model
# ---------------------------
def predict_distance(alpha_deg: float, beta_deg: float, base: float) -> float:
    """
    FORTUNA model prediction (same formula as fortuna.model).
    """
    a_r = np.radians(alpha_deg)
    b_r = np.radians(beta_deg)
    denom = np.sin(M * a_r + N * b_r)
    if np.abs(denom) < 1e-6:
        # numeric guard to avoid division by zero
        denom = np.sign(denom) * 1e-6 if denom != 0 else 1e-6
    num = base * np.sin(b_r)
    return A * (num / denom) + C

def distance_geom(alpha_deg: float, beta_deg: float, base: float) -> float:
    """
    Geometric distance by law of sines:
        d = B * sin(beta) / sin(alpha + beta)
    """
    a_r = np.radians(alpha_deg)
    b_r = np.radians(beta_deg)
    denom = np.sin(a_r + b_r)
    if np.abs(denom) < 1e-6:
        # numeric guard to avoid division by zero
        denom = np.sign(denom) * 1e-6 if denom != 0 else 1e-6
    return base * np.sin(b_r) / denom

def sanity_check(alpha_deg: float, beta_deg: float, base: float):
    """
    Validate inputs and give actionable feedback.
    Returns: (ok: bool, message: str, severity: 'error'|'warning'|'info')
    """
    # Hard limits
    if not (0.0 < alpha_deg < 180.0):
        return False, "Alpha must be between 0° and 180°.", "error"
    if not (0.0 < beta_deg < 180.0):
        return False, "Beta must be between 0° and 180°.", "error"
    if base <= 0:
        return False, "Baseline must be > 0.", "error"

    msgs = []
    # Geometry ill-conditioning if alpha+beta is near 180°
    close_to_180 = abs((alpha_deg + beta_deg) - 180.0)
    if close_to_180 < 2.0:
        msgs.append("α+β is within 2° of 180° → denominator tiny (ill-conditioned).")
    # Poor parallax if beta is very small
    if beta_deg < 2.0:
        msgs.append("β < 2° → very small parallax. Increase baseline or adjust setup.")

    # Gentle nudge to use recommended baseline sizes
    if base not in set(AVAILABLE_BASES):
        msgs.append(f"Baseline {base:g} m is not in the recommended set: {AVAILABLE_BASES}.")

    if msgs:
        return True, " ".join(msgs), "warning"
    return True, "Inputs look OK.", "info"

# ---------------------------
# Baseline helpers
# ---------------------------
def suggest_baseline(d: float) -> int:
    """
    Rule of thumb: baseline ≈ distance / 10 (clamped to device range),
    snapped to AVAILABLE_BASES.
    """
    if d <= 0:
        return AVAILABLE_BASES[0]
    desired = max(DEVICE_MIN_RANGE, min(DEVICE_MAX_RANGE, float(d))) / 10.0
    return min(AVAILABLE_BASES, key=lambda b: abs(b - desired))

@st.cache_resource(show_spinner=False)
def baseline_guidance_pairs() -> List[Tuple[str, int]]:
    """
    Build readable distance ranges for each baseline using midpoints between sizes.
    Ranges are clamped to [DEVICE_MIN_RANGE, DEVICE_MAX_RANGE] meters.
    """
    sizes = AVAILABLE_BASES
    mids  = [(sizes[i] + sizes[i+1]) / 2 for i in range(len(sizes)-1)]
    bounds = [0] + mids + [float("inf")]
    pairs = []
    for i, b in enumerate(sizes):
        lo = bounds[i] * 10
        hi = bounds[i+1] * 10
        lo_c = max(int(round(DEVICE_MIN_RANGE)), int(round(lo)))
        hi_c = min(int(round(DEVICE_MAX_RANGE)), int(round(hi if hi != float("inf") else DEVICE_MAX_RANGE)))
        if lo_c <= hi_c:
            pairs.append((f"{lo_c}–{hi_c}", b))
    return pairs

# ---------------------------
# UI — Tabs
# ---------------------------
tab_calc, tab_help = st.tabs([
    "Distance calculator",
    "User manual",
])

# ---------------------------
# Tab 1 — Distance calculator
# ---------------------------
with tab_calc:
    st.subheader("Distance calculator")
    st.markdown(
        "Enter the measured angles and chosen baseline. "
        "The app computes the **geometric distance** and shows an **uncertainty** derived "
        "from the disagreement between the geometric model and the FORTUNA model."
    )

    # Schematic
    st.image(
        "images/triangulation.png",
        caption=None,
        use_container_width=True,
    )
    st.caption(
        "Image source: ESO – "
        "[vt-2004/Background/Info G4](https://www.eso.org/public/outreach/eduoff/vt-2004/Background/Infol2/EIS-G4_pf.html)"
    )

    # ---------------------------
    # Baseline guidance (right after image)
    # ---------------------------
    st.markdown("### Baseline guidance (rule: baseline ≈ distance / 10)")
    if "est_input" not in st.session_state:
        st.session_state.est_input = 25.0  # default estimate for guidance
    est = st.number_input(
        "Estimated distance [m] (by eye)",
        value=float(st.session_state.est_input),
        min_value=0.0,
        step=1.0,
        format="%.2f",
        key="est_input",
        help="A rough guess helps to choose a suitable baseline before measuring."
    )
    rec_est = suggest_baseline(est if est > 0 else 25.0)
    st.metric("Recommended baseline (by estimate)", f"{rec_est} m")
    with st.expander("Distance ranges → baseline"):
        lines = [f"- **{rng} m** → **{b} m**" for rng, b in baseline_guidance_pairs()]
        st.markdown("\n".join(lines))

    # ---------------------------
    # Calculation
    # ---------------------------
    st.markdown("### Calculation")

    c1, c2, c3 = st.columns(3)
    alpha = c1.number_input(
        "Alpha [°]",
        value=70.0, min_value=0.0, max_value=180.0,
        step=0.5, format="%.1f",
        help="Angle between baseline and line of sight at the first point."
    )
    beta  = c2.number_input(
        "Beta [°]",
        value=20.0, min_value=0.0, max_value=180.0,
        step=0.5, format="%.1f",
        help="Angle between baseline and line of sight at the second point."
    )
    base  = c3.number_input(
        "Baseline [m]",
        value=6.0, min_value=1.0,
        step=1.0, format="%.0f",
        help="Distance between the two measurement points (choose one of the recommended sizes)."
    )

    ok, msg, sev = sanity_check(alpha, beta, base)
    if sev == "error":
        st.error(msg)
    elif sev == "warning":
        st.warning(msg)
    else:
        st.info(msg)

    # Session container for saved measurements
    if "measurements" not in st.session_state:
        st.session_state["measurements"] = []

    if ok:
        # Core calculations
        d_geom = distance_geom(alpha, beta, base)
        d_fort = predict_distance(alpha, beta, base)

        # Uncertainty: absolute disagreement + small floor (prevents 0)
        delta_raw = abs(d_fort - d_geom)
        delta = max(delta_raw, UNCERT_REL_MIN * abs(d_geom), UNCERT_ABS_MIN)

        # Main result
        st.metric("Predicted distance", f"{d_geom:.2f} m ± {delta:.2f} m")

        # Two concise quality indicators:
        # 1) Uncertainty level Δ/d
        rel_unc = delta / max(1e-9, abs(d_geom))
        if rel_unc > UNCERT_WARN:
            st.warning(f"Uncertainty ≈ {100*rel_unc:.0f}% of distance. Consider a larger baseline or adjust angles.")
        elif rel_unc > UNCERT_INFO:
            st.info(f"Uncertainty ≈ {100*rel_unc:.0f}% of distance.")
        else:
            st.success(f"Uncertainty ≈ {100*rel_unc:.0f}% of distance.")

        # 2) Deviation vs. user estimate (if provided)
        if est > 0:
            rel_dev = abs(d_geom - est) / max(1e-9, est)
            if rel_dev < UNCERT_INFO:
                st.success(f"Close to your estimate (≈{100*rel_dev:.0f}% error).")
            elif rel_dev < UNCERT_WARN:
                st.info(f"Moderate deviation (≈{100*rel_dev:.0f}% error).")
            else:
                st.warning(f"Large deviation (≈{100*rel_dev:.0f}% error). Re-check angles/baseline.")

        # Show formula (geometric)
        st.latex(r"d \;=\; \frac{B\,\sin(\beta)}{\sin(\alpha+\beta)}")

        # Compact summary line
        st.caption(
            f"Geometric (law of sines): {d_geom:.2f} m • "
            f"FORTUNA: {d_fort:.2f} m • |Δ|={delta_raw:.2f} m"
        )

        # Details (formulas, params, interpretation)
        with st.expander("Detail calculation"):
            st.markdown(f"""
### Formulas

**Geometric distance**
$$
d = \\frac{{B\\,\\sin(\\beta)}}{{\\sin(\\alpha+\\beta)}}
$$

**FORTUNA prediction**
$$
\\hat d = a\\cdot\\frac{{B\\,\\sin(\\beta)}}{{\\sin(m\\alpha + n\\beta)}} + c
$$

**Reported uncertainty**
$$
\\Delta = \\lvert \\hat d - d \\rvert \\quad (\\text{{with a small floor }}\\Delta_{{\\min}})
$$

### Parameters
- a = {A:.6f}, c = {C:.6f}, m = {M:.6f}, n = {N:.6f}
- RMSE (training): ≈ {RMSE:.2f} m  *(used as background info, not for the interval)*

### How to read it
- **Δ/d < 20%** → typically fine.  
- **20–50%** → usable but be cautious.  
- **>50%** → geometry likely poor → increase baseline or adjust angles.
""")

    # ---------------------------
    # Save measurements
    # ---------------------------
    st.markdown("### Save measurements")

    col_save, col_hint = st.columns([1,3])
    with col_save:
        can_save = ok and ('d_geom' in locals())
        if st.button("Save measurement", type="primary", disabled=not can_save,
                     help="Stores the current input & result to the editable table below."):
            st.session_state.measurements.append({
                "alpha_deg": round(alpha, 1),
                "beta_deg": round(beta, 1),
                "baseline_m": round(base, 0),
                "d_geom_m": round(d_geom, 2),
                "d_fort_m": round(d_fort, 2),
                "uncertainty_m": round(delta, 2),
                "est_eye_m": round(est, 2),
            })
    with col_hint:
        st.caption("Adds the current values to the table. You can edit rows and download them as CSV.")

    # Editable table & CSV download
    df_meas = pd.DataFrame(st.session_state.measurements)
    edited = st.data_editor(
        df_meas,
        num_rows="dynamic",
        use_container_width=True,
        key="meas_editor",
    )
    st.session_state.measurements = edited.to_dict(orient="records")

    csv = edited.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download measurements (.csv)",
        data=csv,
        file_name="measurements.csv",
        mime="text/csv",
        help="Download the current measurement table as a CSV file.",
    )

# ---------------------------
# Tab 2 — User manual
# ---------------------------
with tab_help:
    st.subheader("User manual")
    st.markdown("### Quick guide")
    st.markdown("""
1. Set the target and position the device.
2. Estimate the distance and choose an appropriate **baseline length**.
3. Fix the baseline on the ground using the markers.
4. Enter the chosen baseline length in the app.
5. Align the device **parallel to the baseline**.
6. Aim at the target and measure the angle between baseline and target (**alpha**).
7. Enter **alpha** in the app.
8. Move to the second measurement point; align **parallel to the baseline**.
9. Aim at the target and measure the angle (**beta**).
10. Enter **beta** in the app.
11. The app shows the **distance including uncertainty**. Optionally save the measurement.
12. When finished, **download the measurements** as a `.csv` file.

See detailed instructions in the video below.
""")
    st.markdown("### Detailed instructions")
    st.video("https://www.youtube.com/watch?v=tPfepQXcjnQ")
