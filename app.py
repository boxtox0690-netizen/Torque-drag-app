import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

st.set_page_config(page_title="Torque & Drag Calculator", layout="wide")
st.title("Torque & Drag Calculator (Soft-string vs Stiff-string)")

st.markdown("""
Upload a directional survey (CSV or XLSX) with columns like **MD**, **Inc** (inclination, deg), **Azi** (azimuth, deg).
Then enter pipe/mud/friction inputs and click **Run Analysis**.
""")

# ---------------- Inputs ----------------
st.sidebar.header("Drillstring & Mud Parameters")
hole_size = st.sidebar.number_input("Hole Size (in)", value=8.5)
dc_od = st.sidebar.number_input("Drill Collar OD (in)", value=7.0)
dp_od = st.sidebar.number_input("Drill Pipe OD (in)", value=6.625)
dc_ppf = st.sidebar.number_input("Drill Collar ppf", value=117.42)
dp_ppf = st.sidebar.number_input("Drill Pipe ppf", value=20.89)
dc_len = st.sidebar.number_input("Drill Collar Length (ft)", value=400.0)
mud_wt = st.sidebar.number_input("Mud Weight (ppg)", value=12.0)

mu_pickup = st.sidebar.number_input("Friction μ (Pickup)", value=0.25)
mu_slack = st.sidebar.number_input("Friction μ (Slackoff)", value=0.20)

step_ft = st.sidebar.number_input("Step size along well (ft)", value=25.0, min_value=5.0, max_value=200.0)

# Upload survey
uploaded_file = st.file_uploader("Upload Survey File (CSV/XLSX)", type=["csv","xlsx"])
survey = None
if uploaded_file:
    try:
        if uploaded_file.name.lower().endswith(".xlsx"):
            survey = pd.read_excel(uploaded_file)
        else:
            survey = pd.read_csv(uploaded_file)
        st.write("Survey Preview:", survey.head())
    except Exception as e:
        st.error(f"Could not read file: {e}")

# ---------------- Helpers ----------------
def find_col(possible, cols):
    low = {c.lower().replace(" ","").replace("_",""): c for c in cols}
    for p in possible:
        key = p.lower().replace(" ","").replace("_","")
        if key in low:
            return low[key]
    # fallback: startswith
    for c in cols:
        n = c.lower().replace(" ","").replace("_","")
        for p in possible:
            if n.startswith(p.lower().replace(" ","").replace("_","")):
                return c
    return None

def buoyed_weights(dc_ppf, dp_ppf, mud_ppg):
    steel_ppg = 65.4
    BF = 1 - mud_ppg/steel_ppg
    dc_w = dc_ppf * BF / 12.0  # lbf/in
    dp_w = dp_ppf * BF / 12.0
    return dc_w, dp_w, BF

def dogleg_angle(i1_deg, a1_deg, i2_deg, a2_deg):
    i1 = math.radians(i1_deg); i2 = math.radians(i2_deg)
    dA = math.radians(a2_deg - a1_deg)
    cos_theta = math.cos(i1)*math.cos(i2) + math.sin(i1)*math.sin(i2)*math.cos(dA)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.acos(cos_theta)

# ---------------- Models ----------------
def integrate_soft(mu, sign, md, inc, azi, w_arr):
    T = 0.0
    for i in range(len(md)-1, 0, -1):
        ds_in = (md[i] - md[i-1]) * 12
        theta = math.radians(0.5*(inc[i]+inc[i-1]))
        w_local = 0.5*(w_arr[i]+w_arr[i-1])
        d_alpha = dogleg_angle(inc[i-1], azi[i-1], inc[i], azi[i])
        capstan = math.exp(sign * mu * d_alpha)
        axial = w_local * math.sin(theta) * ds_in
        friction = mu * w_local * math.cos(theta) * ds_in
        T = T * capstan + axial + sign*friction
    return T

def integrate_stiff(mu, sign, md, inc, azi, w_arr):
    T = 0.0
    for i in range(len(md)-1, 0, -1):
        ds_in = (md[i] - md[i-1]) * 12
        theta = math.radians(0.5*(inc[i]+inc[i-1]))
        w_local = 0.5*(w_arr[i]+w_arr[i-1])
        d_alpha = dogleg_angle(inc[i-1], azi[i-1], inc[i], azi[i])
        kappa = d_alpha / max(ds_in, 1e-9)
        N = T*kappa + w_local*math.cos(theta)
        dT = (w_local*math.sin(theta) + sign*mu*N)*ds_in
        T = T + dT
    return T

# ---------------- Run Analysis ----------------
if survey is not None and st.button("Run Analysis"):
    # Get columns robustly
    cols = list(survey.columns)
    md_col  = find_col(["md","measuredepth","measuredepthft","measureddepth"], cols)
    inc_col = find_col(["inc","incl","inclination"], cols)
    azi_col = find_col(["azi","azm","azimuth"], cols)
    if not md_col or not inc_col or not azi_col:
        st.error("Could not detect columns. Please ensure your file has MD, Inc (deg), Azi (deg) columns.")
        st.stop()

    df = survey[[md_col, inc_col, azi_col]].dropna().sort_values(md_col).reset_index(drop=True)
    df.columns = ["MD_ft","Inc_deg","Azi_deg"]

    # Interpolate survey to step_ft
    md = df["MD_ft"].to_numpy()
    inc = df["Inc_deg"].to_numpy()
    azi = df["Azi_deg"].to_numpy()
    md_dense = np.arange(md.min(), md.max()+1e-6, step_ft)
    inc_dense = np.interp(md_dense, md, inc)
    azi_dense = np.interp(md_dense, md, azi)

    # Buoyed weights and string makeup
    dc_w, dp_w, BF = buoyed_weights(dc_ppf, dp_ppf, mud_wt)
    collar_top = md_dense.max() - dc_len
    w_arr = np.where(md_dense >= collar_top, dc_w, dp_w)

    # Hookload vs depth arrays
    depths = md_dense[1:]
    hook_soft_pick = np.array([integrate_soft(mu_pickup,+1, md_dense[:k+1], inc_dense[:k+1], azi_dense[:k+1], w_arr[:k+1]) for k in range(1,len(md_dense))])
    hook_soft_slack= np.array([integrate_soft(mu_slack,-1, md_dense[:k+1], inc_dense[:k+1], azi_dense[:k+1], w_arr[:k+1]) for k in range(1,len(md_dense))])
    hook_stiff_pick= np.array([integrate_stiff(mu_pickup,+1, md_dense[:k+1], inc_dense[:k+1], azi_dense[:k+1], w_arr[:k+1]) for k in range(1,len(md_dense))])
    hook_stiff_slack=np.array([integrate_stiff(mu_slack,-1, md_dense[:k+1], inc_dense[:k+1], azi_dense[:k+1], w_arr[:k+1]) for k in range(1,len(md_dense))])

    # Plot
    st.subheader("Hookload vs Depth")
    fig, ax = plt.subplots(figsize=(6,8))
    ax.plot(hook_soft_pick, depths, label="Soft Pickup")
    ax.plot(hook_soft_slack, depths, label="Soft Slack-off")
    ax.plot(hook_stiff_pick, depths, label="Stiff Pickup")
    ax.plot(hook_stiff_slack, depths, label="Stiff Slack-off")
    ax.invert_yaxis()
    ax.set_xlabel("Hookload (lbf)")
    ax.set_ylabel("Depth (ft)")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    # Results table + download
    results = pd.DataFrame({
        "Depth_ft": depths,
        "Soft_Pickup_lbf": hook_soft_pick,
        "Soft_Slackoff_lbf": hook_soft_slack,
        "Stiff_Pickup_lbf": hook_stiff_pick,
        "Stiff_Slackoff_lbf": hook_stiff_slack
    })
    st.subheader("Results Table")
    st.dataframe(results, use_container_width=True)
    st.download_button("Download Results CSV", results.to_csv(index=False), "torque_drag_results.csv")

    # Info panel
    st.info(f"Buoyancy factor BF = {BF:.4f}. Buoyed unit weights: DC={dc_w:.3f} lbf/in, DP={dp_w:.3f} lbf/in. "
            f"Friction: μ_pickup={mu_pickup}, μ_slackoff={mu_slack}. Step size = {step_ft} ft.")
