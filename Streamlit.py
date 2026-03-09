import streamlit as st

st.title("Wellbore Force Analyzer")

# Inputs in sidebar
with st.sidebar:
    td       = st.number_input("Target Depth (ft)",   value=15000)
    whp      = st.number_input("Wellhead Pressure (psi)", value=500)
    sf       = st.slider("Safety Factor", 0.5, 1.0, 0.85)
    mode     = st.selectbox("Mode", ["pulling_out", "running_in"])
    run      = st.button("Run Analysis")

if run:
    # plug sidebar values into your existing objects
    ops.target_depth_ft = td
    fluid.whp_psi       = whp
    ops.safety_factor   = sf
    ops.mode            = mode

    results = analyze(survey, fluid, tubing, tool, string, ops)

    # Table
    import pandas as pd
    df = pd.DataFrame([{
        "MD (ft)": r.md, "Required T (lbf)": r.required_tension,
        "Max Safe (lbf)": r.max_safe_tension, "Headroom": r.headroom,
        "Status": r.status
    } for r in results])
    st.dataframe(df)

    # Plot
    plot(results, "force_analysis.png")
    st.image("force_analysis.png")