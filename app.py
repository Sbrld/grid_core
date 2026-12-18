import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="GridCore | Grid Stability Predictor", layout="wide")

# Exact feature order used in train_model.py (the saved pipeline expects this order)
FEATURE_COLS = [
    "tau1", "tau2", "tau3", "tau4",
    "p2", "p3", "p4",
    "g1", "g2", "g3", "g4",
    "tau_mean", "g_mean",
]
INPUT_KEYS = FEATURE_COLS[:11]  # the 11 values the user enters

# Dataset averages, used by the Reset button and for the metric deltas
TAU_AVG, G_AVG = 5.25, 0.525

DEFAULTS = {
    "tau1": 5.25, "tau2": 5.25, "tau3": 5.25, "tau4": 5.25,
    "p2": -1.25, "p3": -1.25, "p4": -1.25,
    "g1": 0.53, "g2": 0.53, "g3": 0.53, "g4": 0.53,
}
STABLE_EXAMPLE = {
    "tau1": 2.77, "tau2": 0.62, "tau3": 4.56, "tau4": 0.70,
    "p2": -1.35, "p3": -1.94, "p4": -1.52,
    "g1": 0.21, "g2": 0.47, "g3": 0.14, "g4": 0.81,
}
UNSTABLE_EXAMPLE = {
    "tau1": 5.40, "tau2": 2.38, "tau3": 5.40, "tau4": 7.20,
    "p2": -1.29, "p3": -1.15, "p4": -1.34,
    "g1": 0.98, "g2": 0.85, "g3": 0.80, "g4": 0.78,
}

# Input sections: (label, widget keys for the 4 node columns, min, max).
# None in the power row is the derived p1 field, which the user cannot edit.
NODE_NAMES = ["Producer (1)", "Consumer (2)", "Consumer (3)", "Consumer (4)"]
SECTIONS = [
    ("**Reaction time, tau** :gray[(0.50 - 10.00 s)]", ["tau1", "tau2", "tau3", "tau4"], 0.50, 10.00),
    ("**Price elasticity, g** :gray[(0.05 - 1.00)]", ["g1", "g2", "g3", "g4"], 0.05, 1.00),
    ("**Nominal power, p** :gray[(-2.00 to -0.50)]", [None, "p2", "p3", "p4"], -2.00, -0.50),
]
P1_HELP = ("p1 = -(p2 + p3 + p4), so produced and consumed power are balanced. We drop it before "
           "modelling because it is fully determined by p2, p3 and p4 (multicollinearity).")

# Colors for the schematic: neutral before a prediction, then green or red
STATE_COLORS = {None: "#64748B", 0: "#1F6E43", 1: "#B42318"}

# Small CSS block: page width, card look and aligned metric digits
st.markdown(
    """
<style>
/* Keep the page narrow so it fits on a laptop or projector screen */
.block-container { max-width: 1040px; padding: 2.5rem 1.5rem 2rem; }
/* Cards (bordered containers with a key): white, light border, small radius */
.st-key-input_card, .st-key-result_card, .st-key-grid_card {
    background: #FFFFFF; border-color: #E2E8F0 !important; border-radius: 8px !important;
}
/* Monospace digits so the metric values line up */
[data-testid="stMetricValue"] {
    font-family: "Source Code Pro", monospace; font-variant-numeric: tabular-nums; font-size: 1.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    # Load the trained StandardScaler + RBF SVM pipeline once
    return joblib.load("model.joblib")


def load_preset(values):
    # Copy the preset into the input widgets and clear the old result
    st.session_state.update(values)
    st.session_state.pop("result", None)


def explain(tau_mean, g_mean):
    # One plain sentence comparing the averages with the dataset averages
    slow, strong = tau_mean > TAU_AVG, g_mean > G_AVG
    if slow and strong:
        return ("Both tau_mean and g_mean are above the dataset averages, and slow, strong "
                "reactions to price changes usually make the grid unstable.")
    if slow:
        return ("tau_mean is above the dataset average, and slow reactions to price changes "
                "usually make the grid unstable.")
    if strong:
        return ("g_mean is above the dataset average, and strong reactions to price changes "
                "usually make the grid unstable.")
    return ("Both tau_mean and g_mean are at or below the dataset averages, and fast, moderate "
            "reactions to price changes usually keep the grid stable.")


def grid_svg(v, p1, color):
    # Draw the 4-node star grid with the current values written inside each node.
    # Node: (number, circle x, circle y, radius, label, label x, label y, p value)
    nodes = [
        (1, 180, 82, 38, "Producer 1", 180, 36, p1),
        (2, 52, 56, 34, "Node 2", 52, 14, v["p2"]),
        (3, 308, 56, 34, "Node 3", 308, 14, v["p3"]),
        (4, 180, 182, 34, "Node 4", 238, 186, v["p4"]),
    ]
    svg = ('<svg viewBox="0 0 360 220" style="width:100%;max-width:440px;height:auto;'
           'display:block;margin:0 auto" role="img" aria-label="4-node star grid">')
    # Lines first, so the white circles cover their ends
    for _, x, y, *_ in nodes[1:]:
        svg += f'<line x1="180" y1="82" x2="{x}" y2="{y}" stroke="{color}" stroke-width="1.8"/>'
    for n, x, y, r, label, lx, ly, p in nodes:
        ring, width = (color, 2.4) if n == 1 else ("#94A3B8", 1.2)
        svg += f'<circle cx="{x}" cy="{y}" r="{r}" fill="#FFFFFF" stroke="{ring}" stroke-width="{width}"/>'
        svg += (f'<text x="{lx}" y="{ly}" text-anchor="middle" font-size="12" '
                f'font-weight="600" fill="#1F2937">{label}</text>')
        values = [f"p{n} = {p:.2f}", f"tau{n} = {v[f'tau{n}']:.2f}", f"g{n} = {v[f'g{n}']:.2f}"]
        for dy, text in zip((-12.5, 0, 12.5), values):
            svg += (f'<text x="{x}" y="{y + dy}" text-anchor="middle" dominant-baseline="middle" '
                    f'font-size="11" fill="#334155">{text}</text>')
    return svg + "</svg>"


# Fill the inputs with dataset averages on the first load
for key, val in DEFAULTS.items():
    st.session_state.setdefault(key, val)

model = load_model()

# Current inputs and derived values (widget values are already in session_state)
inputs = {key: st.session_state[key] for key in INPUT_KEYS}
tau_mean = (inputs["tau1"] + inputs["tau2"] + inputs["tau3"] + inputs["tau4"]) / 4
g_mean = (inputs["g1"] + inputs["g2"] + inputs["g3"] + inputs["g4"]) / 4
p1 = -(inputs["p2"] + inputs["p3"] + inputs["p4"])

# Header
st.title("Electrical Grid Stability Predictor")
st.write(
    "Enter the parameters of a 4-node star electrical grid (one producer and three consumers), "
    "and our tuned RBF SVM model will predict whether the grid stays stable or becomes unstable."
)
st.caption("Team GridCore (Project #63) | RBF SVM | Test Accuracy: 97.15% | Macro F1: 0.9692")

col_inputs, col_result = st.columns([1.35, 1], gap="large")

# Left column: input panel
with col_inputs:
    with st.container(border=True, key="input_card"):
        st.subheader("Grid Parameters")
        b1, b2, b3 = st.columns(3)
        b1.button("Stable example", on_click=load_preset, args=(STABLE_EXAMPLE,), width="stretch")
        b2.button("Unstable example", on_click=load_preset, args=(UNSTABLE_EXAMPLE,), width="stretch")
        b3.button("Reset", on_click=load_preset, args=(DEFAULTS,), width="stretch")

        # Column headers: one column per node
        for col, name in zip(st.columns(4), NODE_NAMES):
            col.caption(f"**{name}**")

        for title, keys, low, high in SECTIONS:
            st.markdown(title)
            for col, key in zip(st.columns(4), keys):
                if key is None:
                    col.number_input("p1 (derived)", value=p1, format="%.2f", disabled=True, help=P1_HELP)
                else:
                    col.number_input(key, min_value=low, max_value=high, step=0.01, format="%.2f", key=key)

        if st.button("Predict", type="primary", width="stretch"):
            # Build one row with the same 13 columns, in the same order, as in training
            row = pd.DataFrame([{**inputs, "tau_mean": tau_mean, "g_mean": g_mean}])[FEATURE_COLS]
            pred = int(model.predict(row)[0])
            confidence = float(model.predict_proba(row)[0][pred])
            st.session_state.result = {"inputs": inputs, "pred": pred, "confidence": confidence}

# Only show a result if it was made with the inputs that are on screen now
stale = "result" in st.session_state and st.session_state.result["inputs"] != inputs
result = None if stale else st.session_state.get("result")
pred = result["pred"] if result else None

# Right column: prediction result and grid schematic
with col_result:
    with st.container(border=True, key="result_card"):
        st.subheader("Prediction Result")
        if result is None:
            st.info("The inputs changed. Click Predict to update the result." if stale
                    else "Pick an example or enter your own values, then click Predict.")
        else:
            if pred == 0:
                st.success("Prediction: Stable Grid")
            else:
                st.error("Prediction: Unstable Grid")
            st.progress(result["confidence"], text=f"Confidence: {result['confidence']:.1%}")

            # Above-average tau_mean or g_mean is shown in red, because both push toward instability
            tau_delta = tau_mean - TAU_AVG
            g_delta = g_mean - G_AVG
            m1, m2, m3 = st.columns(3)
            m1.metric("tau_mean", f"{tau_mean:.2f} s", f"{tau_delta:+.2f} vs avg",
                      delta_color="inverse" if round(tau_delta, 2) else "off")
            m2.metric("g_mean", f"{g_mean:.3f}", f"{g_delta:+.3f} vs avg",
                      delta_color="inverse" if round(g_delta, 3) else "off")
            m3.metric("p1 (derived)", f"{p1:.2f}")
            st.write(explain(tau_mean, g_mean))

    with st.container(border=True, key="grid_card"):
        st.subheader("4-Node Star Grid Schematic")
        st.markdown(grid_svg(inputs, p1, STATE_COLORS[pred]), unsafe_allow_html=True)
        st.caption("4-node star grid topology (1 producer connected to 3 consumers).")

# Bottom section: background for the Q&A
with st.expander("About the model and dataset"):
    st.markdown(
        "**Team GridCore:** Yerkin Sherniyaz and Sabyrkhanov Aldair (Project #63).  \n"
        "**Dataset:** 10,000 simulated rows from the Electrical Grid Stability dataset, "
        "36.2% stable and 63.8% unstable.  \n"
        "**Preprocessing:** we dropped `stab` because it directly reveals the label (data leakage) "
        "and `p1` because it equals -(p2 + p3 + p4) (multicollinearity). We added `tau_mean` and "
        "`g_mean`, and the scaling runs inside a scikit-learn `Pipeline`."
    )
    comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "Decision Tree (depth=10)", "KNN (k=11)",
                  "Tuned RBF SVM (C=10, gamma=scale)"],
        "Test Accuracy": [0.8205, 0.8470, 0.8865, 0.9715],
        "Test Macro F1": [0.8015, 0.8328, 0.8704, 0.9692],
        "CV Macro F1": [0.7956, 0.8325, 0.8475, 0.9579],
    })
    number_format ={col: st.column_config.NumberColumn(format="%.4f") for col in comparison.columns[1:]}
    st.dataframe(comparison, hide_index=True, width="stretch", column_config=number_format)
    st.write(
        "Limitation: most errors happen close to the stability boundary (when |stab| is near 0), "
        "and the model is trained on simulated data, not on measurements from a real grid."
    )
