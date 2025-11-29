
import streamlit as st
import pandas as pd, numpy as np, joblib, json, os

st.set_page_config(page_title="T20 Win Predictor", layout="wide")
st.title("T20 Win Predictor — Live Demo")

MODEL_FILE = "model.pkl"
FEAT_FILE = "column_features.json"

if not os.path.exists(MODEL_FILE) or not os.path.exists(FEAT_FILE):
    st.error("model.pkl or column_features.json missing. Upload both files.")
else:
    model = joblib.load(MODEL_FILE)
    features = json.load(open(FEAT_FILE))

    st.sidebar.header("Input match state")

    innings = st.sidebar.selectbox("Innings", [1,2], index=1)

    # HUMAN-FRIENDLY INPUT
    ui_over = st.sidebar.number_input("Over (1–20)", 1, 20, 10)
    ui_ball = st.sidebar.number_input("Ball (1–6)", 1, 6, 4)

    cum_runs = st.sidebar.number_input("Current Runs", 0, 500, 110)
    cum_wkts = st.sidebar.number_input("Wickets down", 0, 10, 2)
    target = st.sidebar.number_input("Target (if chasing)", 0, 500, 170)

    if st.sidebar.button("Predict"):
        # CONVERT TO MODEL FORMAT
        over = ui_over - 1
        ball_in_over = ui_ball - 1

        state = {
            "innings": int(innings),
            "over": int(over),
            "ball_in_over": int(ball_in_over),
            "cum_runs": int(cum_runs),
            "cum_wkts": int(cum_wkts),
            "target": int(target) if innings == 2 else 0
        }

        # FEATURE ENGINEERING (same as model training)
        balls_bowled = state["over"] * 6 + state["ball_in_over"]
        state["balls_bowled"] = balls_bowled

        state["is_innings2"] = 1 if innings == 2 else 0
        state["balls_left"] = max(0, 120 - balls_bowled) if innings == 2 else 120 - balls_bowled
        state["runs_left"] = max(0, state["target"] - state["cum_runs"] + 1) if innings == 2 else 0

        state["overs_bowled"] = balls_bowled / 6 if balls_bowled > 0 else 0
        state["crr"] = state["cum_runs"] / state["overs_bowled"] if state["overs_bowled"] else 0
        state["rrr"] = (
            state["runs_left"] / (state["balls_left"] / 6)
            if state["is_innings2"] == 1 and state["balls_left"] > 0
            else 0
        )

        state["phase_powerplay"] = 1 if state["over"] <= 5 else 0
        state["phase_middle"] = 1 if 6 <= state["over"] <= 15 else 0
        state["phase_death"] = 1 if state["over"] >= 16 else 0

        X = pd.DataFrame([state])[features]
        prob = model.predict_proba(X)[0][1]

        st.metric("Win Probability (Batting Team)", f"{prob*100:.1f}%")

        st.write("Model Input State:")
        st.json(state)
