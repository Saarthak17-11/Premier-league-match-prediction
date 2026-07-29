import streamlit as st
import pandas as pd
import numpy as np
import joblib
from collections import defaultdict

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Premier League Match Predictor",
    page_icon="⚽",
    layout="wide"
)

# --------------------------------------------------------------------------
# Load model, encoders, and historical data (cached)
# --------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("random_forest.pkl")
    home_encoder = joblib.load("home_encoder.pkl")
    away_encoder = joblib.load("away_encoder.pkl")
    target_encoder = joblib.load("target_encoder.pkl")
    return model, home_encoder, away_encoder, target_encoder


@st.cache_resource
def build_team_state(csv_path, window=5):
    """
    Replays the entire match history in chronological order to rebuild the
    same rolling-form, head-to-head, and Elo state used during training.
    The final state (after the last match on file) represents each team's
    "current" form and is what we use to engineer features for a
    hypothetical upcoming fixture.
    """
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    df["HomePoints"] = df["FT Result"].map({"H": 3, "D": 1, "A": 0})
    df["AwayPoints"] = df["FT Result"].map({"H": 0, "D": 1, "A": 3})

    # rolling stat history per team
    stat_history = defaultdict(lambda: defaultdict(list))

    stat_pairs = [
        ("HomePoints", "AwayPoints", "Form"),
        ("FTH Goals", "FTA Goals", "GF"),
        ("FTA Goals", "FTH Goals", "GA"),
        ("H Shots", "A Shots", "Shots"),
        ("H SOT", "A SOT", "SOT"),
        ("H Corners", "A Corners", "Corners"),
        ("H Yellow", "A Yellow", "Yellow"),
        ("H Red", "A Red", "Red"),
    ]

    h2h = defaultdict(lambda: {"HomeWins": 0, "AwayWins": 0, "Draws": 0})
    elo = defaultdict(lambda: 1500.0)
    K = 20

    for _, row in df.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]

        # update rolling stat histories AFTER using them (order doesn't
        # matter here since we only need the final state)
        for home_col, away_col, name in stat_pairs:
            stat_history[name][home].append(row[home_col])
            stat_history[name][away].append(row[away_col])

        # head-to-head
        pair = tuple(sorted([home, away]))
        stats = h2h[pair]
        if row["FT Result"] == "H":
            if home == pair[0]:
                stats["HomeWins"] += 1
            else:
                stats["AwayWins"] += 1
        elif row["FT Result"] == "A":
            if away == pair[0]:
                stats["HomeWins"] += 1
            else:
                stats["AwayWins"] += 1
        else:
            stats["Draws"] += 1

        # elo
        home_elo, away_elo = elo[home], elo[away]
        expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
        expected_away = 1 - expected_home
        if row["FT Result"] == "H":
            actual_home, actual_away = 1, 0
        elif row["FT Result"] == "A":
            actual_home, actual_away = 0, 1
        else:
            actual_home, actual_away = 0.5, 0.5
        elo[home] = home_elo + K * (actual_home - expected_home)
        elo[away] = away_elo + K * (actual_away - expected_away)

    teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
    last_date = df["Date"].max()

    return {
        "stat_history": stat_history,
        "h2h": h2h,
        "elo": elo,
        "teams": teams,
        "window": window,
        "last_date": last_date,
        "n_matches": len(df),
    }


def recent_mean(values, window):
    recent = values[-window:]
    return float(np.mean(recent)) if recent else 0.0


def build_feature_row(state, home_team, away_team, home_encoder, away_encoder):
    window = state["window"]
    hist = state["stat_history"]
    elo = state["elo"]
    h2h = state["h2h"]

    def team_stats(team):
        form = recent_mean(hist["Form"][team], window)
        gf = recent_mean(hist["GF"][team], window)
        ga = recent_mean(hist["GA"][team], window)
        shots = recent_mean(hist["Shots"][team], window)
        sot = recent_mean(hist["SOT"][team], window)
        corners = recent_mean(hist["Corners"][team], window)
        yellow = recent_mean(hist["Yellow"][team], window)
        red = recent_mean(hist["Red"][team], window)
        gd = gf - ga
        shot_acc = sot / (shots + 1e-6)
        conversion = gf / (sot + 1e-6)
        attack = (gf + sot) / 2
        discipline = yellow + 3 * red
        return dict(
            Form5=form, GF5=gf, GA5=ga, GD5=gd, Shots5=shots, SOT5=sot,
            ShotAccuracy=shot_acc, Conversion=conversion, Corners5=corners,
            Yellow5=yellow, Red5=red, Discipline=discipline, Attack=attack,
        )

    h = team_stats(home_team)
    a = team_stats(away_team)

    pair = tuple(sorted([home_team, away_team]))
    stats = h2h[pair]
    total = stats["HomeWins"] + stats["AwayWins"] + stats["Draws"]
    if home_team == pair[0]:
        h2h_home_wins, h2h_away_wins = stats["HomeWins"], stats["AwayWins"]
    else:
        h2h_home_wins, h2h_away_wins = stats["AwayWins"], stats["HomeWins"]
    h2h_draws = stats["Draws"]
    h2h_home_rate = h2h_home_wins / (total + 1e-6)
    h2h_away_rate = h2h_away_wins / (total + 1e-6)

    home_elo, away_elo = elo[home_team], elo[away_team]
    elo_diff = home_elo - away_elo
    home_elo_prob = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
    away_elo_prob = 1 - home_elo_prob

    row = {
        "HomeTeam": home_encoder.transform([home_team])[0],
        "AwayTeam": away_encoder.transform([away_team])[0],

        "Home_Form5": h["Form5"], "Away_Form5": a["Form5"],
        "Form_Diff": h["Form5"] - a["Form5"],

        "Home_GF5": h["GF5"], "Away_GF5": a["GF5"], "GF_Diff": h["GF5"] - a["GF5"],
        "Home_GA5": h["GA5"], "Away_GA5": a["GA5"], "GA_Diff": h["GA5"] - a["GA5"],
        "Home_GD5": h["GD5"], "Away_GD5": a["GD5"], "GD_Diff": h["GD5"] - a["GD5"],

        "Home_Shots5": h["Shots5"], "Away_Shots5": a["Shots5"],
        "Shots_Diff": h["Shots5"] - a["Shots5"],

        "Home_SOT5": h["SOT5"], "Away_SOT5": a["SOT5"], "SOT_Diff": h["SOT5"] - a["SOT5"],

        "Home_ShotAccuracy": h["ShotAccuracy"], "Away_ShotAccuracy": a["ShotAccuracy"],
        "ShotAccuracy_Diff": h["ShotAccuracy"] - a["ShotAccuracy"],

        "Home_Conversion": h["Conversion"], "Away_Conversion": a["Conversion"],
        "Conversion_Diff": h["Conversion"] - a["Conversion"],

        "Home_Corners5": h["Corners5"], "Away_Corners5": a["Corners5"],
        "Corners_Diff": h["Corners5"] - a["Corners5"],

        "Home_Yellow5": h["Yellow5"], "Away_Yellow5": a["Yellow5"],
        "Yellow_Diff": h["Yellow5"] - a["Yellow5"],
        "Home_Red5": h["Red5"], "Away_Red5": a["Red5"], "Red_Diff": h["Red5"] - a["Red5"],
        "Home_Discipline": h["Discipline"], "Away_Discipline": a["Discipline"],
        "Discipline_Diff": h["Discipline"] - a["Discipline"],

        "Home_Attack": h["Attack"], "Away_Attack": a["Attack"],
        "Attack_Diff": h["Attack"] - a["Attack"],

        "H2H_HomeWins": h2h_home_wins, "H2H_AwayWins": h2h_away_wins, "H2H_Draws": h2h_draws,
        "H2H_HomeWinRate": h2h_home_rate, "H2H_AwayWinRate": h2h_away_rate,

        "Home_Elo": home_elo, "Away_Elo": away_elo, "Elo_Diff": elo_diff,
        "Home_Elo_Prob": home_elo_prob, "Away_Elo_Prob": away_elo_prob,
    }

    return row, h, a, home_elo, away_elo


# --------------------------------------------------------------------------
# Load everything
# --------------------------------------------------------------------------
model, home_encoder, away_encoder, target_encoder = load_artifacts()
state = build_team_state("pl_20_25.csv")

RESULT_LABELS = {"H": "Home Win", "D": "Draw", "A": "Away Win"}
RESULT_COLORS = {"H": "#2ecc71", "D": "#f1c40f", "A": "#e74c3c"}

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("⚽ Match Setup")
st.sidebar.caption(
    f"Model trained on {state['n_matches']} matches "
    f"(through {state['last_date'].date()})."
)

teams = state["teams"]
home_team = st.sidebar.selectbox("Home Team", teams, index=teams.index("Arsenal") if "Arsenal" in teams else 0)
away_default_options = [t for t in teams if t != home_team]
away_team = st.sidebar.selectbox(
    "Away Team",
    away_default_options,
    index=away_default_options.index("Chelsea") if "Chelsea" in away_default_options else 0
)

predict_clicked = st.sidebar.button("🔮 Predict Result", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Features (recent form, goals, shots, discipline, head-to-head, Elo "
    "rating) are recomputed live from the last 5 matches of each team in "
    "the historical dataset, exactly as during training."
)

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
st.title("⚽ Premier League Match Result Predictor")
st.write(
    "Pick a home and away team in the sidebar and hit **Predict Result** to "
    "get a win / draw / loss probability from the trained Random Forest model."
)

if home_team == away_team:
    st.warning("Home and Away teams must be different.")
    st.stop()

if predict_clicked:
    row, h_stats, a_stats, home_elo, away_elo = build_feature_row(
        state, home_team, away_team, home_encoder, away_encoder
    )

    feature_order = list(model.feature_names_in_)
    X = pd.DataFrame([row])[feature_order]

    probs = model.predict_proba(X)[0]
    classes = target_encoder.inverse_transform(model.classes_)
    prob_map = dict(zip(classes, probs))

    predicted_class = classes[int(np.argmax(probs))]

    # ---------------- Result headline ----------------
    st.markdown("## Prediction")
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        st.metric(f"{home_team} Win", f"{prob_map.get('H', 0)*100:.1f}%")
    with c2:
        st.metric("Draw", f"{prob_map.get('D', 0)*100:.1f}%")
    with c3:
        st.metric(f"{away_team} Win", f"{prob_map.get('A', 0)*100:.1f}%")

    st.success(
        f"**Most likely outcome: {RESULT_LABELS[predicted_class]}** "
        f"({prob_map[predicted_class]*100:.1f}% confidence)"
    )

    # ---------------- Probability bar chart ----------------
    chart_df = pd.DataFrame({
        "Outcome": [f"{home_team} Win", "Draw", f"{away_team} Win"],
        "Probability": [prob_map.get("H", 0), prob_map.get("D", 0), prob_map.get("A", 0)],
    }).set_index("Outcome")
    st.bar_chart(chart_df, use_container_width=True)

    st.markdown("---")

    # ---------------- Team form comparison ----------------
    st.markdown("## Recent Form Snapshot (last 5 matches)")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### 🏠 {home_team}")
        st.metric("Elo Rating", f"{home_elo:.0f}")
        st.metric("Avg Points / Game", f"{h_stats['Form5']:.2f}")
        st.metric("Goals Scored (avg)", f"{h_stats['GF5']:.2f}")
        st.metric("Goals Conceded (avg)", f"{h_stats['GA5']:.2f}")
        st.metric("Shots on Target (avg)", f"{h_stats['SOT5']:.2f}")

    with col2:
        st.markdown(f"### ✈️ {away_team}")
        st.metric("Elo Rating", f"{away_elo:.0f}")
        st.metric("Avg Points / Game", f"{a_stats['Form5']:.2f}")
        st.metric("Goals Scored (avg)", f"{a_stats['GF5']:.2f}")
        st.metric("Goals Conceded (avg)", f"{a_stats['GA5']:.2f}")
        st.metric("Shots on Target (avg)", f"{a_stats['SOT5']:.2f}")

    st.markdown("---")

    # ---------------- Head to head ----------------
    st.markdown("## Head-to-Head History")
    hh, ha, hd = row["H2H_HomeWins"], row["H2H_AwayWins"], row["H2H_Draws"]
    st.write(f"**{home_team} wins:** {hh}  |  **Draws:** {hd}  |  **{away_team} wins:** {ha}")

    with st.expander("View raw engineered features used for this prediction"):
        st.dataframe(X.T.rename(columns={0: "Value"}), use_container_width=True)

else:
    st.info("Select two teams in the sidebar and click **Predict Result** to see the forecast.")
