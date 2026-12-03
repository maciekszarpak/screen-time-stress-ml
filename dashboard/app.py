import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import dashboard_logic as L

# title in the browser tab, wide layout
st.set_page_config(page_title="Screen time and stress", layout="wide")


# cache_resource: the models and the data are loaded once and kept in memory
# (the page is not re-reading the files after every move of a slider)
@st.cache_resource
def get_artifacts():
    return L.load_artifacts()


# if a model file is missing, show a readable message (it says which script to run) instead of a long error
try:
    art = get_artifacts()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()   # stop drawing the page


# cache_data: SHAP is slow, so the result is remembered for the same answers of the user
# (the inputs are passed as a tuple, because the cache needs a hashable argument)
@st.cache_data(show_spinner="Computing SHAP values...")
def get_shap(inputs_tuple):
    return L.explain_risk(art, dict(inputs_tuple))


df = art["data"]   # the cleaned data 
# icons of the recommendations and the colours of the charts
LEVEL_ICON = {"high": "🔴", "medium": "🟠", "info": "🔵", "ok": "🟢"}
BLUE, RED, GREY = "#2b6cb0", "#d64545", "#b9c9dd"


def med(col):
    # median of a column = the starting value of a slider (a typical person)
    return float(df[col].median())


# sidebar: inputs
st.sidebar.title("Your day")
st.sidebar.caption("Type your habits. The results update immediately.")

# the containers keep the visual order (Screen first), but the sleep slider is created first,
# because the maximum of the screen time slider depends on it (sleep + screen <= 24 h)
screen_box = st.sidebar.container()
life_box = st.sidebar.container()

# slider arguments: label, minimum, maximum, starting value, step
life_box.subheader("Lifestyle")
sleep = life_box.slider("Sleep (hours)", 3.0, 11.0, round(med("sleep_hours"), 1), 0.1, key="sleep")
activity = life_box.slider("Days with physical activity per week", 0, 7, int(med("physical_activity_days")))

max_hours = L.max_screen_hours(sleep)   # 24 h - sleep (at most 18 h)
# st.session_state keeps the value of the screen time slider between the runs of the page
if "hours" not in st.session_state:
    st.session_state["hours"] = round(med("device_hours_per_day"), 1)
# if the sleep was increased, the old screen time may be above the new maximum
st.session_state["hours"] = min(st.session_state["hours"], max_hours)

screen_box.subheader("Screen")
hours = screen_box.slider("Screen time (hours per day)", 0.5, max_hours, step=0.1, key="hours",
                          help=f"Maximum = 24 h - sleep = {max_hours:.1f} h.")
unlocks = screen_box.slider("Phone unlocks per day", 0, 400, int(med("phone_unlocks")))
notifs = screen_box.slider("Notifications per day", 0, 1200, int(med("notifications_per_day")), 10)
social = screen_box.slider("Social media (minutes per day)", 0, 640, int(med("social_media_mins")), 5)

# all answers in one dictionary (the keys are the column names of the training data);
# the logic adds the derived features (the 10 h flag and the hours above 10 h) itself
inputs = {"device_hours_per_day": hours, "phone_unlocks": unlocks, "notifications_per_day": notifs,
          "social_media_mins": social, "sleep_hours": sleep, "physical_activity_days": activity}

# prediction of both models: the stress level (regression) and the risk of high stress (classifier)
pred = L.predict(art, inputs)
# warnings about impossible or unusual combinations
for w in L.consistency_warnings(art, inputs):
    st.sidebar.warning(w + " The prediction may be unreliable.")

# header
st.title("Screen time and stress")
st.caption("A research tool based on machine learning. "
           "It shows statistical associations in survey data. It is not a medical diagnosis.")

tab_pred, tab_curve, tab_rec, tab_data, tab_model = st.tabs(
    ["Prediction", "Risk curve and what-if", "Recommendations", "Data and patterns", "About the model"])

# tab: prediction
with tab_pred:
    c1, c2 = st.columns(2)
    risk_pct = pred["risk"] * 100   # risk as a percentage
    with c1:
        st.subheader("Risk of high stress")
        # colour of the gauge: green below the share of high stress in the data (33%), yellow up to 55%, red above
        color = "#2e9e5b" if risk_pct < 33 else ("#e0a526" if risk_pct < 55 else RED)
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=risk_pct, number={"valueformat": ".0f", "suffix": " %"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, 33], "color": "#e6f4ec"}, {"range": [33, 55], "color": "#fbf1d9"},
                             {"range": [55, 100], "color": "#f8e0e0"}]}))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        base = (df["stress_level"] >= L.HIGH_STRESS).mean() * 100
        st.caption(f"High stress means stress of {L.HIGH_STRESS} or more on the scale 1-10. "
                   f"In the whole sample {base:.0f}% of the people are in this group.")
    with c2:
        st.subheader("Estimated stress level")
        # range of the typical error: prediction +/- MAE (from the test data), cut to the scale 1-10
        lo, hi = max(pred["stress"] - art["mae"], 1), min(pred["stress"] + art["mae"], 10)
        st.metric("Stress (scale 1-10)", f"{pred['stress']:.1f}")
        st.write(f"Typical range: **{lo:.1f} - {hi:.1f}** (the typical error of the model is about "
                 f"±{art['mae']:.1f} points).")
        st.caption("The model explains only about 16% of the differences in stress, so treat the result as "
                   "a rough estimate, not an exact number.")

    st.subheader("What drives your risk (SHAP)")
    # SHAP: how much each feature of the classifier moves the risk of this person up (red) or down (blue)
    try:
        contrib, base_pct = get_shap(tuple(sorted(inputs.items())))
        # the 8 largest contributions by absolute value (the largest at the top of the chart)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:8].iloc[::-1]
        figsh = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h",
                                 marker_color=[RED if v > 0 else BLUE for v in top.values],
                                 text=[f"{v:+.1f} pp" for v in top.values], textposition="outside"))
        figsh.update_layout(title=f"Contribution of each feature to your risk (average risk in the sample: "
                                  f"{base_pct:.0f}%)",
                            xaxis_title="percentage points of risk", height=400)
        st.plotly_chart(figsh, width="stretch")
        st.caption("SHAP shows how much each feature moves your risk up (red) or down (blue) compared with the "
                   "average person. The flag 'screen time above 10 h' is computed from the number you typed, so its "
                   "effect partly overlaps with screen time itself.")
    except ImportError:
        st.info("SHAP is not installed. Run  python -m pip install shap  and restart the dashboard.")

    st.subheader("Where you are compared with the others")
    m1, m2, m3 = st.columns(3)
    # percentile = the share of people in the data with a lower value than the user;
    # delta_color="off": the small text under the number stays grey (it is not "good" or "bad")
    m1.metric("Screen time", f"{hours:.1f} h", f"{L.percentile(df, 'device_hours_per_day', hours):.0f}th percentile",
              delta_color="off")
    m2.metric("Phone unlocks", f"{unlocks}", f"{L.percentile(df, 'phone_unlocks', unlocks):.0f}th percentile",
              delta_color="off")
    m3.metric("Sleep", f"{sleep:.1f} h", f"{L.percentile(df, 'sleep_hours', sleep):.0f}th percentile",
              delta_color="off")

    # bars: mean stress in the screen time groups; the group of the user is blue, the others grey
    ht = L.hours_table(df)
    mine = L.hours_bin(hours)
    figh = go.Figure(go.Bar(x=ht["hours"], y=ht["mean_stress"],
                            marker_color=[BLUE if str(b) == mine else GREY for b in ht["hours"]],
                            text=[f"{v:.1f}" for v in ht["mean_stress"]], textposition="outside"))
    figh.update_layout(title="Mean stress by screen time group (your group is highlighted)",
                       xaxis=dict(title="hours per day", type="category"),
                       yaxis=dict(title="mean stress", range=[0, 10]), height=360)
    st.plotly_chart(figh, width="stretch")

# tab: risk curve and what-if
with tab_curve:
    st.subheader("How the risk changes with screen time")
    # the risk for every value of screen time (the other habits are scaled with it); red dot = the user now
    curve = L.risk_curve(art, inputs)
    figc = go.Figure()
    figc.add_trace(go.Scatter(x=curve["hours"], y=curve["risk"] * 100, mode="lines", line=dict(color=BLUE, width=3),
                              name="model risk"))
    figc.add_trace(go.Scatter(x=[hours], y=[risk_pct], mode="markers", marker=dict(size=14, color=RED),
                              name="you now"))
    figc.add_vline(x=L.SCREEN_THRESHOLD, line_dash="dash", line_color="grey",
                   annotation_text=f"{L.SCREEN_THRESHOLD} h")
    figc.update_layout(xaxis_title="screen time (hours per day)", yaxis=dict(title="risk of high stress (%)",
                       range=[0, 100]), height=400)
    st.plotly_chart(figc, width="stretch")
    st.caption("Your other habits are scaled together with screen time (more time on screens means "
               "proportionally more unlocks, notifications and social media). The step at 10 h comes from "
               "the real pattern in the data.")

    st.subheader("What if you change your habits?")
    c1, c2 = st.columns(2)
    d_hours = c1.slider("How many hours less on screens?", 0.0, 6.0, 1.0, 0.5)
    d_sleep = c2.slider("How many hours more sleep?", 0.0, 3.0, 0.0, 0.5)
    # the same prediction after the change (the models run again with the new values)
    new = L.what_if(art, inputs, hours_delta=d_hours, sleep_delta=d_sleep)
    k1, k2, k3 = st.columns(3)
    k1.metric("Risk now", f"{risk_pct:.0f} %")
    # delta_color="inverse": a lower risk is green, a higher one is red
    k2.metric("Risk after the change", f"{new['risk'] * 100:.0f} %", f"{(new['risk'] - pred['risk']) * 100:+.0f} pp",
              delta_color="inverse")
    k3.metric("Stress after the change", f"{new['stress']:.1f}", f"{new['stress'] - pred['stress']:+.1f}",
              delta_color="inverse")
    st.caption("This is the model's prediction from observational data, not a promise: the data cannot show "
               "whether a change of habits would really lower the stress of a given person.")

# tab: recommendations
with tab_rec:
    st.subheader("Recommendations from the data")
    st.caption("Every recommendation comes from a pattern in the surveyed group. These are statistical "
               "associations, not proof that a change of habit will lower your stress.")
    # the recommendations are rules based on the data patterns (not a machine learning model)
    for r in L.recommendations(art, inputs):
        with st.container(border=True):
            st.markdown(f"{LEVEL_ICON[r['level']]} **{r['title']}**")
            st.write(r["text"])

# tab: data
with tab_data:
    st.subheader("What the data show")
    c1, c2 = st.columns(2)
    with c1:
        # Spearman correlation with stress (red = stress goes up, blue = stress goes down)
        corr = L.correlations_with_stress(df)
        figr = go.Figure(go.Bar(x=corr.values, y=corr.index, orientation="h",
                                marker_color=[RED if v > 0 else BLUE for v in corr.values]))
        figr.update_layout(title="Spearman correlation with stress", height=420, xaxis_title="rho")
        st.plotly_chart(figr, width="stretch")
    with c2:
        # one point = one person; Scattergl is a faster scatter plot (many points)
        figs = go.Figure(go.Scattergl(x=df["device_hours_per_day"], y=df["stress_level"], mode="markers",
                                      marker=dict(size=4, opacity=0.25, color=BLUE)))
        figs.add_vline(x=L.SCREEN_THRESHOLD, line_dash="dash", line_color="red",
                       annotation_text=f"threshold {L.SCREEN_THRESHOLD} h")
        figs.update_layout(title="Screen time and stress (one point = one person)", height=420,
                           xaxis_title="hours per day", yaxis_title="stress")
        st.plotly_chart(figs, width="stretch")
    st.info("Stress is almost flat up to about 8 h of screen time and rises clearly above 10 h. "
            "Sleep matters mostly as a deficit: stress is high below 6 h and flattens after 8 h. "
            "Productivity cannot be predicted from these data.")

# tab: about the model
with tab_model:
    st.subheader("About the model")
    st.write(f"Stress estimate: **{art['reg']['name']}**. Risk of high stress: **{art['clf']['name']}**. "
             f"Data: {len(df)} people, {len(art['reg']['features'])} input features (screen, phone use, sleep, "
             f"lifestyle).")
    # tables saved by the training scripts: the chosen set and the comparison of all the feature sets
    for folder, fname, title in [
            (L.REG_DIR, f"results_regression_{L.regression_label()}.csv", "Regression results (stress 1-10)"),
            (L.REG_DIR, "compare_sets_regression.csv", "Regression: comparison of the feature sets"),
            (L.CLASS_DIR, f"results_binary_{L.binary_label()}.csv", "Classification results (high stress)"),
            (L.CLASS_DIR, "compare_sets_binary.csv", "Classification: comparison of the feature sets")]:
        p = folder / fname
        if p.exists():
            with st.expander(title):
                st.dataframe(pd.read_csv(p), width="stretch")
    # the limitations are written on the page, so the user does not over-trust the numbers
    st.markdown("""
**Limitations**
- The regression model explains about 16% of the variation in stress, and the risk model separates the groups
  moderately (ROC-AUC about 0.69). It is a rough tool, not a precise one.
- The relations are correlational: it is not known whether screens raise stress, or stressed people use screens more.
- Sleep quality, study time and the derived features (digital load index, social share, short sleep flag) are not inputs: they added
  nothing to the model and made its interpretation misleading.
- Psychological scores (anxiety, depression, ...) are not used as inputs, because they are rather consequences of stress.
- Productivity is not predicted, because no model did better than guessing the mean.
""")
