
import math
from statistics import NormalDist
from typing import Dict, Tuple

import pandas as pd
import streamlit as st


# -----------------------------
# Helper functions
# -----------------------------
def safe_rate(successes: float, users: float) -> float:
    if users <= 0:
        return 0.0
    return successes / users


def two_proportion_z_test(success_c: float, n_c: float, success_t: float, n_t: float) -> Dict[str, float]:
    """Return conversion rates, absolute lift, relative lift, z-stat, p-value, and 95% CI."""
    p_c = safe_rate(success_c, n_c)
    p_t = safe_rate(success_t, n_t)
    diff = p_t - p_c

    pooled = (success_c + success_t) / (n_c + n_t)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t)) if n_c > 0 and n_t > 0 else 0

    if se_pooled == 0:
        z = 0.0
        p_value = 1.0
    else:
        z = diff / se_pooled
        p_value = 2 * (1 - NormalDist().cdf(abs(z)))

    # Unpooled standard error for confidence interval
    se_unpooled = math.sqrt((p_c * (1 - p_c) / n_c) + (p_t * (1 - p_t) / n_t)) if n_c > 0 and n_t > 0 else 0
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    rel_lift = (diff / p_c) if p_c > 0 else 0.0

    return {
        "control_rate": p_c,
        "treatment_rate": p_t,
        "absolute_lift": diff,
        "relative_lift": rel_lift,
        "z_stat": z,
        "p_value": p_value,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def guardrail_assessment(control: float, treatment: float, threshold_pct: float = 20.0) -> Dict[str, float | str | bool]:
    """Simple guardrail check based on relative increase."""
    if control == 0:
        rel_change = float("inf") if treatment > 0 else 0.0
    else:
        rel_change = (treatment - control) / control

    degraded = rel_change > (threshold_pct / 100)

    if degraded and rel_change >= 1:
        severity = "Severe"
    elif degraded:
        severity = "Warning"
    else:
        severity = "Safe"

    return {
        "relative_change": rel_change,
        "degraded": degraded,
        "severity": severity,
    }


def make_decision(stats: Dict[str, float], guardrail_bad: bool, mde_pct: float, alpha: float = 0.05) -> Tuple[str, str]:
    """Decision matrix: Ship / Kill / Iterate / Investigate."""
    significant = stats["p_value"] < alpha
    positive = stats["absolute_lift"] > 0
    practical = stats["relative_lift"] >= (mde_pct / 100)

    if guardrail_bad:
        if significant and positive:
            return (
                "INVESTIGATE",
                "The primary metric is positive, but at least one guardrail degraded. Do not ship to 100% yet. Fix the issue or run a smaller follow-up test.",
            )
        return (
            "KILL / DO NOT SHIP",
            "The primary result is not strong enough and guardrails show harm. This is not safe to launch.",
        )

    if significant and positive and practical:
        return (
            "SHIP",
            "The treatment is statistically significant, practically meaningful, and guardrails look safe.",
        )

    if significant and positive and not practical:
        return (
            "ITERATE",
            "The result is statistically significant, but the lift is smaller than the practical threshold. Improve the feature and test again.",
        )

    if significant and not positive:
        return (
            "KILL",
            "The treatment significantly hurts the primary metric.",
        )

    return (
        "ITERATE",
        "The result is not statistically significant. The team should improve the change, collect more data, or redesign the experiment.",
    )


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="AI-Assisted A/B Testing Decision Assistant",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 AI-Assisted A/B Testing Decision Assistant")

st.markdown(
    """
This prototype helps product and analytics teams evaluate an A/B test using:
- a two-proportion z-test,
- a 95% confidence interval,
- practical significance,
- guardrail checks,
- and a simple Ship / Kill / Iterate / Investigate decision framework.
"""
)

with st.sidebar:
    st.header("Project Settings")
    alpha = st.number_input("Significance level alpha", min_value=0.001, max_value=0.20, value=0.05, step=0.01)
    mde_pct = st.number_input("Practical lift threshold / MDE (%)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)
    guardrail_threshold = st.number_input("Guardrail warning threshold: relative increase (%)", min_value=0.0, max_value=500.0, value=20.0, step=5.0)
    st.caption("Example: if crash rate increases more than 20%, the app flags it as a guardrail problem.")

tab1, tab2, tab3 = st.tabs(["Manual Input", "CSV Upload", "About"])

with tab1:
    st.subheader("Primary Metric")
    st.caption("Use this for conversion rate, click-through rate, signup rate, purchase rate, or other proportion-based metrics.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Control Group")
        control_users = st.number_input("Control users", min_value=1, value=10000, step=100)
        control_conversions = st.number_input("Control conversions", min_value=0, max_value=int(control_users), value=500, step=10)

    with col2:
        st.markdown("### Treatment Group")
        treatment_users = st.number_input("Treatment users", min_value=1, value=10000, step=100)
        treatment_conversions = st.number_input("Treatment conversions", min_value=0, max_value=int(treatment_users), value=560, step=10)

    stats = two_proportion_z_test(control_conversions, control_users, treatment_conversions, treatment_users)

    st.divider()
    st.subheader("Guardrail Metrics")
    st.caption("Guardrails are metrics that must not get worse, such as crash rate, support tickets, churn, or page load time.")

    g1, g2, g3 = st.columns(3)

    with g1:
        crash_c = st.number_input("Control crash rate (%)", min_value=0.0, max_value=100.0, value=0.12, step=0.01) / 100
        crash_t = st.number_input("Treatment crash rate (%)", min_value=0.0, max_value=100.0, value=0.15, step=0.01) / 100

    with g2:
        support_c = st.number_input("Control support tickets / day", min_value=0.0, value=85.0, step=1.0)
        support_t = st.number_input("Treatment support tickets / day", min_value=0.0, value=90.0, step=1.0)

    with g3:
        churn_c = st.number_input("Control churn rate (%)", min_value=0.0, max_value=100.0, value=2.10, step=0.05) / 100
        churn_t = st.number_input("Treatment churn rate (%)", min_value=0.0, max_value=100.0, value=2.15, step=0.05) / 100

    guardrails = {
        "Crash rate": guardrail_assessment(crash_c, crash_t, guardrail_threshold),
        "Support tickets/day": guardrail_assessment(support_c, support_t, guardrail_threshold),
        "Churn rate": guardrail_assessment(churn_c, churn_t, guardrail_threshold),
    }
    guardrail_bad = any(g["degraded"] for g in guardrails.values())

    decision, explanation = make_decision(stats, guardrail_bad, mde_pct, alpha)

    st.divider()
    st.subheader("Results")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Control rate", pct(stats["control_rate"]))
    m2.metric("Treatment rate", pct(stats["treatment_rate"]))
    m3.metric("Relative lift", pct(stats["relative_lift"]))
    m4.metric("p-value", f"{stats['p_value']:.4f}")

    ci_col1, ci_col2, ci_col3 = st.columns(3)
    ci_col1.metric("Absolute lift", pct(stats["absolute_lift"]))
    ci_col2.metric("95% CI lower", pct(stats["ci_low"]))
    ci_col3.metric("95% CI upper", pct(stats["ci_high"]))

    st.markdown("### Guardrail Summary")
    guardrail_rows = []
    for name, g in guardrails.items():
        guardrail_rows.append(
            {
                "Guardrail": name,
                "Relative change": "∞" if math.isinf(g["relative_change"]) else pct(g["relative_change"]),
                "Status": g["severity"],
            }
        )
    st.dataframe(pd.DataFrame(guardrail_rows), use_container_width=True)

    st.markdown("### Recommendation")
    if decision == "SHIP":
        st.success(f"Decision: {decision}")
    elif decision in ["INVESTIGATE", "ITERATE"]:
        st.warning(f"Decision: {decision}")
    else:
        st.error(f"Decision: {decision}")

    st.write(explanation)

    st.markdown("### Plain-English Interpretation")
    st.write(
        f"""
The treatment conversion rate is **{pct(stats['treatment_rate'])}**, compared with **{pct(stats['control_rate'])}**
for the control group. The relative lift is **{pct(stats['relative_lift'])}** and the p-value is
**{stats['p_value']:.4f}**. The estimated 95% confidence interval for the absolute lift is
**{pct(stats['ci_low'])} to {pct(stats['ci_high'])}**.

Using alpha = **{alpha}**, practical threshold = **{mde_pct}%**, and guardrail threshold =
**{guardrail_threshold}%**, the recommended decision is **{decision}**.
"""
    )

with tab2:
    st.subheader("Upload CSV")
    st.markdown(
        """
Upload a CSV where **each row is one A/B test**. The app will analyze every row and create a summary table.

Required columns:

`control_users, control_conversions, treatment_users, treatment_conversions`

Optional columns:

`experiment_name, mde_percent, crash_control, crash_treatment, support_control, support_treatment, churn_control, churn_treatment`
"""
    )
    uploaded = st.file_uploader("Upload A/B test CSV", type=["csv"])

    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.markdown("### Uploaded Data")
        st.dataframe(df, use_container_width=True)

        required_cols = [
            "control_users",
            "control_conversions",
            "treatment_users",
            "treatment_conversions",
        ]
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
        else:
            optional_pairs = [
                ("Crash rate", "crash_control", "crash_treatment"),
                ("Support tickets/day", "support_control", "support_treatment"),
                ("Churn rate", "churn_control", "churn_treatment"),
            ]

            results = []
            detail_rows = []
            errors = []

            for idx, row in df.iterrows():
                try:
                    c_users = float(row["control_users"])
                    c_conv = float(row["control_conversions"])
                    t_users = float(row["treatment_users"])
                    t_conv = float(row["treatment_conversions"])

                    if c_users <= 0 or t_users <= 0:
                        raise ValueError("control_users and treatment_users must be greater than 0")
                    if c_conv < 0 or t_conv < 0:
                        raise ValueError("conversions cannot be negative")
                    if c_conv > c_users or t_conv > t_users:
                        raise ValueError("conversions cannot be larger than users")

                    csv_mde = mde_pct
                    if "mde_percent" in df.columns and not pd.isna(row["mde_percent"]):
                        csv_mde = float(row["mde_percent"])

                    if "experiment_name" in df.columns and not pd.isna(row["experiment_name"]):
                        experiment_name = str(row["experiment_name"])
                    elif "experiment_id" in df.columns and not pd.isna(row["experiment_id"]):
                        experiment_name = str(row["experiment_id"])
                    else:
                        experiment_name = f"Row {idx + 1}"

                    csv_stats = two_proportion_z_test(c_conv, c_users, t_conv, t_users)

                    csv_guardrail_bad = False
                    guardrail_notes = []
                    guardrail_detail = []

                    for label, c_col, t_col in optional_pairs:
                        if c_col in df.columns and t_col in df.columns:
                            if not pd.isna(row[c_col]) and not pd.isna(row[t_col]):
                                g = guardrail_assessment(float(row[c_col]), float(row[t_col]), guardrail_threshold)
                                csv_guardrail_bad = csv_guardrail_bad or g["degraded"]
                                rel_change_text = "∞" if math.isinf(g["relative_change"]) else pct(g["relative_change"])
                                guardrail_notes.append(f"{label}: {g['severity']} ({rel_change_text})")
                                guardrail_detail.append(
                                    {
                                        "Experiment": experiment_name,
                                        "Guardrail": label,
                                        "Relative change": rel_change_text,
                                        "Status": g["severity"],
                                    }
                                )

                    csv_decision, csv_explanation = make_decision(csv_stats, csv_guardrail_bad, csv_mde, alpha)

                    results.append(
                        {
                            "Experiment": experiment_name,
                            "Control rate": pct(csv_stats["control_rate"]),
                            "Treatment rate": pct(csv_stats["treatment_rate"]),
                            "Absolute lift": pct(csv_stats["absolute_lift"]),
                            "Relative lift": pct(csv_stats["relative_lift"]),
                            "p-value": round(csv_stats["p_value"], 4),
                            "95% CI lower": pct(csv_stats["ci_low"]),
                            "95% CI upper": pct(csv_stats["ci_high"]),
                            "MDE (%)": csv_mde,
                            "Guardrails": " | ".join(guardrail_notes) if guardrail_notes else "Not provided",
                            "Decision": csv_decision,
                        }
                    )

                    detail_rows.append(
                        {
                            "Experiment": experiment_name,
                            "Explanation": csv_explanation,
                            "Plain English": (
                                f"Treatment rate is {pct(csv_stats['treatment_rate'])}, compared with "
                                f"{pct(csv_stats['control_rate'])} for control. Relative lift is "
                                f"{pct(csv_stats['relative_lift'])}, p-value is {csv_stats['p_value']:.4f}, "
                                f"and the 95% CI for absolute lift is {pct(csv_stats['ci_low'])} to "
                                f"{pct(csv_stats['ci_high'])}. Decision: {csv_decision}."
                            ),
                            "Guardrail Details": guardrail_detail,
                        }
                    )

                except Exception as e:
                    errors.append({"Row": idx + 1, "Error": str(e)})

            if errors:
                st.error("Some rows could not be analyzed. Please check the error table below.")
                st.dataframe(pd.DataFrame(errors), use_container_width=True)

            if results:
                summary_df = pd.DataFrame(results)

                st.markdown("### Summary Results for All Experiments")
                st.dataframe(summary_df, use_container_width=True)

                st.download_button(
                    label="Download summary results as CSV",
                    data=summary_df.to_csv(index=False).encode("utf-8"),
                    file_name="ab_test_summary_results.csv",
                    mime="text/csv",
                )

                st.markdown("### Experiment Detail")
                selected_experiment = st.selectbox(
                    "Choose one experiment to view details",
                    [d["Experiment"] for d in detail_rows],
                )
                selected_detail = next(d for d in detail_rows if d["Experiment"] == selected_experiment)
                st.info(selected_detail["Explanation"])
                st.write(selected_detail["Plain English"])

                if selected_detail["Guardrail Details"]:
                    st.markdown("#### Guardrail Details")
                    st.dataframe(pd.DataFrame(selected_detail["Guardrail Details"]), use_container_width=True)

with tab3:
    st.subheader("About This Prototype")
    st.markdown(
        """
This app is a final project prototype for **Special Topics in Digital Innovation and Information Systems**.

The goal is to show how AI-assisted analytics tools can help business users make better experiment decisions.
The app follows a simple decision framework:

| Primary Metric | Guardrails | Decision |
|---|---|---|
| Significant positive + practical | Safe | Ship |
| Significant positive but small | Safe | Iterate |
| Significant positive | Guardrail degraded | Investigate |
| Not significant | Guardrail degraded | Kill / Do not ship |
| Significant negative | Any | Kill |

This is a prototype, not a production experimentation platform. A production version would need:
- sample ratio mismatch checks,
- sequential testing controls,
- multiple testing correction,
- automated metric logging,
- experiment registry,
- and richer guardrail statistics.

---

### Disclaimer

This project is a personal academic prototype created for educational purposes only.
It is not a production experimentation platform and should not be used as professional,
financial, legal, or business decision-making advice.

The results generated by this app are based on simplified statistical assumptions and
may be incomplete or inaccurate for real-world use cases. The author is not responsible
for any decisions, losses, or consequences resulting from the use of this project.
"""
    )
