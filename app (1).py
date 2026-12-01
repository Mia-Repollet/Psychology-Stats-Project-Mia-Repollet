import json
import math
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats


# ---------------------------------------------------------------------
# Page setup and project notice
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Career Venture Lab | PSY-4",
    page_icon="📊",
    layout="wide",
)

st.title("Study Habits & Wellness Education Studio")
st.caption("AP Statistics Career Venture Lab • Psychology / Behavioral Science • Pathway PSY-4")
st.warning(
    "SIMULATION & ETHICS NOTICE: This is a fictional, nonclinical educational "
    "business. It may offer study-strategy workshops, time-management seminars, "
    "and general stress-awareness education only. It does not diagnose, provide "
    "clinical treatment, collect personal mental-health data, or demonstrate "
    "clinical effectiveness. All baseline values are fictional teaching assumptions."
)


# ---------------------------------------------------------------------
# Exact money helpers: store money as integer cents
# ---------------------------------------------------------------------
def to_cents(value):
    amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(amount * 100)


def from_cents(cents):
    return float(Decimal(int(cents)) / Decimal(100))


def fmt_usd(cents):
    cents = int(cents)
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100:,}.{cents % 100:02d}"


def get_default_state():
    return {
        "team_id": "TEAM-PSY-01",
        "course": "AP Statistics",
        "pathway_id": "PSY-4",
        "business_name": "Study Habits & Wellness Education Studio",
        "snapshot_id": "SNAP-001",
        "state_version": 1,
        "simulation_date": "2027-01-31",
        "random_seed": 2027,
        "selected_level": "Foundation",
        "funding": {
            "owner_contribution_cents": 500000,
            "equipment_assets_cents": 70000,
            "pre_opening_expense_cents": 130000,
            "opening_inventory_cents": 0,
            "opening_cash_cents": 300000,
            "retained_earnings_cents": -130000,
            "loan_principal_cents": 0,
        },
        "current_cash_cents": 300000,
        "current_debt_cents": 0,
        "params": {
            "base_price_cents": 3000,
            "D0": 70,
            "staff_hours": 25.0,
            "hours_per_unit": 0.5,
            "program_seats": 50,
            "completion_rate": 0.80,
            "satisfaction_mean": 4.2,
        },
        "variable_costs_cents": {
            "facilitator_delivery": 300,
            "materials": 200,
            "survey_processing": 100,
        },
        "fixed_costs_cents": {
            "venue": 20000,
            "software": 10000,
            "accessibility": 15000,
            "admin": 10000,
        },
        "ledger": [],
        "processed_run_ids": [],
        "campaigns": [],
        "decisions": [],
        "assumptions": [
            "Nonclinical educational workshops only.",
            "Revenue is recognized when program seats are delivered.",
            "Noncompletion does not trigger an automatic refund.",
            "Tax, depreciation, and loan interest are not modeled by default.",
            "All starter figures are fictional teaching assumptions.",
        ],
    }


def generate_psy_experiment(seed=2027):
    """Create the handbook's synthetic randomized invitation dataset."""
    rng = np.random.default_rng(seed)
    groups = np.array(["A"] * 40 + ["B"] * 40)
    outcomes = np.r_[
        rng.permutation([1] * 12 + [0] * 28),
        rng.permutation([1] * 20 + [0] * 20),
    ]
    frame = pd.DataFrame({
        "prospect_id": [f"P{i:03d}" for i in range(1, 81)],
        "message": groups,
        "enrolled_in_workshop": outcomes,
    })
    return frame.iloc[rng.permutation(80)].reset_index(drop=True)


if "biz_state" not in st.session_state:
    st.session_state.biz_state = get_default_state()

state = st.session_state.biz_state


# ---------------------------------------------------------------------
# Monthly deterministic business engine
# ---------------------------------------------------------------------
def simulate_period(
    sim_date,
    requested,
    ad_cost_cents,
    run_id,
    capacity_override=None,
    refund_cents=0,
    loan_cash_cents=0,
    principal_repay_cents=0,
    interest_cents=0,
    additional_capex_cents=0,
):
    if not str(run_id).strip():
        return False, "Run ID is required."
    if run_id in state["processed_run_ids"]:
        return False, f"Duplicate run_id '{run_id}' rejected. No transactions created."
    try:
        datetime.strptime(sim_date, "%Y-%m-%d")
    except ValueError:
        return False, "Date must use YYYY-MM-DD format."
    if min(requested, ad_cost_cents, refund_cents, loan_cash_cents,
           principal_repay_cents, interest_cents, additional_capex_cents) < 0:
        return False, "Inputs cannot be negative."
    if principal_repay_cents > state["current_debt_cents"] + loan_cash_cents:
        return False, "Principal repayment cannot exceed available debt."

    p = state["params"]
    if capacity_override is None:
        staff_capacity = math.floor(p["staff_hours"] / p["hours_per_unit"])
        capacity = min(staff_capacity, int(p["program_seats"]))
        mode = "NORMAL_DERIVED"
    else:
        capacity = max(0, int(capacity_override))
        mode = "FIXTURE_OVERRIDE"

    sold = min(int(requested), capacity)
    unserved = max(0, int(requested) - sold)
    completed = math.floor(sold * float(p["completion_rate"]))
    unit_variable = sum(state["variable_costs_cents"].values())
    fixed_cost = sum(state["fixed_costs_cents"].values())

    revenue = sold * p["base_price_cents"] - int(refund_cents)
    variable_expense = sold * unit_variable
    operating_expense = variable_expense + fixed_cost + int(ad_cost_cents)
    operating_profit = revenue - operating_expense
    net_profit = operating_profit - int(interest_cents)

    opening_cash = state["current_cash_cents"]
    closing_cash = (
        opening_cash + revenue - variable_expense - fixed_cost
        - int(ad_cost_cents) - int(interest_cents)
        - int(principal_repay_cents) - int(additional_capex_cents)
        + int(loan_cash_cents)
    )

    entry = {
        "run_id": str(run_id).strip(),
        "date": sim_date,
        "mode": mode,
        "requested": int(requested),
        "capacity": capacity,
        "sold": sold,
        "unserved_demand": unserved,
        "completed": completed,
        "completion_rate": float(p["completion_rate"]),
        "satisfaction_mean": float(p["satisfaction_mean"]),
        "unit_price_cents": int(p["base_price_cents"]),
        "revenue_cents": revenue,
        "variable_exp_cents": variable_expense,
        "fixed_exp_cents": fixed_cost,
        "ad_cost_cents": int(ad_cost_cents),
        "interest_cents": int(interest_cents),
        "total_operating_exp_cents": operating_expense,
        "operating_profit_cents": operating_profit,
        "net_profit_cents": net_profit,
        "opening_cash_cents": opening_cash,
        "closing_cash_cents": closing_cash,
        "state_version": state["state_version"],
    }
    state["ledger"].append(entry)
    state["processed_run_ids"].append(entry["run_id"])
    state["current_cash_cents"] = closing_cash
    state["current_debt_cents"] += int(loan_cash_cents) - int(principal_repay_cents)
    state["state_version"] += 1
    state["snapshot_id"] = f"SNAP-{state['state_version']:03d}"
    return True, f"Recorded run '{run_id}' ({mode}). State is now v{state['state_version']}."


# ---------------------------------------------------------------------
# Sidebar: snapshot export/import and reset
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Team & Saved State")
    st.write(f"**Team ID:** `{state['team_id']}`")
    st.write(f"**Pathway:** `{state['pathway_id']}`")
    st.write(f"**State version:** `v{state['state_version']}`")
    st.write(f"**Snapshot:** `{state['snapshot_id']}`")
    st.metric("Current cash", fmt_usd(state["current_cash_cents"]))
    if state["current_cash_cents"] < 60000:
        st.error("Cash alert: spendable cash is below $600.00.")

    st.download_button(
        "Download State JSON",
        data=json.dumps(state, indent=2),
        file_name=f"{state['team_id']}_v{state['state_version']}.json",
        mime="application/json",
        use_container_width=True,
    )
    uploaded_state = st.file_uploader("Restore a State JSON snapshot", type=["json"])
    if uploaded_state is not None:
        if st.button("Validate and Restore Snapshot"):
            try:
                incoming = json.load(uploaded_state)
                required = {"team_id", "pathway_id", "state_version", "params",
                            "ledger", "processed_run_ids", "current_cash_cents"}
                if not required.issubset(incoming):
                    st.error("Snapshot is missing required fields.")
                elif incoming["team_id"] != state["team_id"]:
                    st.error("Snapshot rejected: team ID does not match.")
                elif incoming["pathway_id"] != "PSY-4":
                    st.error("Snapshot rejected: pathway must be PSY-4.")
                elif int(incoming["state_version"]) < int(state["state_version"]):
                    st.error("Snapshot rejected: it is older than the current state.")
                else:
                    st.session_state.biz_state = incoming
                    st.success("Snapshot restored.")
                    st.rerun()
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f"Could not read snapshot: {exc}")

    if st.button("Reset to Post-Startup Baseline", use_container_width=True):
        st.session_state.biz_state = get_default_state()
        st.rerun()


# ---------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------
tabs = st.tabs([
    "1. Overview",
    "2. Inputs & Simulation",
    "3. AP Statistics",
    "4. Ledger & Reports",
    "5. Acceptance Tests",
])

with tabs[0]:
    params = state["params"]
    unit_variable = sum(state["variable_costs_cents"].values())
    fixed_total = sum(state["fixed_costs_cents"].values())
    capacity = min(
        math.floor(params["staff_hours"] / params["hours_per_unit"]),
        params["program_seats"],
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current cash", fmt_usd(state["current_cash_cents"]))
    c2.metric("Monthly capacity", f"{capacity} seats")
    c3.metric("Price / variable cost", f"{fmt_usd(params['base_price_cents'])} / {fmt_usd(unit_variable)}")
    c4.metric("Monthly fixed costs", fmt_usd(fixed_total))

    st.subheader("Business model")
    st.write(
        "The studio provides nonclinical educational programs: study-strategy "
        "workshops, time-management seminars, and general stress-awareness education."
    )
    st.info(
        "Data flow: Marketing campaign costs → requested demand → capacity-limited "
        "program seats → deterministic finance engine → ledger and reports → "
        "independent student review."
    )
    st.subheader("Startup balances")
    funding = state["funding"]
    startup_table = pd.DataFrame([
        ["Owner contribution", fmt_usd(funding["owner_contribution_cents"])],
        ["Equipment assets", fmt_usd(funding["equipment_assets_cents"])],
        ["Pre-opening expense", fmt_usd(funding["pre_opening_expense_cents"])],
        ["Opening spendable cash", fmt_usd(funding["opening_cash_cents"])],
    ], columns=["Item", "Amount"])
    st.dataframe(startup_table, hide_index=True, use_container_width=True)
    st.caption("Baseline figures are fictional teaching assumptions from the PSY-4 project materials.")

with tabs[1]:
    st.subheader("Operational and cost parameters")
    left, right = st.columns(2)
    with left:
        with st.form("parameter_form"):
            new_price = st.number_input(
                "Price per program seat ($)", min_value=1.0,
                value=from_cents(state["params"]["base_price_cents"]), step=1.0
            )
            new_demand = st.number_input(
                "Baseline requested demand (seats/month)", min_value=0,
                value=int(state["params"]["D0"]), step=1
            )
            new_staff = st.number_input(
                "Facilitator staff hours/month", min_value=0.0,
                value=float(state["params"]["staff_hours"]), step=1.0
            )
            new_hours = st.number_input(
                "Hours per seat", min_value=0.1,
                value=float(state["params"]["hours_per_unit"]), step=0.1
            )
            new_seats = st.number_input(
                "Monthly program seat cap", min_value=0,
                value=int(state["params"]["program_seats"]), step=1
            )
            new_completion = st.slider(
                "Completion rate", 0.0, 1.0,
                float(state["params"]["completion_rate"]), 0.05
            )
            new_satisfaction = st.slider(
                "Satisfaction mean (summary metric)", 1.0, 5.0,
                float(state["params"]["satisfaction_mean"]), 0.1
            )
            save_params = st.form_submit_button("Save Parameter Updates")
        if save_params:
            state["params"].update({
                "base_price_cents": to_cents(new_price),
                "D0": int(new_demand),
                "staff_hours": float(new_staff),
                "hours_per_unit": float(new_hours),
                "program_seats": int(new_seats),
                "completion_rate": float(new_completion),
                "satisfaction_mean": float(new_satisfaction),
            })
            state["state_version"] += 1
            state["snapshot_id"] = f"SNAP-{state['state_version']:03d}"
            st.success("Parameters saved. No ledger transaction was created.")
            st.rerun()

    with right:
        st.subheader("Advance one simulated month")
        with st.form("simulation_form"):
            sim_date = st.date_input("Period end date", value=date(2027, 1, 31))
            run_id = st.text_input("Unique run ID", value=f"RUN-{state['state_version']:03d}")
            requested = st.number_input(
                "Requested seats this month", min_value=0,
                value=int(state["params"]["D0"]), step=1
            )
            ad_spend = st.number_input("Approved advertising expense ($)", min_value=0.0, value=0.0, step=25.0)
            submitted = st.form_submit_button("Approve & Advance Simulation")
        if submitted:
            ok, message = simulate_period(
                sim_date=sim_date.isoformat(),
                requested=int(requested),
                ad_cost_cents=to_cents(ad_spend),
                run_id=run_id.strip(),
            )
            if ok:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    st.subheader("Cost structure")
    costs = []
    for label, cents in state["variable_costs_cents"].items():
        costs.append({"Type": "Variable cost per seat", "Cost item": label.replace("_", " ").title(), "Amount": fmt_usd(cents)})
    for label, cents in state["fixed_costs_cents"].items():
        costs.append({"Type": "Monthly fixed cost", "Cost item": label.title(), "Amount": fmt_usd(cents)})
    st.dataframe(pd.DataFrame(costs), hide_index=True, use_container_width=True)

with tabs[2]:
    st.subheader("AP Statistics skills and challenge levels")
    levels = ["Foundation", "Applied", "Advanced"]
    level = st.radio(
        "Choose a challenge level",
        levels,
        index=levels.index(state.get("selected_level", "Foundation")),
        horizontal=True,
    )
    state["selected_level"] = level
    experiment = generate_psy_experiment(state["random_seed"])
    group_a = experiment[experiment["message"] == "A"]
    group_b = experiment[experiment["message"] == "B"]
    n_a, n_b = len(group_a), len(group_b)
    x_a = int(group_a["enrolled_in_workshop"].sum())
    x_b = int(group_b["enrolled_in_workshop"].sum())
    p_a, p_b = x_a / n_a, x_b / n_b
    difference = p_b - p_a

    st.markdown(
        "**Business question:** Does invitation Message B produce a different "
        "workshop-enrollment proportion than Message A?"
    )
    st.caption("The 80 prospects and outcomes are synthetic teaching data, not real students.")

    if level == "Foundation":
        st.markdown("#### Foundation: Study design and exploring data")
        st.write(
            "- Experimental units: 80 fictional prospective participants.\n"
            "- Explanatory variable: invitation message (A or B), randomly assigned.\n"
            "- Response variable: enrolled in workshop (1 = yes, 0 = no).\n"
            "- There are 40 prospects in each message group."
        )
        summary = pd.DataFrame([
            {"Group": "Message A", "Sample size": n_a, "Enrolled": x_a, "Not enrolled": n_a-x_a, "Sample proportion": p_a},
            {"Group": "Message B", "Sample size": n_b, "Enrolled": x_b, "Not enrolled": n_b-x_b, "Sample proportion": p_b},
        ])
        st.dataframe(summary, hide_index=True, use_container_width=True)
        fig = px.bar(summary, x="Group", y="Sample proportion", text="Enrolled",
                     range_y=[0, 1], title="Workshop enrollment proportions")
        st.plotly_chart(fig, use_container_width=True)
        st.write(
            f"Message A enrollment: {x_a}/{n_a} = {p_a:.3f}. "
            f"Message B enrollment: {x_b}/{n_b} = {p_b:.3f}. "
            f"The observed difference (B − A) is {difference:.3f}."
        )
        st.info(
            "Because the invitations are randomly assigned, the experiment can support "
            "a causal comparison for the volunteer prospects in this study. The volunteer "
            "email-list sample does not automatically represent all high school students."
        )

    elif level == "Applied":
        st.markdown("#### Applied: Two-proportion confidence interval and hypothesis test")
        pooled = (x_a + x_b) / (n_a + n_b)
        se_unpooled = math.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
        z_star = stats.norm.ppf(0.975)
        ci_low = difference - z_star * se_unpooled
        ci_high = difference + z_star * se_unpooled
        se_pooled = math.sqrt(pooled*(1-pooled)*(1/n_a + 1/n_b))
        z_stat = difference / se_pooled
        p_value = 2 * stats.norm.sf(abs(z_stat))

        st.markdown("**Hypotheses:** H₀: pB − pA = 0; Hₐ: pB − pA ≠ 0")
        st.write(
            f"Random assignment: yes, according to the synthetic experiment design. "
            f"Large counts for the interval: A successes = {x_a}, A failures = {n_a-x_a}, "
            f"B successes = {x_b}, B failures = {n_b-x_b}."
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Observed difference (B − A)", f"{difference:.4f}")
        m2.metric("95% confidence interval", f"[{ci_low:.4f}, {ci_high:.4f}]")
        m3.metric("Pooled z-test p-value", f"{p_value:.4f}")
        st.write(f"Pooled z statistic: **{z_stat:.4f}**")
        if p_value < 0.05:
            st.success("At α = 0.05, reject H₀. The data provide statistically significant evidence of a difference.")
        else:
            st.warning("At α = 0.05, fail to reject H₀. The data do not provide statistically significant evidence of a difference.")
        st.caption("Do not say that the null hypothesis is proven or accepted. Statistical significance and practical importance are different.")

    else:
        st.markdown("#### Advanced: Simulation, power, and decisions under uncertainty")
        sample_n = st.slider("Simulated sample size per group", 40, 300, 80, 10)
        true_lift = st.slider("Assumed true enrollment lift for B", 0.05, 0.35, 0.20, 0.01)
        simulations = st.slider("Number of simulated experiments", 500, 10000, 2000, 500)
        rng = np.random.default_rng(2027)
        sim_a = rng.binomial(sample_n, 0.30, size=simulations)
        sim_b = rng.binomial(sample_n, min(0.99, 0.30 + true_lift), size=simulations)
        pooled_sim = (sim_a + sim_b) / (2 * sample_n)
        valid = (pooled_sim > 0) & (pooled_sim < 1)
        z_values = np.zeros(simulations)
        z_values[valid] = (
            (sim_b[valid] / sample_n - sim_a[valid] / sample_n)
            / np.sqrt(pooled_sim[valid] * (1 - pooled_sim[valid]) * (2 / sample_n))
        )
        estimated_power = float(np.mean(np.abs(z_values) >= 1.96))
        st.metric("Estimated power at α = 0.05", f"{estimated_power:.1%}")
        st.write(
            f"Simulation assumptions: pA = 0.30, pB = {0.30 + true_lift:.2f}, "
            f"n = {sample_n} per group, {simulations:,} simulated experiments."
        )
        st.info(
            "A confidence interval for pB − pA estimates a plausible range for a population "
            "parameter difference. It is not the same as a forecast band for monthly sales, "
            "which must also account for demand and seat capacity."
        )

    with st.expander("View and download synthetic experiment.csv"):
        st.dataframe(experiment, hide_index=True, use_container_width=True)
        st.download_button(
            "Download experiment.csv",
            data=experiment.to_csv(index=False),
            file_name="experiment.csv",
            mime="text/csv",
        )

with tabs[3]:
    st.subheader("Ledger and reconciled reports")
    if not state["ledger"]:
        st.info("No transactions have been recorded. Run a simulation in Tab 2 or the acceptance tests in Tab 5.")
    else:
        ledger = pd.DataFrame(state["ledger"])
        display = pd.DataFrame({
            "Run ID": ledger["run_id"],
            "Date": ledger["date"],
            "Mode": ledger["mode"],
            "Requested": ledger["requested"],
            "Capacity": ledger["capacity"],
            "Sold": ledger["sold"],
            "Completed": ledger["completed"],
            "Revenue": ledger["revenue_cents"].map(fmt_usd),
            "Operating expenses": ledger["total_operating_exp_cents"].map(fmt_usd),
            "Operating profit": ledger["operating_profit_cents"].map(fmt_usd),
            "Closing cash": ledger["closing_cash_cents"].map(fmt_usd),
        })
        st.dataframe(display, hide_index=True, use_container_width=True)
        chart = go.Figure()
        chart.add_bar(x=ledger["date"], y=ledger["revenue_cents"] / 100, name="Revenue")
        chart.add_bar(x=ledger["date"], y=ledger["total_operating_exp_cents"] / 100, name="Operating expenses")
        chart.add_scatter(x=ledger["date"], y=ledger["operating_profit_cents"] / 100,
                          mode="lines+markers", name="Operating profit")
        chart.add_hline(y=0, line_dash="dash", annotation_text="Break-even")
        chart.update_layout(title="Revenue, expenses, and operating profit",
                            xaxis_title="Period end date", yaxis_title="USD ($)", barmode="group")
        st.plotly_chart(chart, use_container_width=True)
        st.download_button(
            "Export Ledger CSV",
            data=display.to_csv(index=False),
            file_name=f"{state['team_id']}_ledger.csv",
            mime="text/csv",
        )


with tabs[4]:
    st.subheader("Stage 1 acceptance tests")
    st.write("These checks compare the deterministic engine with the PSY-4 project fixture.")
    if st.button("Run Stage 1 Verification Suite"):
        backup = json.loads(json.dumps(st.session_state.biz_state))
        results = []

        # Test 1: zero sales
        st.session_state.biz_state = get_default_state()
        state = st.session_state.biz_state
        simulate_period("2027-01-31", 0, 0, "TEST-ZERO")
        row = state["ledger"][-1]
        passed = row["revenue_cents"] == 0 and row["variable_exp_cents"] == 0 and row["operating_profit_cents"] == -55000
        results.append({"Test": "Zero sales", "Expected": "Revenue $0; variable cost $0; profit -$550", "Actual": f"{fmt_usd(row['revenue_cents'])}; {fmt_usd(row['variable_exp_cents'])}; {fmt_usd(row['operating_profit_cents'])}", "Status": "PASS" if passed else "FAIL"})

        # Test 2: three-month fixture
        st.session_state.biz_state = get_default_state()
        state = st.session_state.biz_state
        fixture = [
            ("2027-01-31", 70, 50, 0, "FIX-2027-01"),
            ("2027-02-28", 77, 50, 10000, "FIX-2027-02"),
            ("2027-03-31", 63, 37, 0, "FIX-2027-03"),
        ]
        for dt, demand, cap, ad, rid in fixture:
            simulate_period(dt, demand, ad, rid, capacity_override=cap)
        jan, feb, mar = state["ledger"]
        fixture_pass = (
            jan["sold"] == 50 and jan["closing_cash_cents"] == 365000
            and feb["sold"] == 50 and feb["closing_cash_cents"] == 420000
            and mar["sold"] == 37 and mar["closing_cash_cents"] == 453800
        )
        results.append({"Test": "Three-month fixture replay", "Expected": "Closing cash $3,650; $4,200; $4,538", "Actual": f"{fmt_usd(jan['closing_cash_cents'])}; {fmt_usd(feb['closing_cash_cents'])}; {fmt_usd(mar['closing_cash_cents'])}", "Status": "PASS" if fixture_pass else "FAIL"})

        # Test 3: duplicate run ID
        duplicate_ok, _ = simulate_period("2027-03-31", 63, 0, "FIX-2027-03", capacity_override=37)
        duplicate_pass = not duplicate_ok and len(state["ledger"]) == 3
        results.append({"Test": "Duplicate run ID protection", "Expected": "Duplicate rejected; 3 ledger rows", "Actual": f"Accepted={duplicate_ok}; rows={len(state['ledger'])}", "Status": "PASS" if duplicate_pass else "FAIL"})

        # Test 4: completion rate
        st.session_state.biz_state = get_default_state()
        state = st.session_state.biz_state
        state["params"]["completion_rate"] = 0.50
        simulate_period("2027-01-31", 70, 0, "TEST-COMP")
        row = state["ledger"][-1]
        completion_pass = row["sold"] == 50 and row["completed"] == 25 and row["revenue_cents"] == 150000 and row["operating_profit_cents"] == 65000
        results.append({"Test": "Completion rate = 0.50", "Expected": "50 sold; 25 completed; revenue $1,500; profit $650", "Actual": f"{row['sold']} sold; {row['completed']} completed; revenue {fmt_usd(row['revenue_cents'])}; profit {fmt_usd(row['operating_profit_cents'])}", "Status": "PASS" if completion_pass else "FAIL"})

        # Test 5: AP Statistics synthetic experiment
        exp_test = generate_psy_experiment(2027)
        a_success = int(exp_test.loc[exp_test["message"] == "A", "enrolled_in_workshop"].sum())
        b_success = int(exp_test.loc[exp_test["message"] == "B", "enrolled_in_workshop"].sum())
        exp_pass = len(exp_test) == 80 and a_success == 12 and b_success == 20
        results.append({"Test": "Synthetic AP Stats experiment", "Expected": "80 rows; A = 12/40; B = 20/40", "Actual": f"{len(exp_test)} rows; A = {a_success}/40; B = {b_success}/40", "Status": "PASS" if exp_pass else "FAIL"})

        st.session_state.biz_state = backup
        state = st.session_state.biz_state
        result_df = pd.DataFrame(results)
        st.dataframe(result_df, hide_index=True, use_container_width=True)
        if (result_df["Status"] == "PASS").all():
            st.success("All five acceptance tests passed.")
        else:
            st.error("One or more tests failed. Review the expected and actual values above.")
