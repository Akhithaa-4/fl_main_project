import streamlit as st
from bank_server import (
    server_status,
    connected_banks,
    current_round,
    last_aggregation,
    latest_metrics
)

st.title("Federated Learning Server Dashboard")

st.write(f"🟢 Server Status: **{server_status}**")
st.write(f"🏦 Connected Banks: **{connected_banks}**")
st.write(f"🔁 Current Round: **{current_round}**")
st.write(f"⚙️ Aggregation: **{last_aggregation}**")

st.subheader("Global Metrics")
st.json(latest_metrics)

st.caption("🔐 Privacy: No raw transaction data is stored on the server")
