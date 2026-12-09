"""Streamlit interface for the support ticket classifier."""
from __future__ import annotations

import streamlit as st

from predict import predict

st.set_page_config(page_title="Ticket Triage | FUTURE_ML_02", page_icon="🎫", layout="centered")
st.title("Support Ticket Triage")
st.caption("FUTURE_ML_02 · NLP classification and priority support")
st.write("Enter a customer message to get an initial category and urgency estimate.")

with st.form("ticket_form"):
    ticket = st.text_area(
        "Ticket message", height=150,
        placeholder="Example: I cannot access my account after resetting my password.",
    )
    submitted = st.form_submit_button("Classify ticket", type="primary")

if submitted:
    if not ticket.strip():
        st.warning("Enter a ticket message first.")
    else:
        try:
            result = predict(ticket)
            left, right = st.columns(2)
            left.metric("Suggested category", result["category"])
            right.metric("Suggested priority", result["priority"])
            st.caption(
                f"Model scores: category {result['category_confidence']:.0%} · "
                f"priority {result['priority_confidence']:.0%}"
            )
            st.info("Review the ticket and your team's impact/SLA policy before assigning work.")
        except FileNotFoundError as exc:
            st.error(str(exc))

with st.expander("How this demo works"):
    st.write(
        "Two TF-IDF + Logistic Regression pipelines estimate category and priority independently. "
        "The included examples are synthetic and educational; scores are not production guarantees."
    )
