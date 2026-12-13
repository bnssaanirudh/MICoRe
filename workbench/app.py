"""Read-only frozen-result dashboard and development-only sensor replay."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from micore_fuse.acquisition import Replay
from micore_fuse.acquisition.datasets import chambers_development
from micore_fuse.provenance import verify_manifest
from micore_fuse.data.chambers import S, G

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(page_title="MICoRe-FUSE | Diagnostic workbench", layout="wide")
st.title("MICoRe-FUSE")
st.caption("Offline research workbench — not a plant controller or safety certification.")
tab1, tab2 = st.tabs(["Frozen evidence", "Development replay"])
with tab1:
    st.subheader("Published-benchmark results")
    st.warning("Primary physics superiority hypothesis not supported. TEP calibration assumptions require review.")
    assets = ROOT / "paper/assets"
    for title, filename in [
        ("Chambers — harmful flips", "chambers_harm.csv"),
        ("Chambers — held-out contrasts", "chambers_contrasts.csv"),
        ("LiU-ICE — shift", "liuice_shift.csv"),
        ("TEP — run harm", "tep_run_harm.csv"),
    ]:
        st.markdown("**" + title + "**")
        if (assets / filename).is_file():
            df = pd.read_csv(assets / filename)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Frozen asset unavailable; build the paper assets first.")
    if (assets / "sources.json").is_file():
        with st.expander("Source manifest"):
            st.json(json.loads((assets / "sources.json").read_text()))
with tab2:
    st.subheader("Causal replay: Causal Chambers development recordings")
    st.info("Engineering only. No learned diagnoses, accuracy or risk guarantee. Costs are proxy units.")
    split = json.loads((ROOT / "results/protocol/splits.json").read_text())
    recording = st.selectbox("Locked development recording", split["chambers"]["development"])
    budget = st.number_input("Episode budget (proxy units)", min_value=0, max_value=100, value=12)
    limit = st.number_input("Maximum samples", min_value=1, max_value=500, value=64)
    key = (recording, int(budget), int(limit))
    if st.button("Load / reset replay"):
        st.session_state.pop("replay", None)
        st.session_state.pop("replay_key", None)
        try:
            # Read-only replay does not produce a scientific result or require a Git checkout.
            verify_manifest("chambers_lt_interventions_standard_v1", root=ROOT)
            episode = chambers_development(recording, root=ROOT, limit=int(limit))
            st.session_state.replay = Replay(episode, initial=S, costs={c: 1 for c in G}, budget=int(budget))
            st.session_state.replay_key = key
        except Exception as exc:
            st.error(f"Replay unavailable: {exc}. Download and verify the dataset first.")
    if "replay" in st.session_state and st.session_state.get("replay_key") == key:
        replay = st.session_state.replay
        obs = replay.snapshot()
        if obs.available:
            channel = st.selectbox("Available sensor query", obs.available)
            if st.button("Acquire current reading"):
                replay.acquire(channel)
                st.rerun()
        if st.button("Advance one sample"):
            try:
                replay.advance()
                st.rerun()
            except StopIteration:
                st.info("End of episode.")
        obs = replay.snapshot()
        a, b = st.columns(2)
        a.metric("Current timestamp", obs.history[-1].time)
        b.metric("Remaining budget", obs.remaining_budget)
        values = pd.DataFrame([f.values for f in obs.history], columns=obs.channels,
                              index=[f.time for f in obs.history])
        st.line_chart(values)
        st.dataframe(pd.DataFrame({"sensor": obs.channels,
                                   "revealed": obs.history[-1].revealed,
                                   "value": obs.history[-1].values}), hide_index=True)
        # Do not export raw signal values.
        events = [{"kind": e.kind, "time": e.time, "channel": e.channel,
                   "charged_cost": e.charged_cost, "remaining_budget": e.remaining_budget}
                  for e in replay.audit]
        st.dataframe(pd.DataFrame(events), hide_index=True)
        st.download_button("Export acquisition audit (no sensor values)",
                           json.dumps(events, indent=2), "acquisition_audit.json", "application/json")
