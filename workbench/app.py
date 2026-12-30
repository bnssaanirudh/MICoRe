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
tab1, tab4, tab2, tab3 = st.tabs(["Frozen evidence", "Incumbent vs fused", "Development replay", "Learned engineering demo"])
with tab1:
    st.subheader("Published-benchmark results")
    st.warning("Primary physics superiority hypothesis not supported. TEP correction: 100 calibration seeds; 10% and 5% targets pass retrospectively under stated assumptions, 2% does not. The TEP G2 rows are not a descriptor test (D-080). Harm counts below use a matched override rate; with development-fixed thresholds the gates harm 6–8 of 20 recordings (D-079).")
    assets = ROOT / "paper/assets"
    for title, filename in [
        ("Chambers — harmful flips", "chambers_harm.csv"),
        ("Chambers — held-out contrasts", "chambers_contrasts.csv"),
        ("LiU-ICE — shift", "liuice_shift.csv"),
        ("TEP — seed-level harm", "tep_seed_harm.csv"),
    ]:
        st.markdown("**" + title + "**")
        if (assets / filename).is_file():
            df = pd.read_csv(assets / filename)
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info("Frozen asset unavailable; build the paper assets first.")
    if (assets / "sources.json").is_file():
        with st.expander("Source manifest"):
            st.json(json.loads((assets / "sources.json").read_text()))
with tab4:
    st.subheader("Incumbent vs fused: Chambers development disagreements")
    st.info("Development data only, held-out-pair predictions with frozen gate settings (beta = 2). Not test evidence.")
    path = ROOT / "results/workbench/chambers_development_events.json"
    if not path.is_file():
        st.info("Run experiments/workbench_export.py first.")
    else:
        data = json.loads(path.read_text())
        st.dataframe(pd.DataFrame(data["summary"]).T, width="stretch")
        ev = pd.DataFrame(data["rows"])
        pick = st.selectbox("Development recording", sorted(ev["recording"].unique()))
        gate = st.selectbox("Gate", list(data["summary"]), index=list(data["summary"]).index("G3"))
        sub = ev[ev["recording"] == pick]
        view = sub[["timestamp", "true", "incumbent_f0", "fused_f1", "outcome"]].assign(
            score=sub["score"].map(lambda d: d.get(gate)), accepted=sub["accept"].map(lambda d: d[gate]),
            structural=sub["structural_descriptor"], statistical=sub["statistical_descriptor"])
        view["diagnosis_shown"] = view["fused_f1"].where(view["accepted"], view["incumbent_f0"])
        a, b, c = st.columns(3)
        a.metric("Disagreements", len(view))
        b.metric("Accepted corrections", int(((view.outcome == "correction") & view.accepted).sum()))
        c.metric("Accepted flips (harm)", int(((view.outcome == "flip") & view.accepted).sum()))
        st.dataframe(view, hide_index=True, width="stretch")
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

with tab3:
    st.subheader("Learned sensor-acquisition qualification")
    st.warning("Generated software fixture only — not a real industrial experiment, validation, or safety certificate.")
    from micore_fuse.acquisition.sequential import fixture_partitions, ObservedModels, simulate

    @st.cache_resource
    def fixture_model():
        groups = fixture_partitions()
        model = ObservedModels.fit(groups["train"], excluded=groups["development"]+groups["calibration"]+groups["test"])
        return groups["development"], model

    ep_index = st.number_input("Development fixture episode", min_value=0, max_value=23, value=0)
    policy = st.selectbox("Acquisition policy", ["none","fixed","random","entropy","utility"])
    demo_budget = st.number_input("Demo query budget", min_value=0, max_value=12, value=4)
    threshold = st.slider("Revision utility threshold", min_value=0., max_value=1., value=.2)
    if st.button("Run learned fixture replay"):
        episodes, model = fixture_model()
        ep = episodes[int(ep_index)]
        st.session_state.fixture_demo = simulate(ep, model, policy=policy, budget=int(demo_budget), threshold=float(threshold))
        st.session_state.fixture_key = (int(ep_index),policy,int(demo_budget),float(threshold))
    if st.session_state.get("fixture_key") == (int(ep_index),policy,int(demo_budget),float(threshold)):
        run = st.session_state.fixture_demo
        a,b,c = st.columns(3)
        a.metric("Query cost",run["cost"])
        b.metric("Fixture accuracy",f"{run['accuracy']:.1%}")
        c.metric("Harmful revisions",run["flips"])
        trace = pd.DataFrame(run["trace"])
        st.line_chart(trace.set_index("step")[["initial","diagnosis"]])
        st.dataframe(trace, hide_index=True)
        st.caption("Trace includes actual model decisions and hypothetical utility scores, not hidden sensor readings or labels.")
