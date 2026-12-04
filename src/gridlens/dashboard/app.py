"""
Streamlit dashboard & Live Arena for GridLens.

Run with:
    streamlit run src/gridlens/dashboard/app.py
"""

from __future__ import annotations

import asyncio
import glob as _glob
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="GridLens — Circuit Reasoning Benchmark",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ GridLens — Multimodal Circuit Reasoning Benchmark")
st.caption(
    "Dual-solver verified synthetic electrical schematics for benchmarking & debugging multimodal LLMs."
)

# ---------------------------------------------------------------------------
# Sidebar — data sources
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Data sources")
    dataset_path = st.text_input("Dataset JSONL", value="data/circuits.jsonl")
    results_glob = st.text_input("Results JSONL(s) (glob)", value="results/*.jsonl")
    image_dir = st.text_input("Image directory", value="data/images")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_tasks(path: str) -> list[dict]:
    from gridlens.tasks.store import TaskStore

    store = TaskStore(path)
    return [t.model_dump() for t in store]


@st.cache_data
def load_results(pattern: str) -> pd.DataFrame:
    from gridlens.tasks.store import ResultStore

    all_rows = []
    for f in sorted(_glob.glob(pattern)):
        store = ResultStore(f)
        for a in store:
            row = a.model_dump()
            row["results_file"] = Path(f).stem
            if not row.get("style"):
                row["style"] = "clean"
            all_rows.append(row)
    return pd.DataFrame(all_rows)


def _solve_and_highlight(circuit, task_type: str, source: str, target: str, comp_type: str):
    """Compute verified ground-truth answer and visual overlay edges."""
    from gridlens.circuit.cross_verify import CrossVerifiedSolver

    solver = CrossVerifiedSolver(circuit)
    hl_edges: set[tuple[str, str, int]] = set()
    hl_nodes: set[str] = set()
    hl_color = "#16a34a"

    if task_type == "reachability":
        question = f"Can current flow from node {source} to node {target}?"
        answer = solver.can_reach(source, target)
        answer_type = "bool"
        hl_nodes = {source, target}
        if answer:
            hl_edges = set(solver.conducting_path_edges(source, target))
            hl_color = "#16a34a"
        else:
            hl_color = "#dc2626"
    elif task_type == "connectivity":
        question = "Is the circuit fully connected (can current flow between all nodes)?"
        answer = solver.is_connected()
        answer_type = "bool"
    elif task_type == "component_count":
        question = f"How many {comp_type.replace('_', ' ')}s are in the circuit?"
        answer = solver.count_components(comp_type)
        answer_type = "int"
    else:  # short_circuit
        question = "Does this circuit contain a short circuit?"
        answer = solver.has_short_circuit()
        answer_type = "bool"
        if answer:
            hl_edges = set(solver.short_circuit_edges())
            hl_color = "#dc2626"

    return question, answer, answer_type, hl_edges, hl_nodes, hl_color


async def _run_live_models(task, img_path: Path, style: str, models: list[str]):
    from gridlens.eval.runner import get_adapter
    from gridlens.eval.scoring import score_answer

    results = []
    for m in models:
        adapter = get_adapter(m)
        if hasattr(adapter, "_max_attempts"):
            adapter._max_attempts = 2
        ans = await adapter.evaluate(task, img_path, style=style)
        results.append(score_answer(ans, task))
    return results


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_arena, tab_results, tab_data, tab_viewer = st.tabs(
    ["⚡ Live Arena", "🏆 Benchmark & Robustness", "📊 Dataset", "🖼️ Image Viewer"]
)


# ===========================================================================
# TAB 1: Live Arena & Circuit Debugger
# ===========================================================================

with tab_arena:
    from gridlens.circuit.components import ComponentType
    from gridlens.circuit.graph import TOPOLOGIES, generate_circuit
    from gridlens.renderer.augment import AugmentConfig, augment
    from gridlens.renderer.rasteriser import svg_to_png_bytes
    from gridlens.renderer.svg_builder import build_svg
    from gridlens.tasks.schema import Task, TaskType

    ctrl_col, view_col = st.columns([1, 1.4], gap="large")

    with ctrl_col:
        st.subheader("1. Build & Perturb Circuit")
        topology = st.selectbox("Circuit topology", list(TOPOLOGIES), index=1)
        seed = st.number_input("Seed", min_value=0, max_value=10000, value=42, step=1)
        style_live = st.selectbox("Visual style", ["clean", "printed", "handdrawn", "scanned"], index=0)
        show_overlay = st.checkbox("Highlight verified solver path / short-circuit loop", value=True)

        circuit = generate_circuit(topology=topology, n_nodes=6, n_edges=8, seed=int(seed))

        # Interactive switch toggles
        switch_edges = [
            (idx, u, v, k, d)
            for idx, (u, v, k, d) in enumerate(circuit.edges)
            if d.get("type") in (ComponentType.SWITCH_OPEN, ComponentType.SWITCH_CLOSED)
        ]
        if switch_edges:
            st.markdown("**Interactive Switches** *(flip to test solver & LLM sensitivity)*")
            for idx, u, v, k, d in switch_edges:
                is_closed = d.get("type") == ComponentType.SWITCH_CLOSED
                lbl = d.get("label") or f"S{idx}"
                cb_key = f"sw_{topology}_{seed}_{u}_{v}_{k}"
                cur_state = bool(st.session_state.get(cb_key, is_closed))
                new_closed = st.checkbox(
                    f"{lbl} ({u} ↔ {v}) — {'CLOSED' if cur_state else 'OPEN'}",
                    value=is_closed,
                    key=cb_key,
                )
                d["type"] = ComponentType.SWITCH_CLOSED if new_closed else ComponentType.SWITCH_OPEN
                d["conducts"] = new_closed
                d["closed"] = new_closed

        st.subheader("2. Reasoning Task")
        task_type_live = st.selectbox(
            "Task type",
            ["reachability", "short_circuit", "connectivity", "component_count"],
            index=0,
        )
        nodes = circuit.nodes or ["n0", "n1"]
        src_node = nodes[0]
        tgt_node = nodes[-1]
        comp_choice = "resistor"
        if task_type_live == "reachability":
            c_a, c_b = st.columns(2)
            src_node = c_a.selectbox("Source node", nodes, index=0)
            tgt_node = c_b.selectbox("Target node", nodes, index=len(nodes) - 1)
        elif task_type_live == "component_count":
            comp_choice = st.selectbox(
                "Component type",
                ["resistor", "capacitor", "inductor", "voltage_source"],
            )

        question, gt_answer, gt_type, hl_edges, hl_nodes, hl_color = _solve_and_highlight(
            circuit, task_type_live, src_node, tgt_node, comp_choice
        )
        st.info(f"**Question:** {question}\n\n**Verified Ground Truth (NX + Matrix):** `{gt_answer}`")

    with view_col:
        st.subheader("3. Rendered Schematic & Live LLM Comparison")
        svg_model = build_svg(circuit, width=640, height=480)
        png_model = augment(
            svg_to_png_bytes(svg_model, scale=1.5),
            AugmentConfig(style=style_live, noise_sigma=10 if style_live == "scanned" else 0, seed=int(seed)),
        )

        if show_overlay and (hl_edges or hl_nodes):
            svg_disp = build_svg(
                circuit,
                width=640,
                height=480,
                highlight_edges=hl_edges,
                highlight_nodes=hl_nodes,
                highlight_color=hl_color,
            )
            png_disp = augment(
                svg_to_png_bytes(svg_disp, scale=1.5),
                AugmentConfig(style=style_live, noise_sigma=10 if style_live == "scanned" else 0, seed=int(seed)),
            )
            st.image(png_disp, caption=f"{topology} ({style_live}) + Verified Solver Overlay", width="stretch")
        else:
            st.image(png_model, caption=f"{topology} ({style_live})", width="stretch")

        st.markdown("**Query Models Side-by-Side (on the clean/unhighlighted image)**")
        st.caption(
            "Fastest free-tier model: `gemini-3.5-flash-lite` (~5s). "
            "Open-weights: `gemma-4-31b-it` / `gemma-4-26b-a4b-it` (may occasionally return 503 under high demand). "
            "Also supports `claude-*` / `gpt-*` with funded keys."
        )
        m_col1, m_col2 = st.columns(2)
        model_a = m_col1.text_input("Model A", value="gemini-3.5-flash-lite")
        model_b = m_col2.text_input("Model B (optional)", value="")

        if st.button("🚀 Run Live Evaluation", type="primary"):
            models_to_run = [m.strip() for m in (model_a, model_b) if m.strip()]
            tmp_dir = Path("data/.arena_tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_img = tmp_dir / f"arena_{topology}_{seed}_{style_live}.png"
            tmp_img.write_bytes(png_model)

            live_task = Task(
                circuit_id=circuit.graph_id,
                circuit=circuit.to_dict(),
                topology=topology,
                task_type=TaskType(task_type_live),
                question=question,
                answer=gt_answer,
                answer_type=gt_type,
                seed=int(seed),
            )
            with st.spinner(f"Querying {', '.join(models_to_run)}…"):
                try:
                    live_results = asyncio.run(_run_live_models(live_task, tmp_img, style_live, models_to_run))
                    cols_res = st.columns(len(live_results))
                    for col_r, res in zip(cols_res, live_results):
                        with col_r:
                            if res.error:
                                st.error(f"**{res.model_id}** — API Error\n\n`{res.error[:180]}`")
                            elif res.exact_match:
                                st.success(
                                    f"**{res.model_id}** — ✅ Correct\n\n"
                                    f"Parsed: `{res.parsed_answer}` | Raw: `{res.raw_response}` | {res.latency_s:.2f}s"
                                )
                            else:
                                st.warning(
                                    f"**{res.model_id}** — ❌ Incorrect\n\n"
                                    f"Parsed: `{res.parsed_answer}` (Expected `{gt_answer}`) | Raw: `{res.raw_response}` | {res.latency_s:.2f}s"
                                )
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")


# ===========================================================================
# TAB 2: Results & Robustness
# ===========================================================================

with tab_results:
    result_files = sorted(_glob.glob(results_glob))
    if result_files:
        with st.spinner("Loading results…"):
            rdf = load_results(results_glob)

        if rdf.empty:
            st.warning("No results loaded.")
        else:
            rdf["is_error"] = rdf["error"].notna() & (rdf["error"].astype(str) != "")
            valid_rdf = rdf[~rdf["is_error"]].copy()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total evaluated rows", len(rdf))
            m2.metric("Valid responses", len(valid_rdf))
            m3.metric("API errors", int(rdf["is_error"].sum()))
            valid_acc = valid_rdf["exact_match"].mean() if not valid_rdf.empty else 0.0
            m4.metric("Valid accuracy", f"{valid_acc:.1%}")

            st.subheader("Model comparison — accuracy (valid responses vs all)")
            if not valid_rdf.empty:
                agg = valid_rdf.groupby(["model_id", "results_file"])["exact_match"].mean().reset_index()
                agg.columns = ["model_id", "file", "accuracy"]
                bar = alt.Chart(agg).mark_bar().encode(
                    x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("model_id:N", sort="-x"),
                    color="model_id:N",
                    tooltip=["model_id", "file", alt.Tooltip("accuracy:Q", format=".1%")],
                ).properties(height=max(100, len(agg) * 42))
                st.altair_chart(bar, width="stretch")
            else:
                st.warning("All recorded rows currently have API errors (`error != null`). Re-run `gridlens evaluate --rpm 4` to collect valid responses.")

            # Style robustness breakdown
            if "style" in valid_rdf.columns and valid_rdf["style"].nunique() > 1:
                st.subheader("Visual robustness — accuracy across image styles")
                st_agg = valid_rdf.groupby(["model_id", "style"])["exact_match"].mean().reset_index()
                st_chart = alt.Chart(st_agg).mark_line(point=True).encode(
                    x=alt.X("style:N", sort=["clean", "printed", "handdrawn", "scanned"]),
                    y=alt.Y("exact_match:Q", scale=alt.Scale(domain=[0, 1]), title="Accuracy"),
                    color="model_id:N",
                    tooltip=["model_id", "style", alt.Tooltip("exact_match:Q", format=".1%")],
                ).properties(height=240)
                st.altair_chart(st_chart, width="stretch")

            if Path(dataset_path).exists() and not valid_rdf.empty:
                st.subheader("Per-task-type breakdown (valid responses)")
                tasks_df = pd.DataFrame(load_tasks(dataset_path))
                merged = valid_rdf.merge(tasks_df[["task_id", "task_type"]], on="task_id", how="left")
                tt_agg = merged.groupby(["model_id", "task_type"])["exact_match"].mean().reset_index()
                tt_chart = alt.Chart(tt_agg).mark_bar().encode(
                    x=alt.X("exact_match:Q", scale=alt.Scale(domain=[0, 1])),
                    y="task_type:N",
                    color="model_id:N",
                    row="model_id:N",
                    tooltip=["model_id", "task_type", alt.Tooltip("exact_match:Q", format=".1%")],
                ).properties(height=110)
                st.altair_chart(tt_chart, width="content")

            st.subheader("Raw results & Failure Inspector")
            filter_mode = st.radio("Filter rows", ["All", "Valid only", "Incorrect (valid)", "Errors only"], horizontal=True)
            view_rdf = rdf.copy()
            if filter_mode == "Valid only":
                view_rdf = view_rdf[~view_rdf["is_error"]]
            elif filter_mode == "Incorrect (valid)":
                view_rdf = view_rdf[(~view_rdf["is_error"]) & (view_rdf["exact_match"] == False)]  # noqa: E712
            elif filter_mode == "Errors only":
                view_rdf = view_rdf[view_rdf["is_error"]]

            cols_to_show = [c for c in ["model_id", "style", "task_id", "parsed_answer", "raw_response", "exact_match", "latency_s", "error"] if c in view_rdf.columns]
            raw_df = view_rdf[cols_to_show].head(50).copy()
            for col in ("parsed_answer", "raw_response", "error"):
                if col in raw_df.columns:
                    raw_df[col] = raw_df[col].astype(str)
            st.dataframe(raw_df, width="stretch")
    else:
        st.info("No result files found. Run `gridlens evaluate` first.")


# ===========================================================================
# TAB 3: Dataset Explorer
# ===========================================================================

with tab_data:
    if Path(dataset_path).exists():
        with st.spinner("Loading dataset…"):
            tasks = load_tasks(dataset_path)

        st.metric("Total tasks", len(tasks))
        df = pd.DataFrame(tasks)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Task type distribution")
            counts = df["task_type"].value_counts().reset_index()
            counts.columns = ["task_type", "count"]
            chart = alt.Chart(counts).mark_bar().encode(
                x=alt.X("count:Q"),
                y=alt.Y("task_type:N", sort="-x"),
                color=alt.Color("task_type:N", legend=None),
            ).properties(height=200)
            st.altair_chart(chart, width="stretch")

        with col2:
            if "topology" in df.columns and df["topology"].nunique() > 1:
                st.subheader("Circuit topology distribution")
                t_counts = df["topology"].value_counts().reset_index()
                t_counts.columns = ["topology", "count"]
                t_chart = alt.Chart(t_counts).mark_bar().encode(
                    x=alt.X("count:Q"),
                    y=alt.Y("topology:N", sort="-x"),
                    color=alt.Color("topology:N", legend=None),
                ).properties(height=200)
                st.altair_chart(t_chart, width="stretch")
            else:
                st.subheader("Answer distribution (bool tasks)")
                bool_df = df[df["answer_type"] == "bool"].copy()
                if not bool_df.empty:
                    bool_df["answer_str"] = bool_df["answer"].astype(str)
                    bool_counts = bool_df["answer_str"].value_counts().reset_index()
                    bool_counts.columns = ["answer", "count"]
                    pie = alt.Chart(bool_counts).mark_arc().encode(
                        theta="count:Q",
                        color="answer:N",
                    ).properties(height=200)
                    st.altair_chart(pie, width="stretch")

        st.subheader("Sample tasks")
        sample_cols = [c for c in ["task_id", "topology", "task_type", "question", "answer"] if c in df.columns]
        sample_df = df[sample_cols].head(20).copy()
        sample_df["answer"] = sample_df["answer"].astype(str)
        st.dataframe(sample_df, width="stretch")
    else:
        st.info(f"No dataset found at `{dataset_path}`. Run `gridlens generate` first.")


# ===========================================================================
# TAB 4: Image Viewer
# ===========================================================================

with tab_viewer:
    img_dir = Path(image_dir)
    if img_dir.exists():
        images = sorted(img_dir.glob("*.png"))
        if images:
            selected = st.selectbox("Select image", [f.name for f in images])
            if selected:
                img_path = img_dir / selected
                st.image(str(img_path), caption=selected, width="stretch")

                if Path(dataset_path).exists():
                    task_id = selected.split("_clean")[0].split("_scanned")[0].split("_printed")[0].split("_handdrawn")[0]
                    tasks_df = pd.DataFrame(load_tasks(dataset_path))
                    match = tasks_df[tasks_df["task_id"].str.startswith(task_id)]
                    if not match.empty:
                        st.subheader("Task details")
                        row = match.iloc[0]
                        st.write(f"**Question:** {row['question']}")
                        st.write(f"**Answer:** `{row['answer']}`")
                        st.write(f"**Task type:** `{row['task_type']}`")
        else:
            st.info("No images found in the specified directory.")
    else:
        st.info(f"Image directory `{image_dir}` does not exist. Run `gridlens render` first.")
