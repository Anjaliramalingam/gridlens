# GridLens

**Visual circuit-diagram reasoning benchmark for multimodal LLMs.**

GridLens generates synthetic electrical-circuit diagrams at scale, labels each with
ground-truth answers to reasoning tasks, and rigorously evaluates multimodal LLMs
against those answers.

---

## Quick start

```bash
# 1  Install
pip install -e ".[dev]"
cp .env.example .env          # fill in your API keys

# 2  Generate a dataset
gridlens generate --n 200 --seed 42 --out data/circuits.jsonl

# 3  Render images
gridlens render --dataset data/circuits.jsonl --out data/images/

# 4  Evaluate a model
gridlens evaluate --dataset data/circuits.jsonl --model claude-opus-4-5 --out results/

# 5  Score results
gridlens score --results results/claude-opus-4-5.jsonl

# 6  Open dashboard
streamlit run src/gridlens/dashboard/app.py
```

---

## Architecture

```
gridlens/
├── circuit/          # Graph model + dual solvers
│   ├── components.py
│   ├── graph.py
│   ├── solver_nx.py      # NetworkX reachability solver
│   └── solver_matrix.py  # Independent matrix solver (cross-check)
├── tasks/            # Pydantic task schema + JSONL store
│   ├── schema.py
│   └── store.py
├── renderer/         # SVG generation + image augmentation
│   ├── svg_builder.py
│   ├── rasteriser.py
│   └── augment.py
├── eval/             # LLM adapters + scoring
│   ├── adapter_base.py
│   ├── adapter_claude.py
│   ├── adapter_openai.py
│   ├── adapter_gemini.py
│   ├── runner.py
│   └── scoring.py
├── cli.py            # Click CLI
└── dashboard/        # Streamlit app
    └── app.py
```

---

## Task types

| Task | Question | Answer type |
|------|----------|-------------|
| `reachability` | Can current flow from node A to node B? | `bool` |
| `connectivity` | Is the circuit fully connected? | `bool` |
| `component_count` | How many resistors are in the circuit? | `int` |
| `short_circuit` | Is there a short circuit? | `bool` |

---

## Scoring

- **Exact match** — primary metric for all tasks  
- **Set F1** — used when the answer is a set of nodes (future extension)

---

## Environment variables

| Variable | Purpose |
|----------|---------|
| `ANTHROPIC_API_KEY` | Claude API |
| `OPENAI_API_KEY` | GPT-4o |
| `GOOGLE_API_KEY` | Gemini |
| `GRIDLENS_DATA_DIR` | Default data directory (default: `./data`) |
