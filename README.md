# WaterPlanningAgent

A multi-agent LLM framework for the design of water distribution networks.
An engineer states requirements in natural language. The system translates
them into formal constraints, optimises pipe diameters with NSGA-II and EPANET,
explains the trade-offs between candidate designs, elicits preferences, selects
a design, and tests it under uncertain future conditions. Every decision is
written to an audit trail.

All numerical work is deterministic (EPyT/EPANET, pymoo, AHP, TOPSIS). The
language models decide and explain; they never compute.

## Architecture

```
Natural-language request
  └─ Translation Agent      NL → hard / soft constraints (conversational, tool calls)
       └─ Main Agent        LangGraph orchestrator (or fixed loop, for ablation)
            ├─ Optimisation Agent    drives GA / NSGA-II (pymoo + EPyT) via tool calls
            ├─ Explainability Agent  representative options, network maps, decision brief
            ├─ Preference Agent      a-posteriori AHP pairwise judgments
            ├─ Decision Agent        deterministic AHP → TOPSIS selection
            ├─ Validation Agent      robustness under perturbed future scenarios (EPyT)
            └─ LLM Router            relax constraint / adjust search / accept
```

| Folder | Content |
|---|---|
| `agents/` | The agents, the LangGraph orchestrator (`graph.py`) and the router |
| `schemas/` | Pydantic data contracts (constraints, solutions, audit trail) |
| `optimisation/` | Objectives, GA/NSGA-II wrappers, sizing heuristics, AHP, Pareto and spatial utilities |
| `simulator/` | EPyT wrapper, scenario generator, diagnostics, network-map renderer |
| `utils/` | Audit logging, constraint relaxation, plotting, token accounting |
| `benchmarks/` | EPANET networks: Hanoi, Net3 (original and SI-unit version), Balerma |
| `experiments/` | Evaluation scripts, test cases (`cases/`) and reference fronts (`fixtures/`) |
| `tests/` | Unit and pipeline tests (LLM calls are mocked) |

`config.py` holds all settings (models, thresholds, search budgets);
`networks.py` registers the benchmark networks.

## Requirements

- Python 3.11 or later
- API keys for the language models (see below)

```bash
pip install -r requirements.txt
cp .env.example .env      # then add your keys
```

| Variable | Used by |
|---|---|
| `DEEPSEEK_API_KEY` | Translation, Optimisation, Preference and Router agents; constraint relaxation (DeepSeek R1, direct API) |
| `OPENROUTER_API_KEY` | Explainability Agent narration (any vision-capable OpenRouter model). Without it, the agent returns a deterministic summary instead |

## Running the pipeline

```bash
python -m agents.main_agent --network hanoi --input "Keep pressure above 30 m at all nodes, minimise cost"
python -m agents.main_agent --network net3 --mode fixed --input "..."
```

`--mode` selects the orchestrator: `agentic` (LangGraph with the LLM router,
default) or `fixed` (deterministic loop). `run.py` is an interactive entry point
that renders the agents' reasoning and the Pareto front in the terminal.

## Reproducing the evaluation

Each agent has its own evaluation script. Results are written to
`experiments/eval_out/`.

| Component | Command |
|---|---|
| Translation | `python -m experiments.eval_translation --suite` |
| Optimisation | `python -m experiments.eval_optimisation --suite` |
| Preference | `python -m experiments.eval_preference --suite` |
| Decision | `python -m experiments.eval_decision` |
| Explainability | `python -m experiments.eval_explainability --matrix` |
| Explainability (re-score) | `python -m experiments.rescore_explainability` |
| Validation | `python -m experiments.eval_validation` |
| Router | `python -m experiments.eval_router` |
| Orchestration | `python -m experiments.run_orchestration --modes both --repeats 5` |
| End to end | `python -m experiments.run_end_to_end --mode both` |
| Agentic vs fixed | `python -m experiments.run_ablation --network hanoi --mode both --input "..."` |

The reference Pareto fronts in `experiments/fixtures/` are deterministic and can
be rebuilt without any LLM call
(`python -m experiments.eval_optimisation --build-references`,
`python -m experiments.eval_explainability --build-cases`,
`python -m experiments.run_orchestration --build`).
Suites that call a language model incur API costs, and their outputs vary
slightly between runs.

## Tests

```bash
pytest tests/ -v
```

Tests run offline; LLM calls are mocked. Live-model tests are skipped unless
`RUN_LIVE_LLM_TESTS=1` is set.
