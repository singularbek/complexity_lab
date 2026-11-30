# complexity_lab

A small, typed Python laboratory for **complex-systems simulation** and **LLM-driven scientific investigation**.

It has two cores:

1. **Simulation core**: a deterministic, vectorised 2D cellular automaton engine (Life-like B/S rules) behind a pluggable simulation interface, with analysis observables (density, entropy, periodicity, damage spreading).
2. **Agent core**: a hypothesis-driven research agent. An LLM proposes a hypothesis and an experiment plan; the code runs the experiments through schema-validated tools; the LLM synthesizes a report from the measured results.

The guiding principle: **the LLM reasons, the code computes.** Every number in a report comes from a tool call, never from the model.

Requires Python 3.11+.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install pytest ruff mypy   # dev tools (configured in pyproject.toml)
```

Dependencies: `numpy`, `pydantic>=2.5`, `matplotlib`, `typer`, `rich` (Pillow is used for image output and comes with matplotlib).

---

## Architecture

```
application  (ExperimentService, agent/*)
     │            └─► analysis, visualization, simulations
     ▼
simulations ──► domain        analysis ──► domain
```

Dependencies point inward; `domain` imports nothing from the project.

| Package                             | Responsibility                                                                                                    |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `domain/`                           | Value objects (`StrEnum`s), the `Experiment` entity and its lifecycle, `Artifact`, `ExperimentResult`, exceptions |
| `simulations/`                      | `Simulation` protocol, `BaseSimulation` template, `SimulationRegistry`, the cellular automaton engine             |
| `analysis/`                         | Pure functions over grids and trajectories: observables and summaries                                             |
| `application/experiment_service.py` | Facade: create → run → analyze → (render) → complete or fail an experiment                                        |
| `application/agent/`                | Pydantic models, prompts, LLM providers, tools, orchestrator, multi-round campaign                                |

---

## Simulation core

### Domain model

- `ExperimentParameters` (frozen): `steps`, `grid_size`, `extra_params`.
- `Experiment` (mutable entity): `CREATED → RUNNING → COMPLETED | FAILED` through `start()`, `complete(result, artifacts)`, `fail(message)`. Illegal transitions raise `DomainValidationError`. A model validator enforces timestamp ordering.
- `ExperimentResult` holds `observables` (scalars) and `time_series` (per-step lists).

### The simulation interface

```python
@runtime_checkable
class Simulation(Protocol):
    name: str
    def validate_parameters(self, parameters) -> BaseModel: ...
    def initialize(self, seed: int, parameters) -> None: ...
    def step(self) -> np.ndarray: ...
    def run(self, steps: int) -> list[np.ndarray]: ...   # returns steps + 1 states (includes t=0)
    current_state: np.ndarray | None
    current_step: int
```

`BaseSimulation[TParams]` (generic ABC) implements parameter validation and `run()`. Subclasses only implement `initialize` and `step`. Stored states are copies, so history cannot be mutated by later steps.

Simulations register themselves with a decorator:

```python
@SimulationRegistry.register("cellular_automaton")
class CellularAutomatonSimulation(BaseSimulation[CellularAutomatonParameters]): ...

SimulationRegistry.list_simulations()   # ["cellular_automaton"]
SimulationRegistry.get("cellular_automaton")
```

`SimulationType` also lists `ising_model` and `hopfield_network`, but they are **not implemented** yet.

### Cellular automaton

A synchronous, totalistic 2D automaton. Rules use **B/S notation**: `B3/S23` means a dead cell with 3 live neighbours is born, and a live cell with 2 or 3 survives. Accepted formats: `B3/S23`, `S23/B3`, and legacy `23/3` (survival/birth).

| Parameter                        | Default    | Options                                                                                 |
| -------------------------------- | ---------- | --------------------------------------------------------------------------------------- |
| `grid_size`                      | `(64, 64)` | `(rows, cols)`                                                                          |
| `rule`                           | `"B3/S23"` | any B/S string, e.g. `B36/S23` (HighLife), `B2/S` (Seeds), `B3678/S34678` (Day & Night) |
| `boundary`                       | `periodic` | `periodic` (torus), `fixed` (dead border), `reflective` (mirror)                        |
| `neighborhood`                   | `moore`    | `moore` (8), `von_neumann` (4)                                                          |
| `init_mode`                      | `random`   | `random`, `pattern`, `empty`, `custom`                                                  |
| `init_density`                   | `0.2`      | probability a cell starts alive (random mode)                                           |
| `init_pattern`, `pattern_offset` | `None`     | pattern name, `(row, col)` top-left                                                     |
| `custom_grid`                    | `None`     | 2D list, must match `grid_size`                                                         |

Built-in patterns: `block`, `beehive`, `tub` (still lifes); `blinker`, `toad`, `beacon`, `pulsar` (oscillators); `glider`, `lwss` (spaceships); `gosper_glider_gun` (needs at least a 9x36 grid).

How it works:

- **Boundaries** are a single `np.pad` call (`wrap`, `constant`, `symmetric`).
- **Neighbour counts** come from summing shifted slices of the padded grid. No Python loops; O(H·W) per step.
- **Rule application** uses `np.isin` masks for birth and survival, then one `np.where`.
- **Determinism**: randomness exists only in initialisation, via `np.random.default_rng(seed)`. The same seed and parameters give a bit-identical trajectory.
- **Activity** (cells changed per step) is tracked each step, which separates frozen from active dynamics.

```python
from complexity_lab.simulations import CellularAutomatonSimulation

sim = CellularAutomatonSimulation()
sim.initialize(seed=1, parameters={
    "grid_size": (32, 32), "init_mode": "pattern",
    "init_pattern": "glider", "pattern_offset": (5, 5),
})
trajectory = sim.run(steps=40)      # 41 arrays of int8 (0/1)
```

### Analysis observables

| Function                                  | Meaning                                                                                                        |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `compute_density`                         | fraction of live cells (order parameter)                                                                       |
| `compute_shannon_entropy`                 | binary entropy of the density, in bits (density-only, not spatial)                                             |
| `compute_block_entropy(grid, k)`          | entropy of the distribution of k×k block patterns (spatial structure)                                          |
| `detect_periodicity(traj, max_period=32)` | `(is_periodic, period)`; period 1 means a fixed point                                                          |
| `compute_hamming_distance`                | cells that differ between two grids                                                                            |
| `compute_damage_spreading`                | Hamming series between two runs that differ by a small perturbation; reports initial, final, max, mean, healed |
| `summarize_trajectory`                    | builds an `ExperimentResult`                                                                                   |

`summarize_trajectory` observables: `steps, total_cells, initial_alive, final_alive, mean_density, density_variance, final_entropy, is_periodic, period, mean_activity, final_activity, is_extinct, is_static`. Time series: `density`, `shannon_entropy`, `activity`.

### Running an experiment

```python
from complexity_lab.application import ExperimentService
from complexity_lab.domain import SimulationType

exp = ExperimentService().run_experiment(
    simulation_type=SimulationType.CELLULAR_AUTOMATON,
    parameters={"rule": "B36/S23", "boundary": "fixed", "init_density": 0.3},
    seed=7, steps=80, grid_size=(40, 40),
)
print(exp.status, exp.result.observables["mean_density"])
```

Any exception during the run is captured and the experiment ends as `FAILED` with an error message.

---

## Agent core

### Pipeline

`ScientificAgent(provider, ...).investigate(goal)` runs four phases:

1. **Discover**: list registered simulations and tool schemas.
2. **Plan**: `provider.formulate_plan(...)` returns an `ExperimentPlan` (a hypothesis plus planned experiments).
3. **Execute**: each `PlannedExperiment` runs through the `run_experiment` tool; results become `ExperimentFinding`s.
4. **Synthesize**: `provider.synthesize(...)` returns synthesis, conclusion and next steps, packaged as a `ScientificReport` (`.to_markdown()` renders it).

> This is a plan, execute, synthesize pipeline. The LLM does not call tools turn by turn; the orchestrator runs them for it. The tool schemas are already in OpenAI function-calling format, so adding a real tool-calling loop is a natural next step.

### Structured outputs (`agent/models.py`)

```
Hypothesis(statement, reasoning, expected_outcome)
PlannedExperiment(experiment_name, simulation_type, parameters, seed, steps, grid_size)
ExperimentPlan(goal, hypothesis, planned_experiments)
ExperimentFinding(experiment_name, experiment_id, status, key_metrics, interpretation)
ScientificReport(research_goal, hypothesis, experiments_executed, synthesis,
                 conclusion, suggested_next_steps, artifacts)
```

These are both the internal data model and the JSON contract with the LLM: `ExperimentPlan.model_json_schema()` goes into the prompt and the reply is parsed with `model_validate_json`.

### Tools (`agent/tools.py`)

Each tool is a `BaseTool` with a name, description, a Pydantic `args_schema` (bounds included), `execute(**kwargs) -> dict`, and `to_json_schema()` for function calling. Errors are returned as data (`{"error": ...}`), not raised, so a model can read and recover.

| Tool                                              | Purpose                                                                                   |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `list_simulations`                                | names of registered simulations                                                           |
| `inspect_simulation`                              | parameter schema, boundaries, neighbourhoods, init modes, patterns, known rules           |
| `run_experiment`                                  | run one simulation; returns id, status, observables, series summary                       |
| `compare_experiments`                             | run 2-10 configurations and tabulate key metrics                                          |
| `parameter_sweep`                                 | vary one parameter over 2-20 values                                                       |
| `measure_damage_spreading`                        | twin runs with 1-10 flipped cells; classifies the regime (healed / localized / spreading) |
| `render_animation`, `plot_dynamics`, `plot_sweep` | produce GIF / PNG artifacts                                                               |

`ToolRegistry` registers all of them around one shared `ExperimentService`:

```python
registry = ToolRegistry()
registry.get("run_experiment").execute(steps=40, parameters={"rule": "B3/S23"})
registry.get_schemas()        # pass to an LLM API
registry.register(MyTool())   # extend
```

Schema bounds (`steps`, grid size, sweep length) cap the compute an LLM can request.

### Providers (`agent/providers.py`)

```python
class LLMProvider(Protocol):
    def formulate_plan(self, goal, available_simulations, tool_schemas) -> ExperimentPlan: ...
    def synthesize(self, goal, hypothesis, findings) -> tuple[str, str, list[str]]: ...
```

`ExternalAPIProvider(api_key, model="gpt-4o", base_url="https://api.openai.com/v1", timeout=180.0)` talks to any OpenAI-compatible `/chat/completions` endpoint using only the standard library (`temperature=0.2`).

- **Planning is a two-call prompt chain.** First a free-text hypothesis (`HYPOTHESIS_PROMPT`), then a JSON-mode call (`PLANNING_PROMPT` plus the `ExperimentPlan` schema) validated with Pydantic.
- **Synthesis is one JSON-mode call** (`SYNTHESIS_PROMPT`) returning `synthesis`, `conclusion`, `suggested_next_steps`.
- All calls carry `SYSTEM_PROMPT`.
- A failed `ExperimentPlan` validation gets one corrective JSON retry that includes the invalid reply and validation error.

`LLMProvider` is a structural Protocol, so any object with those two methods works, including a test stub.

### Prompt engineering (`agent/prompts.py`)

- **Role framing**: autonomous research agent in complex systems.
- **Grounding rule**: the model must not invent numerical data; every metric must come from a tool call.
- **Explicit workflow**: formulate a falsifiable hypothesis, plan controlled experiments with fixed seeds, execute, then conclude strictly from evidence.
- **Templates** (`str.format` placeholders): `HYPOTHESIS_PROMPT {goal, simulations}`, `PLANNING_PROMPT {statement}`, `SYNTHESIS_PROMPT {results_summary, statement}`.

### Using the agent

```python
import os
from complexity_lab.application import ScientificAgent, ExternalAPIProvider

provider = ExternalAPIProvider(api_key=os.environ["OPENAI_API_KEY"])
agent = ScientificAgent(
    provider=provider,
    observer_callback=lambda event, payload: print(event),
)
report = agent.investigate("Compare Conway Life and HighLife", output_path="report.md")
print(report.conclusion)
```

`provider` is required. Observer events: `investigation_started`, `environment_discovered`, `plan_formulated`, `executing_experiment`, `experiment_completed`, `report_saved`, `investigation_completed`.

### Multi-round campaigns (`agent/campaign.py`)

```python
from complexity_lab.application.agent import AutonomousResearchCampaign

campaign = AutonomousResearchCampaign(provider=provider)      # or agent=my_agent
report = campaign.execute_campaign("boundary effects", max_rounds=3, output_path="journal.md")
```

Pass either an `agent` or a `provider` (otherwise `ValueError`). Each round runs a full investigation, saves a per-round report, produces a dynamics plot, writes a reflection, and refines the next sub-goal. The result is a `ResearchCampaignReport` with a chronological journal. Additional events: `campaign_started`, `round_started`, `round_completed`, `campaign_report_saved`, `campaign_completed`.

### Testing the agent without an LLM

`tests/integration/conftest.py` provides a `StubProvider` fixture that returns a fixed plan and synthesis, so the full pipeline runs offline and deterministically:

```python
def test_investigation(stub_provider):
    report = ScientificAgent(provider=stub_provider).investigate("boundary effects")
    assert all(f.status == "COMPLETED" for f in report.experiments_executed)
```

---

## Extending

**New simulation**: subclass `BaseSimulation[YourParams]` (frozen Pydantic params), implement `initialize` and `step`, decorate with `@SimulationRegistry.register("name")`, and import the module in `simulations/__init__.py`. Add the name to `SimulationType`.

**New tool**: define an args model with bounded fields, subclass `BaseTool` (set `name`, `description`, `args_schema`, implement `execute`), then `registry.register(tool)`.

**New provider**: implement `formulate_plan` and `synthesize` and pass it as `provider=`.

---

## Testing

```bash
pytest -m unit          # domain, boundaries, rules, metrics, tools
pytest -m integration   # agent and campaign workflows (stub provider), service artifacts
pytest -m scientific    # known Game of Life invariants
```

The scientific tests encode domain facts rather than implementation details: still lifes never change, blinkers have period 2, the pulsar has period 3, a glider moves `(1, 1)` every 4 steps on a torus, empty grids stay empty, and a lone cell dies. Markers are strict (`--strict-markers`).

Lint and types: `ruff check src tests` and `mypy` (strict mode).

---

## Current limitations

- Only the cellular automaton is implemented (`ising_model` and `hopfield_network` are reserved names).
- The agent does not call tools in a loop yet; `tool_schemas` are accepted by providers but unused.
- Campaign reflections and the final campaign conclusion are templated text, not derived from results.
- Experiments use single seeds; there are no error bars or effect sizes.
- `ExternalAPIProvider` has no network retry or fallback; plan JSON validation gets one corrective retry.
- Shannon entropy depends only on density; use `compute_block_entropy` for spatial structure.
- Periodicity detection checks only the tail of a trajectory up to `max_period`.

## License

See `LICENSE`.
