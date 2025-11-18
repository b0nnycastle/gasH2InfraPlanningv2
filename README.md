# Large H2 Network Scaffold v4 (Scenarios + Breakeven + MC)

This is a circular-import-safe scaffold integrating a scenario pipeline into the v2 model.
It includes:
- Grid sweeps & Monte-Carlo samplers (config-driven)
- Breakeven H2 price search (bisection)
- Balanced KNN pruning with port reachability
- Single H2 export port gating (zPortH2)
- CH4 revenue split (local vs Bonny export) and CH4 compression variable OPEX
- Deterministic inputs snapshot & pruned arcs
- Metrics (SAMTs, totals, counts) and consolidated suite summary
- Minimal tests to detect circular imports & smoke-run a scenario (with a MOCK solver)

## Quickstart
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py --config configs/baseline.yaml
python run.py --config configs/breakeven.yaml
python run.py --config configs/baseline.yaml --sweep configs/scenarios/one_at_a_time.yaml
python run.py --config configs/baseline.yaml --mc configs/scenarios/mc.yaml --n 50
python tests/run_tests.py
```

If no MILP solver is available, set `solve.backend: mock` in your config to create artifacts and run the full scenario pipeline deterministically without optimization.
