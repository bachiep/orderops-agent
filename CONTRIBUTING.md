# Contributing

Thank you for contributing to **OrderOps Agent**.

## Development Setup

```bash
# Prerequisites: Python 3.13+, Docker (optional for container smoke tests)
git clone https://github.com/bachiep/orderops-agent.git
cd orderops-agent
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env
python -m scripts.seed_demo_db       # seed embedded SQLite demo store
pytest -v                            # run 49-test unit/integration suite
```

## Workflow

1. **Open an Issue** describing the bug or enhancement.
2. **Create a branch** from `main`: `feat/issue-<n>-<slug>` or `fix/issue-<n>-<slug>`.
3. **Add tests** for guardrail rules, HITL state transitions, or tool-calling logic.
4. **Follow Conventional Commits**: `feat(guardrails): enforce idempotent refund decision (#9)`.
5. **Verify locally** before pushing: `ruff check . && pytest -v`.
6. **Open a Pull Request** referencing the issue: `Closes #<n>`.

## Code Standards

- Python 3.13, async FastAPI handlers, Pydantic v2 strict tool schemas, SQLite `WAL` with `BEGIN IMMEDIATE` for mutations.
- `ruff check .` with zero warnings.
- **3-Layer Defense-in-Depth Guardrails (`src/orderops/guardrails/`):**
  1. `input_guard.py` + `pii.py` — length bounds, EN/VI prompt-injection filter, and PII masking.
  2. `policy_gate.py` — deterministic business rules (14-day window, category rules, and `> 500,000 VND` HITL approval gate).
  3. `output_guard.py` — `TriageResolution` schema validation and tool-trace reconciliation.
- Deterministic 30-scenario local baseline in `evals/`.

## Docker Smoke Tests

```bash
docker compose up -d --build api
curl -fsS http://127.0.0.1:8302/health
docker compose down -v
```

## Evaluation

```bash
python -m evals.run_eval                     # 30-scenario local deterministic baseline
LLM_PROVIDER=gemini python -m evals.run_eval # live cloud LLM evaluation (requires API key)
```
