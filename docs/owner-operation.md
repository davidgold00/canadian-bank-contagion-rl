# Owner operation

Northern Signal publishes immutable research cases and checks current providers on the first visit in a browser session. **Check for updated data** calls `GET /api/refresh` again. The refresh agent fetches adjusted closes and macro observations from the existing providers, validates the joined calendar and recalculates the model-derived risk, scenarios and CVaR portfolio. The response records the latest complete inputs and the exact observation dates used for macro features. The live views reuse the last successful check across pages for 15 minutes.

The agent uses the existing Python pipeline and runs within the Vercel function. It needs no LLM, API key, scheduler or database. Sequential checks fetch fresh inputs. Concurrent checks on the same warm process can share in-flight work. Published artifacts remain available during provider failures.

Run `.venv/bin/python scripts/rebuild_research.py --capture-live` to capture the latest complete provider response in a new versioned release. The homepage displays that reading immediately and refreshes on load. The captured response also supplies the live pages while a check runs or if providers are unavailable.

The live view uses the provider's current adjusted history. Its CVaR path is a model-derived replay from the saved comparison's start date. Historical adjustments can revise that replay. The matched evaluation, PPO results and saved case remain reproducible from the versioned research inputs.

## Four explicit stages

1. **Data and current proposal:** `python scripts/rebuild_research.py --download`. Downloads into a unique staging directory, validates provenance and completeness, compares historical inputs, prepares a current paper path/proposal and renders a complete release. It reads the frozen evaluation; it never trains or changes final-test boundaries.
2. **Training (only intentional new research):** `python scripts/train_research.py --dataset DATASET --output NEW_EVALUATION_DIRECTORY --ppo --steps 100000`. Three seeds, unchanged architecture and reward. New input versions require new run directories. Never overwrite the baseline.
3. **Evaluation (only intentional new research):** `python scripts/evaluate_research.py --dataset DATASET --evaluation NEW_EVALUATION_DIRECTORY`. Freezes the matched comparison once. Update `configs/research-case.json` only after inspecting the new artifacts. A refresh never invokes this stage.
4. **Publication:** render with `python scripts/render_release.py`, preview with `python scripts/serve_site.py`, then deploy the complete release. Vercel serves the compiled site and the refresh function. Rendering the saved case uses Python's standard library. The refresh runtime uses the dependencies in `pyproject.toml`. Research rebuilds and training use `requirements-research.txt`.

For the checked-in baseline, use `python scripts/rebuild_research.py` without `--download`. It verifies existing input hashes, prepares the case and publishes locally through one atomic symlink swap. Failed rendering or validation leaves the prior symlink active. Local serving binds to localhost. `make serve` uses the same refresh function as Vercel. Provider requests and derived calculations run on demand. Owner publication stays a separate authenticated operation.

## Authenticated GitHub workflow

`.github/workflows/refresh-research.yml` is a manual workflow. It requires repository access. Manual workflows must exist on the default branch (`main`) before GitHub exposes the Run workflow control. The implementation branch can be selected once that prerequisite is satisfied.

Configure the GitHub environment `research-production` with secrets `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`. Use the existing `canadian-bank-contagion-rl` Vercel project. Credentials are never put in HTML or JSON. A linked local CLI login is not a GitHub Actions secret.

The job checks out the requested revision, installs the tested Python/Node dependencies, runs the staged rebuild and tests, creates a preview deployment, checks its expected manifest, routes and refresh endpoint, then promotes that deployment. Concurrency prevents overlapping publications. A final production-manifest check establishes success. Logs and the built artifact bundle upload even on failure. Review/approval protection can be configured on the GitHub environment without changing the public site.

Use the workflow's `download` input for fresh data. The default is a reproducible build from the pinned dataset. Historical vendor revisions (including adjusted-price revisions) cause fresh-data builds to stop for explicit research review. Reacquire into a new intake directory and deliberately train/evaluate that input version; do not silently reinterpret an old final-test result. This restriction may prevent an everyday update after a dividend adjustment. It is intentional evidence protection, not a promise of uninterrupted live pricing.

## Failure and retention

Every owner run has a stage log under `build/jobs/`. A failed provider request cannot substitute sample data. A failed data or evidence check cannot advance the publication pointer. The most recent good Vercel deployment stays active until a complete preview passes. Publication verification compares the exact snapshot ID, not merely an HTTP 200.

Pinned cases are retained in the publication bundle. Before a new deployment, the workflow restores all pinned cases from the live publication catalogue, verifying every file hash. If an existing v2 archive cannot be restored, publication stops. A date/build guard rejects out-of-order promotions. The first transition publishes the retained September 4 legacy evidence separately. Retain GitHub artifacts and archive approved releases outside their retention period if you need indefinite rollback. Repository baseline case/evaluation/data artifacts remain reproducible independently of workflow retention.

## Local commands

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-research.txt
.venv/bin/python scripts/rebuild_research.py
.venv/bin/python -m pytest tests/test_research_v2.py tests/test_publication.py
node --test tests/web.test.mjs
.venv/bin/python scripts/serve_site.py --port 8000
```

No paid compute is needed. No retraining or hyperparameter search occurs as a publication side effect.

## Working entry points

- `make all` regenerates the results and README from frozen inputs, prepares the matching case, exercises the active test suites and renders the site. It works offline after dependencies are installed.
- `make sample` uses only `data/sample` prices and macro observations. It runs the existing CVaR allocator and the validation-selected PPO checkpoint on synthetic returns, then writes a labelled page, ledgers, score, network and scenario to `build/sample`. It never publishes a case.
- `make reproduce` starts with the recorded market and macro intake, regenerates features, refits the classifier, trains every declared PPO seed, evaluates the matched strategies and renders a separate local site under `build/reproductions`. Each invocation has its own directory. Floating-point libraries and hardware can affect independently trained policies. The saved comparison remains the recruiting baseline.
- `make test` runs all active Python and Node tests and checks README result parity. The retired Streamlit suite and checked-in-HTML contract are in the pre-cleanup archive.
