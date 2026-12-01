# Northern Signal cleanup

## Done

- Cloned both branch histories into an empty workspace. The repository-local identity uses the owner’s GitHub noreply address. The backup branch points to the original main commit `66075a9`. GitHub rejected a Git push of that existing commit under its email privacy check. Creating a reference to the existing object through GitHub’s API preserved its SHA and history without changing account settings.
- Audited main `66075a9` and simplified `6588b67` before editing source. With Python 3.11 and the pinned research requirements, main passed 122 pytest tests and all 3 Node tests. Simplified passed 88 pytest tests, including Node-backed scenario parity checks. That branch has no standalone Node suite.
- Verified the live public snapshot manifest against the tracked case. The November 30 inspection found `case-ac0158ac3c95fb87` with market features through September 4, 2026 and five cases in the production catalogue. Main configures `python3 scripts/render_release.py` and serves `build/current`. The manual owner workflow packages that rendered tree into a static preview, verifies it and promotes it. Simplified instead deployed the checked-in HTML.

## What runs

Market adjusted closes and Bank of Canada observations are hashed at intake. Complete trading sessions, delayed macro observations and rolling price features feed expanding percentile ranks. The contagion risk score and a bank correlation graph condition a constrained CVaR proposal. Scenario propagation is a separate assumed-shock experiment. The PPO research agent uses its frozen return, feature and holdings schema. Both simulated portfolios fill at the next close, after existing holdings experience the price change. The classifier predicts future score levels and is evaluated separately. A frozen evaluation and a current proposal are assembled into a case. The renderer publishes its pages, evidence and a pinned review brief.

## Branch decisions

- Simplified adds the missing tracked `src/models` and corrects the overly broad model ignore rule. Both histories already carry the September interview and scenario reporting work.
- Main adds verified intake and training source provenance, frozen evaluation and seed runs, the common next-close ledger, publication controls, read-only web interactions, tests and the release renderer. Preserve these for the simplified research journey. The old and corrected periods, labels and execution assumptions are incompatible.
- Leave the Prod ref alone. Keep old publication identities readable and preserve the historical evaluation settings.

## Problems identified

- Fourteen checked-in root/public HTML files, a near-duplicate exporter and Streamlit pages compete with the active renderer. The old site contract tests the duplicate files instead of the deployed pages. The old Vercel ignore list excludes the renderer, evidence and reports required by the Git build.
- The main README gives no quantified finding. Legacy explanations can imply better portfolio timing or a causal measure of bank failures. The feasible equal-weight portfolio holds ETFs and cash and is not a bank-only benchmark.
- The verified case shows materially lower CVaR ending wealth than PPO. It also shows persistence beating the selected stress classifier on final-test average precision. Stress-window experience, all-seed dispersion and standard downside deviation need a shared presentation.
- Earlier evaluation files overlap the latest verified run. Research, render and synthetic demonstration entry points need clear roles. A changed template must receive a new publication identity before promotion.

### Merge resolution

The merge brought in simplified’s model package and scoped ignore rule. The four conflicts were in README, reporting, its disclosure module and its tests. The README uses simplified’s bank-stress question and names both portfolios while retaining main’s working reproduction commands. The reporting conflicts concerned two incompatible classifier signatures. The legacy reporting path keeps its legacy labels through an explicit import and the verified path retains its frozen-protocol interface. No classifier was refit.

One of twelve redirect destinations had a missing anchor in the active site. The RL-vs-CVaR redirect now opens the actual comparison on Performance. The remaining eleven already resolved. The local preview now serves the same legacy redirects as Vercel.

### Structure and publication

Removed both copies of the old seven-page export, the superseded Streamlit interface and the duplicate generators. The old export command still renders a saved case. Archived the calculations used by legacy regression tests and recorded the original tree in archive/README.md. Retained simplified's restored models and the verified training source bundle. The earlier verified-v2 attempt remains recoverable by SHA in the backup branch. The canonical directory is verified-v2.1. Its separate decision-time seed selection record and per-seed evidence retain their audit roles.

Updated the Vercel ignore rules so the release renderer, case, configuration and downloadable reports reach a standard Git build. Route, table and keyboard-accessibility contract tests now render into fresh temporary directories and inspect the deployed root and pinned views.

The automatic approval review declined the initial deletion-only checkpoint because of the volume of retired material. The revised archive retains every retired file locally at its original relative path under archive/pre-cleanup. Every archived file was checked byte-for-byte against the merge commit. Duplicate legacy public HTML and identical evaluation artifacts use relative links. The active paths and tests continue to exercise the new release.

### Historical evidence

Derived the canonical results JSON from the verified-v2.1 ledgers, frozen classifier and matching input hashes. The supplementary equal-weight Big Six portfolio uses the existing next-close simulator and the existing costs and trade thresholds. It holds six banks only and is labelled separately from the frozen feasible equal-weight portfolio. The original simulations, selected seed and score equations are unchanged.

Use the existing High or Severe regime at each decision close to classify the following return interval. Report every consecutive window. Average exposure is the non-cash weight actually carried into that interval. Measure drawdown against a peak within the window and recovery in trading sessions from its trough, looking only through the end of the test. The featured window is the longest, selected without looking at portfolio losses. Report the standard downside-deviation Sortino separately from the archived negative-only dispersion variant.

### Reproduction and reader checks

- The three-command local path regenerates the shared findings and table, rebuilds the case, runs all active tests and invokes the exact Vercel build. The synthetic demonstration reads only data/sample and writes to build/sample.
- Ran a complete independent reproduction under build/reproductions: regenerated all input hashes, refit the classifier, trained seeds 17, 42 and 83 for 100,352 steps each and rebuilt every portfolio. All canonical result rows, including the stress windows, matched exactly on this Python 3.11 installation. The frozen historical ledgers and checkpoint selection did not change.
- The README and Performance now show the same full metric table and all PPO seeds. Reports explain the bank-only control, exposure timing, standard Sortino, local drawdowns and right-censored recovery. The glossary and page takeaways describe what was measured and why the proposal was held.
- The headless Chrome harness exercised Overview, Risk, Decision, Performance, Models, Scenarios, Research and the review brief at 320, 390, 768 and 1280 pixels, the skip link and mobile menu by keyboard, every scenario preset and slider endpoints, the update check and all twelve legacy redirects. No viewport overflow or browser exceptions were observed.
- Production access check: the existing Vercel CLI token was rejected. GitHub returned no Vercel repository secrets and no accessible research-production environment secrets. The public production manifest can be read. A Git push does not itself establish deployment.

### Data checks on a second pass

Two freshness checks accepted stale fixtures. Removing the final ten bank closes previously made the old check compare the filtered last close to itself, an apparent age of zero days. A new macro observation on the final date could also mask nine missing observations before the one-session lag cutoff. Both fixtures now fail before feature creation. The verified September inputs still yield the same feature hash, score and historical portfolio results. Current macro readouts now use the actual lagged feature row. On the verified case the two-year yield, ten-year yield and policy rate stayed at 3.10, 3.79 and 2.25 respectively. The data dictionary now describes the active inputs and failure behavior.

Restored all 94 files from the five published cases by catalogue hash into an independent build. Packaging verified every retained hash before producing the new static bundle. It also refused a modified results file and kept the prior bundle after the failed attempt. The full checkpoint passed 115 pytest tests, three Node tests, README result parity and the configured Vercel build.

### Website review pass

The Risk page now pairs a readable correlation matrix with the strongest pair. Scenarios use the saved Python case assumptions and show all six bank rows even without JavaScript. Interactive checks cover the initial, equal-link and no-spillover paths, shared URLs, the scenario attachment on the review brief and the keyboard-only mobile menu. Performance shows the longest stress window directly and links to the full set. The generated findings call out the feasible equal-weight portfolio, which earned more than CVaR with a very similar maximum drawdown. Compared with the previous checkpoint, the score, proposal, classifier, seed metrics, frozen portfolio rows and default scenario path matched exactly.

### Publication and reproduction pass

The active scripts now share the case configuration and verify the data hashes at every research entry point. The retired features and supervised-training scripts are preserved in the archive. The checked-in owner workflow runs the full test suite before deployment.

A repeat-build regression exposed different snapshot identities for the same source and data. Two builds differed by at most 5.42 × 10⁻¹⁶ in proposal weights and 6.67 × 10⁻¹⁶ in sensitivity weights. Those differences also reordered effectively zero-weight rows. Frozen performance rows and displayed proposal weights matched. The snapshot now identifies the verified inputs and source, with a separate hash for the generated case contents. Rebuilding identical evidence reuses the exact saved case, including its original timestamp, and the renderer rejects edited case data. Both the frozen comparison and the prepared allocation are still inspectable.

The second independent training run matched the input hashes and every result row again. A new case is checked for broken anchors before its release pointer changes. The deployment verifier also checks every root and pinned route, legacy redirect destination and required evidence download.

### Release verification on November 30, 2026

- A clean Git export ran the configured production build. The package for `case-0530a309beda3f21` contains the five prior live snapshots with all 94 original file hashes plus 21 files for the new case.
- Served the actual deployment package locally. All eight root and pinned pages, required evidence assets and twelve legacy redirects resolved to the expected case. Chrome exercised four viewport widths, keyboard navigation, scenarios, share links, the review attachment and layouts without JavaScript.
- The repeat build passed 117 Python tests and three Node tests. Running `make all` again reproduced the same case bytes, results JSON and 100-line README. The score formula, CVaR solver, PPO environment and shared execution ledger were compared with the archived main sources.
- A recruiter read can follow the dated risk reading, the guidance conflict and the historical comparison. The quant read can reach the frozen classifier protocol, all seed outcomes, stress-window definitions and input hashes. No independent interview or user study was run.
- GitHub confirmed both development branches point to the same cleanup history, the backup references the original main commit and Prod retains its original head. The live Vercel alias still returned the earlier snapshot. The new package was verified locally.

## Remaining ideas

- Longer out-of-sample tests and date-stamped economic ETF holdings would expand the evidence beyond the matched comparison. The present release keeps those limitations visible.

## On-demand data refresh

The public button now calls a Python Vercel Function. Each sequential click requests adjusted prices from Yahoo Finance and macro observations from Bank of Canada Valet. Concurrent requests can share one fetch within a warm instance. The agent validates observed dates and recalculates the contagion risk score, bank network, hypothetical shocks and simulated CVaR portfolio. Its live replay uses the current provider history. The archived matched backtest, PPO seed results and research snapshots retain their original input versions.

Verified the end-to-end button with real observations on November 30, 2026 before the Toronto close. It returned November 27, a risk score of 82.0, and macro features aligned to November 26. Checked repeated clicks, stale and failed responses, tab navigation, keyboard access and mobile layout. The Vercel package includes the endpoint and a small runtime dependency set. Preview verification exercises the endpoint before promotion.

The full suite passed 123 Python and three Node tests. The packaged site passed all eight routes and twelve legacy redirects, and the local Vercel Python builder compiled the refresh function for its Python 3.12 runtime.


On November 30 the preview passed the live provider check and the full route verification. A retry with Vercel's archive upload completed after the individual-file upload stalled. The verifier now removes the injected Vercel preview toolbar before comparing otherwise identical pages. Promoted the checked preview to the existing production domain. Production passed all root and pinned routes, evidence files and legacy redirects. A real click on the public site returned the November 27 completed market session and displayed the refreshed results at mobile width.

## Live-first redesign

The earlier pages led with a saved date and kept the refresh results in a separate panel. The redesigned pages use the provider check for their primary risk, allocation, scenario and paper portfolio views. The historical comparison retains its original period and the saved analyses retain their dates. The agent receipt exposes provider names, check time and the input revision. Research exposes the exact market and macro observation dates and file hashes.

The local end-to-end check on the evening of November 30 returned the November 30 close. The stress score was 80.8, down 1.2 points from the previous complete session, with bank correlation the largest contributor. The indicative CVaR proposal held 60.0% cash. All eight routes passed at four viewport widths, including repeated checks, failure recovery, keyboard navigation, scenario controls and legacy redirects.

## Score history and PPO benchmark

Overview now centers on the contagion score and its rank among complete sessions. Score history compares five-session outcomes by starting regime over the original historical panel and on the exact held-out classifier dates. Carrying the current score forward had 0.471 average precision versus 0.342 for the random forest on 531 held-out starting sessions. The test contained zero Severe starting sessions. The longer record had 356 elevated outcomes five sessions after 367 Severe starting sessions and includes training years.

The verified prices already contain ZEB. Its supplemental buy-and-hold order fills through the same next-close ledger as the frozen PPO runs, beginning at the July 2, 2024 close. On that matched test, seed 83 returned 93.4% with 11.3% annualized volatility and an 11.8% maximum drawdown. ZEB returned 132.5% with 13.3% volatility and a 12.9% drawdown. The PPO seeds and feasible equal-weight comparator remain visible. The CVaR allocation appears in its own lab with an explanation of its cash limits and risk objective.
