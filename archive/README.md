# Historical material

The complete Streamlit application, old HTML export and first corrected training attempt are available in the [pre-cleanup snapshot](https://github.com/davidgold00/canadian-bank-contagion-rl/tree/backup/main-pre-cleanup). The verified-v2.1 directory retains all three checkpoints, date boundaries, source files and test ledgers. The earlier verified-v2 attempt reproduced the validation rewards and ending values but lacked the pre-training source capture.

The historical September comparison is preserved in `artifacts/legacy`. Its longer evaluation period and same-close timing give different results from the current study. The reporting helpers here let the legacy reconciliation tests run without rebuilding its superseded interface.

The `pre-cleanup/` tree also preserves every retired file in this checkout, including the original HTML, Streamlit pages, original contract tests, exporter and earlier corrected training attempt. Paths beneath it mirror their original paths. Identical public HTML and evaluation artifacts point to their matching copies. To run the old application with its original dependencies and path layout, check out the pre-cleanup snapshot in a separate worktree.

The pre-cleanup scripts also preserve the old feature export and standalone supervised training. The active commands are described in the repository README and use verified provenance and chronological evaluation.
