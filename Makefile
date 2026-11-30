PYTHON ?= .venv/bin/python

.PHONY: all results test render serve sample reproduce

all: results
	$(PYTHON) scripts/rebuild_research.py
	$(MAKE) test
	$(MAKE) render

results:
	$(PYTHON) scripts/summarize_results.py
	$(PYTHON) scripts/update_readme.py

test:
	$(PYTHON) -m pytest -q
	node --test tests/web.test.mjs
	$(PYTHON) scripts/update_readme.py --check

render:
	python3 scripts/render_release.py

serve:
	$(PYTHON) scripts/serve_site.py --port 8000

sample:
	$(PYTHON) scripts/sample_research.py

reproduce:
	$(PYTHON) scripts/reproduce.py
