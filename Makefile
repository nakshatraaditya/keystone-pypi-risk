PY ?= python
export PYTHONPATH := src

.PHONY: install all ingest data model analysis outputs test lint clean

install:            ## install the package and dev tools
	$(PY) -m pip install -e ".[dev]"

all:                ## full pipeline: crawl -> warehouse -> model -> outputs (~6 min, crawl cached)
	$(PY) -m keystone.cli all

ingest:             ## crawl PyPI (resumable, cached in data/raw)
	$(PY) -m keystone.cli ingest

data: ingest        ## parse + build the DuckDB warehouse
	$(PY) -m keystone.cli parse
	$(PY) -m keystone.cli warehouse

model:              ## point-in-time features, tuning, out-of-time backtest
	$(PY) -m keystone.cli features
	$(PY) -m keystone.cli tuning
	$(PY) -m keystone.cli model

analysis:           ## dependency graph, survival analysis, live scoring
	$(PY) -m keystone.cli graph
	$(PY) -m keystone.cli survival
	$(PY) -m keystone.cli score

outputs:            ## figures, Power BI star schema, HTML dashboard
	$(PY) -m keystone.cli figures
	$(PY) -m keystone.cli powerbi
	$(PY) -m keystone.cli dashboard

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests

# The parsed tables are kept: without data/raw they can only be rebuilt by a new crawl,
# which would change the numbers.
PARSED := packages releases dependencies owners vulnerabilities

clean:              ## remove derived data (keeps the raw crawl cache and the parsed tables)
	find data/processed -type f $(foreach t,$(PARSED),! -name $(t).parquet) -delete
	rm -rf data/keystone.duckdb reports/figures dashboard/index.html powerbi/data
