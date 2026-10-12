"""Пути и общие настройки проекта."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
WAREHOUSE = ROOT / 'warehouse' / 'tv.duckdb'
LOGS = ROOT / 'logs'
REPORTS = ROOT / 'reports'
FIGURES = REPORTS / 'figures'

YEAR_FROM, YEAR_TO = 1990, 2025
# Сериал считается заметным, если у него не меньше этого числа голосов на IMDb.
MIN_VOTES = 100
USER_AGENT = 'tv-genre-cycles/1.0 (student coursework; contact: ierofeev2006@gmail.com)'

for p in (RAW, PROCESSED, WAREHOUSE.parent, LOGS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
