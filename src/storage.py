"""Хранилище: DuckDB (аналитическая колоночная СУБД) + Parquet-копии таблиц.

Схема «звезда»:
  series        — измерение, одна строка на сериал (ключ tconst), атрибуты всех источников
  series_genre  — связь сериал—жанр с весом нормировки
  texts         — описания сериалов, их тональность и тема
  events        — хронология отраслевых событий
  genre_year    — витрина: доля и метрики жанра по годам
  load_log      — журнал загрузок для инкрементального обновления
"""
import duckdb
import pandas as pd

from .config import WAREHOUSE, PROCESSED
from .logs import log

DDL = """
CREATE TABLE IF NOT EXISTS series (
    tconst VARCHAR PRIMARY KEY, titleType VARCHAR, primaryTitle VARCHAR, originalTitle VARCHAR,
    startYear INTEGER, endYear INTEGER, runtimeMinutes INTEGER, genres VARCHAR,
    averageRating DOUBLE, numVotes BIGINT, episodes BIGINT, seasons INTEGER,
    notable BOOLEAN, n_genres INTEGER, lifespan_years INTEGER,
    tvmaze_id BIGINT, type VARCHAR, language VARCHAR, genres_tvm VARCHAR, status VARCHAR,
    premiered DATE, ended DATE, rating_tvm DOUBLE, weight DOUBLE, network VARCHAR, web_channel VARCHAR,
    is_streaming BOOLEAN, country VARCHAR, region VARCHAR, region_source VARCHAR, in_tvmaze BOOLEAN,
    wd_item VARCHAR, wd_start DATE, wd_genres VARCHAR, wd_countries VARCHAR, wd_networks VARCHAR,
    wd_seasons DOUBLE, wd_episodes DOUBLE, in_wikidata BOOLEAN,
    loaded_at TIMESTAMP DEFAULT current_timestamp
);
CREATE TABLE IF NOT EXISTS series_genre (
    tconst VARCHAR, genre VARCHAR, weight DOUBLE, PRIMARY KEY (tconst, genre)
);
CREATE TABLE IF NOT EXISTS load_log (
    loaded_at TIMESTAMP DEFAULT current_timestamp, source VARCHAR, inserted BIGINT, updated BIGINT
);
"""

SERIES_COLS = None  # заполняется из DDL при первом подключении


def connect(path=WAREHOUSE) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(path))
    con.execute(DDL)
    return con


def upsert_series(con, df: pd.DataFrame, source: str = 'merge') -> dict:
    """Инкрементальное обновление: новые tconst вставляются, существующие перезаписываются."""
    cols = [r[0] for r in con.execute("DESCRIBE series").fetchall() if r[0] != 'loaded_at']
    df = df[[c for c in cols if c in df.columns]].copy()
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]
    con.register('incoming', df)
    existing = con.execute("SELECT count(*) FROM incoming i JOIN series s USING (tconst)").fetchone()[0]
    con.execute(f"""
        INSERT INTO series ({', '.join(cols)})
        SELECT {', '.join(cols)} FROM incoming
        ON CONFLICT (tconst) DO UPDATE SET
        {', '.join(f'{c} = excluded.{c}' for c in cols if c != 'tconst')},
        loaded_at = now()
    """)
    inserted = len(df) - existing
    con.execute("INSERT INTO load_log (source, inserted, updated) VALUES (?, ?, ?)", [source, inserted, existing])
    con.unregister('incoming')
    log.info('series: вставлено %s, обновлено %s', inserted, existing)
    return {'inserted': inserted, 'updated': existing}


def replace_table(con, name: str, df: pd.DataFrame):
    con.register('tmp_df', df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
    con.unregister('tmp_df')
    log.info('Таблица %s: %s строк', name, len(df))


def upsert_series_genre(con, long: pd.DataFrame):
    con.register('g', long[['tconst', 'genre', 'weight']].drop_duplicates(['tconst', 'genre']))
    con.execute("""INSERT INTO series_genre SELECT tconst, genre, weight FROM g
                   ON CONFLICT (tconst, genre) DO UPDATE SET weight = excluded.weight""")
    con.unregister('g')


def export_parquet(con, tables=('series', 'series_genre', 'texts', 'events', 'genre_year')):
    for t in tables:
        if con.execute(f"SELECT count(*) FROM information_schema.tables WHERE table_name = '{t}'").fetchone()[0]:
            con.execute(f"COPY {t} TO '{PROCESSED / (t + '.parquet')}' (FORMAT PARQUET)")
