"""Сравнение pandas, polars и DuckDB на одних и тех же операциях."""
import time

import duckdb
import pandas as pd
import polars as pl

from .config import RAW
from . import extract


def _t(fn, repeat=1):
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best, res


def bench_read():
    rows = []
    dt, df = _t(extract.read_imdb_pandas)
    rows.append({'операция': 'Чтение IMDb и фильтр сериалов', 'инструмент': 'pandas (чанки)', 'секунд': dt, 'строк': len(df)})
    dt, df = _t(extract.read_imdb_polars)
    rows.append({'операция': 'Чтение IMDb и фильтр сериалов', 'инструмент': 'polars (lazy)', 'секунд': dt, 'строк': df.height})
    q = f"""
      SELECT b.*, r.averageRating, r.numVotes
      FROM read_csv('{RAW / 'title.basics.tsv.gz'}', delim='\t', nullstr='\\N', quote='', header=true, all_varchar=true) b
      LEFT JOIN read_csv('{RAW / 'title.ratings.tsv.gz'}', delim='\t', nullstr='\\N', header=true) r USING (tconst)
      WHERE b.titleType IN ('tvSeries', 'tvMiniSeries')
    """
    dt, n = _t(lambda: duckdb.sql(q).df().shape[0])
    rows.append({'операция': 'Чтение IMDb и фильтр сериалов', 'инструмент': 'DuckDB (SQL по файлу)', 'секунд': dt, 'строк': n})
    return rows


def bench_aggregate(long_pd: pd.DataFrame, repeat=3):
    rows = []
    def pd_agg():
        d = long_pd[long_pd['notable']]
        a = d.groupby(['startYear', 'genre'])['weight'].sum().reset_index()
        a['share'] = a['weight'] / a.groupby('startYear')['weight'].transform('sum')
        return a
    lpl = pl.from_pandas(long_pd)
    def pl_agg():
        return (lpl.filter(pl.col('notable')).group_by(['startYear', 'genre'])
                .agg(pl.col('weight').sum())
                .with_columns((pl.col('weight') / pl.col('weight').sum().over('startYear')).alias('share')))
    con = duckdb.connect()
    con.register('lg', long_pd)
    def dd_agg():
        return con.sql("""SELECT startYear, genre, sum(weight) w,
                          sum(weight) / sum(sum(weight)) OVER (PARTITION BY startYear) AS genre_share
                          FROM lg WHERE notable GROUP BY 1, 2""").df()
    for name, fn in [('pandas', pd_agg), ('polars', pl_agg), ('DuckDB', dd_agg)]:
        dt, res = _t(fn, repeat)
        rows.append({'операция': 'Агрегация «жанр — год»', 'инструмент': name, 'секунд': dt, 'строк': len(res)})
    return rows


def bench_merge(imdb: pd.DataFrame, tvm: pd.DataFrame, wd: pd.DataFrame, repeat=3):
    rows = []
    dt, res = _t(lambda: imdb.merge(tvm, on='tconst', how='left').merge(wd, on='tconst', how='left'), repeat)
    rows.append({'операция': 'Слияние трёх источников', 'инструмент': 'pandas', 'секунд': dt, 'строк': len(res)})
    a, b, c = pl.from_pandas(imdb), pl.from_pandas(tvm), pl.from_pandas(wd)
    dt, res = _t(lambda: a.join(b, on='tconst', how='left').join(c, on='tconst', how='left'), repeat)
    rows.append({'операция': 'Слияние трёх источников', 'инструмент': 'polars', 'секунд': dt, 'строк': res.height})
    con = duckdb.connect()
    con.register('i', imdb); con.register('t', tvm); con.register('w', wd)
    dt, res = _t(lambda: con.sql("SELECT * FROM i LEFT JOIN t USING (tconst) LEFT JOIN w USING (tconst)").df(), repeat)
    rows.append({'операция': 'Слияние трёх источников', 'инструмент': 'DuckDB', 'секунд': dt, 'строк': len(res)})
    return rows
