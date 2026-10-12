"""Скрипты слияния и обновления.

    python -m src.pipeline build    # полная сборка хранилища из всех источников
    python -m src.pipeline update   # инкрементальное обновление по изменениям TVMaze за неделю
"""
import sys
import time

import pandas as pd

from . import extract, transform, storage, http
from .events import events_df
from .logs import log, timer, TIMINGS
from .ml import sentiment


def build() -> dict:
    stats = {}
    with timer('Загрузка IMDb', 'polars', reraise=True):
        extract.download_imdb()
        imdb = transform.clean_imdb(extract.read_imdb_polars())
    with timer('Загрузка TVMaze', 'REST API, JSON'):
        tvm = transform.clean_tvmaze(extract.flatten_tvmaze(extract.fetch_tvmaze()))
    with timer('Загрузка Wikidata', 'SPARQL, XML'):
        wd = transform.clean_wikidata(extract.fetch_wikidata())
    with timer('Слияние по tconst', 'pandas', reraise=True):
        merged = transform.merge_sources(imdb, tvm, wd)
        long = transform.explode_genres(imdb)
        shares = transform.genre_year_shares(long)
    with timer('Тональность описаний', 'VADER'):
        texts = merged.loc[merged['summary'].notna(), ['tconst', 'startYear', 'summary', 'summary_words']].copy()
        texts['sentiment'] = sentiment(texts['summary'])
    with timer('Запись в DuckDB', 'upsert', reraise=True):
        con = storage.connect()
        try:
            stats.update(storage.upsert_series(con, merged, source='build'))
            storage.upsert_series_genre(con, long)
            storage.replace_table(con, 'genre_year', shares)
            storage.replace_table(con, 'texts', texts)
            storage.replace_table(con, 'events', events_df())
            storage.export_parquet(con)
        finally:
            con.close()
    return stats


def update(days: str = 'week') -> dict:
    """TVMaze отдаёт список сериалов, изменённых за день/неделю/месяц. Обновляем только их."""
    con = storage.connect()
    try:
        with timer('Обновление: список изменений TVMaze', days):
            changed = http.get('https://api.tvmaze.com/updates/shows', params={'since': days}).json()
            known = set(con.execute("SELECT tvmaze_id FROM series WHERE tvmaze_id IS NOT NULL").df()['tvmaze_id'])
            ids = [int(i) for i in changed if int(i) in known]
            log.info('Изменено в TVMaze: %s, из них в хранилище: %s', len(changed), len(ids))
        shows = []
        with timer('Обновление: загрузка карточек', f'{len(ids)} шт.'):
            for i in ids:
                try:
                    shows.append(http.get(f'https://api.tvmaze.com/shows/{i}').json())
                except Exception as e:
                    log.warning('TVMaze %s не обновлён: %s', i, e)
                time.sleep(0.55)
        if not shows:
            return {'inserted': 0, 'updated': 0}
        fresh = transform.clean_tvmaze(extract.flatten_tvmaze(shows)).dropna(subset=['tconst'])
        base = con.execute("SELECT * FROM series WHERE tconst IN (SELECT unnest(?))", [fresh['tconst'].tolist()]).df()
        cols = [c for c in fresh.columns if c in base.columns and c != 'tconst']
        upd = base.drop(columns=cols).merge(fresh[['tconst'] + cols], on='tconst', how='inner')
        upd['region'] = upd['country'].map(transform.region_of)
        with timer('Обновление: upsert', 'DuckDB'):
            stats = storage.upsert_series(con, upd, source=f'tvmaze_update_{days}')
        return stats
    finally:
        con.close()


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'build'
    result = build() if cmd == 'build' else update(sys.argv[2] if len(sys.argv) > 2 else 'week')
    print(result)
    print(pd.DataFrame(TIMINGS).to_string(index=False))
