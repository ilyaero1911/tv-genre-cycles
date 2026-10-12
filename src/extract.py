"""Извлечение данных из четырёх источников."""
import json
import time
import xml.etree.ElementTree as ET

import pandas as pd
import polars as pl

from . import http
from .config import RAW, YEAR_FROM, YEAR_TO
from .logs import log

IMDB_URL = 'https://datasets.imdbws.com/'
IMDB_FILES = ['title.basics.tsv.gz', 'title.ratings.tsv.gz', 'title.episode.tsv.gz']
SERIES_TYPES = ['tvSeries', 'tvMiniSeries']


# ---------- 1. IMDb: реляционный источник ----------

def download_imdb(force: bool = False) -> list:
    paths = []
    for name in IMDB_FILES:
        path = RAW / name
        if force or not path.exists() or path.stat().st_size == 0:
            tmp = path.with_suffix('.part')
            with http.get(IMDB_URL + name, stream=True, timeout=600) as r:
                with open(tmp, 'wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(path)
            log.info('IMDb: скачан %s, %.1f МБ', name, path.stat().st_size / 1e6)
        paths.append(path)
    return paths


def read_imdb_polars() -> pl.DataFrame:
    """Ленивое чтение: фильтр по типу выполняется до загрузки 11 млн строк в память."""
    basics = (pl.scan_csv(RAW / 'title.basics.tsv.gz', separator='\t', null_values='\\N',
                          quote_char=None, infer_schema=False)
              .filter(pl.col('titleType').is_in(SERIES_TYPES))
              .select(['tconst', 'titleType', 'primaryTitle', 'originalTitle', 'isAdult',
                       'startYear', 'endYear', 'runtimeMinutes', 'genres'])
              .with_columns([pl.col(c).cast(pl.Int32, strict=False)
                             for c in ('startYear', 'endYear', 'runtimeMinutes', 'isAdult')]))
    ratings = pl.scan_csv(RAW / 'title.ratings.tsv.gz', separator='\t', null_values='\\N')
    episodes = (pl.scan_csv(RAW / 'title.episode.tsv.gz', separator='\t', null_values='\\N',
                            quote_char=None, infer_schema=False)
                .with_columns(pl.col('seasonNumber').cast(pl.Int32, strict=False))
                .group_by('parentTconst')
                .agg(pl.len().alias('episodes'), pl.col('seasonNumber').max().alias('seasons'))
                .rename({'parentTconst': 'tconst'}))
    return (basics.join(ratings, on='tconst', how='left')
                  .join(episodes, on='tconst', how='left')
                  .collect())


def read_imdb_pandas() -> pd.DataFrame:
    """Тот же результат средствами pandas — для сравнения скорости."""
    basics = pd.read_csv(RAW / 'title.basics.tsv.gz', sep='\t', na_values='\\N', quoting=3,
                         usecols=['tconst', 'titleType', 'primaryTitle', 'originalTitle', 'isAdult',
                                  'startYear', 'endYear', 'runtimeMinutes', 'genres'],
                         dtype=str, chunksize=1_000_000)
    basics = pd.concat(ch[ch['titleType'].isin(SERIES_TYPES)] for ch in basics)
    for c in ('startYear', 'endYear', 'runtimeMinutes', 'isAdult'):
        basics[c] = pd.to_numeric(basics[c], errors='coerce').astype('Int32')
    ratings = pd.read_csv(RAW / 'title.ratings.tsv.gz', sep='\t', na_values='\\N')
    episodes = pd.read_csv(RAW / 'title.episode.tsv.gz', sep='\t', na_values='\\N', quoting=3, dtype=str)
    episodes['seasonNumber'] = pd.to_numeric(episodes['seasonNumber'], errors='coerce')
    episodes = (episodes.groupby('parentTconst')
                .agg(episodes=('tconst', 'size'), seasons=('seasonNumber', 'max'))
                .reset_index().rename(columns={'parentTconst': 'tconst'}))
    return basics.merge(ratings, on='tconst', how='left').merge(episodes, on='tconst', how='left')


# ---------- 2. Wikidata: иерархический источник (XML) ----------

WDQS = 'https://query.wikidata.org/sparql'
SPARQL = """
SELECT ?item ?imdb ?start ?genreLabel ?countryLabel ?networkLabel ?seasons ?episodes WHERE {
  ?item wdt:P31/wdt:P279* wd:Q5398426 ;
        wdt:P345 ?imdb ;
        wdt:P580 ?start .
  FILTER(YEAR(?start) = %d)
  OPTIONAL { ?item wdt:P136  ?genre . }
  OPTIONAL { ?item wdt:P495  ?country . }
  OPTIONAL { ?item wdt:P449  ?network . }
  OPTIONAL { ?item wdt:P2437 ?seasons . }
  OPTIONAL { ?item wdt:P1113 ?episodes . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""
NS = {'s': 'http://www.w3.org/2005/sparql-results#'}


def parse_sparql_xml(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    rows = []
    for res in root.iterfind('.//s:result', NS):
        row = {}
        for b in res.iterfind('s:binding', NS):
            node = b.find('s:literal', NS)
            if node is None:
                node = b.find('s:uri', NS)
            row[b.get('name')] = node.text if node is not None else None
        rows.append(row)
    return rows


def fetch_wikidata(years=range(YEAR_FROM, YEAR_TO + 1), cache: bool = True) -> pd.DataFrame:
    frames = []
    for y in years:
        path = RAW / 'wikidata' / f'{y}.xml'
        path.parent.mkdir(exist_ok=True)
        if not (cache and path.exists()):
            try:
                r = http.get(WDQS, params={'query': SPARQL % y},
                             headers={'Accept': 'application/sparql-results+xml'}, timeout=120)
                path.write_text(r.text, encoding='utf-8')
                time.sleep(1)
            except Exception as e:
                log.warning('Wikidata: год %s не выгружен: %s: %s', y, type(e).__name__, e)
                continue
        rows = parse_sparql_xml(path.read_text(encoding='utf-8'))
        df = pd.DataFrame(rows)
        df['query_year'] = y
        frames.append(df)
        log.info('Wikidata %s: %s строк', y, len(df))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------- 3. TVMaze: API с выдачей JSON ----------

TVMAZE = 'https://api.tvmaze.com/shows'


def fetch_tvmaze(max_pages: int = 1000, cache: bool = True) -> list[dict]:
    """Каталог TVMaze постранично, 250 сериалов на страницу. Лимит API — 20 запросов за 10 с."""
    out_dir = RAW / 'tvmaze'
    out_dir.mkdir(exist_ok=True)
    shows = []
    for page in range(max_pages):
        path = out_dir / f'page_{page:04d}.json'
        if cache and path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
        else:
            r = http.get(TVMAZE, params={'page': page}, timeout=60, allow=(404,))
            if r.status_code == 404:
                break
            data = r.json()
            path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            time.sleep(0.55)
        if not data:
            break
        shows.extend(data)
    log.info('TVMaze: %s сериалов', len(shows))
    return shows


def flatten_tvmaze(shows: list[dict]) -> pd.DataFrame:
    rows = []
    for s in shows:
        net, web = s.get('network') or {}, s.get('webChannel') or {}
        country = (net.get('country') or {}).get('code') or (web.get('country') or {}).get('code')
        rows.append({
            'tvmaze_id': s['id'], 'tconst': (s.get('externals') or {}).get('imdb'),
            'name': s.get('name'), 'type': s.get('type'), 'language': s.get('language'),
            'genres_tvm': '|'.join(s.get('genres') or []) or None, 'status': s.get('status'),
            'premiered': s.get('premiered'), 'ended': s.get('ended'),
            'runtime': s.get('averageRuntime') or s.get('runtime'),
            'rating_tvm': (s.get('rating') or {}).get('average'), 'weight': s.get('weight'),
            'network': net.get('name'), 'web_channel': web.get('name'),
            'is_streaming': bool(web) and not net, 'country': country,
            'summary_html': s.get('summary'),
        })
    return pd.DataFrame(rows)


# ---------- 4. Неструктурированные тексты ----------

def fetch_reddit(query: str = 'tv genre', limit: int = 100) -> pd.DataFrame:
    """Обсуждения r/television. С серверов Reddit часто отвечает 403 — это пишется в журнал."""
    r = http.get('https://www.reddit.com/r/television/search.json', retries=1,
                 params={'q': query, 'restrict_sr': 1, 'sort': 'top', 't': 'all', 'limit': limit})
    posts = r.json()['data']['children']
    return pd.DataFrame([{'title': p['data']['title'], 'text': p['data'].get('selftext', ''),
                          'created': pd.to_datetime(p['data']['created_utc'], unit='s'),
                          'score': p['data']['score']} for p in posts])
