"""Очистка, нормализация и слияние источников."""
import html
import re

import numpy as np
import pandas as pd
import polars as pl

from .config import YEAR_FROM, YEAR_TO, MIN_VOTES
from .logs import log

# Неигровые форматы вне границ исследования.
NON_SCRIPTED = {'Reality-TV', 'Talk-Show', 'News', 'Game-Show', 'Documentary', 'Sport', 'Adult'}


def clean_imdb(df: pl.DataFrame) -> pd.DataFrame:
    """Сериалы 1990–2025, только игровые, с флагом заметности."""
    before = df.height
    out = (df.filter(pl.col('startYear').is_between(YEAR_FROM, YEAR_TO))
             .filter(pl.col('isAdult').fill_null(0) == 0)
             .filter(pl.col('genres').is_not_null())
             .with_columns(pl.col('genres').str.split(',').alias('genre_list')))
    out = out.filter(~pl.col('genre_list').list.eval(pl.element().is_in(list(NON_SCRIPTED))).list.any())
    out = out.with_columns(
        (pl.col('numVotes').fill_null(0) >= MIN_VOTES).alias('notable'),
        pl.col('genre_list').list.len().alias('n_genres'),
        # сериал ещё идёт или год окончания неизвестен
        pl.when(pl.col('endYear').is_not_null())
          .then(pl.col('endYear') - pl.col('startYear') + 1).otherwise(None).alias('lifespan_years'),
    )
    log.info('IMDb: %s -> %s строк после фильтров (годы, неигровые, без жанра, 18+)', before, out.height)
    return out.drop('genre_list').to_pandas()


def explode_genres(series: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на пару «сериал — жанр» с весом 1/число жанров."""
    g = series[['tconst', 'startYear', 'genres', 'averageRating', 'numVotes', 'notable']].copy()
    g['genre'] = g['genres'].str.split(',')
    g = g.explode('genre').reset_index(drop=True)
    g['weight'] = 1 / g.groupby('tconst')['genre'].transform('size')
    return g.drop(columns='genres')


def genre_year_shares(long: pd.DataFrame, notable_only: bool = True, weighted: bool = True) -> pd.DataFrame:
    """Доля жанра среди премьер года. weighted=False — каждая метка считается целиком."""
    d = long[long['notable']] if notable_only else long
    w = 'weight' if weighted else None
    agg = (d.assign(w=d[w] if w else 1.0)
             .groupby(['startYear', 'genre'])
             .agg(w=('w', 'sum'), titles=('tconst', 'nunique'),
                  rating=('averageRating', 'mean'), votes=('numVotes', 'median'))
             .reset_index())
    total = agg.groupby('startYear')['w'].transform('sum')
    agg['share'] = agg['w'] / total
    return agg.rename(columns={'startYear': 'year'})


def strip_html(text):
    if not isinstance(text, str):
        return None
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r'\s+', ' ', html.unescape(text)).strip() or None


def clean_tvmaze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['premiered'] = pd.to_datetime(df['premiered'], errors='coerce')
    df['ended'] = pd.to_datetime(df['ended'], errors='coerce')
    df['summary'] = df['summary_html'].map(strip_html)
    df['summary_words'] = df['summary'].fillna('').str.split().str.len()
    df['tconst'] = df['tconst'].where(df['tconst'].str.match(r'^tt\d+$', na=False))
    dup = df['tconst'].notna() & df.duplicated('tconst', keep='first')
    if dup.any():
        log.warning('TVMaze: %s дублей по tconst, оставлен первый', int(dup.sum()))
    return df[~dup].drop(columns='summary_html')


def clean_wikidata(df: pd.DataFrame) -> pd.DataFrame:
    """Длинная таблица SPARQL -> одна строка на сериал с перечнями значений."""
    if df.empty:
        return df
    df = df.copy()
    df = df[df['imdb'].str.match(r'^tt\d+$', na=False)]
    df['start'] = pd.to_datetime(df['start'].str[:10], errors='coerce')
    for c in ('seasons', 'episodes'):
        df[c] = pd.to_numeric(df.get(c), errors='coerce')
    # метки без русского/английского названия приходят как Q-идентификаторы — отбрасываем
    for c in ('genreLabel', 'countryLabel', 'networkLabel'):
        df.loc[df[c].str.match(r'^Q\d+$', na=False), c] = None
    agg = (df.groupby('imdb')
             .agg(wd_item=('item', 'first'), wd_start=('start', 'min'),
                  wd_genres=('genreLabel', lambda s: '|'.join(sorted(set(s.dropna())))),
                  wd_countries=('countryLabel', lambda s: '|'.join(sorted(set(s.dropna())))),
                  wd_networks=('networkLabel', lambda s: '|'.join(sorted(set(s.dropna())))),
                  wd_seasons=('seasons', 'max'), wd_episodes=('episodes', 'max'))
             .reset_index().rename(columns={'imdb': 'tconst'}))
    for c in ('wd_genres', 'wd_countries', 'wd_networks'):
        agg[c] = agg[c].replace('', None)
    return agg


REGION = {'US': 'США', 'GB': 'Великобритания', 'RU': 'Россия',
          'CA': 'Европа и Канада'}
EUROPE = {'DE', 'FR', 'IT', 'ES', 'NL', 'SE', 'NO', 'DK', 'FI', 'PL', 'BE', 'AT', 'CH', 'IE', 'PT',
          'CZ', 'GR', 'HU', 'RO', 'IS', 'SK', 'SI', 'HR', 'RS', 'BG', 'UA', 'BY', 'LT', 'LV', 'EE'}
ASIA = {'JP', 'KR', 'CN', 'TW', 'IN', 'TH', 'PH', 'HK', 'ID', 'MY', 'SG', 'VN', 'TR'}


def region_of(code):
    if not isinstance(code, str):
        return None
    if code in ('US',):
        return 'США'
    if code == 'GB':
        return 'Великобритания'
    if code == 'RU':
        return 'Россия'
    if code in EUROPE:
        return 'Европа'
    if code in ASIA:
        return 'Азия'
    return 'Другие'


# Страны Wikidata (английские метки) -> регион. Используется, когда TVMaze не знает страну.
WD_COUNTRY_REGION = {
    'United States': 'США', 'United Kingdom': 'Великобритания', 'Russia': 'Россия', 'Soviet Union': 'Россия',
    **{c: 'Европа' for c in ['Germany', 'France', 'Italy', 'Spain', 'Sweden', 'Norway', 'Denmark', 'Finland',
                             'Netherlands', 'Belgium', 'Poland', 'Austria', 'Switzerland', 'Ireland', 'Portugal',
                             'Czech Republic', 'Czechia', 'Greece', 'Hungary', 'Romania', 'Iceland', 'Slovakia',
                             'Croatia', 'Serbia', 'Bulgaria', 'Ukraine', 'Belarus', 'Lithuania', 'Latvia', 'Estonia',
                             'Slovenia', 'West Germany', 'East Germany', 'Yugoslavia', 'Czechoslovakia']},
    **{c: 'Азия' for c in ['Japan', 'South Korea', "People's Republic of China", 'China', 'Taiwan', 'India',
                           'Thailand', 'Philippines', 'Hong Kong', 'Indonesia', 'Malaysia', 'Singapore', 'Vietnam',
                           'Turkey', 'Pakistan', 'Bangladesh']},
}


def region_from_wikidata(countries):
    """Первый известный регион по списку стран Wikidata (через |). Неизвестные страны -> «Другие»."""
    if not isinstance(countries, str) or not countries:
        return None
    for c in countries.split('|'):
        if c in WD_COUNTRY_REGION:
            return WD_COUNTRY_REGION[c]
    return 'Другие'


# Соответствие меток жанров Wikidata жанрам IMDb — для перекрёстной проверки разметки.
WD_GENRE_KEYWORDS = [
    ('sitcom', 'Comedy'), ('comedy', 'Comedy'), ('drama', 'Drama'), ('telenovela', 'Drama'),
    ('soap opera', 'Drama'), ('science fiction', 'Sci-Fi'), ('sci-fi', 'Sci-Fi'), ('thriller', 'Thriller'),
    ('crime', 'Crime'), ('detective', 'Mystery'), ('mystery', 'Mystery'), ('romance', 'Romance'),
    ('romantic', 'Romance'), ('anime', 'Animation'), ('animated', 'Animation'), ('animation', 'Animation'),
    ('horror', 'Horror'), ('fantasy', 'Fantasy'), ('action', 'Action'), ('adventure', 'Adventure'),
    ("children's", 'Family'), ('family', 'Family'), ('historical', 'History'), ('history', 'History'),
    ('war', 'War'), ('western', 'Western'), ('musical', 'Musical'), ('music', 'Music'), ('sport', 'Sport'),
    ('biograph', 'Biography'),
]


def wd_genres_to_imdb(wd_genres):
    """Метки Wikidata -> множество жанров IMDb по ключевым словам."""
    if not isinstance(wd_genres, str) or not wd_genres:
        return set()
    out = set()
    for label in wd_genres.lower().split('|'):
        for kw, g in WD_GENRE_KEYWORDS:
            if kw in label:
                out.add(g)
    return out


def genre_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Для сериалов с жанрами в обоих источниках: совпадает ли хотя бы один жанр; точность по жанрам."""
    d = df.dropna(subset=['genres', 'wd_genres']).copy()
    d['imdb_set'] = d['genres'].str.split(',').map(set)
    d['wd_set'] = d['wd_genres'].map(wd_genres_to_imdb)
    d = d[d['wd_set'].map(len) > 0]
    d['any_match'] = [bool(a & b) for a, b in zip(d['imdb_set'], d['wd_set'])]
    rows = []
    for g in sorted({x for s in d['wd_set'] for x in s}):
        has_wd = d['wd_set'].map(lambda s: g in s)
        has_imdb = d['imdb_set'].map(lambda s: g in s)
        n = int(has_wd.sum())
        if n < 100:
            continue
        rows.append({'genre': g, 'n_wikidata': n,
                     'precision': float((has_wd & has_imdb).sum() / n),
                     'recall': float((has_wd & has_imdb).sum() / max(int(has_imdb.sum()), 1))})
    return d, pd.DataFrame(rows).sort_values('n_wikidata', ascending=False)


def merge_sources(imdb: pd.DataFrame, tvm: pd.DataFrame, wd: pd.DataFrame) -> pd.DataFrame:
    """Слияние по общему ключу tconst (IMDb ID есть и в TVMaze, и в Wikidata)."""
    m = imdb.merge(tvm, on='tconst', how='left', indicator='_tvm')
    m['in_tvmaze'] = m.pop('_tvm').eq('both')
    m = m.merge(wd, on='tconst', how='left', indicator='_wd')
    m['in_wikidata'] = m.pop('_wd').eq('both')
    m['region_source'] = np.where(m['country'].notna(), 'tvmaze',
                                  np.where(m['wd_countries'].notna(), 'wikidata', None))
    m['region'] = m['country'].map(region_of)
    m['region'] = m['region'].fillna(m['wd_countries'].map(region_from_wikidata))
    log.info('Слияние: %s сериалов, из них в TVMaze %s, в Wikidata %s',
             len(m), int(m['in_tvmaze'].sum()), int(m['in_wikidata'].sum()))
    return m
