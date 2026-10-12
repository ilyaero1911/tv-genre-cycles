"""Проверки функций подготовки данных. Запуск: pytest -q"""
import pandas as pd
import polars as pl

from src import transform, extract


def test_weights_sum_to_one_per_series():
    df = pd.DataFrame({'tconst': ['a', 'b'], 'startYear': [2000, 2001], 'genres': ['Drama,Comedy,Crime', 'Drama'],
                       'averageRating': [7.0, 6.0], 'numVotes': [500, 50], 'notable': [True, False]})
    long = transform.explode_genres(df)
    sums = long.groupby('tconst')['weight'].sum()
    assert (sums.round(9) == 1).all()
    assert len(long) == 4


def test_shares_sum_to_one_per_year():
    df = pd.DataFrame({'tconst': list('abcd'), 'startYear': [2000] * 4,
                       'genres': ['Drama,Comedy', 'Drama', 'Comedy', 'Crime'],
                       'averageRating': [7, 6, 5, 8], 'numVotes': [500] * 4, 'notable': [True] * 4})
    sh = transform.genre_year_shares(transform.explode_genres(df))
    assert abs(sh['share'].sum() - 1) < 1e-9


def test_strip_html():
    assert transform.strip_html('<p><b>Hi</b> &amp; bye</p>') == 'Hi & bye'
    assert transform.strip_html(None) is None
    assert transform.strip_html('<p></p>') is None


def test_region_mapping():
    assert transform.region_of('US') == 'США'
    assert transform.region_of('DE') == 'Европа'
    assert transform.region_of('KR') == 'Азия'
    assert transform.region_of('BR') == 'Другие'
    assert transform.region_of(None) is None
    assert transform.region_from_wikidata('Japan|United States') == 'Азия'
    assert transform.region_from_wikidata('Atlantis') == 'Другие'


def test_wikidata_genre_mapping():
    assert transform.wd_genres_to_imdb('sitcom|drama television series') == {'Comedy', 'Drama'}
    assert transform.wd_genres_to_imdb('science fiction television series') == {'Sci-Fi'}
    assert transform.wd_genres_to_imdb(None) == set()


def test_parse_sparql_xml():
    xml = '''<?xml version="1.0"?><sparql xmlns="http://www.w3.org/2005/sparql-results#">
    <head><variable name="imdb"/><variable name="genreLabel"/></head><results>
    <result><binding name="imdb"><literal>tt0001</literal></binding>
            <binding name="genreLabel"><literal>sitcom</literal></binding></result>
    <result><binding name="imdb"><literal>tt0002</literal></binding></result>
    </results></sparql>'''
    rows = extract.parse_sparql_xml(xml)
    assert rows == [{'imdb': 'tt0001', 'genreLabel': 'sitcom'}, {'imdb': 'tt0002'}]


def test_clean_imdb_filters_non_scripted_and_years():
    df = pl.DataFrame({'tconst': ['a', 'b', 'c', 'd'], 'titleType': ['tvSeries'] * 4,
                       'primaryTitle': ['x'] * 4, 'originalTitle': ['x'] * 4, 'isAdult': [0, 0, 1, 0],
                       'startYear': [2000, 1980, 2000, 2000], 'endYear': [None] * 4, 'runtimeMinutes': [30] * 4,
                       'genres': ['Drama', 'Drama', 'Drama', 'Reality-TV'],
                       'averageRating': [7.0] * 4, 'numVotes': [1000] * 4, 'episodes': [10] * 4, 'seasons': [1] * 4},
                      schema_overrides={'startYear': pl.Int32, 'endYear': pl.Int32, 'runtimeMinutes': pl.Int32, 'isAdult': pl.Int32})
    out = transform.clean_imdb(df)
    assert list(out['tconst']) == ['a']
    assert bool(out['notable'].iloc[0]) is True
