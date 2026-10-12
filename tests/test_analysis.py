"""Проверка единицы перестановки в тесте смены жанров."""
import pandas as pd

from src.analysis import genre_period_permutation


def test_permutation_keeps_genre_labels_of_a_series_together():
    rows = []
    for i in range(30):
        genres = ('Drama', 'Comedy') if i < 15 else ('Crime', 'Thriller')
        for genre in genres:
            rows.append({'tconst': f'tt{i}', 'genre': genre, 'weight': .5,
                         'startYear': 2000 if i < 15 else 2010})
    data = pd.DataFrame(rows)
    result = genre_period_permutation(data, [1990, 2005, 2020],
                                      ['Drama', 'Comedy', 'Crime', 'Thriller'],
                                      n_perm=199, seed=4)
    assert result['n_series'] == 30
    assert result['p'] <= .01
