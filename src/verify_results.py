"""Быстрая повторная проверка основных выводов на сохранённом DuckDB."""
import duckdb
from statsmodels.stats.multitest import multipletests

from . import analysis, dashboard
from .config import WAREHOUSE


def main():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    total, notable = con.sql('SELECT count(*), sum(notable::integer) FROM series').fetchone()
    shares = con.sql('SELECT * FROM genre_year WHERE year <= 2024').df()
    long = con.sql('''
        SELECT sg.tconst, sg.genre, sg.weight, s.startYear, s.notable, s.numVotes
        FROM series_genre sg JOIN series s USING (tconst)
        WHERE s.notable AND s.startYear <= 2024
    ''').df()
    cyc = analysis.cyclicity_table(shares, dashboard.TOP, range(1990, 2025))
    adjusted = multipletests(cyc['p_перестановки'], method='fdr_bh')[1]
    chi = analysis.chi2_periods(long, [1990, 2000, 2010, 2015, 2025],
                                ['1990-е', '2000-е', '2010–14', '2015–24'], dashboard.TOP)
    cluster_test = analysis.genre_period_permutation(
        long, [1990, 2000, 2010, 2015, 2025], dashboard.TOP)
    profile = (shares[shares.genre.isin(dashboard.TOP)]
               .pivot(index='year', columns='genre', values='share')
               .fillna(0)[dashboard.TOP] * 100)
    z = ((profile - profile.mean()) / profile.std()).to_numpy()
    breaks = {pen: analysis.change_points(z, profile.index.to_numpy(), pen)
              for pen in (2, 3, 4, 5, 6)}
    print(f'Сериалов: {total:,}; с >=100 голосами: {notable:,}')
    print(f'Значимых циклов после BH: {sum(adjusted < 0.05)} из {len(cyc)}')
    print(f'Хи-квадрат по жанровым меткам (описательно): {chi["chi2"]:.0f}; V Крамера: {chi["cramer_v"]:.3f}')
    print(f'Перестановка периодов целых сериалов: p = {cluster_test["p"]:.3f}; n = {cluster_test["n_series"]}')
    print(f'Точки разладки по штрафам: {breaks}')
    print('Г3 о динамике исторического спроса не проверяется без датированных замеров.')


if __name__ == '__main__':
    main()
