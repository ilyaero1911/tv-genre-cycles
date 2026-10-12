"""Статичные графики для пояснительной записки и презентации."""
import duckdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import WAREHOUSE, FIGURES
from .dashboard import TOP, RU, PALETTE, COLOR
from .analysis import detrend

plt.rcParams.update({'figure.dpi': 150, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25})


def build_all(bt: pd.DataFrame):
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    sh = con.sql("SELECT * FROM genre_year WHERE year <= 2024").df()
    sg = con.sql("""SELECT g.*, s.startYear, s.notable, s.is_streaming, s.in_tvmaze, s.region
                    FROM series_genre g JOIN series s USING (tconst)""").df()
    ser = con.sql("SELECT startYear, notable, in_tvmaze, is_streaming FROM series").df()
    tx = con.sql("SELECT t.startYear, t.sentiment, s.notable FROM texts t JOIN series s USING (tconst)").df()
    ev = con.sql("SELECT * FROM events").df()
    con.close()
    piv = sh[sh.genre.isin(TOP)].pivot(index='year', columns='genre', values='share').fillna(0)[TOP] * 100
    out = {}

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.stackplot(piv.index, piv.T.values, labels=[RU[g] for g in TOP], colors=PALETTE, alpha=0.92)
    ax.axvspan(2014.5, 2015.5, color='#c55a11', alpha=0.25)
    ax.text(2015, 97, 'разладка 2015', ha='center', va='top', fontsize=9, color='#7a3500')
    ax.set_xlim(1990, 2024); ax.set_ylim(0, 100); ax.set_ylabel('% премьер года')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    ax.set_title('Жанровая структура премьер заметных сериалов, 1990–2024')
    out['shares'] = _save(fig, 'fig1_shares.png')

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for g in ['Comedy', 'Drama', 'Romance', 'Thriller', 'Family']:
        ax.plot(piv.index, piv[g], label=RU[g], color=COLOR[g], lw=2.2)
    ax.set_xlim(1990, 2024); ax.set_ylabel('% премьер'); ax.legend(frameon=False, ncol=5, loc='upper center')
    ax.set_title('Жанры с наибольшим изменением доли')
    out['trends'] = _save(fig, 'fig2_trends.png')

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=False)
    for ax, g in zip(axes, ['Drama', 'Comedy', 'Horror']):
        y = piv[g].to_numpy(); tr, rs = detrend(y)
        ax.bar(piv.index, rs, color='#9aa3ad', label='остаток')
        ax2 = ax.twinx(); ax2.plot(piv.index, y, color=COLOR[g], lw=2); ax2.plot(piv.index, tr, 'k--', lw=1.2)
        ax2.grid(False); ax.set_title(RU[g]); ax.set_xlim(1990, 2024)
    axes[0].set_ylabel('остаток, п.п.')
    fig.suptitle('Г1: доля жанра (цвет), тренд LOWESS (пунктир) и остаток (столбцы)', y=1.02)
    out['cycles'] = _save(fig, 'fig3_cycles.png')

    s = ser[ser.notable & ser.in_tvmaze]
    by = s.groupby('startYear')['is_streaming'].mean().loc[1995:2024] * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(by.index, by.values, color='#c55a11', lw=2.5, marker='o', ms=3)
    for _, e in ev[ev.category == 'стриминг'].iterrows():
        if 1995 <= e.year <= 2024:
            ax.axvline(e.year, color='grey', ls=':', lw=1)
    ax.set_ylabel('% премьер на стриминге'); ax.set_xlim(1995, 2024)
    ax.set_title('Доля премьер стриминговых сервисов (пунктир — запуски сервисов)')
    out['streaming'] = _save(fig, 'fig4_streaming.png')

    d = sg[sg.notable & sg.in_tvmaze & (sg.startYear >= 2015) & sg.genre.isin(TOP)]
    mix = d.groupby(['is_streaming', 'genre'])['weight'].sum().unstack(0).fillna(0)
    mix = (mix / mix.sum() * 100).loc[TOP]
    diff = (mix[True] - mix[False]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([RU[g] for g in diff.index], diff.values, color=['#1f4e79' if v < 0 else '#c55a11' for v in diff.values])
    ax.axvline(0, color='black', lw=0.8); ax.set_xlabel('разница доли: стриминг минус ТВ, п.п.')
    ax.set_title('Чем жанровый профиль стриминга отличается от ТВ (премьеры с 2015 года)')
    out['stream_mix'] = _save(fig, 'fig5_stream_mix.png')

    fig, ax = plt.subplots(figsize=(10, 3.8))
    x = np.arange(len(bt)); w = 0.27
    for i, (col, c, lab) in enumerate([('naive', '#4f9d69', 'как в прошлом году'), ('trend', '#1f4e79', 'тренд'),
                                        ('trend+cycle', '#c55a11', 'тренд + цикл')]):
        ax.bar(x + (i - 1) * w, bt[col], w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([RU[g] for g in bt.index], rotation=35, ha='right')
    ax.set_ylabel('MAE, п.п.'); ax.legend(frameon=False)
    ax.set_title('Прогноз долей на 2020–2024: цикл не улучшает точность')
    out['backtest'] = _save(fig, 'fig6_backtest.png')

    t = tx[tx.notable & tx.sentiment.notna() & tx.startYear.between(1995, 2024)]
    g = t.groupby('startYear')['sentiment'].agg(['mean', 'std', 'count'])
    se = g['std'] / np.sqrt(g['count'])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(g.index, g['mean'] - 1.96 * se, g['mean'] + 1.96 * se, color='#1f4e79', alpha=0.15)
    ax.plot(g.index, g['mean'], color='#1f4e79', lw=2.3)
    ax.axvline(2015, color='#c55a11', ls='--'); ax.axhline(0, color='grey', ls=':')
    ax.set_ylabel('тональность (VADER)'); ax.set_xlim(1995, 2024)
    ax.set_title('Тональность описаний сериалов по году премьеры')
    out['sentiment'] = _save(fig, 'fig7_sentiment.png')

    d = sg[sg.notable & sg.region.notna() & sg.genre.isin(TOP) & (sg.region != 'Другие')]
    prof = d.groupby(['region', 'genre'])['weight'].sum().unstack(0).fillna(0)
    prof = (prof / prof.sum() * 100).loc[TOP][['США', 'Великобритания', 'Европа', 'Россия', 'Азия']]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    im = ax.imshow(prof.values, cmap='Oranges', aspect='auto')
    ax.set_xticks(range(prof.shape[1])); ax.set_xticklabels(prof.columns)
    ax.set_yticks(range(prof.shape[0])); ax.set_yticklabels([RU[g] for g in prof.index]); ax.grid(False)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            ax.text(j, i, f'{prof.values[i, j]:.1f}', ha='center', va='center', fontsize=8,
                    color='white' if prof.values[i, j] > 20 else 'black')
    ax.set_title('Жанровый профиль регионов, % премьер')
    out['regions'] = _save(fig, 'fig8_regions.png')
    return out


def _save(fig, name):
    path = FIGURES / name
    fig.tight_layout(); fig.savefig(path, bbox_inches='tight'); plt.close(fig)
    return path
