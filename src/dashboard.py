"""Интерактивный дашборд: один HTML-файл, восемь связанных разрезов."""
import json

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal, stats

from .analysis import detrend
from .config import WAREHOUSE, REPORTS

TOP = ['Drama', 'Comedy', 'Romance', 'Animation', 'Crime', 'Action', 'Adventure',
       'Thriller', 'Mystery', 'Family', 'Fantasy', 'History', 'Horror', 'Sci-Fi']
RU = {'Drama': 'Драма', 'Comedy': 'Комедия', 'Romance': 'Романтика', 'Animation': 'Анимация',
      'Crime': 'Криминал', 'Action': 'Боевик', 'Adventure': 'Приключения', 'Thriller': 'Триллер',
      'Mystery': 'Детектив', 'Family': 'Семейный', 'Fantasy': 'Фэнтези', 'History': 'Исторический',
      'Horror': 'Ужасы', 'Sci-Fi': 'Фантастика'}
PALETTE = ['#1f4e79', '#c55a11', '#b0306a', '#4f9d69', '#7a3db8', '#d4a017', '#2a9d8f',
           '#e76f51', '#264653', '#8d99ae', '#9c6644', '#6d597a', '#bc4749', '#3a86ff']
COLOR = dict(zip(TOP, PALETTE))
LAYOUT = dict(template='plotly_white', font=dict(family='Inter, Arial, sans-serif', size=13),
              margin=dict(l=60, r=30, t=60, b=50), hoverlabel=dict(font_size=12))


def load():
    con = duckdb.connect(str(WAREHOUSE), read_only=True)
    d = {
        'shares': con.sql("SELECT * FROM genre_year WHERE year <= 2024").df(),
        'series': con.sql("""SELECT tconst, startYear, genres, averageRating, numVotes, notable,
                                    is_streaming, in_tvmaze, region FROM series""").df(),
        'sg': con.sql("SELECT sg.*, s.startYear, s.notable, s.is_streaming, s.in_tvmaze, s.region "
                      "FROM series_genre sg JOIN series s USING (tconst)").df(),
        'texts': con.sql("SELECT t.*, s.notable FROM texts t JOIN series s USING (tconst)").df(),
        'events': con.sql("SELECT * FROM events").df(),
    }
    con.close()
    return d


def fig_shares(sh, events):
    piv = sh[sh.genre.isin(TOP)].pivot(index='year', columns='genre', values='share').fillna(0)[TOP] * 100
    fig = go.Figure()
    for g in TOP[::-1]:
        fig.add_trace(go.Scatter(x=piv.index, y=piv[g], name=RU[g], stackgroup='one', mode='lines',
                                 line=dict(width=0.5, color=COLOR[g]),
                                 hovertemplate=f'{RU[g]}: %{{y:.1f}}%<extra>%{{x}}</extra>'))
    for _, e in events.iterrows():
        if 1990 <= e.year <= 2024:
            fig.add_vline(x=e.year, line=dict(color='rgba(0,0,0,0.25)', dash='dot', width=1))
    fig.add_vrect(x0=2014.5, x1=2015.5, fillcolor='#c55a11', opacity=0.15, line_width=0,
                  annotation_text='точка разладки 2015', annotation_position='top left')
    fig.update_layout(**LAYOUT, title='1. Структура производства: доля жанра среди премьер года',
                      yaxis=dict(title='% премьер (с весом 1/число жанров)', range=[0, 100]),
                      xaxis=dict(title='год премьеры'), legend=dict(traceorder='reversed'), height=520)
    return fig


def fig_heatmap(sh):
    piv = sh[sh.genre.isin(TOP)].pivot(index='genre', columns='year', values='share').fillna(0).loc[TOP]
    z = piv.div(piv.max(axis=1), axis=0)
    fig = go.Figure(go.Heatmap(z=z.values, x=piv.columns, y=[RU[g] for g in TOP], colorscale='Blues',
                               customdata=piv.values * 100,
                               hovertemplate='%{y}, %{x}: %{customdata:.1f}% премьер<extra></extra>',
                               colorbar=dict(title='от максимума<br>жанра')))
    fig.update_layout(**LAYOUT, title='2. Когда у жанра был пик: доля относительно собственного максимума',
                      height=520, xaxis=dict(title='год'))
    return fig


def fig_cycles(sh):
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38],
                        subplot_titles=('Доля жанра, тренд и остаток', 'Периодограмма остатка'))
    buttons = []
    n_tr = 4
    for i, g in enumerate(TOP):
        y = sh[sh.genre == g].set_index('year')['share'].reindex(range(1990, 2025)).fillna(0).to_numpy() * 100
        trend, resid = detrend(y)
        f, p = signal.periodogram(resid - resid.mean(), detrend=False)
        per = np.where(f > 0, 1 / np.where(f > 0, f, 1), np.nan)
        vis = i == 0
        yrs = list(range(1990, 2025))
        fig.add_trace(go.Scatter(x=yrs, y=y, name='доля', line=dict(color=COLOR[g], width=2), visible=vis), 1, 1)
        fig.add_trace(go.Scatter(x=yrs, y=trend, name='тренд LOWESS', line=dict(color='black', dash='dash'), visible=vis), 1, 1)
        fig.add_trace(go.Bar(x=yrs, y=resid, name='остаток', marker_color='rgba(120,120,120,0.45)', visible=vis), 1, 1)
        fig.add_trace(go.Bar(x=per[1:], y=p[1:], name='мощность', marker_color=COLOR[g], visible=vis,
                             hovertemplate='период %{x:.1f} лет<extra></extra>'), 1, 2)
        mask = [False] * (n_tr * len(TOP))
        mask[i * n_tr:(i + 1) * n_tr] = [True] * n_tr
        buttons.append(dict(label=RU[g], method='update', args=[{'visible': mask}]))
    fig.update_xaxes(title_text='период, лет', type='log', row=1, col=2)
    fig.update_yaxes(title_text='% премьер', row=1, col=1)
    fig.update_layout(**LAYOUT, height=480, showlegend=True, barmode='overlay',
                      title='3. Проверка Г1: есть ли повторяющийся цикл после снятия тренда',
                      updatemenus=[dict(buttons=buttons, x=0, y=1.18, xanchor='left', direction='down')])
    return fig


def fig_streaming(series, sg):
    s = series[series.notable & series.in_tvmaze]
    by_year = s.groupby('startYear')['is_streaming'].mean().loc[1995:2024] * 100
    d = sg[sg.notable & sg.in_tvmaze & (sg.startYear >= 2015) & sg.genre.isin(TOP)]
    mix = d.groupby(['is_streaming', 'genre'])['weight'].sum().unstack(0).fillna(0)
    mix = mix / mix.sum() * 100
    mix = mix.loc[TOP]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
                        subplot_titles=('Доля премьер стриминговых сервисов, %', 'Жанровый профиль с 2015 года, %'))
    fig.add_trace(go.Scatter(x=by_year.index, y=by_year.values, mode='lines+markers', name='стриминг',
                             line=dict(color='#c55a11', width=3)), 1, 1)
    fig.add_trace(go.Bar(y=[RU[g] for g in TOP], x=mix[False], orientation='h', name='телеканалы',
                         marker_color='#1f4e79'), 1, 2)
    fig.add_trace(go.Bar(y=[RU[g] for g in TOP], x=mix[True], orientation='h', name='стриминг',
                         marker_color='#c55a11'), 1, 2)
    fig.update_yaxes(autorange='reversed', row=1, col=2)
    fig.update_layout(**LAYOUT, height=500, barmode='group',
                      title='4. Фактор влияния: рост стриминга и чем его контент отличается от ТВ')
    return fig


def fig_regions(sg):
    d = sg[sg.notable & sg.region.notna() & sg.genre.isin(TOP) & (sg.region != 'Другие')]
    prof = d.groupby(['region', 'genre'])['weight'].sum().unstack(0).fillna(0)
    prof = (prof / prof.sum() * 100).loc[TOP]
    regions = ['США', 'Великобритания', 'Европа', 'Россия', 'Азия']
    prof = prof[[r for r in regions if r in prof.columns]]
    fig = go.Figure(go.Heatmap(z=prof.values, x=prof.columns, y=[RU[g] for g in TOP], colorscale='Oranges',
                               text=np.round(prof.values, 1), texttemplate='%{text}',
                               hovertemplate='%{x}, %{y}: %{z:.1f}%<extra></extra>',
                               colorbar=dict(title='% премьер<br>региона')))
    fig.update_layout(**LAYOUT, height=520,
                      title='5. Разрез по регионам: жанровый профиль известной страны, % (TVMaze + Wikidata)')
    return fig


def fig_audience(sh, series):
    yr = series[series.notable].groupby('startYear')['averageRating'].mean()
    rows = []
    for g in TOP:
        s = sh[sh.genre == g].set_index('year').reindex(range(1990, 2025))
        share = s['share'].fillna(0).to_numpy()
        rel = (s['rating'] - yr.reindex(s.index)).interpolate().bfill().ffill().to_numpy()
        ds, dx = np.diff(share), np.diff(rel)
        for k in range(0, 5):
            r, p = stats.pearsonr(dx[:len(dx) - k], ds[k:])
            rows.append({'genre': RU[g], 'lag': k, 'r': r, 'p': p})
    d = pd.DataFrame(rows)
    piv = d.pivot(index='genre', columns='lag', values='r').loc[[RU[g] for g in TOP]]
    pv = d.pivot(index='genre', columns='lag', values='p').loc[[RU[g] for g in TOP]]
    txt = np.where(pv.values < 0.05, np.round(piv.values, 2).astype(str), '')
    fig = go.Figure(go.Heatmap(z=piv.values, x=[f'через {k} г.' for k in piv.columns], y=piv.index,
                               zmid=0, colorscale='RdBu', text=txt, texttemplate='%{text}',
                               hovertemplate='%{y}, %{x}: r = %{z:.2f}<extra></extra>',
                               colorbar=dict(title='r')))
    fig.update_layout(**LAYOUT, height=520,
                      title='6. Разведочный анализ: текущий рейтинг IMDb и доля жанра через k лет<br>'
                            '<sup>рейтинг измерен сегодня, а не в год премьеры; Г3 о спросе прямо не проверена</sup>')
    return fig


def fig_texts(texts):
    t = texts[texts.notable & texts.sentiment.notna() & texts.startYear.between(1995, 2024)]
    by = t.groupby('startYear')['sentiment'].agg(['mean', 'count', 'std'])
    se = by['std'] / np.sqrt(by['count'])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=by.index, y=by['mean'] + 1.96 * se, line=dict(width=0), showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=by.index, y=by['mean'] - 1.96 * se, fill='tonexty', fillcolor='rgba(31,78,121,0.15)',
                             line=dict(width=0), name='95% интервал', hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=by.index, y=by['mean'], mode='lines+markers', name='средняя тональность',
                             line=dict(color='#1f4e79', width=3)))
    fig.add_hline(y=0, line=dict(color='grey', dash='dot'))
    fig.add_vline(x=2015, line=dict(color='#c55a11', dash='dash'))
    fig.update_layout(**LAYOUT, height=440, yaxis=dict(title='VADER compound, от −1 до 1'),
                      title='7. Неструктурированные данные: тональность описаний сериалов по году премьеры')
    return fig


def fig_models(bt: pd.DataFrame):
    names = {'naive': 'как в прошлом году', 'trend': 'линейный тренд', 'trend+cycle': 'тренд + цикл'}
    fig = go.Figure()
    for col, c in zip(['naive', 'trend', 'trend+cycle'], ['#4f9d69', '#1f4e79', '#c55a11']):
        fig.add_trace(go.Bar(x=[RU[g] for g in bt.index], y=bt[col], name=names[col], marker_color=c))
    fig.update_layout(**LAYOUT, barmode='group', height=460, yaxis=dict(title='MAE, п.п. доли'),
                      title='8. Прогноз долей на 2020–2024 по данным 1990–2019: ошибка трёх моделей')
    return fig


PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>Жанровые тренды телесериалов 1990–2024</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{{font-family:Inter,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1b1f24}}
 header{{background:#1f4e79;color:#fff;padding:28px 40px}}
 header h1{{margin:0 0 6px;font-size:28px}} header p{{margin:0;opacity:.85}}
 nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #dde1e6;padding:10px 40px;z-index:10}}
 nav a{{margin-right:16px;color:#1f4e79;text-decoration:none;font-size:14px}}
 main{{max-width:1280px;margin:0 auto;padding:24px 40px}}
 .kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin:8px 0 24px}}
 .kpi div{{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:16px}}
 .kpi b{{display:block;font-size:30px;color:#1f4e79}} .kpi span{{font-size:13px;color:#5a636e}}
 section{{background:#fff;border:1px solid #dde1e6;border-radius:8px;padding:16px 20px;margin-bottom:24px}}
 section p.note{{font-size:14px;color:#3b434c;margin:6px 4px 0}}
 footer{{text-align:center;color:#6b7580;font-size:13px;padding:24px}}
</style></head><body>
<header><h1>Жанровые тренды в производстве телесериалов, 1990–2024</h1>
<p>Курсовой проект «Технологии обработки больших данных» · Ерофеев Илья, ИД24-1 · источники: IMDb, Wikidata, TVMaze</p></header>
<nav>{nav}</nav><main>
<div class="kpi">{kpi}</div>
{sections}
</main><footer>Сборка: {built}. Данные — открытые выгрузки IMDb, Wikidata SPARQL, TVMaze API.</footer></body></html>"""


def build(bt: pd.DataFrame, kpis: list[tuple], notes: dict, path=REPORTS / 'dashboard.html'):
    d = load()
    figs = [fig_shares(d['shares'], d['events']), fig_heatmap(d['shares']), fig_cycles(d['shares']),
            fig_streaming(d['series'], d['sg']), fig_regions(d['sg']), fig_audience(d['shares'], d['series']),
            fig_texts(d['texts']), fig_models(bt)]
    titles = ['Структура', 'Пики жанров', 'Циклы', 'Стриминг', 'Регионы', 'Зрители', 'Тексты', 'Модели']
    sections = []
    for i, (f, t) in enumerate(zip(figs, titles)):
        html = f.to_html(full_html=False, include_plotlyjs=(i == 0), config={'displaylogo': False})
        sections.append(f'<section id="s{i + 1}">{html}<p class="note">{notes.get(i + 1, "")}</p></section>')
    nav = ''.join(f'<a href="#s{i + 1}">{i + 1}. {t}</a>' for i, t in enumerate(titles))
    kpi = ''.join(f'<div><b>{v}</b><span>{k}</span></div>' for k, v in kpis)
    path.write_text(PAGE.format(nav=nav, kpi=kpi, sections='\n'.join(sections),
                                built=pd.Timestamp.now().strftime('%d.%m.%Y %H:%M')), encoding='utf-8')
    return path, figs
