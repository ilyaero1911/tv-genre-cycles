"""Проверка гипотез Г1–Г3 и вспомогательный анализ."""
import numpy as np
import pandas as pd
from scipy import stats, signal
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, grangercausalitytests, ccf

RNG = np.random.default_rng(42)


# ---------- Г1: цикличность ----------

def detrend(y: np.ndarray, frac: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Тренд LOWESS с широким окном; остаток — кандидат на циклическую составляющую."""
    x = np.arange(len(y))
    trend = lowess(y, x, frac=frac, return_sorted=False)
    return trend, y - trend


def dominant_period(resid: np.ndarray, min_p: float = 4, max_p: float = 16, n_perm: int = 2000):
    """Пик периодограммы в диапазоне периодов и его значимость перестановочным тестом.

    Нулевая гипотеза: остаток — перемешанный шум без порядка во времени.
    p-value = доля перестановок, где максимальная мощность в том же диапазоне не меньше наблюдаемой.
    """
    f, p = signal.periodogram(resid - resid.mean(), detrend=False)
    mask = (f > 0) & (1 / np.where(f > 0, f, np.inf) >= min_p) & (1 / np.where(f > 0, f, np.inf) <= max_p)
    if not mask.any():
        return np.nan, np.nan, np.nan
    i = np.argmax(np.where(mask, p, -np.inf))
    obs = p[i]
    null = np.empty(n_perm)
    for k in range(n_perm):
        _, pp = signal.periodogram(RNG.permutation(resid) - resid.mean(), detrend=False)
        null[k] = pp[mask].max()
    pval = (np.sum(null >= obs) + 1) / (n_perm + 1)
    return 1 / f[i], obs / p[f > 0].sum(), pval


def cyclicity_table(shares: pd.DataFrame, genres: list[str], years: range) -> pd.DataFrame:
    rows = []
    for g in genres:
        y = (shares[shares['genre'] == g].set_index('year')['share']
             .reindex(years).fillna(0).to_numpy())
        trend, resid = detrend(y)
        period, power_share, p_perm = dominant_period(resid)
        lb = acorr_ljungbox(resid, lags=[6], return_df=True)
        ac = acf(resid, nlags=12, fft=False)
        rows.append({'жанр': g, 'доля_начало': y[:3].mean(), 'доля_конец': y[-3:].mean(),
                     'период_лет': period, 'вклад_пика': power_share, 'p_перестановки': p_perm,
                     'p_Льюнг_Бокс': float(lb['lb_pvalue'].iloc[0]),
                     'макс_acf_лаг': int(np.argmax(ac[2:]) + 2), 'макс_acf': float(ac[2:].max())})
    return pd.DataFrame(rows)


def cycle_phase(y: np.ndarray) -> str:
    """Фаза на последней точке по сглаженному остатку: знак уровня и наклона."""
    _, resid = detrend(y)
    sm = pd.Series(resid).rolling(3, center=True, min_periods=1).mean().to_numpy()
    level, slope = sm[-1], sm[-1] - sm[-3]
    if slope > 0:
        return 'рост' if level < 0 else 'пик'
    return 'спад' if level > 0 else 'дно'


# ---------- Г2: смена предпочтений ----------

def chi2_periods(long: pd.DataFrame, bins, labels, top_genres) -> dict:
    d = long[long['notable'] & long['genre'].isin(top_genres)].reset_index(drop=True)
    d['period'] = pd.cut(d['startYear'], bins=bins, labels=labels, right=False)
    ct = pd.crosstab(d['genre'], d['period'])
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    cramer_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    return {'chi2': chi2, 'p': p, 'dof': dof, 'cramer_v': cramer_v, 'table': ct}


def genre_period_permutation(long: pd.DataFrame, bins, genres: list[str],
                             n_perm: int = 999, seed: int = 42) -> dict:
    """Проверить смену жанров, перемешивая периоды целых сериалов.

    Все жанровые метки одного сериала сохраняются вместе; каждая имеет вес
    1 / число меток. Это устраняет предположение о независимости меток,
    необходимое обычному хи-квадрату по развёрнутой таблице.
    """
    d = long[long['genre'].isin(genres)].copy()
    d['period'] = pd.cut(d['startYear'], bins=bins, right=False, labels=False)
    d = d.dropna(subset=['period'])
    title_ids, titles = pd.factorize(d['tconst'], sort=False)
    title_period = d.drop_duplicates('tconst')['period'].to_numpy(dtype=np.int64)
    genre_ids = pd.Categorical(d['genre'], categories=genres).codes
    weights = d['weight'].to_numpy(dtype=float)
    n_periods, n_genres = len(bins) - 1, len(genres)

    def statistic(periods):
        observed = np.bincount(periods[title_ids] * n_genres + genre_ids,
                               weights=weights, minlength=n_periods * n_genres)
        observed = observed.reshape(n_periods, n_genres)
        expected = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / observed.sum()
        return float(np.sum(np.divide((observed - expected) ** 2, expected,
                                      out=np.zeros_like(observed), where=expected > 0)))

    actual = statistic(title_period)
    rng = np.random.default_rng(seed)
    extreme = sum(statistic(rng.permutation(title_period)) >= actual for _ in range(n_perm))
    return {'statistic': actual, 'p': (extreme + 1) / (n_perm + 1),
            'n_series': len(titles), 'n_perm': n_perm}


def change_points(matrix: np.ndarray, years: np.ndarray, penalty: float) -> list[int]:
    import ruptures as rpt
    algo = rpt.Pelt(model='rbf', min_size=3).fit(matrix)
    bkps = algo.predict(pen=penalty)[:-1]
    return [int(years[b]) for b in bkps]


# ---------- Г3: опережение зрительской реакции ----------

def lead_lag(share: np.ndarray, signal_: np.ndarray, max_lag: int = 4) -> pd.DataFrame:
    """Корреляция изменения сигнала в год t с изменением доли в год t+k (на разностях, без тренда)."""
    ds, dx = np.diff(share), np.diff(signal_)
    rows = []
    for k in range(0, max_lag + 1):
        a, b = dx[:len(dx) - k], ds[k:]
        r, p = stats.pearsonr(a, b) if len(a) > 3 else (np.nan, np.nan)
        rows.append({'лаг': k, 'r': r, 'p': p})
    return pd.DataFrame(rows)


def granger_p(share: np.ndarray, signal_: np.ndarray, maxlag: int = 3) -> dict:
    """p-value теста Грейнджера «сигнал -> доля» на разностях рядов."""
    data = np.column_stack([np.diff(share), np.diff(signal_)])
    res = grangercausalitytests(data, maxlag=maxlag)
    return {lag: res[lag][0]['ssr_ftest'][1] for lag in res}


def sensitivity_g1(long: pd.DataFrame, genres, years, thresholds=(50, 100, 200), fracs=(0.4, 0.6, 0.8),
                   n_perm=500) -> pd.DataFrame:
    """Сколько жанров имеют значимый цикл (после поправки BH) при разных порогах заметности и окнах LOWESS."""
    from statsmodels.stats.multitest import multipletests
    from .transform import genre_year_shares
    rows = []
    for thr in thresholds:
        lg = long.copy()
        lg['notable'] = lg['numVotes'].fillna(0) >= thr
        sh = genre_year_shares(lg)
        sh = sh[sh['year'] <= max(years)]
        for frac in fracs:
            pvals, periods = [], []
            for g in genres:
                y = sh[sh['genre'] == g].set_index('year')['share'].reindex(years).fillna(0).to_numpy()
                _, resid = detrend(y, frac=frac)
                period, _, p = dominant_period(resid, n_perm=n_perm)
                pvals.append(p); periods.append(period)
            adj = multipletests(pvals, method='fdr_bh')[1]
            rows.append({'порог голосов': thr, 'окно LOWESS': frac,
                         'значимых до поправки': int(sum(p < 0.05 for p in pvals)),
                         'значимых после BH': int(sum(p < 0.05 for p in adj)),
                         'медианный период, лет': float(np.median(periods))})
    return pd.DataFrame(rows)


def sensitivity_changepoint(long: pd.DataFrame, genres, years, thresholds=(50, 100, 200), pens=(3, 4, 5)) -> pd.DataFrame:
    from .transform import genre_year_shares
    rows = []
    for thr in thresholds:
        lg = long.copy()
        lg['notable'] = lg['numVotes'].fillna(0) >= thr
        sh = genre_year_shares(lg)
        piv = (sh[sh['year'] <= max(years) & sh['genre'].isin(genres)] if False else
               sh[(sh['year'] <= max(years)) & (sh['genre'].isin(genres))]).pivot(index='year', columns='genre', values='share').reindex(years).fillna(0)[genres]
        Z = ((piv - piv.mean()) / piv.std()).to_numpy()
        for pen in pens:
            rows.append({'порог голосов': thr, 'штраф PELT': pen,
                         'точки разладки': ', '.join(map(str, change_points(Z, np.array(list(years)), pen))) or '—'})
    return pd.DataFrame(rows)
