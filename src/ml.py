"""Модели: проверка Г1 прогнозом, анализ текстов, классификация стриминга."""
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ---------- Проверка Г1 прогнозом ----------

def _fit_predict(years_tr, y_tr, years_te, kind, period=None):
    t_tr = np.asarray(years_tr, float)[:, None]
    t_te = np.asarray(years_te, float)[:, None]
    if kind == 'naive':
        return np.repeat(y_tr[-1], len(years_te))
    if kind == 'trend':
        return LinearRegression().fit(t_tr, y_tr).predict(t_te)
    if kind == 'trend+cycle':
        def feats(t):
            return np.hstack([t, np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period)])
        return LinearRegression().fit(feats(t_tr), y_tr).predict(feats(t_te))
    raise ValueError(kind)


def backtest_cycle_vs_trend(shares: pd.DataFrame, genres, periods: dict, cut=2019, end=2024):
    """Обучение на годах до cut, прогноз долей на cut+1..end. Сравнение ошибки трёх моделей."""
    rows = []
    for g in genres:
        s = shares[shares['genre'] == g].set_index('year')['share'].reindex(range(1990, end + 1)).fillna(0)
        tr, te = s.loc[:cut], s.loc[cut + 1:end]
        for kind in ('naive', 'trend', 'trend+cycle'):
            pred = _fit_predict(tr.index, tr.values, te.index, kind, periods.get(g))
            rows.append({'жанр': g, 'модель': kind, 'MAE_пп': mean_absolute_error(te.values, pred) * 100})
    res = pd.DataFrame(rows).pivot(index='жанр', columns='модель', values='MAE_пп')
    return res[['naive', 'trend', 'trend+cycle']]


# ---------- Тексты описаний ----------

def sentiment(texts: pd.Series) -> pd.Series:
    sia = SentimentIntensityAnalyzer()
    return texts.fillna('').map(lambda t: sia.polarity_scores(t)['compound'] if t else np.nan)


def topics(texts: pd.Series, n_topics: int = 8, max_features: int = 5000, random_state: int = 42):
    vec = TfidfVectorizer(stop_words='english', max_features=max_features, min_df=5, max_df=0.5,
                          token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]{2,}\b')
    X = vec.fit_transform(texts.fillna(''))
    nmf = NMF(n_components=n_topics, random_state=random_state, init='nndsvda', max_iter=400)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    top_terms = [', '.join(terms[np.argsort(c)[-8:][::-1]]) for c in nmf.components_]
    return W.argmax(axis=1), W.max(axis=1), top_terms, X, vec


# ---------- Классификация: сериал стримингового сервиса или телеканала ----------

def streaming_classifier(df: pd.DataFrame, random_state: int = 42):
    """Можно ли по жанрам, стране, языку и тексту описания отличить стриминговый сериал от телевизионного."""
    d = df.dropna(subset=['summary']).copy()
    d = d[d['startYear'] >= 2015]          # эпоха, где стриминг массовый
    y = d['is_streaming'].astype(int).to_numpy()
    d['genres'] = d['genres'].fillna('').str.replace(',', ' ')
    ct = ColumnTransformer([
        ('text', TfidfVectorizer(stop_words='english', max_features=20000, min_df=3, ngram_range=(1, 2)), 'summary'),
        ('genres', TfidfVectorizer(token_pattern=r'[^ ]+', lowercase=False), 'genres'),
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=20), ['region', 'language', 'titleType']),
        ('num', StandardScaler(), ['startYear', 'summary_words']),
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(d, y, test_size=0.25, stratify=y, random_state=random_state)
    X_tr = X_tr.fillna({'region': 'нет', 'language': 'нет'}); X_te = X_te.fillna({'region': 'нет', 'language': 'нет'})
    out = {}
    base = make_pipeline(ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), ['region', 'language'])]),
                         LogisticRegression(max_iter=2000, class_weight='balanced'))
    base.fit(X_tr, y_tr)
    out['baseline_region_language'] = _scores(base, X_te, y_te)
    full = make_pipeline(ct, LogisticRegression(max_iter=4000, C=2.0, class_weight='balanced'))
    full.fit(X_tr, y_tr)
    out['full_text_genres'] = _scores(full, X_te, y_te)
    out['n_train'], out['n_test'], out['positive_share'] = len(y_tr), len(y_te), y.mean()
    return full, out


def _scores(model, X, y):
    p = model.predict_proba(X)[:, 1]
    return {'roc_auc': roc_auc_score(y, p), 'f1': f1_score(y, (p >= 0.5).astype(int))}
