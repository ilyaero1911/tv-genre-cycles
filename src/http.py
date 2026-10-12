"""HTTP-запросы с повторами и записью неуспешных ответов."""
import time

import requests

from .config import USER_AGENT
from .logs import log

SESSION = requests.Session()
SESSION.headers['User-Agent'] = USER_AGENT


def get(url: str, retries: int = 3, backoff: float = 2.0, allow: tuple = (), **kw) -> requests.Response:
    """allow — коды, которые не считаются ошибкой (например, 404 как признак конца выдачи)."""
    kw.setdefault('timeout', 60)
    for attempt in range(1, retries + 1):
        try:
            r = SESSION.get(url, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get('Retry-After', backoff * attempt))
                log.warning('HTTP %s, попытка %s/%s, пауза %.1f c: %s', r.status_code, attempt, retries, wait, r.url[:160])
                time.sleep(wait)
                continue
            if r.status_code in allow:
                return r
            if r.status_code >= 400:
                log.warning('HTTP %s: %s', r.status_code, r.url[:160])
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == retries:
                raise
            log.warning('Сбой запроса (%s), попытка %s/%s: %s', type(e).__name__, attempt, retries, url[:160])
            time.sleep(backoff * attempt)
    raise RuntimeError(f'Не удалось получить {url}')
