"""Журналирование и замер времени этапов."""
import logging
import time
import traceback
from contextlib import contextmanager

from .config import LOGS

TIMINGS: list[dict] = []


def get_logger(name: str = 'tv') -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s | %(levelname)-7s | %(name)s | %(message)s', '%Y-%m-%d %H:%M:%S')
    run = logging.FileHandler(LOGS / 'run.log', encoding='utf-8')
    run.setFormatter(fmt)
    err = logging.FileHandler(LOGS / 'errors.log', encoding='utf-8')
    err.setLevel(logging.WARNING)
    err.setFormatter(fmt)
    logger.addHandler(run)
    logger.addHandler(err)
    logging.captureWarnings(True)
    for h in (run, err):
        logging.getLogger('py.warnings').addHandler(h)
    return logger


log = get_logger()


@contextmanager
def timer(stage: str, method: str = '', rows: int | None = None, reraise: bool = False):
    """Замеряет время этапа. Ошибка пишется в errors.log; по умолчанию не прерывает выполнение."""
    rec = {'этап': stage, 'метод': method, 'строк': rows}
    t0 = time.perf_counter()
    log.info('Старт: %s %s', stage, method)
    try:
        yield rec
        rec['статус'] = 'ok'
    except Exception as e:
        rec['статус'] = 'ошибка'
        log.error('Этап «%s» (%s): %s: %s\n%s', stage, method, type(e).__name__, e, traceback.format_exc())
        print(f'ОШИБКА на этапе «{stage}»: {type(e).__name__}: {e}. Подробности в logs/errors.log')
        if reraise:
            raise
    finally:
        rec['секунд'] = round(time.perf_counter() - t0, 3)
        TIMINGS.append(rec)
        log.info('Конец: %s %s — %.3f c, %s', stage, method, rec['секунд'], rec.get('статус'))
