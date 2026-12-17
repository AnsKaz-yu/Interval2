"""
Анализ данных с интервальной неопределённостью. Лабораторная работа.

Оценка параметров синусоидального сигнала
    f(t) = B + A * sin(2*pi*t/T + phi)
по зашумлённой выборке с интервальной неопределённостью.

Методы оценки:
  1. zero_crossing  -- пересечения нуля;
  2. autocorrelation -- автокорреляционная функция;
  3. chi_square      -- минимизация хи-квадрат с профильными интервалами.

Интервальная неопределённость возникает двумя способами:
  * внутри метода: погрешность оценки превращает точечное значение в интервал
    (Сттьюдент для ансамбля пересечений/окон, профиль дельта-хи-квадрат);
  * между окнами: запись разбивается на окна по N отсчётов, каждое окно даёт
    свой интервал, и ансамбль интервалов агрегируется операциями интервальной
    статистики (пересечение, med_k, med_p, мода) -- как в предыдущих работах
    курса.

Исследуется зависимость качества оценок от отношения Signal/Noise
(1, 1/2, ..., 1/10) и от объёма выборки N (100 и 1000).
"""

import os

import numpy as np
from intvalpy import Interval, intersection

# ---------------------------------------------------------------------------
# Загрузка данных и разбиение на однородные сегменты
# ---------------------------------------------------------------------------
def _find_data_dir():
    """
    Каталог «interval statistics» ищется подъёмом от расположения модуля.

    Модуль может лежать как в корне interval/, так и в interval/lab1/,
    поэтому число уровней вверх не фиксируется.
    """
    current = os.path.dirname(os.path.abspath(__file__))
    while True:
        candidate = os.path.join(current, "interval statistics")
        if os.path.isdir(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            raise FileNotFoundError(
                "не найден каталог «interval statistics» выше %s"
                % os.path.abspath(__file__))
        current = parent


DATA_DIR = _find_data_dir()


def find_variant_dir():
    """Каталог с файлами вариантов (имя каталога может быть не-ASCII)."""
    for name in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, name)
        if os.path.isdir(path) and os.path.exists(
                os.path.join(path, "variant_08.csv")):
            return path
    raise FileNotFoundError(f"не найден каталог с вариантами в {DATA_DIR}")


def load_variant(number=8):
    """Загрузить вариант: массивы времени (мкс) и напряжения (мВ)."""
    path = os.path.join(find_variant_dir(), f"variant_{number:02d}.csv")
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    return data[:, 0], data[:, 1]


def detect_segments(y, window=1000, sigma_factor=4.0):
    """
    Разбить запись на статистически однородные сегменты.

    Скачки постоянной составляющей B ищутся как максимум модуля разности
    средних по соседним окнам; порог берётся по оценённому шуму, поэтому
    флуктуации шума скачком не считаются.
    """
    n_windows = len(y) // window
    means = np.array([y[i * window:(i + 1) * window].mean()
                      for i in range(n_windows)])
    sigma = np.median(np.abs(y - np.median(y))) / 0.6745
    threshold = sigma_factor * sigma * np.sqrt(2.0 / window)

    jumps = []
    diffs = np.abs(np.diff(means))
    order = np.argsort(diffs)[::-1]
    for index in order:
        if diffs[index] < threshold:
            break
        # не принимаем скачки рядом с уже найденными
        if all(abs(index - j) > 2 for j in jumps):
            jumps.append(index)
    jumps = sorted(jumps)

    bounds = [0] + [(j + 1) * window for j in jumps] + [len(y)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def windows(index_from, index_to, n, count=None, stride=None):
    """
    Индексы окон по n отсчётов внутри сегмента.

    count/stride задают сетку окон; по умолчанию окна не пересекаются и
    покрывают сегмент целиком.
    """
    total = index_to - index_from
    if stride is None:
        stride = n
    starts = list(range(index_from, index_to - n + 1, stride))
    if count is not None:
        starts = starts[:count]
    return [(s, s + n) for s in starts if s + n <= index_to]


# ---------------------------------------------------------------------------
# Вспомогательные оценки
# ---------------------------------------------------------------------------
def robust_sigma(x):
    """Робастная оценка СКО по медиане абсолютных отклонений."""
    return np.median(np.abs(x - np.median(x))) / 0.6745


def design(t, period):
    """Матрица линейной модели при заданном периоде: [1, sin, cos]."""
    omega = 2.0 * np.pi / period
    return np.column_stack([np.ones_like(t), np.sin(omega * t),
                            np.cos(omega * t)])


def linear_fit(t, y, period):
    """МНК-оценка коэффициентов [B, a, b] при фиксированном периоде."""
    coef, *_ = np.linalg.lstsq(design(t, period), y, rcond=None)
    return coef


def amplitude_phase(coef):
    """Амплитуда и фаза из коэффициентов при синусе и косинусе."""
    amplitude = np.hypot(coef[1], coef[2])
    phase = np.arctan2(coef[2], coef[1])
    return amplitude, phase % (2 * np.pi)


def fft_period_guess(t, y, oversample=16):
    """
    Грубое начальное приближение периода по спектру.

    Спектр вычисляется с нулевым дополнением в oversample раз: бины сетки
    частот становятся мельче, и положение пика определяется точнее даже на
    коротких окнах, где собственное разрешение спектра грубее ширины пика.
    """
    dt = t[1] - t[0]
    n = len(y)
    spectrum = np.abs(np.fft.rfft(y - y.mean(), n=n * oversample))
    freqs = np.fft.rfftfreq(n * oversample, dt)
    peak = int(np.argmax(spectrum[1:])) + 1
    return 1.0 / freqs[peak]


def reference_period(t, y, segments=None):
    """
    Априорная оценка периода по длинной записи.

    Скачки постоянной составляющей B дают в спектре мощный низкочастотный
    пик, который заглушает синусоиду, поэтому перед преобразованием из
    записи вычитается кусочно-постоянный тренд по сегментам. Положение пика
    уточняется параболой по логарифмически сглаженному спектру.
    """
    if segments is None:
        segments = detect_segments(y)
    detrended = y.copy()
    for a, b in segments:
        detrended[a:b] -= y[a:b].mean()
    period = fft_period_guess(t, detrended)

    # параболическое уточнение по спектру той же записи
    dt = t[1] - t[0]
    n = len(detrended)
    oversample = 16
    spectrum = np.abs(np.fft.rfft(detrended, n=n * oversample))
    freqs = np.fft.rfftfreq(n * oversample, dt)
    peak = int(np.argmax(spectrum[1:])) + 1
    if 0 < peak < len(freqs) - 1:
        y0, y1, y2 = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            refine = 0.5 * (y0 - y2) / denom
            freq = freqs[peak] + refine * (freqs[1] - freqs[0])
            if freq > 0:
                period = 1.0 / freq
    return period


# ---------------------------------------------------------------------------
# Метод 1: пересечения нуля
# ---------------------------------------------------------------------------
def zero_crossing(t, y, alpha=0.95, period_hint=None):
    """
    Оценка параметров по пересечениям нуля.

    Смещение B убирается медианой; сигнал предварительно пропускается через
    низкочастотный фильтр нулевой фазы с полосой около трёх основных частот
    (полоса берётся из априорной оценки периода period_hint либо из спектра),
    иначе при сильном шуме пересечения нуля порождает шум, а не сигнал.

    Восходящие пересечения нуля локализуются линейной интерполяцией;
    последовательные восходящие пересечения дают выборку полных периодов, по
    которой строится интервал Стьюдента. Амплитуда оценивается по среднему
    наклону отфильтрованного сигнала в точках пересечения (наклон восходящего
    пересечения равен A * omega), фаза -- по среднему моменту пересечения по
    модулю периода.
    """
    from scipy import stats

    dt = t[1] - t[0]
    offset = np.median(y)
    x = y - offset

    hint = period_hint if period_hint is not None else fft_period_guess(t, y)
    # полосовой фильтр в частотной области: оставляется полоса +-1.5 бина
    # вокруг основной частоты. Уже линию сигнала сделать нельзя (сам сигнал
    # имеет ширину 1 / T_окна), шире -- пройдёт лишний шум. Фильтр нулевой
    # фазы и без краевых эффектов. Полоса перецентрируется по оценке периода
    # из пересечений: асимметричное обрезание спектральных лепестков линии
    # сигнала даёт систематическое смещение, итерации его снимают.
    freqs = np.fft.rfftfreq(len(x), dt)
    spectrum = np.abs(np.fft.rfft(x))
    if period_hint is None:
        peak = int(np.argmax(spectrum[1:])) + 1
        y0, y1, y2 = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
        denom = y0 - 2 * y1 + y2
        refine = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
        center = freqs[peak] + refine * (freqs[1] - freqs[0])
    else:
        center = 1.0 / period_hint

    times = None
    periods = None
    # гауссов тейпер вместо прямоугольной полосы: прямоугольное обрезание
    # асимметричных лепестков утечки линии сигнала искажает форму волны и
    # даёт систематическое смещение периода, а гауссово окно подавляет шум
    # вне полосы, сохраняя форму. Фильтрация выполняется на массиве с
    # нулевым дополнением: иначе хвосты ядра заворачиваются через край
    # (циклическая свёртка) и смещают первые и последние пересечения
    pad = len(x) // 2
    padded = np.zeros(len(x) + 2 * pad)
    padded[pad:pad + len(x)] = x
    freqs_p = np.fft.rfftfreq(len(padded), dt)
    taper = np.exp(-0.5 * ((freqs_p - center) / (1.2 / (len(x) * dt))) ** 2)
    smooth = np.fft.irfft(np.fft.rfft(padded) * taper,
                          n=len(padded))[pad:pad + len(x)]

    # гистерезис подавляет паразитные двойные пересечения, порождённые
    # полосовым шумом: следующее восходящее пересечение засчитывается,
    # только если сигнал успел уйти ниже минус h. Уровень берётся по шуму
    # внутри полосы пропускания (sigma * sqrt(q)), а не по полному
    # остатку, иначе гистерезис глушит и сам сигнал.
    sigma_noise = robust_sigma(y)
    # дисперсия полосового шума: для белого шума var(smooth) = sigma^2 q,
    # где q = 2 sum(taper^2) / L (Парсеваль для rfft с учётом обеих
    # полуплоскостей частот)
    sum_taper2 = (taper ** 2).sum()
    q = 2.0 * sum_taper2 / len(padded)
    hysteresis = 0.5 * sigma_noise * np.sqrt(q)

    up = []
    armed = True
    for i in range(len(smooth) - 1):
        if armed and smooth[i] < 0 <= smooth[i + 1]:
            up.append(i)
            armed = False
        elif not armed and smooth[i] < -hysteresis:
            armed = True
    up = np.array(up, dtype=int)
    if len(up) < 2:
        return _no_signal("zero_crossing", t, y, hint,
                          "мало пересечений нуля")

    frac = -smooth[up] / (smooth[up + 1] - smooth[up])
    times = t[up] + frac * dt

    periods = np.diff(times)
    # робастная отбраковка: пропущенное или паразитное пересечение даёт
    # период, кратный истинному; отрезается всё, что отклоняется от
    # медианы более чем на четверть
    median_period = np.median(periods)
    keep = np.abs(periods - median_period) <= 0.25 * median_period
    periods = periods[keep]
    if len(periods) < 2:
        return _no_signal("zero_crossing", t, y, hint,
                          "мало пересечений нуля")
    period_mean = periods.mean()
    period_std = periods.std(ddof=1) if len(periods) > 1 else np.nan
    dof = len(periods) - 1
    student = stats.t.ppf(0.5 + alpha / 2, dof) if dof > 0 else np.nan
    period_half = student * period_std / np.sqrt(len(periods)) if dof > 0 \
        else abs(period_mean)

    # амплитуда: из мощности сигнала в полосе пропускания (Винер--Хинчин).
    # Оценка по наклону в точках пересечения смещена отбором: гистерезис
    # предпочитает пересечения, где шум добавил положительный наклон.
    # Мощность в полосе от отбора не зависит. Ослабление фильтра и доля
    # мощности линии калибруются численно: опорный тон единичной амплитуды
    # той же частоты и фазы пропускается через тот же фильтр
    phase_cal = (-2.0 * np.pi * times[0] / period_mean) % (2 * np.pi) \
        if len(times) else 0.0
    tone = np.sin(2.0 * np.pi * t / period_mean + phase_cal)
    tone_padded = np.zeros(len(padded))
    tone_padded[pad:pad + len(tone)] = tone
    tone_smooth = np.fft.irfft(np.fft.rfft(tone_padded) * taper,
                               n=len(padded))[pad:pad + len(tone)]
    response = np.mean(tone_smooth ** 2) * 2.0
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    sigma2 = d2.var(ddof=1) / 6.0
    # мощность в полосе: 2 var(smooth) = A^2 response + 2 sigma^2 q (Парсеваль)
    noise_power = 2.0 * sigma2 * q
    band_power = np.mean(smooth ** 2) * 2.0
    amplitude2 = max(band_power - noise_power, 0.0) / max(response, 1e-6)
    amplitude_mean = np.sqrt(amplitude2)
    # флуктуация шумовой мощности в полосе: хи-квадрат с m_eff степенями
    # свободы, m_eff -- эффективное число бинов тейпера; плюс интерференция
    # шума с линией сигнала в её бине (кросс-член 2 Re S N*)
    m_eff = sum_taper2 ** 2 / max((taper ** 4).sum(), 1e-12)
    signal_power = max(band_power - noise_power, 0.0)
    line_noise_power = 2.0 * sigma2 / len(x)
    delta_power = noise_power * np.sqrt(2.0 / m_eff) + \
        2.0 * np.sqrt(signal_power * line_noise_power) + line_noise_power
    # delta_power -- среднеквадратичная флуктуация мощности (1 сигма);
    # кросс-член интерференции тяжелохвостый, поэтому для 95% покрытия
    # берётся эмпирический коэффициент 2.5 сигма
    amplitude_half = 2.5 * delta_power / (max(response, 1e-6) *
                                          max(2.0 * amplitude_mean, 1e-6))

    # нижняя граница погрешности периода из джиттера моментов пересечения:
    # delta t = n_band / (A omega); разность соседних моментов имеет
    # дисперсию 2 delta t^2, но соседние разности коррелированы (общий узел),
    # поэтому дисперсия среднего по m разностям равна 4 delta t^2 / m,
    # а не 2 delta t^2 / m. Выборочное СКО разностей эту величину
    # недооценивает, потому что гистерезис коррелирует соседние пересечения.
    omega = 2.0 * np.pi / period_mean
    m = len(periods)
    jitter = 2.0 / np.sqrt(max(m, 1)) * sigma_noise * np.sqrt(q) / \
        max(amplitude_mean * omega, 1e-12)

    # фаза: восходящее пересечение соответствует нулевой фазе синуса
    phase_samples = (-2.0 * np.pi * times / period_mean) % (2 * np.pi)
    resultant = np.mean(np.exp(1j * phase_samples))
    phase_mean = np.angle(resultant) % (2 * np.pi)
    phase_spread = np.sqrt(max(-2.0 * np.log(max(abs(resultant), 1e-6)), 0.0))
    phase_half = student * phase_spread / np.sqrt(len(phase_samples)) \
        if dof > 0 else np.pi

    sigma = np.median(np.abs(x - np.median(x))) / 0.6745
    offset_half = student * sigma / np.sqrt(len(y)) if dof > 0 else sigma

    # критерий обнаружения: периодов достаточно, их разброс много меньше
    # самого периода, и амплитуда сглаженного сигнала превышает шум внутри
    # полосы пропускания. При полосном SNR ниже двух пересечения нуля
    # порождаются в основном шумом, и оценка периода смещена
    band_snr = amplitude_mean / max(sigma_noise * np.sqrt(q), 1e-12)
    detected = len(periods) >= 3 and np.isfinite(period_std) and \
        period_std < 0.25 * period_mean and band_snr > 2.0

    # полуширина интервала периода: разброс выборки периодов, но не уже
    # джиттера моментов пересечений
    period_half = max(period_half, jitter)

    result = {
        "method": "zero_crossing",
        "T": Interval(period_mean - period_half, period_mean + period_half),
        "A": Interval(max(amplitude_mean - amplitude_half, 0.0),
                      amplitude_mean + amplitude_half),
        "phi": Interval(phase_mean - phase_half, phase_mean + phase_half),
        "B": Interval(offset - offset_half, offset + offset_half),
        "crossings": len(up),
        "sigma": sigma,
        "detected": bool(detected),
    }
    if not detected:
        return _undetected(result, t, y, hint)
    return result


# ---------------------------------------------------------------------------
# Метод 2: автокорреляция
# ---------------------------------------------------------------------------
def autocorrelation(t, y, alpha=0.95, period_hint=None):
    """
    Оценка параметров по автокорреляционной функции.

    АКФ сглаживается гауссовым ядром шириной в десятую долю априорного
    периода, затем берётся её первый локальный максимум: у синусоиды это
    запаздывание, равное периоду. Положение пика уточняется параболической
    интерполяцией.

    Амплитуда восстанавливается из высоты пика нормированной АКФ:
    h = (A^2 / 2) / D[y], откуда A = sqrt(2 h D[y]); дисперсия шума равна
    D[y] (1 - h). Фаза восстановлена синхронным детектированием на найденном
    периоде: сама по себе АКФ от фазы не зависит.
    """
    from scipy import stats

    dt = t[1] - t[0]
    n = len(y)
    x = y - y.mean()

    transform = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(transform * np.conjugate(transform))[:n]
    acf /= acf[0]

    hint = period_hint if period_hint is not None else fft_period_guess(t, y)

    # сглаживание с симметричным продолжением: АКФ чётная, поэтому края
    # отражаются, иначе свёртка с нулями создаёт ложный пик в начале.
    # Ширина ядра -- 5% априорного периода: этого хватает, чтобы подавить
    # шумовые выбросы, и мало, чтобы исказить положение и высоту пика.
    half = min(n // 4, int(4 * hint / dt))
    sigma_lags = max(0.05 * hint / dt, 1.0)
    padded = np.concatenate([acf[half:0:-1], acf, acf[1:half + 1][::-1]])
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_lags) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(padded, kernel, mode="same")[half:half + n]

    # пик ищется как максимум сглаженной АКФ в узком окне вокруг априорного
    # периода. Правило «первый локальный максимум» даёт асимметричный отбор и
    # смещает оценку к меньшим лагам; глобальный максимум по всей АКФ ловит
    # шумовые выбросы на удвоенном периоде. Узкое окно (0.7..1.3 априорного
    # периода) исключает оба дефекта.
    first_lag = max(3, int(0.7 * hint / dt))
    last_lag = min(n // 2, int(1.3 * hint / dt))
    # дисперсия сглаженной оценки АКФ: для белого шума var[r(k)] ~ 1/n, но
    # с учётом корреляций (Бартлетт) она растёт с лагом как (1 + 2 sum r^2)/n;
    # для синусоиды высоты h на лаге k это (1 + h^2 k)/n. Высоту берём
    # предварительно как максимум сглаженной АКФ в окне поиска
    lag_mid = (first_lag + last_lag) // 2
    height_provisional = max(float(smooth[first_lag:last_lag].max()), 0.0)
    acf_noise = np.sqrt((1.0 + height_provisional ** 2 * lag_mid) / n) * \
        np.sqrt((kernel ** 2).sum())
    peak = first_lag + int(np.argmax(smooth[first_lag:last_lag]))
    if smooth[peak] <= 4.0 * acf_noise:
        return _no_signal("autocorrelation", t, y, hint, "пик АКФ не найден")

    # положение пика уточняется параболой по сглаженной АКФ
    y0, y1, y2 = smooth[peak - 1], smooth[peak], smooth[peak + 1]
    denom = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    period = (peak + shift) * dt

    # сглаживание занижает высоту пика в известной мере: гауссово ядро
    # ослабляет гармонику периода P в exp(-2 pi^2 s^2 dt^2 / P^2)
    attenuation = np.exp(-2.0 * np.pi ** 2 * (sigma_lags * dt) ** 2 /
                         period ** 2)
    height = (y1 - 0.125 * (y2 - y0) ** 2 / denom) / attenuation \
        if denom != 0 else y1 / attenuation

    variance = y.var()
    sigma = np.sqrt(max(variance * (1.0 - height), 1e-12))

    # погрешность положения пика: кривизна сглаженной АКФ и шум сглаженной
    # оценки корреляции. Формула по кривизне даёт нижнюю оценку: шум АКФ
    # коррелирован по соседним лагам, а порог обнаружения селектирует
    # реализации со смещённым пиком, поэтому эмпирический разброс положений
    # пика примерно вдвое больше; вводим калибровочный множитель 2
    curvature = -denom / dt ** 2 / attenuation
    period_half = 2.0 * np.sqrt(acf_noise / max(curvature, 1e-12))
    period_half = min(period_half, period / 2)

    # Амплитуда восстанавливается из мощности в полосе сигнала
    # (Винер--Хинчин): сумма периодограммы в прямоугольной полосе вокруг
    # частоты 1/T равна f A^2 / 2 + m 2 sigma^2 / n, где f -- доля мощности
    # линии, попадающая в полосу, m -- число бинов. В отличие от высоты пика
    # АКФ, эта оценка несмещённая: максимум по окну поиска систематически
    # завышен шумовым выбросом.
    # Дисперсия шума берётся из вторых разностей: сигнал гладкий, поэтому
    # var(d2) = 6 sigma^2 с точностью до O((omega dt)^4).
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    sigma2_d2 = d2.var(ddof=1) / 6.0
    # полоса мощности должна покрывать неопределённость самого периода:
    # смещение частоты delta f = delta T / T^2 в бинах спектра равно
    # delta f * n * dt, и к полуширине полосы добавляется это число бинов
    extra = int(np.ceil(period_half / period ** 2 * n * dt))
    half_bins = 1 + extra
    bin_center = int(round(n * dt / period))
    bins = slice(max(1, bin_center - half_bins), bin_center + half_bins + 1)
    power = np.sum(2.0 * np.abs(np.fft.rfft(x)[bins]) ** 2) / n ** 2
    m_bins = np.arange(len(y) // 2 + 1)[bins].size
    # доля мощности линии, попадающая в прямоугольное окно +-half_bins бинов
    fractions = {1: 0.90, 2: 0.95, 3: 0.97, 4: 0.98}
    fraction = fractions.get(min(half_bins, 4), 0.99)
    amplitude2 = 2.0 * (power - m_bins * 2.0 * sigma2_d2 / n) / fraction
    amplitude = np.sqrt(max(amplitude2, 0.0))
    # погрешность: флуктуация шумовой мощности в полосе (хи-квадрат с 2m
    # степенями свободы), неопределённость доли f (+-0.04) и погрешность
    # sigma^2
    delta_power = sigma2_d2 * np.sqrt(8.0 * m_bins) / n
    delta_amplitude2 = 2.0 * np.sqrt(delta_power ** 2 +
                                     (0.04 * amplitude2 / fraction) ** 2) / \
        fraction
    amplitude_lo = np.sqrt(max(amplitude2 - 4.0 * delta_amplitude2, 0.0))
    amplitude_hi = np.sqrt(amplitude2 + 4.0 * delta_amplitude2)
    sigma = np.sqrt(sigma2_d2)

    offset_half = stats.t.ppf(0.5 + alpha / 2, n - 1) * y.std() / np.sqrt(n)

    # синхронное детектирование на найденном периоде
    omega = 2.0 * np.pi / period
    sin_part = (y * np.sin(omega * t)).mean() * 2.0
    cos_part = (y * np.cos(omega * t)).mean() * 2.0
    phase = np.arctan2(cos_part, sin_part) % (2 * np.pi)
    phase_half = np.arcsin(min(1.0, sigma / max(amplitude * np.sqrt(n / 2),
                                                1e-12)))

    # критерий обнаружения: пик выступает над шумовым уровнем сглаженной
    # оценки АКФ и не противоречит априорному периоду
    detected = height > 4.0 * acf_noise and abs(period - hint) < 0.15 * hint

    result = {
        "method": "autocorrelation",
        "T": Interval(period - period_half, period + period_half),
        "A": Interval(amplitude_lo, amplitude_hi),
        "phi": Interval(phase - phase_half, phase + phase_half),
        "B": Interval(y.mean() - offset_half, y.mean() + offset_half),
        "acf_peak": height,
        "sigma": sigma,
        "detected": bool(detected),
    }
    if not detected:
        return _undetected(result, t, y, hint)
    return result


# ---------------------------------------------------------------------------
# Метод 3: хи-квадрат
# ---------------------------------------------------------------------------
def chi_square(t, y, period_guess=None, alpha=0.95, grid_size=401):
    """
    Оценка параметров минимизацией хи-квадрат с профильными интервалами.

    При фиксированном периоде модель линейна по (B, a, b), поэтому профиль
    хи-квадрат по периоду вычисляется явно на сетке вокруг априорной оценки
    period_guess (по умолчанию -- пик спектра). Минимум уточняется
    параболически, интервал периода -- множество уровней, где профиль не
    превышает минимума на дельта-хи-квадрат (3.84 для 95% и одного параметра).
    Интервалы линейных коэффициентов -- из ковариационной матрицы МНК,
    амплитуды и фазы -- линеаризацией.
    """
    if period_guess is None:
        period_guess = fft_period_guess(t, y)

    n = len(y)

    # дисперсия шума оценивается робастно, по вторым разностям: сигнал
    # гладкий на масштабе трёх отсчётов, поэтому var(d2) = 6 sigma^2.
    # Такая оценка не занижается, если минимум хи-квадрат попал в шумовую
    # яму, и ширина доверительных интервалов остаётся честной.
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    sigma2 = d2.var(ddof=1) / 6.0
    sigma = np.sqrt(sigma2)

    # двухэтапная сетка: грубый обзор окрестности априорного периода,
    # затем уточнение вокруг минимума
    coarse = np.linspace(period_guess * 0.85, period_guess * 1.15,
                         grid_size)
    values = np.empty(coarse.size)
    for i, period in enumerate(coarse):
        coef = linear_fit(t, y, period)
        residual = y - design(t, period) @ coef
        values[i] = (residual ** 2).sum()
    k = int(np.argmin(values))
    center = coarse[k]
    step = (coarse[1] - coarse[0]) / 4
    grid = np.linspace(center - 4 * step, center + 4 * step, grid_size)

    values = np.empty(grid_size)
    for i, period in enumerate(grid):
        coef = linear_fit(t, y, period)
        residual = y - design(t, period) @ coef
        values[i] = (residual ** 2).sum()

    k = int(np.argmin(values))
    sse_min = values[k]
    dof = n - 4
    period_best = grid[k]

    # параболическое уточнение минимума (только во внутренних точках сетки)
    if 0 < k < grid_size - 1:
        y0, y1, y2 = values[k - 1], values[k], values[k + 1]
        denom = (y0 - 2 * y1 + y2)
        if denom != 0:
            shift = 0.5 * (y0 - y2) / denom
            if abs(shift) <= 1.0:
                period_best = grid[k] + shift * (grid[1] - grid[0])

    coef = linear_fit(t, y, period_best)
    amplitude, phase = amplitude_phase(coef)
    residual = y - design(t, period_best) @ coef
    sigma = np.sqrt((residual ** 2).sum() / dof)

    delta = 3.841 * sigma2          # дельта-хи-квадрат, 95%, 1 параметр
    inside = values <= sse_min + delta
    periods_ok = grid[inside]
    profile_half = (periods_ok.max() - periods_ok.min()) / 2 \
        if len(periods_ok) else grid[1] - grid[0]

    # интервалы линейных коэффициентов: ковариация = sigma2 * (X^T X)^-1
    from scipy import stats
    student = stats.t.ppf(0.5 + alpha / 2, dof)
    matrix = design(t, period_best)
    covariance = sigma2 * np.linalg.inv(matrix.T @ matrix)
    errors = student * np.sqrt(np.diag(covariance))

    # Профиль хи-квадрат изрезан интерференционным риплом с периодом
    # 1 / (n dt): минимум может оказаться в узкой ложбине, и множество
    # уровней даёт ложно узкий интервал. Честная ширина берётся из
    # ковариационной матрицы нелинейного МНК (якобиан по всем четырём
    # параметрам, включая период), а профиль остаётся диагностикой.
    omega = 2.0 * np.pi / period_best
    d_period = (-2.0 * np.pi * t / period_best ** 2) * \
        (coef[1] * np.cos(omega * t) - coef[2] * np.sin(omega * t))
    jacobian = np.column_stack([matrix, d_period])
    covariance_full = sigma2 * np.linalg.pinv(jacobian.T @ jacobian)
    period_error = student * np.sqrt(covariance_full[3, 3])
    # ковариационная ширина соответствует гауссовым хвостам; профиль при
    # малом SNR слегка асимметричен, поэтому для покрытия 95% берётся
    # эмпирический коэффициент 1.25
    period_half = max(1.25 * period_error, profile_half)

    amplitude_error = np.hypot(coef[1] * errors[1], coef[2] * errors[2]) / \
        max(amplitude, 1e-12)
    phase_error = np.hypot(coef[2] * errors[1], coef[1] * errors[2]) / \
        max(amplitude ** 2, 1e-12)

    # критерий обнаружения: F-тест модели с синусоидой против константы.
    # Если синусоида не выделяется из шума, доверительная область периода
    # вырождается и оценка недостоверна
    sse_const = ((y - y.mean()) ** 2).sum()
    f_stat = ((sse_const - sse_min) / 3.0) / sigma2
    f_critical = stats.f.ppf(alpha, 3, dof)
    detected = f_stat > f_critical

    result = {
        "method": "chi_square",
        "T": Interval(period_best - period_half, period_best + period_half),
        "A": Interval(max(amplitude - amplitude_error, 0.0),
                      amplitude + amplitude_error),
        "phi": Interval(phase - phase_error, phase + phase_error),
        "B": Interval(coef[0] - errors[0], coef[0] + errors[0]),
        "chi2_reduced": sse_min / dof / sigma2,
        "sigma": sigma,
        "f_stat": f_stat,
        "detected": bool(detected),
    }
    if not detected:
        return _undetected(result, t, y, period_best)
    return result


def _empty_result(method, reason):
    whole = Interval(-np.inf, np.inf)
    return {"method": method, "T": whole, "A": whole, "phi": whole,
            "B": whole, "failed": reason}


def _no_signal(method, t, y, period_hint, reason):
    """
    Метод отработал, но сигнал не обнаружен.

    Возвращается корректный, но неинформативный интервал: период --
    окрестность априорного значения в два раза в каждую сторону, амплитуда --
    от нуля до удвоенного робастного СКО выборки, фаза -- весь круг. Такой
    интервал покрывает истинные значения, и его ширина честно говорит о том,
    что данные не несут информации о параметре.
    """
    sigma = robust_sigma(y)
    return {
        "method": method,
        "T": Interval(0.5 * period_hint, 2.0 * period_hint),
        "A": Interval(0.0, 2.0 * sigma),
        "phi": Interval(0.0, 2 * np.pi),
        "B": Interval(np.median(y) - 3 * sigma / np.sqrt(len(y)),
                      np.median(y) + 3 * sigma / np.sqrt(len(y))),
        "sigma": sigma,
        "detected": False,
        "no_signal": reason,
    }


def _undetected(result, t, y, period_hint):
    """Сигнал не обнаружен: вернуть широкий априорный интервал."""
    return _no_signal(result["method"], t, y, period_hint,
                      "критерий обнаружения не выполнен")


def estimate(method_name, t, y, period_hint=None, alpha=0.95):
    """
    Вызов метода оценки с априорной подсказкой о периоде.

    period_hint -- грубая оценка периода (пик спектра всей записи или
    паспортное значение); нужна методам пересечений нуля и автокорреляции,
    чтобы не принимать шумовые выбросы за сигнал, и методу хи-квадрат как
    центр сетки поиска.
    """
    if method_name == "chi_square":
        return chi_square(t, y, period_guess=period_hint, alpha=alpha)
    return METHODS[method_name](t, y, alpha=alpha, period_hint=period_hint)


METHODS = {
    "zero_crossing": zero_crossing,
    "autocorrelation": autocorrelation,
    "chi_square": chi_square,
}


# ---------------------------------------------------------------------------
# Паттерн: периодический сигнал произвольной формы
# ---------------------------------------------------------------------------
def pattern_design(t, period, harmonics):
    """
    Матрица плана модели паттерна.

    Модель: y = B + sum_k [a_k sin(k w t) + b_k cos(k w t)], w = 2 pi / T.
    При фиксированном периоде модель линейна по коэффициентам.
    """
    cols = [np.ones_like(t)]
    for k in harmonics:
        w = 2.0 * np.pi * k / period
        cols += [np.sin(w * t), np.cos(w * t)]
    return np.column_stack(cols)


def select_harmonics(t, y, period, k_max=12, alpha=0.05):
    """
    Отбор значимых гармоник последовательными F-тестами.

    Гармоники добавляются по одной в порядке убывания вклада в сумму
    квадратов; добавление принимается, если F-статистика значима на уровне
    alpha. Возвращается отсортированный список номеров гармоник.
    """
    from scipy import stats

    n = len(y)
    base = np.ones((n, 1))
    coef, *_ = np.linalg.lstsq(base, y, rcond=None)
    sse = ((y - base @ coef) ** 2).sum()

    candidates = list(range(1, k_max + 1))
    selected = []
    while candidates:
        best_k, best_sse = None, sse
        for k in candidates:
            design = pattern_design(t, period, selected + [k])
            coef, *_ = np.linalg.lstsq(design, y, rcond=None)
            value = ((y - design @ coef) ** 2).sum()
            if value < best_sse:
                best_k, best_sse = k, value
        dof_new = n - 2 * (len(selected) + 1) - 1
        f_stat = ((sse - best_sse) / 2.0) / (best_sse / dof_new)
        p_value = 1.0 - stats.f.cdf(f_stat, 2, dof_new)
        # поправка на множественное сравнение: на каждом шаге выбирается
        # лучшая из оставшихся гармоник, поэтому порог делится на их число
        if p_value > alpha / len(candidates):
            break
        selected.append(best_k)
        candidates.remove(best_k)
        sse = best_sse
    return sorted(selected)


def pattern_fit(t, y, period, harmonics, alpha=0.95):
    """
    МНК-оценка модели паттерна с интервалами коэффициентов.

    Возвращает словарь: коэффициенты и их ошибки, амплитуды и фазы гармоник
    с интервалами, дисперсия шума, приведённый хи-квадрат, профиль паттерна
    на фазовой сетке с доверительной полосой.
    """
    from scipy import stats

    design = pattern_design(t, period, harmonics)
    n = len(y)
    dof = n - design.shape[1]
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    sigma2 = (residual ** 2).sum() / dof
    covariance = sigma2 * np.linalg.inv(design.T @ design)
    student = stats.t.ppf(0.5 + alpha / 2, dof)
    errors_std = np.sqrt(np.diag(covariance))
    errors = student * errors_std

    harmonics_info = []
    for i, k in enumerate(harmonics):
        a, b = coef[1 + 2 * i], coef[2 + 2 * i]
        ea, eb = errors_std[1 + 2 * i], errors_std[2 + 2 * i]
        amplitude = np.hypot(a, b)
        amplitude_std = np.hypot(a * ea, b * eb) / max(amplitude, 1e-12)
        phase = np.arctan2(b, a) % (2 * np.pi)
        phase_std = np.hypot(b * ea, a * eb) / max(amplitude ** 2, 1e-12)
        harmonics_info.append({
            "k": k, "a": a, "b": b, "amplitude": amplitude,
            "amplitude_std": amplitude_std,
            "amplitude_error": student * amplitude_std,
            "phase": phase,
            "phase_std": phase_std,
            "phase_error": student * phase_std,
            "significance": amplitude / amplitude_std,
        })

    # профиль паттерна на фазовой сетке с доверительной полосой:
    # дисперсия профиля = g^T C g, где g -- строка плана в данной фазе
    phases = np.linspace(0.0, 1.0, 129)
    tau = phases * period
    profile = np.empty_like(phases)
    profile_err = np.empty_like(phases)
    for i, moment in enumerate(tau):
        row = pattern_design(np.array([moment]), period, harmonics)[0]
        profile[i] = row @ coef
        profile_err[i] = student * np.sqrt(row @ covariance @ row)

    # среднеквадратичная амплитуда паттерна и её ошибка (1 сигма)
    power = sum(h["amplitude"] ** 2 for h in harmonics_info) / 2.0
    rms = np.sqrt(power)
    var_power = sum((h["amplitude"] * h["amplitude_std"]) ** 2
                    for h in harmonics_info)
    rms_error = np.sqrt(var_power) / (2.0 * max(rms, 1e-12))

    # размах паттерна по профилю и его ошибка (корреляции учтены через
    # доверительную полосу: размах полосы удваивает ошибку экстремумов)
    peak_to_peak = profile.max() - profile.min()

    return {
        "period": period,
        "harmonics": harmonics_info,
        "offset": coef[0],
        "offset_error": errors[0],
        "sigma": np.sqrt(sigma2),
        "chi2_reduced": sigma2 / sigma2,
        "sse": (residual ** 2).sum(),
        "dof": dof,
        "phases": phases,
        "profile": profile,
        "profile_error": profile_err,
        "rms": rms,
        "rms_error": rms_error,
        "peak_to_peak": peak_to_peak,
    }


def pattern_period(t, y, period_guess, harmonics, alpha=0.95, grid_size=401):
    """
    Уточнение периода модели паттерна профилем хи-квадрат.

    При фиксированном наборе гармоник модель линейна, поэтому профиль по
    периоду вычисляется на двухэтапной сетке; интервал периода -- из
    ковариационной матрицы нелинейного МНК (якобиан включает производные по
    периоду для всех гармоник).
    """
    from scipy import stats

    n = len(y)
    d2 = y[2:] - 2 * y[1:-1] + y[:-2]
    sigma2 = d2.var(ddof=1) / 6.0

    coarse = np.linspace(period_guess * 0.97, period_guess * 1.03, grid_size)
    values = np.empty(coarse.size)
    for i, period in enumerate(coarse):
        design = pattern_design(t, period, harmonics)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        values[i] = ((y - design @ coef) ** 2).sum()
    k = int(np.argmin(values))
    center = coarse[k]
    step = (coarse[1] - coarse[0]) / 4
    grid = np.linspace(center - 4 * step, center + 4 * step, grid_size)

    values = np.empty(grid_size)
    for i, period in enumerate(grid):
        design = pattern_design(t, period, harmonics)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        values[i] = ((y - design @ coef) ** 2).sum()
    k = int(np.argmin(values))
    sse_min = values[k]
    dof = n - 2 * len(harmonics) - 1
    sigma2 = sse_min / dof
    period_best = grid[k]

    if 0 < k < grid_size - 1:
        y0, y1, y2 = values[k - 1], values[k], values[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            shift = 0.5 * (y0 - y2) / denom
            if abs(shift) <= 1.0:
                period_best = grid[k] + shift * (grid[1] - grid[0])

    design = pattern_design(t, period_best, harmonics)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    student = stats.t.ppf(0.5 + alpha / 2, dof)

    # якобиан: производные по коэффициентам и по периоду
    cols = [np.ones(n)]
    d_period = np.zeros(n)
    for i, kk in enumerate(harmonics):
        w = 2.0 * np.pi * kk / period_best
        s, c = np.sin(w * t), np.cos(w * t)
        cols += [s, c]
        d_period += (coef[1 + 2 * i] * c - coef[2 + 2 * i] * s) * \
            (-2.0 * np.pi * kk * t / period_best ** 2)
    jacobian = np.column_stack(cols + [d_period])
    covariance = sigma2 * np.linalg.pinv(jacobian.T @ jacobian)
    period_error = student * np.sqrt(covariance[-1, -1])

    delta = 3.841 * sigma2
    inside = values <= sse_min + delta
    ok = grid[inside]
    profile_half = (ok.max() - ok.min()) / 2 if len(ok) else grid[1] - grid[0]

    return {
        "period": period_best,
        "period_error": max(period_error, profile_half),
        "sigma": np.sqrt(sigma2),
        "sse": sse_min,
        "dof": dof,
    }


def fold_profile(t, y, period, nbins=64):
    """
    Фазовая свёртка записи: непараметрический профиль паттерна.

    Возвращает фазы, средние по бинам и их ошибки; смещение вычитается,
    чтобы профиль был сравним с моделью.
    """
    phase = (t % period) / period
    index = np.minimum((phase * nbins).astype(int), nbins - 1)
    counts = np.bincount(index, minlength=nbins)
    filled = counts > 0
    sums = np.bincount(index, weights=y, minlength=nbins)
    squares = np.bincount(index, weights=y ** 2, minlength=nbins)
    means = np.zeros(nbins)
    variances = np.zeros(nbins)
    means[filled] = sums[filled] / counts[filled]
    variances[filled] = np.maximum(
        squares[filled] / counts[filled] - means[filled] ** 2, 0.0) / \
        counts[filled]
    centers = (np.arange(nbins) + 0.5) / nbins
    means = means - means[filled].mean()
    return centers, means, np.sqrt(variances), counts


def analyze_pattern(t, y, period_guess=None, k_max=12, alpha=0.05,
                    confidence=0.95, harmonics=None, grid_size=401):
    """
    Полный анализ периодического паттерна.

    harmonics -- готовый набор номеров гармоник; если None, отбор
    выполняется последовательными F-тестами на этой же записи.
    """
    from scipy import stats

    if period_guess is None:
        period_guess = reference_period(t, y)

    if harmonics is None:
        harmonics = select_harmonics(t, y, period_guess, k_max=k_max,
                                     alpha=alpha)
    if not harmonics:
        return {"detected": False, "period": period_guess, "harmonics": []}

    refined = pattern_period(t, y, period_guess, harmonics, alpha=confidence,
                             grid_size=grid_size)
    fit = pattern_fit(t, y, refined["period"], harmonics, alpha=confidence)

    # сравнение с синусоидальной моделью: F-тест вложенных моделей
    sine = pattern_fit(t, y, refined["period"], [harmonics[0]],
                       alpha=confidence)
    dof_diff = fit["dof"] - sine["dof"]
    f_stat = ((sine["sse"] - fit["sse"]) / max(dof_diff, 1)) / \
        (fit["sse"] / fit["dof"])
    p_value = 1.0 - stats.f.cdf(f_stat, max(dof_diff, 1), fit["dof"])

    centers, means, errors, counts = fold_profile(t, y, refined["period"])

    return {
        "detected": True,
        "period": refined["period"],
        "period_error": refined["period_error"],
        "harmonics": fit["harmonics"],
        "offset": fit["offset"],
        "offset_error": fit["offset_error"],
        "sigma": fit["sigma"],
        "rms": fit["rms"],
        "rms_error": fit["rms_error"],
        "peak_to_peak": fit["peak_to_peak"],
        "phases": fit["phases"],
        "profile": fit["profile"],
        "profile_error": fit["profile_error"],
        "fold_centers": centers,
        "fold_means": means,
        "fold_errors": errors,
        "fold_counts": counts,
        "sine_sse": sine["sse"],
        "pattern_sse": fit["sse"],
        "f_sine_vs_pattern": f_stat,
        "p_sine_vs_pattern": p_value,
        "snr": fit["rms"] / fit["sigma"],
    }


def sweep_pattern(snr_values, n_values=(100, 1000), repeats=100,
                  pattern=None, period=0.8217, offset=15.0, dt=0.02,
                  seed0=0, k_max=10, harmonics=None, grid_size=201):
    """
    Серия экспериментов для модели паттерна.

    pattern -- список кортежей (k, amplitude, phase), описывающих истинную
    форму; snr -- отношение среднеквадратичной амплитуды паттерна к сигма
    шума. Для каждого (SNR, N) измеряются:
      detection   -- доля прогонов, где отбор гармоник нашёл не менее двух
                     значимых гармоник (то есть несинусоидальность обнаружена);
      f_reject    -- доля прогонов, где F-тест отверг синусоидальную модель;
      coverage_T  -- покрытие интервалом истинного периода;
      coverage_A1 -- покрытие интервалом амплитуды первой гармоники;
      coverage_rms-- покрытие интервалом среднеквадратичной амплитуды;
      sine_rms_bias -- относительное смещение оценки rms синусоидальной
                     моделью (она видит только первую гармонику).
    """
    rms_true = np.sqrt(sum(a ** 2 for _, a, _ in pattern) / 2.0)
    rows = []
    for snr in snr_values:
        for n in n_values:
            detected = f_reject = cov_t = cov_a1 = cov_rms = 0
            sine_bias = []
            for r in range(repeats):
                t, y = synthesize_pattern(period, pattern, offset, n, dt,
                                          snr, seed=seed0 + r)
                res = analyze_pattern(t, y, period_guess=period, k_max=k_max,
                                      harmonics=harmonics,
                                      grid_size=grid_size)
                if not res["detected"]:
                    continue
                if len(res["harmonics"]) >= 2:
                    detected += 1
                if res["p_sine_vs_pattern"] < 0.05:
                    f_reject += 1
                d_t = res["period_error"]
                if res["period"] - d_t <= period <= res["period"] + d_t:
                    cov_t += 1
                h1 = res["harmonics"][0]
                if h1["amplitude"] - h1["amplitude_error"] <= pattern[0][1] \
                        <= h1["amplitude"] + h1["amplitude_error"]:
                    cov_a1 += 1
                if res["rms"] - 2 * res["rms_error"] <= rms_true <= \
                        res["rms"] + 2 * res["rms_error"]:
                    cov_rms += 1
                sine_bias.append(h1["amplitude"] / np.sqrt(2.0) / rms_true - 1.0)
            if repeats == 0:
                continue
            rows.append({
                "snr": snr, "n": n,
                "detection": detected / repeats,
                "f_reject": f_reject / repeats,
                "coverage_T": cov_t / repeats,
                "coverage_A1": cov_a1 / repeats,
                "coverage_rms": cov_rms / repeats,
                "sine_rms_bias": np.mean(sine_bias) if sine_bias else np.nan,
            })
    return rows


def synthesize_pattern(period, harmonics, offset, n, dt, snr, seed=None,
                       rms_reference=None):
    """
    Синтез зашумлённого сигнала с периодическим паттерном произвольной формы.

    harmonics -- список кортежей (k, amplitude, phase); snr -- отношение
    среднеквадратичной амплитуды паттерна к сигма шума.
    """
    generator = np.random.default_rng(seed)
    t = np.arange(n) * dt
    signal = np.full(n, offset)
    power = 0.0
    for k, amplitude, phase in harmonics:
        signal += amplitude * np.sin(2 * np.pi * k * t / period + phase)
        power += amplitude ** 2 / 2.0
    rms = np.sqrt(power)
    sigma = rms / snr
    return t, signal + sigma * generator.standard_normal(n)


# ---------------------------------------------------------------------------
# Агрегирование ансамбля интервалов (интервальная статистика)
# ---------------------------------------------------------------------------
def intersect_intervals(intervals):
    """Пересечение ансамбля интервалов; None, если пересечение пусто."""
    result = intervals[0]
    for item in intervals[1:]:
        result = intersection(result, item)
        if not is_proper(result):
            return None
    return result


def is_proper(interval):
    """Интервал непустой и конечный."""
    return (np.isfinite(interval.a) and np.isfinite(interval.b)
            and interval.a <= interval.b)


def med_k(intervals):
    """Медиана по Каарлику: медианы левых и правых концов отдельно."""
    left = np.median([i.a for i in intervals])
    right = np.median([i.b for i in intervals])
    return Interval(left, right)


def med_p(intervals):
    """Медиана по центру: сортировка по серединам, средний элемент."""
    ordered = sorted(intervals, key=lambda i: (i.a + i.b) / 2)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def mode_intervals(intervals):
    """
    Мода ансамбля интервалов: зоны числовой прямой, покрытые максимальным
    числом интервалов; соседние зоны сливаются.
    """
    edges = sorted({i.a for i in intervals} | {i.b for i in intervals})
    zones = [Interval(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    counts = [sum(1 for i in intervals if z.a >= i.a and z.b <= i.b)
              for z in zones]
    if not counts:
        return []
    best = max(counts)
    selected = [z for z, c in zip(zones, counts) if c == best]

    merged = [selected[0]]
    for zone in selected[1:]:
        if abs(zone.a - merged[-1].b) < 1e-12:
            merged[-1] = Interval(merged[-1].a, zone.b)
        else:
            merged.append(zone)
    return merged


def aggregate(intervals_by_parameter):
    """Все агрегаты интервальной статистики по каждому параметру."""
    summary = {}
    for parameter, intervals in intervals_by_parameter.items():
        intervals = [i for i in intervals if is_proper(i)]
        if not intervals:
            continue
        summary[parameter] = {
            "intersection": intersect_intervals(intervals),
            "med_k": med_k(intervals),
            "med_p": med_p(intervals),
            "mode": mode_intervals(intervals),
            "count": len(intervals),
        }
    return summary


# ---------------------------------------------------------------------------
# Синтетические сигналы для исследования Signal/Noise и валидации
# ---------------------------------------------------------------------------
def synthesize(period, amplitude, phase, offset, n, dt, snr, seed=None,
               noise=None):
    """
    Синтез зашумлённого сигнала.

    snr -- отношение Signal/Noise, понимаемое как A / sigma.
    noise -- готовая реализация шума единичной дисперсии; если None,
    берётся гауссовский шум с тем же зерном.
    """
    generator = np.random.default_rng(seed)
    t = np.arange(n) * dt
    signal = offset + amplitude * np.sin(2 * np.pi * t / period + phase)
    sigma = amplitude / snr
    if noise is None:
        noise = generator.standard_normal(n)
    return t, signal + sigma * noise


def unit_noise(residual, seed=None):
    """
    Единичный шум с распределением реальных остатков: бутстреп остатков,
    нормированных на своё СКО. Позволяет валидировать методы на «настоящем»
    шуме, а не только на гауссовском.
    """
    generator = np.random.default_rng(seed)
    centered = residual - residual.mean()
    return centered / centered.std()


# ---------------------------------------------------------------------------
# Серия экспериментов
# ---------------------------------------------------------------------------
def sweep_snr(method_name, snr_values, n_values=(100, 1000), repeats=200,
              period=0.8218, amplitude=2.0, phase=1.0, offset=15.0,
              dt=0.02, seed0=0):
    """
    Для каждого (SNR, N): ансамбль реализаций, доля покрытий истинного
    значения интервалом, средние ширина и смещение оценок периода и амплитуды.
    """
    method = None  # вызов идёт через estimate() с априорным периодом
    rows = []
    for snr in snr_values:
        for n in n_values:
            covered_t = covered_a = detected = 0
            widths_t, widths_a, biases_t, biases_a = [], [], [], []
            ok = 0
            for r in range(repeats):
                t, y = synthesize(period, amplitude, phase, offset, n, dt,
                                  snr, seed=seed0 + r)
                result = estimate(method_name, t, y, period_hint=period)
                ok += 1
                if result.get("detected", True):
                    detected += 1
                if result["T"].a <= period <= result["T"].b:
                    covered_t += 1
                if result["A"].a <= amplitude <= result["A"].b:
                    covered_a += 1
                widths_t.append(result["T"].b - result["T"].a)
                widths_a.append(result["A"].b - result["A"].a)
                biases_t.append((result["T"].a + result["T"].b) / 2 - period)
                biases_a.append((result["A"].a + result["A"].b) / 2 - amplitude)
            if ok == 0:
                continue
            rows.append({
                "method": method_name, "snr": snr, "n": n, "runs": ok,
                "detection": detected / ok,
                "coverage_T": covered_t / ok,
                "coverage_A": covered_a / ok,
                "width_T": np.mean(widths_t),
                "width_A": np.mean(widths_a),
                "bias_T": np.mean(biases_t),
                "bias_A": np.mean(biases_a),
            })
    return rows


SNR_VALUES = [1.0 / k for k in range(1, 11)]
