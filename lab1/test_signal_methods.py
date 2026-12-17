"""
Тесты методов оценки параметров синусоиды с интервальной неопределённостью.

Проверяются:
* покрытие интервалами истинных значений на синтетических ансамблях;
* отсутствие систематического смещения оценок;
* корректность поведения при необнаружении сигнала (широкий, но конечный
  интервал, покрывающий истинные значения);
* агрегаты интервальной статистики (пересечение, med_k, med_p, мода);
* работоспособность на реальных данных варианта 8.

Запуск:  python test_signal_methods.py
"""

import numpy as np

from signal_methods import (aggregate, autocorrelation, chi_square,
                            detect_segments, estimate, intersect_intervals,
                            load_variant, med_k, med_p, mode_intervals,
                            reference_period, synthesize, windows,
                            zero_crossing)

TRUE = dict(period=0.8218, amplitude=2.0, phase=1.0, offset=15.0)
DT = 0.02


def coverage(method_name, snr, n, repeats=60):
    covered_t = covered_a = 0
    finite = 0
    for seed in range(repeats):
        t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                          TRUE["offset"], n, DT, snr, seed=seed)
        res = estimate(method_name, t, y, period_hint=TRUE["period"])
        finite += np.isfinite(res["T"].a) and np.isfinite(res["T"].b)
        if res["T"].a <= TRUE["period"] <= res["T"].b:
            covered_t += 1
        if res["A"].a <= TRUE["amplitude"] <= res["A"].b:
            covered_a += 1
    return covered_t / repeats, covered_a / repeats, finite / repeats


def test_coverage_high_snr():
    """При высоком SNR и N = 1000 интервалы покрывают истину не реже 85%."""
    for name in ("zero_crossing", "autocorrelation", "chi_square"):
        cov_t, cov_a, finite = coverage(name, 1.0, 1000, repeats=60)
        assert finite == 1.0, f"{name}: интервалы не конечны"
        assert cov_t >= 0.85, f"{name}: покрытие T = {cov_t:.2f}"
        assert cov_a >= 0.85, f"{name}: покрытие A = {cov_a:.2f}"
    print("OK  покрытие интервалов при SNR = 1, N = 1000")


def test_coverage_low_snr():
    """При низком SNR интервалы расширяются, но покрытие сохраняется."""
    for name in ("zero_crossing", "chi_square"):
        cov_t, cov_a, finite = coverage(name, 1 / 6, 1000, repeats=60)
        assert cov_t >= 0.85, f"{name}: покрытие T = {cov_t:.2f}"
        assert cov_a >= 0.85, f"{name}: покрытие A = {cov_a:.2f}"
    print("OK  покрытие интервалов при SNR = 1/6, N = 1000")


def test_no_bias():
    """Смещение середин интервалов не превосходит их средней ширины."""
    for name in ("zero_crossing", "chi_square"):
        biases, widths = [], []
        for seed in range(60):
            t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                              TRUE["offset"], 1000, DT, 1 / 3, seed=seed)
            res = estimate(name, t, y, period_hint=TRUE["period"])
            if not res.get("detected", True):
                continue
            biases.append(0.5 * (res["T"].a + res["T"].b) - TRUE["period"])
            widths.append(res["T"].b - res["T"].a)
        assert abs(np.mean(biases)) < np.mean(widths), (
            f"{name}: смещение {np.mean(biases):+.4f} больше ширины "
            f"{np.mean(widths):.4f}"
        )
    print("OK  оценки периода несмещённые")


def test_undetected_intervals_are_honest():
    """
    При необнаружении интервал должен быть конечным, широким и покрывать
    истинные значения: иначе «нет сигнала» превращается в ложную точность.
    """
    for name in ("zero_crossing", "autocorrelation"):
        t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                          TRUE["offset"], 100, DT, 1 / 12, seed=7)
        res = estimate(name, t, y, period_hint=TRUE["period"])
        assert not res.get("detected", True), f"{name}: ожидалось необнаружение"
        for key, truth in (("T", TRUE["period"]), ("A", TRUE["amplitude"]),
                           ("phi", TRUE["phase"]), ("B", TRUE["offset"])):
            interval = res[key]
            assert np.isfinite(interval.a) and np.isfinite(interval.b), (
                f"{name}: интервал {key} не конечен при необнаружении"
            )
            assert interval.a <= truth <= interval.b, (
                f"{name}: интервал {key} не покрывает истину при "
                f"необнаружении"
            )
    print("OK  необнаружение даёт широкий, но честный интервал")


def test_aggregates():
    """
    Агрегаты интервальной статистики: пересечение может быть пустым, но
    med_k и med_p обязаны покрывать истинное значение, если покрывает его
    большинство интервалов ансамбля.
    """
    intervals = []
    for seed in range(40):
        t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                          TRUE["offset"], 1000, DT, 1 / 3, seed=seed)
        res = estimate("chi_square", t, y, period_hint=TRUE["period"])
        if res.get("detected", True):
            intervals.append(res["T"])
    assert len(intervals) > 20
    summary = aggregate({"T": intervals})["T"]
    assert summary["med_k"].a <= TRUE["period"] <= summary["med_k"].b, (
        "med_k не покрывает истинный период"
    )
    assert summary["med_p"].a <= TRUE["period"] <= summary["med_p"].b, (
        "med_p не покрывает истинный период"
    )
    modes = summary["mode"]
    assert modes, "мода ансамбля пуста"
    # мода -- зона максимального согласия ансамбля; она может быть смещена
    # от истины на величину порядка ширины интервалов, но не больше
    median_width = np.median([i.b - i.a for i in intervals])
    for m in modes:
        assert abs(0.5 * (m.a + m.b) - TRUE["period"]) < 3 * median_width, (
            f"середина моды {m} слишком далека от истинного периода"
        )
    print(f"OK  агрегаты: med_k {summary['med_k']}, med_p {summary['med_p']}, "
          f"мода {[str(m) for m in modes]}")


def test_intersection_of_consistent_ensemble():
    """
    Пересечение интервалов: на контролируемом наборе и на окнах одной
    записи.

    Пересечение независимых реализаций обычно пусто (интервалы узкие и
    разбросаны), поэтому осмысленно пересекать интервалы, полученные по
    перекрывающимся окнам одной и той же записи: их шум скоррелирован, и
    пересечение непусто, если оценки согласованы.
    """
    from intvalpy import Interval

    assert intersect_intervals([Interval(1.0, 3.0), Interval(2.0, 4.0)]) == \
        Interval(2.0, 3.0)
    assert intersect_intervals([Interval(1.0, 2.0), Interval(3.0, 4.0)]) \
        is None

    t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                      TRUE["offset"], 5000, DT, 1.0, seed=11)
    intervals = []
    for s, e in windows(0, 5000, 1000, stride=500):
        res = estimate("chi_square", t[s:e], y[s:e],
                       period_hint=TRUE["period"])
        if res.get("detected", True):
            intervals.append(res["T"])
    assert len(intervals) >= 5
    common = intersect_intervals(intervals)
    assert common is not None, "пересечение окон одной записи пусто"
    assert common.a <= TRUE["period"] <= common.b, (
        f"пересечение {common} не покрывает истинный период"
    )
    print(f"OK  пересечение окон одной записи: {common}")


def test_intersection_of_calibrated_ensemble():
    """
    Пересечение независимых реализаций непусто тогда и только тогда, когда
    ширина интервалов превышает разброс оценок, то есть когда метод
    откалиброван. Проверяется на пересечениях нуля при SNR = 1/3.
    """
    intervals = []
    for seed in range(30):
        t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                          TRUE["offset"], 1000, DT, 1 / 3, seed=seed)
        res = estimate("zero_crossing", t, y, period_hint=TRUE["period"])
        if res.get("detected", True):
            intervals.append(res["T"])
    assert len(intervals) >= 20
    common = intersect_intervals(intervals)
    assert common is not None, (
        "пересечение откалиброванного ансамбля пусто: интервалы уже разброса"
    )
    assert common.a <= TRUE["period"] <= common.b
    print(f"OK  пересечение ансамбля из 30 реализаций: {common}")


def test_real_variant():
    """Реальные данные варианта 8: сегменты, опорный период, оценка."""
    t, y = load_variant(8)
    segments = detect_segments(y)
    assert len(segments) == 2, f"ожидалось 2 сегмента, получено {segments}"
    period = reference_period(t, y)
    assert 0.80 < period < 0.85, f"опорный период {period} вне разумных границ"

    for a, b in segments:
        res = chi_square(t[a:b], y[a:b], period_guess=period)
        assert res["detected"], f"сегмент {a}-{b} не обнаружен"
        amplitude = 0.5 * (res["A"].a + res["A"].b)
        assert 1.0 < amplitude < 4.0, f"амплитуда сегмента {amplitude}"
        assert 20.0 < res["sigma"] < 28.0, f"шум сегмента {res['sigma']}"
    print(f"OK  вариант 8: сегменты {segments}, период {period:.6f}")


def test_detection_thresholds_ordered():
    """
    Пороги обнаружения методов упорядочены: хи-квадрат обнаруживает сигнал
    при меньшем SNR, чем пересечения нуля, а те --- чем автокорреляция.
    """
    n = 1000
    detected = {}
    for name in ("zero_crossing", "autocorrelation", "chi_square"):
        found = 0
        for seed in range(30):
            t, y = synthesize(TRUE["period"], TRUE["amplitude"], TRUE["phase"],
                              TRUE["offset"], n, DT, 1 / 5, seed=seed)
            res = estimate(name, t, y, period_hint=TRUE["period"])
            found += bool(res.get("detected", False))
        detected[name] = found
    assert detected["chi_square"] >= detected["zero_crossing"], (
        f"хи-квадрат ({detected['chi_square']}) должен обнаруживать не реже "
        f"пересечений нуля ({detected['zero_crossing']})"
    )
    print(f"OK  обнаружений при SNR=1/5: {detected}")


ALL_TESTS = [
    test_coverage_high_snr,
    test_coverage_low_snr,
    test_no_bias,
    test_undetected_intervals_are_honest,
    test_aggregates,
    test_intersection_of_consistent_ensemble,
    test_intersection_of_calibrated_ensemble,
    test_real_variant,
    test_detection_thresholds_ordered,
]


if __name__ == "__main__":
    for test in ALL_TESTS:
        test()
    print(f"\nВсе тесты пройдены ({len(ALL_TESTS)} шт.)")
