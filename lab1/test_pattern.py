"""
Тесты анализа периодического паттерна (несинусоидального сигнала).

Проверяются:
* отбор гармоник восстанавливает истинный набор на синтетике;
* F-тест отвергает синусоидальную модель для несинусоидального паттерна и
  не отвергает её для чисто синусоидального сигнала;
* интервалы периода, амплитуд гармоник и rms покрывают истинные значения;
* профиль паттерна согласован с непараметрической фазовой свёрткой;
* анализ на реальных данных варианта 8 находит несинусоидальный паттерн.

Запуск:  python test_pattern.py
"""

import numpy as np

from signal_methods import (analyze_pattern, fold_profile, load_variant,
                            detect_segments, pattern_fit, select_harmonics,
                            synthesize_pattern)

# истинный паттерн, близкий к форме записи варианта 8
PATTERN = [(1, 2.0, 3.47), (2, 1.3, 2.90), (3, 0.8, 4.51),
           (5, 0.6, 4.98), (6, 0.65, 3.69)]
PERIOD = 0.8217
OFFSET = 15.0
DT = 0.02
RMS_TRUE = np.sqrt(sum(a ** 2 for _, a, _ in PATTERN) / 2.0)


def test_harmonic_selection():
    """Отбор гармоник находит истинный набор при достаточном SNR."""
    t, y = synthesize_pattern(PERIOD, PATTERN, OFFSET, 30000, DT, 1 / 3,
                              seed=1)
    selected = select_harmonics(t, y, PERIOD, k_max=10)
    true_set = {k for k, _, _ in PATTERN}
    assert true_set <= set(selected), (
        f"отбор {selected} пропустил истинные гармоники {true_set}"
    )
    assert not (set(selected) - true_set - {4, 7, 8, 9, 10}), (
        f"отбор добавил лишние гармоники: {set(selected) - true_set}"
    )
    print(f"OK  отбор гармоник: {selected} при истинных {sorted(true_set)}")


def test_sine_rejected_for_pattern():
    """F-тест отвергает синусоидальную модель для несинусоидального паттерна."""
    rejected = 0
    for seed in range(20):
        t, y = synthesize_pattern(PERIOD, PATTERN, OFFSET, 20000, DT, 1 / 3,
                                  seed=seed)
        res = analyze_pattern(t, y, period_guess=PERIOD)
        rejected += res["p_sine_vs_pattern"] < 0.05
    assert rejected >= 18, f"синусоида отвергнута лишь в {rejected}/20"
    print(f"OK  синусоидальная модель отвергнута в {rejected}/20 прогонов")


def test_sine_accepted_for_sine():
    """Для чисто синусоидального сигнала F-тест не отвергает синусоиду."""
    rejected = 0
    for seed in range(20):
        t, y = synthesize_pattern(PERIOD, [(1, 2.0, 1.0)], OFFSET, 20000, DT,
                                  1 / 3, seed=seed)
        res = analyze_pattern(t, y, period_guess=PERIOD)
        rejected += res["p_sine_vs_pattern"] < 0.05
    assert rejected <= 3, f"синусоида отвергнута в {rejected}/20 (ложные)"
    print(f"OK  для синусоиды ложных отвержений {rejected}/20")


def test_coverage_pattern():
    """Интервалы периода, первой гармоники и rms покрывают истину."""
    cov_t = cov_a = cov_r = 0
    repeats = 30
    for seed in range(repeats):
        t, y = synthesize_pattern(PERIOD, PATTERN, OFFSET, 20000, DT, 1 / 3,
                                  seed=seed)
        res = analyze_pattern(t, y, period_guess=PERIOD,
                              harmonics=[k for k, _, _ in PATTERN])
        d = res["period_error"]
        cov_t += res["period"] - d <= PERIOD <= res["period"] + d
        h1 = res["harmonics"][0]
        cov_a += (h1["amplitude"] - h1["amplitude_error"] <= PATTERN[0][1]
                  <= h1["amplitude"] + h1["amplitude_error"])
        cov_r += (res["rms"] - 2 * res["rms_error"] <= RMS_TRUE
                  <= res["rms"] + 2 * res["rms_error"])
    assert cov_t / repeats >= 0.85, f"покрытие T {cov_t / repeats:.2f}"
    assert cov_a / repeats >= 0.85, f"покрытие A1 {cov_a / repeats:.2f}"
    assert cov_r / repeats >= 0.85, f"покрытие rms {cov_r / repeats:.2f}"
    print(f"OK  покрытие: T {cov_t / repeats:.2f}, A1 {cov_a / repeats:.2f}, "
          f"rms {cov_r / repeats:.2f}")


def test_profile_matches_fold():
    """Модельный профиль согласован с непараметрической фазовой свёрткой."""
    t, y = synthesize_pattern(PERIOD, PATTERN, OFFSET, 40000, DT, 1 / 3,
                              seed=5)
    res = analyze_pattern(t, y, period_guess=PERIOD,
                          harmonics=[k for k, _, _ in PATTERN])
    centers, means, errors, counts = fold_profile(t, y, res["period"],
                                                  nbins=32)
    model = np.interp(centers, res["phases"], res["profile"]) - res["offset"]
    chi2 = float(((means - model) ** 2 / errors ** 2).mean())
    assert 0.5 < chi2 < 2.0, f"профиль не согласован со свёрткой: chi2={chi2}"
    print(f"OK  профиль модели согласован со свёрткой: chi2/dof = {chi2:.2f}")


def test_real_variant_pattern():
    """На записи варианта 8 паттерн несинусоидален и устойчив по сегментам."""
    t, y = load_variant(8)
    segments = detect_segments(y)
    results = [analyze_pattern(t[a:b], y[a:b]) for a, b in segments]
    for res in results:
        assert res["detected"]
        assert res["p_sine_vs_pattern"] < 1e-4, (
            "синусоидальная модель не отвергнута на реальной записи: "
            f"p = {res['p_sine_vs_pattern']:.2e}"
        )
        assert len(res["harmonics"]) >= 2
    periods = [res["period"] for res in results]
    errors = [res["period_error"] for res in results]
    assert abs(periods[0] - periods[1]) < 3 * max(errors), (
        f"периоды сегментов расходятся: {periods}"
    )
    print(f"OK  вариант 8: паттерн несинусоидален, T = {periods[1]:.6f}, "
          f"гармоник {[len(r['harmonics']) for r in results]}")


ALL_TESTS = [
    test_harmonic_selection,
    test_sine_rejected_for_pattern,
    test_sine_accepted_for_sine,
    test_coverage_pattern,
    test_profile_matches_fold,
    test_real_variant_pattern,
]


if __name__ == "__main__":
    for test in ALL_TESTS:
        test()
    print(f"\nВсе тесты пройдены ({len(ALL_TESTS)} шт.)")
