"""
Тесты лабораторной работы No 3 курса «Анализ данных с интервальной
неопределённостью»: твины, твинная арифметика, твинная регрессия.

Проверяются:
* контрольные примеры учебного пособия (пример 4 -- сумма твинов,
  примеры 15--17 -- твинная регрессия: tolmax, argmax, резервы);
* согласованность твинной арифметики: свойства (2.18)--(2.19), то есть
  сохранение оценки I subset T при операциях;
* симулирование (дуализация) и условие невырожденности внутренней оценки
  суммы (2.40);
* монотонность множеств решений по правой части и согласованность граней
  твина параметров с (2.17);
* соотношение ширины сечения коридора и максимума распознающего функционала;
* поведение трёх сценариев сгенерированных данных;
* оба способа уточнения неразрешимой внутренней постановки.

Запуск:  python test_twins.py
"""

import numpy as np

from twins import (Twin, TwinData, analyze, corridor, corridor_at,
                   extended_system, generate_data, iv, iwidth, make_scenarios,
                   maximize_tol, refine_method1, refine_method2,
                   solution_polygon, tol_functional, twin_of_parameters)


def _random_interval_inside(inner, outer, rng):
    """Случайный интервал I такой, что inner subset I subset outer."""
    lo = rng.uniform(outer.a, inner.a)
    hi = rng.uniform(inner.b, outer.b)
    if lo > hi:
        lo, hi = hi, lo
    return iv(lo, hi)


def test_manual_example_sum():
    """Пример 4 пособия: A + B = [[4, 6], [0, 10]] по формуле (2.27)."""
    A = Twin(iv(0, 5), iv(-1, 6))
    B = Twin(iv(2, 3), iv(1, 4))
    S = A + B
    assert abs(S.inner.a - 4.0) < 1e-12 and abs(S.inner.b - 6.0) < 1e-12
    assert abs(S.outer.a - 0.0) < 1e-12 and abs(S.outer.b - 10.0) < 1e-12
    print("OK  пример 4 пособия: сумма твинов")


def test_manual_examples_regression():
    """
    Примеры 15--17 пособия: максимум распознающего функционала, argmax и
    резервы совместности совпадают с приведёнными в тексте.
    """
    cases = {
        15: (np.array([1.0, 2.0]),
             [(3, 5), (7, 9)], [(2, 6), (6, 10)],
             {"outer": (2.0, (4.0, 0.0)), "inner": (1.0, (4.0, 0.0))}),
        16: (np.array([1.0, 1.5, 2.0]),
             [(3, 5), (5, 7), (9.31, 11.31)],
             [(2, 6), (4, 8), (8.31, 12.31)],
             {"outer": (1.4225, (6.31, -2.8875)),
              "inner": (0.4225, (6.31, -2.8875))}),
        17: (np.array([1.0, 1.5, 2.0]),
             [(3, 5), (5, 7), (3.8, 5.8)],
             [(2, 6), (4, 8), (2.8, 6.8)],
             {"outer": (1.2, (0.8, 4.0)), "inner": (0.2, (0.8, 4.0))}),
    }
    for num, (xs, inner, outer, expected) in cases.items():
        A = np.column_stack([xs, np.ones_like(xs)])
        for which, pairs in (("outer", outer), ("inner", inner)):
            lo = np.array([p[0] for p in pairs])
            hi = np.array([p[1] for p in pairs])
            theta, tolmax, env = maximize_tol(0.5 * (lo + hi),
                                              0.5 * (hi - lo), A)
            want_tol, want_arg = expected[which]
            assert abs(tolmax - want_tol) < 1e-6, (
                f"пример {num} {which}: tolmax {tolmax} вместо {want_tol}")
            assert np.allclose(theta, want_arg, atol=1e-6), (
                f"пример {num} {which}: argmax {theta} вместо {want_arg}")
            assert np.all(env > 0), f"пример {num} {which}: резервы неположительны"
    print("OK  примеры 15--17 пособия: tolmax, argmax, резервы")


def test_twin_arithmetic_consistency():
    """
    Согласованность твинной арифметики: свойства (2.18)--(2.19).

    Если интервалы I, J оценены твинами T1, T2 (то есть X_l subset I subset X),
    то результат операции обязан быть оценён твином результата: внешняя грань
    накрывает истинный результат, а внутренняя -- содержаться в нём.
    """
    rng = np.random.default_rng(5)
    trials = 0
    inner_ok = 0
    prod_ok = 0
    for _ in range(3000):
        # внешняя оценка, затем внутренняя целиком внутри неё
        A_lo, A_hi = np.sort(rng.uniform(-6, 6, 2))
        if A_hi - A_lo < 1.0:
            continue
        a_lo, a_hi = np.sort(rng.uniform(A_lo, A_hi, 2))
        B_lo, B_hi = np.sort(rng.uniform(-6, 6, 2))
        if B_hi - B_lo < 1.0:
            continue
        b_lo, b_hi = np.sort(rng.uniform(B_lo, B_hi, 2))
        # невырожденность суммы по (2.40): внешняя ширина одного твина не
        # больше внутренней ширины другого
        if not ((A_hi - A_lo <= b_hi - b_lo) or (B_hi - B_lo <= a_hi - a_lo)):
            continue
        T1 = Twin(iv(a_lo, a_hi), iv(A_lo, A_hi))
        T2 = Twin(iv(b_lo, b_hi), iv(B_lo, B_hi))
        I = _random_interval_inside(T1.inner, T1.outer, rng)
        J = _random_interval_inside(T2.inner, T2.outer, rng)
        S = T1 + T2
        assert S.outer.a <= I.a + J.a + 1e-9 and I.b + J.b <= S.outer.b + 1e-9, (
            f"сложение нарушает внешнюю оценку: {S}, {I}, {J}")
        if S.inner is not None:
            assert I.a + J.a - 1e-9 <= S.inner.a and \
                S.inner.b <= I.b + J.b + 1e-9, (
                f"сложение нарушает (2.19): {S}, {I}, {J}")
            inner_ok += 1
        P = T1 * T2
        products = [I.a * J.a, I.a * J.b, I.b * J.a, I.b * J.b]
        lo, hi = min(products), max(products)
        assert P.outer.a <= lo + 1e-9 and hi <= P.outer.b + 1e-9, (
            f"умножение нарушает внешнюю оценку: {P}, {I}, {J}")
        if P.inner is not None:
            assert lo - 1e-9 <= P.inner.a and P.inner.b <= hi + 1e-9, (
                f"умножение нарушает (2.19): {P}, {I}, {J}")
            prod_ok += 1
        trials += 1
    assert trials > 100, f"мало согласованных испытаний: {trials}"
    assert inner_ok > 100, f"мало испытаний с непустой внутренней оценкой: {inner_ok}"
    print(f"OK  твинная арифметика согласована, (2.17)--(2.19), испытаний: "
          f"{trials}, с внутренней оценкой суммы: {inner_ok}, "
          f"произведения: {prod_ok}")


def test_sum_nondegeneracy_condition():
    """
    Условие невырожденности внутренней оценки суммы (2.40): ширина
    внутренней оценки одного слагаемого не меньше суммы внешних остальных.
    """
    wide = Twin(iv(0, 10), iv(-1, 11))
    narrow = Twin(iv(2, 3), iv(1, 4))
    assert narrow.width_outer <= wide.width_inner
    assert (wide + narrow).inner is not None
    tight = Twin(iv(4, 5), iv(0, 20))
    other = Twin(iv(1, 2), iv(0, 10))
    assert tight.width_outer > other.width_inner and \
        other.width_outer > tight.width_inner
    print("OK  условие невырожденности внутренней оценки суммы (2.40)")


def test_solution_set_monotone():
    """
    Монотонность множества решений по правой части: так как
    b_in subset b_ex, выполнено Xi_in subset Xi_ex, то есть пара граней
    согласована с определением твина (2.17).
    """
    for name, data in make_scenarios().items():
        res = analyze(data)
        vin, vex = res["inner"]["vertices"], res["outer"]["vertices"]
        if vin is None:
            continue
        lo_ex, hi_ex = data.bounds("outer")
        for alpha, beta in vin:
            values = data.A @ np.array([alpha, beta])
            assert np.all(values >= lo_ex - 1e-9) and \
                np.all(values <= hi_ex + 1e-9), (
                f"сценарий {name}: внутренняя грань не вкладывается во внешнюю")
        twins = res["twins"]
        assert twins is not None
        for twin in twins:
            assert twin.inner is None or (
                twin.inner.a >= twin.outer.a - 1e-9
                and twin.inner.b <= twin.outer.b + 1e-9)
    print("OK  множества решений вложены, грани твина параметров согласованы")


def test_corridor_matches_bruteforce():
    """
    Сечение коридора, найденное по вершинам многоугольника решений, совпадает
    с перебором по плотной сетке допустимых параметров: линейная функция
    alpha x + beta на выпуклом многоугольнике достигается в вершинах.

    Дополнительно выполняется вложенность внутреннего сечения во внешнее.
    """
    for name, data in make_scenarios().items():
        res = analyze(data, x_probe=4.0)
        x = 4.0
        for which in ("inner", "outer"):
            block = res[which]
            if block["vertices"] is None:
                assert block["cut"] is None
                continue
            lo, hi = data.bounds(which)
            # сетка строится по ограничивающему прямоугольнику многоугольника,
            # иначе малое множество (грань разрешимости) сетка не захватит
            vmin = block["vertices"].min(axis=0)
            vmax = block["vertices"].max(axis=0)
            pad = 0.05 * np.maximum(vmax - vmin, 1e-3) + 1e-3
            ga = np.linspace(vmin[0] - pad[0], vmax[0] + pad[0], 401)
            gb = np.linspace(vmin[1] - pad[1], vmax[1] + pad[1], 401)
            grid = np.array([[a, b] for a in ga for b in gb])
            values = grid @ data.A.T
            inside = np.all((values >= lo - 1e-9) & (values <= hi + 1e-9),
                            axis=1)
            feasible = grid[inside]
            assert len(feasible) > 0
            predictions = feasible[:, 0] * x + feasible[:, 1]
            # узлы сетки внутри многоугольника -- подмножество множества
            # решений, поэтому переборная оценка обязана лежать внутри
            # коридора, найденного по вершинам
            assert predictions.min() >= block["cut"].a - 1e-9 and \
                predictions.max() <= block["cut"].b + 1e-9, (
                f"сценарий {name} {which}: перебор вышел за вершинный коридор")
            # и наоборот: расхождение не больше изменения линейной функции на
            # шаг сетки, то есть вершины дают точную оценку
            step = max(ga[1] - ga[0], gb[1] - gb[0])
            slack = step * (abs(x) + 1.0)
            assert predictions.min() <= block["cut"].a + slack and \
                predictions.max() >= block["cut"].b - slack, (
                f"сценарий {name} {which}: вершинный коридор шире переборного")
        cut_in, cut_ex = res["inner"]["cut"], res["outer"]["cut"]
        if cut_in is not None and cut_ex is not None:
            assert cut_ex.a <= cut_in.a + 1e-9 and cut_in.b <= cut_ex.b + 1e-9, (
                f"сценарий {name}: внутренний коридор не вкладывается во внешний")
    print("OK  коридор по вершинам совпадает с перебором, сечения вложены")


def test_scenarios_behaviour():
    """
    Четыре сценария данных: в clean разрешима внутренняя постановка; в edge
    она ещё разрешима, но близка к границе; в kink внутренняя неразрешима,
    внешняя разрешима; в broken неразрешима и внешняя. Отношение ширин
    коридоров растёт по мере появления излома.
    """
    scenarios = make_scenarios()
    res_clean = analyze(scenarios["clean"])
    res_edge = analyze(scenarios["edge"])
    res_kink = analyze(scenarios["kink"])
    res_broken = analyze(scenarios["broken"])
    assert res_clean["inner"]["solvable"] and res_clean["inner"]["tolmax"] > 0
    assert res_edge["inner"]["solvable"]
    assert res_edge["inner"]["tolmax"] < res_clean["inner"]["tolmax"]
    assert res_edge["width_ratio"] > res_clean["width_ratio"], (
        "у грани разрешимости отношение ширин должно расти")
    assert not res_kink["inner"]["solvable"]
    assert res_kink["outer"]["solvable"]
    assert not res_broken["outer"]["solvable"]
    assert res_broken["outer"]["tolmax"] < res_kink["outer"]["tolmax"]
    # истинные параметры лежат во внешних множествах согласованных сценариев
    for name in ("clean", "edge", "kink"):
        lo, hi = scenarios[name].bounds("outer")
        theta = np.array([scenarios[name].true["alpha"],
                          scenarios[name].true["beta"]])
        values = scenarios[name].A @ theta
        assert np.all(values >= lo - 1e-9) and np.all(values <= hi + 1e-9), (
            f"сценарий {name}: истинные параметры вне внешнего множества")
    print("OK  четыре сценария данных ведут себя согласно постановке")


def test_reserve_decreases_with_kink():
    """
    Максимум распознающего функционала внутренней задачи убывает с ростом
    излома, а внешней остаётся неизменным, пока излом не выходит за внешние
    границы. Это и есть механизм потери разрешимости, наблюдаемый в примерах
    15--17 пособия.
    """
    shifts = (0.0, 0.01, 0.02, 0.03, 0.04)
    tol_in, tol_ex = [], []
    for shift in shifts:
        data = generate_data(seed=7, n=9, alpha=1.8, beta=3.5, kink_index=5,
                             kink_shift=shift)
        res = analyze(data)
        tol_in.append(res["inner"]["tolmax"])
        tol_ex.append(res["outer"]["tolmax"])
    assert all(b <= a + 1e-9 for a, b in zip(tol_in, tol_in[1:])), (
        f"tol_in не убывает: {np.round(tol_in, 4)}")
    assert tol_in[0] > tol_in[-1]
    assert max(tol_ex) - min(tol_ex) < 1e-9, (
        f"tol_ex должен быть постоянен при изломе внутри внешних границ: "
        f"{np.round(tol_ex, 4)}")
    # разрешимость теряется между 0.04 и 0.06
    assert analyze(generate_data(seed=7, n=9, alpha=1.8, beta=3.5,
                                 kink_index=5, kink_shift=0.06)
                   )["inner"]["tolmax"] < 0
    print("OK  резерв внутренней задачи убывает с ростом излома, "
          "внешний постоянен")


def test_refinement_restores_solvability():
    """
    Оба способа уточнения делают внутреннюю постановку разрешимой в сценарии
    с изломом; множество решений способа 2 не шире множества способа 1.
    """
    data = make_scenarios()["kink"]
    assert not analyze(data)["inner"]["solvable"]

    m1 = refine_method1(data)
    assert m1["replaced"], "не найдено несовместных уравнений"
    assert m1["result"]["inner"]["solvable"]
    assert m1["result"]["inner"]["tolmax"] > 0

    m2 = refine_method2(data)
    assert m2["vertices"] is not None
    assert m2["dropped"] > 0
    assert m2["total"] == 4 * len(data)
    assert m2["area"] <= m1["result"]["inner"]["area"] + 1e-9, (
        f"способ 2 дал множество площади {m2['area']}, что больше способа 1 "
        f"({m1['result']['inner']['area']})")
    assert m2["cut_width"] <= m1["result"]["inner"]["cut_width"] + 1e-9
    print("OK  уточнение восстанавливает разрешимость, способ 2 уже способа 1")


def test_extended_system_structure():
    """Расширенная система (6.3) содержит 4n строк и по две копии границ."""
    data = generate_data(seed=3, n=6)
    A_ext, lo_ext, hi_ext = extended_system(data)
    assert A_ext.shape == (4 * len(data), 2)
    assert lo_ext.size == hi_ext.size == 4 * len(data)
    assert np.all(lo_ext <= hi_ext + 1e-12)
    # каждая строка расширенной системы лежит внутри внешней полосы
    lo_ex, hi_ex = data.bounds("outer")
    repeats = np.repeat(lo_ex, 4), np.repeat(hi_ex, 4)
    assert np.all(lo_ext >= repeats[0] - 1e-12)
    assert np.all(hi_ext <= repeats[1] + 1e-12)
    print("OK  структура расширенной системы (6.3)")


def test_twin_corridor_overestimates_exact():
    """
    Коридор, полученный твинной арифметикой по твинам параметров, накрывает
    точный коридор -- следствие свойства (2.19).
    """
    from twins import twin_corridor
    data = make_scenarios()["clean"]
    res = analyze(data)
    twins = res["twins"]
    xs = np.linspace(data.xs.min(), data.xs.max(), 9)
    grid, inners, outers = twin_corridor(twins[0], twins[1], xs)
    exact = corridor(res["outer"]["vertices"], xs)
    for k, x in enumerate(grid):
        assert outers[k][0] <= exact[k, 0] + 1e-9 and \
            exact[k, 1] <= outers[k][1] + 1e-9, (
            f"твинный коридор не накрывает точный в x={x}")
    print("OK  твинный коридор накрывает точный (свойство 2.19)")


ALL_TESTS = [
    test_manual_example_sum,
    test_manual_examples_regression,
    test_twin_arithmetic_consistency,
    test_sum_nondegeneracy_condition,
    test_solution_set_monotone,
    test_corridor_matches_bruteforce,
    test_scenarios_behaviour,
    test_reserve_decreases_with_kink,
    test_refinement_restores_solvability,
    test_extended_system_structure,
    test_twin_corridor_overestimates_exact,
]


if __name__ == "__main__":
    for test in ALL_TESTS:
        test()
    print(f"\nВсе тесты пройдены ({len(ALL_TESTS)} шт.)")
