"""
Тесты лабораторной работы No 2 курса «Анализ данных с интервальной
неопределённостью»: интервальные объекты, коэффициент Жаккара, аддитивная и
мультипликативная модели зависимости.

Проверяются:
* свойства коэффициента Жаккара (симметрия, границы, монотонность);
* точность аналитического максимума аддитивной модели против перебора;
* структура допустимых множеств (вложенность по gamma, покрытие оптимума);
* мультипликативная модель на точном масштабе (J = 1);
* полярное и декартовое отношения масштаба содержат истинный масштаб;
* поведение в двух размещениях: наложенные и несовместные объекты;
* восстановление объектов по сгенерированным данным.

Запуск:  python test_objects.py
"""

import numpy as np

from objects import (Box, TRUE, additive_admissible, additive_fit,
                     additive_fit_jk, cartesian_ratio_interval, generate_data,
                     jaccard, multiplicative_admissible, multiplicative_fit,
                     multiplicative_fit_jk, polar_ratio_interval,
                     tolerance_scale_interval)


def test_jaccard_properties():
    """Симметрия, границы [0, 1], единица на совпадающих объектах."""
    x = Box(0, 2, 0, 1)
    y = Box(1, 4, 0.5, 2)
    assert abs(jaccard(x, y) - jaccard(y, x)) < 1e-12
    assert 0.0 <= jaccard(x, y) <= 1.0
    assert jaccard(x, Box(5, 6, 5, 6)) == 0.0
    assert abs(jaccard(x, x) - 1.0) < 1e-12
    # вложенный объект: J = S_small / S_big
    small = Box(0.5, 1.0, 0.25, 0.5)
    assert abs(jaccard(small, x) - small.area / x.area) < 1e-12
    print("OK  свойства коэффициента Жаккара")


def test_additive_maximum_matches_bruteforce():
    """Аналитический максимум аддитивной модели совпадает с перебором."""
    rng = np.random.default_rng(3)
    for trial in range(30):
        x = Box(*sorted(rng.uniform(-3, 3, 2)), *sorted(rng.uniform(-3, 3, 2)))
        y = Box(*sorted(rng.uniform(-3, 3, 2)), *sorted(rng.uniform(-3, 3, 2)))
        fit = additive_fit(x, y)
        grid = np.linspace(-8, 8, 81)
        best = max(jaccard(x.translate(a1, a2), y)
                   for a1 in grid for a2 in grid)
        assert fit["jaccard"] >= best - 1e-9, (
            f"аналитика {fit['jaccard']:.4f} хуже перебора {best:.4f}"
        )
    print("OK  аналитический максимум аддитивной модели не хуже перебора")


def test_additive_admissible_nested():
    """Допустимые множества аддитивной модели вложены по gamma."""
    x, y = TRUE["a"]["x"], TRUE["a"]["y"]
    previous = None
    for gamma in (0.1, 0.2, 0.3, 0.4, 0.5):
        ad = additive_admissible(x, y, gamma)
        if ad is None:
            break
        current = (ad["a1"].a, ad["a1"].b, ad["a2"].a, ad["a2"].b)
        if previous is not None:
            assert current[0] >= previous[0] - 1e-9 and \
                current[1] <= previous[1] + 1e-9 and \
                current[2] >= previous[2] - 1e-9 and \
                current[3] <= previous[3] + 1e-9, (
                f"множество при gamma={gamma} не вложено в предыдущее"
            )
        previous = current
    # оптимум лежит в допустимом множестве при gamma ниже максимума
    fit = additive_fit(x, y)
    ad = additive_admissible(x, y, 0.9 * fit["jaccard"])
    assert ad is not None
    assert ad["a1"].a <= fit["a"][0] <= ad["a1"].b
    assert ad["a2"].a <= fit["a"][1] <= ad["a2"].b
    print("OK  допустимые множества аддитивной модели вложены и содержат оптимум")


def test_multiplicative_exact_scale():
    """На точном масштабе мультипликативная модель даёт J = 1."""
    x = Box(0.4, 0.8, 0.2, 0.5)
    for t in (2.0, 6.0, 11.3):
        y = x.scale(t)
        assert abs(jaccard(x.scale(t), y) - 1.0) < 1e-12
        fit = multiplicative_fit(x, y)
        assert abs(fit["t"] - t) < 1e-3, f"t={fit['t']} вместо {t}"
        assert abs(fit["jaccard"] - 1.0) < 1e-9
    print("OK  мультипликативная модель восстанавливает точный масштаб")


def test_multiplicative_admissible_contains_optimum():
    """Допустимое множество масштаба содержит оптимум и вложено по gamma."""
    x, y = TRUE["b"]["x"], TRUE["b"]["y"]
    fit = multiplicative_fit(x, y)
    previous = None
    for gamma in (0.3, 0.5, 0.7, 0.9):
        intervals = multiplicative_admissible(x, y, gamma)
        assert intervals, f"при gamma={gamma} множество пусто"
        assert any(i.a <= fit["t"] <= i.b for i in intervals), (
            f"оптимум {fit['t']} вне множества при gamma={gamma}"
        )
        if previous is not None:
            assert intervals[0].a >= previous[0].a - 1e-9 and \
                intervals[0].b <= previous[0].b + 1e-9
        previous = intervals
    print("OK  допустимые множества масштаба вложены и содержат оптимум")


def test_scale_estimates_contain_true():
    """Полярное и декартовое отношения масштаба содержат истинный масштаб."""
    x = Box(0.4, 0.8, 0.2, 0.5)
    for t in (3.0, 6.0, 9.5):
        y = x.scale(t)
        pr = polar_ratio_interval(x, y)
        cr = cartesian_ratio_interval(x, y)
        ts = tolerance_scale_interval(x, y)
        assert pr.a <= t <= pr.b, f"полярное {pr} не содержит {t}"
        assert cr.a <= t <= cr.b, f"декартово {cr} не содержит {t}"
        assert ts is not None and ts.a <= t <= ts.b, (
            f"толерантное {ts} не содержит {t}"
        )
    print("OK  интервальные оценки масштаба содержат истинный масштаб")


def test_placements_behave_as_expected():
    """
    Размещение а) наложенные объекты: J(X, Y) > 0 и аддитивная модель
    улучшает совместность. Размещение б) несовместные объекты разного
    размера: J(X, Y) = 0, аддитивная модель бессильна, мультипликативная
    даёт J = 1.
    """
    x, y = TRUE["a"]["x"], TRUE["a"]["y"]
    assert jaccard(x, y) > 0.1
    assert additive_fit(x, y)["jaccard"] > jaccard(x, y)

    x, y = TRUE["b"]["x"], TRUE["b"]["y"]
    assert jaccard(x, y) == 0.0
    assert additive_fit(x, y)["jaccard"] < 0.05
    assert multiplicative_fit(x, y)["jaccard"] > 0.99
    # аддитивное допустимое множество пусто уже при умеренном gamma
    assert additive_admissible(x, y, 0.3) is None
    print("OK  оба размещения ведут себя согласно постановке")


def test_generated_data_recovers_boxes():
    """Оценки объектов по сгенерированным данным покрывают истинные объекты."""
    data = generate_data(seed=11)
    for placement in ("a", "b"):
        for name in ("x", "y"):
            truth = data[placement]["true"][name]
            est = data[placement]["estimated"][name]
            # оценка шире истины (интервал покрытия), но центр близок
            assert est.wx >= 0.8 * truth.wx
            assert abs(est.center[0] - truth.center[0]) < 0.15 * truth.wx
            assert abs(est.center[1] - truth.center[1]) < 0.15 * truth.wy
    print("OK  сгенерированные данные восстанавливают объекты")


def test_jk_properties():
    """
    Свойства обобщённой меры JK по пособию tr22-142: диапазон [-1, 1] (2.13),
    единица при совпадении (2.9), ноль при касании (2.10), минус единица для
    различных вещественных значений (2.12), отрицательность при пустом
    пересечении (2.11) и переход в классический индекс Жаккара (2.8).
    """
    from objects import jk_1d, jk_positive
    assert abs(jk_1d(1, 3, 1, 3) - 1.0) < 1e-12
    assert abs(jk_1d(1, 3, 3, 5)) < 1e-12          # касание в точке
    assert abs(jk_1d(2, 2, 5, 5) + 1.0) < 1e-12    # различные точки
    assert jk_1d(0, 1, 5, 6) < 0                   # несовместны
    rng = np.random.default_rng(4)
    for _ in range(2000):
        a, b = np.sort(rng.uniform(-5, 5, 2))
        c, d = np.sort(rng.uniform(-5, 5, 2))
        value = jk_1d(a, b, c, d)
        assert -1.0 - 1e-9 <= value <= 1.0 + 1e-9
        assert abs(value - jk_1d(c, d, a, b)) < 1e-12   # симметрия
        assert 0.0 <= jk_positive(value) <= 1.0
        # для пересекающихся интервалов JK = классический индекс Жаккара
        overlap = min(b, d) - max(a, c)
        if overlap > 0:
            union = max(b, d) - min(a, c)
            assert abs(value - overlap / union) < 1e-12
    print("OK  свойства обобщённой меры JK (2.8)--(2.14)")


def test_jk_vector_and_scalarization():
    """Покоординатный вектор (2.22) и скаляризация по наихудшей координате."""
    from objects import jk_vector, jk_min, jk_1d
    x, y = TRUE["b"]["x"], TRUE["b"]["y"]
    vector = jk_vector(x, y)
    assert abs(vector[0] - jk_1d(x.x_lo, x.x_hi, y.x_lo, y.x_hi)) < 1e-12
    assert abs(vector[1] - jk_1d(x.y_lo, x.y_hi, y.y_lo, y.y_hi)) < 1e-12
    assert abs(jk_min(x, y) - min(vector)) < 1e-12
    # несовместные объекты дают отрицательные координаты, а не ноль
    assert all(v < 0 for v in vector)
    # после точного масштабирования обе координаты дают единицу
    scaled = x.scale(6.0)
    assert all(abs(v - 1.0) < 1e-9 for v in jk_vector(scaled, y))
    print("OK  вектор JK для брусов и скаляризация")


def test_jk_additive_same_plateau():
    """
    Максимум JK аддитивной модели достигается на том же плато, что и
    максимум площадного Жаккара: JK строго возрастает по знаковой ширине
    пересечения, а ширины при сдвиге не меняются.
    """
    from objects import additive_fit_jk
    for placement in ("a", "b"):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        area = additive_fit(x, y)
        jk = additive_fit_jk(x, y)
        assert np.allclose(area["a"], jk["a"], atol=1e-12)
        assert np.allclose(area["plateau"][0], jk["plateau"][0], atol=1e-12)
        assert np.allclose(area["plateau"][1], jk["plateau"][1], atol=1e-12)
        # значение JK не меньше площадного J: покоординатная мера мягче
        assert jk["jk_min"] >= area["jaccard"] - 1e-9
    print("OK  плато аддитивной модели совпадает для обеих мер")


def test_jk_admissible_nested():
    """Допустимые множества JK вложены по gamma и содержат оптимум."""
    from objects import additive_admissible_jk, multiplicative_admissible_jk
    for placement in ("a", "b"):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        fit = additive_fit_jk(x, y)
        previous = None
        for gamma in (-0.5, -0.2, 0.0, 0.1, 0.15):
            ad = additive_admissible_jk(x, y, gamma)
            if ad is None:
                break
            current = (ad["a1"].a, ad["a1"].b, ad["a2"].a, ad["a2"].b)
            if previous is not None:
                assert current[0] >= previous[0] - 1e-9 and \
                    current[1] <= previous[1] + 1e-9 and \
                    current[2] >= previous[2] - 1e-9 and \
                    current[3] <= previous[3] + 1e-9
            previous = current
        ad = additive_admissible_jk(x, y, 0.9 * fit["jk_min"])
        assert ad is not None
        assert ad["a1"].a <= fit["a"][0] <= ad["a1"].b
        assert ad["a2"].a <= fit["a"][1] <= ad["a2"].b

        mfit = multiplicative_fit_jk(x, y)
        previous = None
        for gamma in (-0.2, 0.0, 0.2, 0.3):
            intervals = multiplicative_admissible_jk(x, y, gamma)
            if not intervals:
                break
            assert any(i.a <= mfit["t"] <= i.b for i in intervals)
            if previous is not None:
                assert intervals[0].a >= previous[0].a - 1e-9 and \
                    intervals[0].b <= previous[0].b + 1e-9
            previous = intervals
    print("OK  допустимые множества JK вложены и содержат оптимум")


def test_jk_multiplicative_exact_scale():
    """Мультипликативная модель по JK восстанавливает точный масштаб."""
    from objects import multiplicative_fit_jk
    x = Box(0.4, 0.8, 0.2, 0.5)
    for t in (2.0, 6.0, 11.3):
        y = x.scale(t)
        fit = multiplicative_fit_jk(x, y)
        assert abs(fit["t"] - t) < 1e-3, f"t={fit['t']} вместо {t}"
        assert abs(fit["jk_min"] - 1.0) < 1e-6
    print("OK  мультипликативная модель по JK восстанавливает масштаб")


def test_jk_negative_level_recovers_disjoint():
    """
    Отрицательный уровень совместности осмыслен для несовместных объектов:
    множество {JK >= gamma} непусто при gamma < 0, тогда как классический
    площадной Жаккара при любом gamma > 0 даёт пустое множество.
    """
    from objects import additive_admissible_jk
    x, y = TRUE["b"]["x"], TRUE["b"]["y"]
    assert additive_admissible(x, y, 0.3) is None
    assert additive_admissible_jk(x, y, 0.3) is None
    ad = additive_admissible_jk(x, y, -0.2)
    assert ad is not None
    assert ad["a1"].a < ad["a1"].b and ad["a2"].a < ad["a2"].b
    print("OK  отрицательный уровень совместности для несовместных объектов")


ALL_TESTS = [
    test_jaccard_properties,
    test_additive_maximum_matches_bruteforce,
    test_additive_admissible_nested,
    test_multiplicative_exact_scale,
    test_multiplicative_admissible_contains_optimum,
    test_scale_estimates_contain_true,
    test_placements_behave_as_expected,
    test_generated_data_recovers_boxes,
    test_jk_properties,
    test_jk_vector_and_scalarization,
    test_jk_additive_same_plateau,
    test_jk_admissible_nested,
    test_jk_multiplicative_exact_scale,
    test_jk_negative_level_recovers_disjoint,
]


if __name__ == "__main__":
    for test in ALL_TESTS:
        test()
    print(f"\nВсе тесты пройдены ({len(ALL_TESTS)} шт.)")
