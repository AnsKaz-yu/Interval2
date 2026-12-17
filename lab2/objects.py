"""
Анализ данных с интервальной неопределённостью. Лабораторная работа No 2.

Два интервальных объекта (неопределённость по обеим координатам X и Y),
различающиеся размерами. Мера совместности -- коэффициент Жаккара.
Две модели зависимости между объектами (частные случаи линейной зависимости
Y = beta0 + beta1 X из работы о калибровке):

* аддитивная          Y = X + a,  a = (a1, a2) -- сдвиг объекта X;
* мультипликативная   Y = t X,    t > 0        -- масштабирование от начала
                                                 координат.

Рассматриваются два варианта размещения объектов:

а) объекты наложены друг на друга (совместны, J(X, Y) > 0);
б) объекты несовместны и сильно различны по размеру; малый объект лежит
   близко к началу координат, большой -- далеко; для мультипликативной
   модели естественно перейти к полярным координатам, поскольку
   масштабирование есть умножение радиуса: t * (r, phi) = (t r, phi).

Для каждой модели строится точечная оценка параметра (максимум коэффициента
Жаккара) и интервальное множество допустимых параметров
{параметр : J >= gamma} -- интервальное решение уравнения модели при уровне
совместности gamma.
"""

import math

import numpy as np
from intvalpy import Interval, intersection


# ---------------------------------------------------------------------------
# Интервальный объект
# ---------------------------------------------------------------------------
class Box:
    """
    Интервальный объект на плоскости: прямоугольник

        [x_lo, x_hi] x [y_lo, y_hi],

    то есть точка, координаты которой известны с интервальной
    неопределённостью. Размеры объекта -- ширины интервалов координат.
    """

    __slots__ = ("x_lo", "x_hi", "y_lo", "y_hi")

    def __init__(self, x_lo, x_hi, y_lo, y_hi):
        if x_lo > x_hi or y_lo > y_hi:
            raise ValueError("интервалы объекта должны быть корректными")
        self.x_lo, self.x_hi = float(x_lo), float(x_hi)
        self.y_lo, self.y_hi = float(y_lo), float(y_hi)

    # ------------------------------------------------------------ свойства
    @property
    def wx(self):
        return self.x_hi - self.x_lo

    @property
    def wy(self):
        return self.y_hi - self.y_lo

    @property
    def area(self):
        return self.wx * self.wy

    @property
    def center(self):
        return (0.5 * (self.x_lo + self.x_hi), 0.5 * (self.y_lo + self.y_hi))

    # ---------------------------------------------------------- операции
    def translate(self, dx, dy):
        """Сдвиг объекта: аддитивная модель."""
        return Box(self.x_lo + dx, self.x_hi + dx, self.y_lo + dy,
                   self.y_hi + dy)

    def scale(self, t):
        """Масштабирование от начала координат: мультипликативная модель."""
        if t <= 0:
            raise ValueError("масштаб должен быть положительным")
        return Box(t * self.x_lo, t * self.x_hi, t * self.y_lo, t * self.y_hi)

    def intersect(self, other):
        """Пересечение объектов; None, если пересечение пусто."""
        x_lo, x_hi = max(self.x_lo, other.x_lo), min(self.x_hi, other.x_hi)
        y_lo, y_hi = max(self.y_lo, other.y_lo), min(self.y_hi, other.y_hi)
        if x_lo >= x_hi or y_lo >= y_hi:
            return None
        return Box(x_lo, x_hi, y_lo, y_hi)

    def jaccard(self, other):
        """Коэффициент Жаккара: площадь пересечения к площади объединения."""
        common = self.intersect(other)
        if common is None:
            return 0.0
        union = self.area + other.area - common.area
        return common.area / union if union > 0 else 1.0

    # ------------------------------------------------------------- полярная
    def polar(self):
        """
        Представление объекта в полярных координатах.

        Для объекта, лежащего в положительном квадранте, радиус и угол
        пробегают интервалы: ближайшая к началу координат вершина даёт
        нижнюю границу радиуса, дальняя -- верхнюю; угол ограничен
        направлениями на вершины (x_hi, y_lo) и (x_lo, y_hi).
        """
        if min(self.x_lo, self.y_lo) <= 0:
            raise ValueError("полярное представление требует положительного "
                             "квадранта")
        r_lo = math.hypot(self.x_lo, self.y_lo)
        r_hi = math.hypot(self.x_hi, self.y_hi)
        phi_lo = math.atan2(self.y_lo, self.x_hi)
        phi_hi = math.atan2(self.y_hi, self.x_lo)
        return {"r": Interval(r_lo, r_hi), "phi": Interval(phi_lo, phi_hi)}

    def __repr__(self):
        return (f"Box(x=[{self.x_lo:.4g}, {self.x_hi:.4g}], "
                f"y=[{self.y_lo:.4g}, {self.y_hi:.4g}])")


def jaccard(a, b):
    return a.jaccard(b)


# ---------------------------------------------------------------------------
# Обобщённая мера совместности JK (Jaccard + Kaucher)
# по пособию А. Н. Баженова «Обобщение мер совместности для анализа данных
# с интервальной неопределённостью» (СПбПУ, 2022), формулы (2.6)--(2.14),
# (2.22)--(2.23)
# ---------------------------------------------------------------------------
def jk_1d(x_lo, x_hi, y_lo, y_hi):
    """
    Обобщённая бинарная мера совместности двух интервалов (2.6):

        JK(x, y) = (min{x, y} - max{x, y}) / (max{x, y} - min{x, y}),

    где min и max берутся по включению в полной интервальной арифметике
    Каухера. В явной записи через концы:

        числитель   = min(x_hi, y_hi) - max(x_lo, y_lo)   -- wid(x & y),
        знаменатель = max(x_hi, y_hi) - min(x_lo, y_lo)   -- wid(x | y).

    Числитель -- знаковая ширина пересечения: при пустом пересечении
    минимум по включению есть неправильный интервал, и числитель
    отрицателен. Поэтому JK принимает значения в [-1, 1] (2.13):
    +1 при совпадении, 0 при касании, -1 для различных вещественных
    значений. Для пересекающихся интервалов JK переходит в классический
    индекс Жаккара (2.8).
    """
    numerator = min(x_hi, y_hi) - max(x_lo, y_lo)
    denominator = max(x_hi, y_hi) - min(x_lo, y_lo)
    if denominator <= 0:
        return 1.0
    return numerator / denominator


def jk_vector(x, y):
    """
    Покоординатный вектор меры совместности брусов (2.22):
    JK_k(x, y), k = 1, 2. Возвращает кортеж (JK_x, JK_y).
    """
    return (jk_1d(x.x_lo, x.x_hi, y.x_lo, y.x_hi),
            jk_1d(x.y_lo, x.y_hi, y.y_lo, y.y_hi))


def jk_min(x, y):
    """
    Скаляризация вектора (2.22) по наихудшей координате:
    min_k JK_k. Именно она задаёт гарантированный уровень совместности
    объекта: {p : min_k JK_k >= gamma} есть пересечение покоординатных
    множеств уровня.
    """
    return min(jk_vector(x, y))


def jk_positive(value):
    """Альтернативное определение JK_p = (1 + JK) / 2 (2.14), значения [0, 1]."""
    return 0.5 * (1.0 + value)


def jk_from_overlap(overlap, width_sum):
    """
    JK через знаковую ширину пересечения и сумму ширин.

    Тождество wid(x | y) = wid(x) + wid(y) - wid(x & y) выполняется и для
    неправильного пересечения (тогда wid(x & y) < 0), поэтому
    JK = num / (S - num). Функция строго возрастает по num, значит
    максимум JK достигается там же, где максимум знакового пересечения.
    """
    denominator = width_sum - overlap
    if denominator <= 0:
        return 1.0
    return overlap / denominator


def overlap_signed(lo1, hi1, lo2, hi2):
    """Знаковая ширина пересечения: отрицательна при пустом пересечении."""
    return min(hi1, hi2) - max(lo1, lo2)


# ---------------------------------------------------------------------------
# Аддитивная модель по мере JK: Y = X + a
# ---------------------------------------------------------------------------
def additive_fit_jk(x, y):
    """
    Максимум min_k JK_k(X + a, Y) по a.

    Поскольку JK = num / (S - num) строго возрастает по знаковой ширине
    пересечения num, а ширины при сдвиге не меняются, максимум каждой
    координаты достигается на том же плато, что и у площадного Жаккара.
    Максимум по координате равен min(w_k^x, w_k^y) / (S_k - min(w_k^x, w_k^y)).
    """
    px, py = additive_plateau(x, y)
    a1 = 0.5 * (px[0] + px[1])
    a2 = 0.5 * (py[0] + py[1])
    mx, my = min(x.wx, y.wx), min(x.wy, y.wy)
    jkx = jk_from_overlap(mx, x.wx + y.wx)
    jky = jk_from_overlap(my, x.wy + y.wy)
    return {
        "a": (a1, a2),
        "plateau": (px, py),
        "jk": (jkx, jky),
        "jk_min": min(jkx, jky),
    }


def additive_admissible_jk(x, y, gamma):
    """
    Множество допустимых сдвигов {a : min_k JK_k(X + a, Y) >= gamma}.

    Условие JK_k >= gamma равносильно num_k >= K_k, где
    K_k = gamma (w_k^x + w_k^y) / (1 + gamma) -- та же конструкция, что и
    для площадного Жаккара, но с ширинами вместо площадей. Координаты
    разделяются, поэтому множество есть прямоугольник (произведение
    отрезков), а не только его проекции.
    """
    result = {}
    for axis, (wx, wy, xlo, xhi, ylo, yhi) in {
        "a1": (x.wx, y.wx, x.x_lo, x.x_hi, y.x_lo, y.x_hi),
        "a2": (x.wy, y.wy, x.y_lo, x.y_hi, y.y_lo, y.y_hi),
    }.items():
        k = gamma * (wx + wy) / (1.0 + gamma)
        if k > min(wx, wy) + 1e-12:
            return None
        result[axis] = Interval(ylo + k - xhi, yhi - k - xlo)
        result["K_" + axis] = k
    return result


# ---------------------------------------------------------------------------
# Мультипликативная модель по мере JK: Y = t X
# ---------------------------------------------------------------------------
def multiplicative_jk_vector(t, x, y):
    """Вектор (JK_x, JK_y) для масштабированного объекта t X."""
    scaled = x.scale(t)
    return jk_vector(scaled, y)


def multiplicative_jk(t, x, y):
    """Скаляризация min_k JK_k(t X, Y)."""
    return min(multiplicative_jk_vector(t, x, y))


def multiplicative_fit_jk(x, y, t_range=None, n=200001):
    """
    Максимум min_k JK_k(t X, Y) по t > 0.

    В отличие от аддитивной модели знаменатель S_k(t) = t w_k^x + w_k^y
    зависит от t, поэтому максимум ищется численно: плотная сетка и
    уточнение методом золотого сечения.
    """
    if t_range is None:
        t_range = default_t_range(x, y)
    grid = np.linspace(t_range[0], t_range[1], n)
    values = np.array([multiplicative_jk(t, x, y) for t in grid])
    k = int(np.argmax(values))
    lo = grid[max(k - 1, 0)]
    hi = grid[min(k + 1, n - 1)]
    t_best = _golden_section_jk(x, y, lo, hi)
    return {
        "t": t_best,
        "jk": multiplicative_jk_vector(t_best, x, y),
        "jk_min": multiplicative_jk(t_best, x, y),
        "t_range": t_range,
    }


def _golden_section_jk(x, y, lo, hi, iterations=200, tol=1e-12):
    """Максимум унимодальной функции min_k JK_k(t X, Y) на отрезке."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = multiplicative_jk(c, x, y), multiplicative_jk(d, x, y)
    for _ in range(iterations):
        if b - a < tol:
            break
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = multiplicative_jk(c, x, y)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = multiplicative_jk(d, x, y)
    return 0.5 * (a + b)


def multiplicative_admissible_jk(x, y, gamma, t_range=None, n=200001):
    """
    Множество {t : min_k JK_k(t X, Y) >= gamma} как пересечение
    покоординатных множеств уровня. Возвращает список интервалов либо None.
    """
    if t_range is None:
        t_range = default_t_range(x, y)
    grid = np.linspace(t_range[0], t_range[1], n)
    per_axis = []
    for axis in (0, 1):
        values = np.array([multiplicative_jk_vector(t, x, y)[axis]
                           for t in grid])
        good = values >= gamma
        runs = []
        start = None
        for i, flag in enumerate(good):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, n - 1))
        intervals = []
        for lo_i, hi_i in runs:
            t_lo, t_hi = grid[lo_i], grid[hi_i]
            if lo_i > 0:
                t_lo = _bisect_jk(x, y, gamma, axis, grid[lo_i - 1], grid[lo_i])
            if hi_i < n - 1:
                t_hi = _bisect_jk(x, y, gamma, axis, grid[hi_i + 1], grid[hi_i])
            intervals.append(Interval(t_lo, t_hi))
        per_axis.append(intervals)
    # пересечение покоординатных множеств (каждое -- один отрезок)
    if not per_axis[0] or not per_axis[1]:
        return None
    common = intersection(per_axis[0][0], per_axis[1][0])
    if common is None or common.a > common.b:
        return None
    return [common]


def _bisect_jk(x, y, gamma, axis, t_out, t_in, iterations=60):
    """Граница множества {JK_axis >= gamma} между t_out и t_in."""
    for _ in range(iterations):
        mid = 0.5 * (t_out + t_in)
        if multiplicative_jk_vector(mid, x, y)[axis] >= gamma:
            t_in = mid
        else:
            t_out = mid
    return t_in


# ---------------------------------------------------------------------------
# Аддитивная модель: Y = X + a
# ---------------------------------------------------------------------------
def _overlap_length(lo1, hi1, lo2, hi2):
    return max(0.0, min(hi1, hi2) - max(lo1, lo2))


def additive_intersection(a1, a2, x, y):
    """Площадь пересечения (X + a) и Y."""
    ix = _overlap_length(x.x_lo + a1, x.x_hi + a1, y.x_lo, y.x_hi)
    iy = _overlap_length(x.y_lo + a2, x.y_hi + a2, y.y_lo, y.y_hi)
    return ix * iy


def additive_plateau(x, y):
    """
    Интервалы сдвига, на которых пересечение максимально по каждой координате.

    Пересечение по координате постоянно и равно меньшей ширине, когда меньший
    интервал целиком лежит внутри большего; это множество -- отрезок
    [min(B_lo - A_lo, B_hi - A_hi), max(...)].
    """
    px = sorted((y.x_lo - x.x_lo, y.x_hi - x.x_hi))
    py = sorted((y.y_lo - x.y_lo, y.y_hi - x.y_hi))
    return px, py


def additive_fit(x, y):
    """
    Точное решение задачи максимизации J(X + a, Y) по a.

    Площадь пересечения разделяется: i(a) = ix(a1) * iy(a2), каждая скобка
    вогнута и достигает максимума (меньшей ширины) на отрезке, поэтому
    максимум достигается на прямоугольнике-плато, а максимальная площадь
    пересечения равна произведению меньших ширин, то есть площади меньшего
    объекта, целиком помещённого в больший.
    """
    px, py = additive_plateau(x, y)
    a1 = 0.5 * (px[0] + px[1])
    a2 = 0.5 * (py[0] + py[1])
    intersection = min(x.wx, y.wx) * min(x.wy, y.wy)
    union = x.area + y.area - intersection
    return {
        "a": (a1, a2),
        "plateau": (px, py),
        "intersection": intersection,
        "jaccard": intersection / union if union > 0 else 1.0,
    }


def additive_admissible(x, y, gamma):
    """
    Проекции множества допустимых сдвигов {a : J(X + a, Y) >= gamma}.

    J >= gamma эквивалентно i(a) >= K, где K = gamma (Sx + Sy) / (1 + gamma).
    Поскольку i = ix * iy, проекция на a1 получается при наилучшем iy:
    ix(a1) >= K / iy_max, что даёт отрезок; симметрично для a2.
    """
    k = gamma * (x.area + y.area) / (1.0 + gamma)
    ix_max = min(x.wx, y.wx)
    iy_max = min(x.wy, y.wy)
    cx, cy = k / iy_max, k / ix_max
    if cx > ix_max or cy > iy_max:
        return None
    # ix(a1) >= c  <=>  a1 in [y_lo + c - x_hi, y_hi - c - x_lo]
    a1_interval = Interval(y.x_lo + cx - x.x_hi, y.x_hi - cx - x.x_lo)
    a2_interval = Interval(y.y_lo + cy - x.y_hi, y.y_hi - cy - x.y_lo)
    return {"a1": a1_interval, "a2": a2_interval, "K": k}


# ---------------------------------------------------------------------------
# Мультипликативная модель: Y = t X
# ---------------------------------------------------------------------------
def multiplicative_intersection(t, x, y):
    """Площадь пересечения t X и Y."""
    scaled = x.scale(t)
    ix = _overlap_length(scaled.x_lo, scaled.x_hi, y.x_lo, y.x_hi)
    iy = _overlap_length(scaled.y_lo, scaled.y_hi, y.y_lo, y.y_hi)
    return ix * iy


def multiplicative_jaccard(t, x, y):
    scaled = x.scale(t)
    return scaled.jaccard(y)


def default_t_range(x, y):
    """Диапазон поиска масштаба: полярное отношение радиусов с запасом."""
    ratio = polar_ratio_interval(x, y)
    return (0.6 * ratio.a, 1.6 * ratio.b)


def multiplicative_fit(x, y, t_range=None, n=200001):
    """
    Максимум J(t X, Y) по t > 0.

    Площадь пересечения кусочно-квадратична по t, а сама функция J(t)
    унимодальна с изломом в точке точного масштаба, поэтому после поиска на
    плотной сетке максимум уточняется методом золотого сечения по трём
    соседним узлам сетки.
    """
    if t_range is None:
        t_range = default_t_range(x, y)
    grid = np.linspace(t_range[0], t_range[1], n)
    values = np.array([multiplicative_jaccard(t, x, y) for t in grid])
    k = int(np.argmax(values))
    lo = grid[max(k - 1, 0)]
    hi = grid[min(k + 1, n - 1)]
    t_best = _golden_section(x, y, lo, hi)
    return {
        "t": t_best,
        "jaccard": multiplicative_jaccard(t_best, x, y),
        "t_range": t_range,
    }


def _golden_section(x, y, lo, hi, iterations=200, tol=1e-12):
    """Максимум унимодальной функции J(t X, Y) на отрезке [lo, hi]."""
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = multiplicative_jaccard(c, x, y)
    fd = multiplicative_jaccard(d, x, y)
    for _ in range(iterations):
        if b - a < tol:
            break
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = multiplicative_jaccard(c, x, y)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = multiplicative_jaccard(d, x, y)
    return 0.5 * (a + b)


def multiplicative_admissible(x, y, gamma, t_range=None, n=200001):
    """
    Множество допустимых масштабов {t : J(t X, Y) >= gamma} как список
    интервалов (множество может быть несвязным, хотя обычно это один отрезок
    вокруг максимума).
    """
    if t_range is None:
        t_range = default_t_range(x, y)
    grid = np.linspace(t_range[0], t_range[1], n)
    values = np.array([multiplicative_jaccard(t, x, y) for t in grid])
    good = values >= gamma

    runs = []
    start = None
    for i, flag in enumerate(good):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, n - 1))

    intervals = []
    for lo, hi in runs:
        t_lo, t_hi = grid[lo], grid[hi]
        # уточнение границ бисекцией по монотонным участкам
        if lo > 0:
            t_lo = _bisect(x, y, gamma, grid[lo - 1], grid[lo])
        if hi < n - 1:
            t_hi = _bisect(x, y, gamma, grid[hi + 1], grid[hi])
        intervals.append(Interval(t_lo, t_hi))
    return intervals


def _bisect(x, y, gamma, t_out, t_in, iterations=60):
    """Граница множества {J >= gamma} между t_out (вне) и t_in (внутри)."""
    for _ in range(iterations):
        mid = 0.5 * (t_out + t_in)
        if multiplicative_jaccard(mid, x, y) >= gamma:
            t_in = mid
        else:
            t_out = mid
    return t_in


# ---------------------------------------------------------------------------
# Отношения масштаба: полярное и декартово
# ---------------------------------------------------------------------------
def polar_ratio_interval(x, y):
    """
    Оценка масштаба из полярного представления.

    Масштабирование умножает радиус и не меняет угол, поэтому необходимое
    условие совместности объектов по мультипликативной модели -- пересечение
    угловых интервалов, а отношение радиальных интервалов даёт интервальную
    оценку масштаба (объединённое решение): t in [r_lo^Y / r_hi^X,
    r_hi^Y / r_lo^X].
    """
    px, py = x.polar(), y.polar()
    return Interval(py["r"].a / px["r"].b, py["r"].b / px["r"].a)


def polar_angles_compatible(x, y):
    px, py = x.polar(), y.polar()
    common = intersection(px["phi"], py["phi"])
    return common.a <= common.b


def cartesian_ratio_interval(x, y):
    """
    Оценка масштаба покоординатным интервальным делением Y / X.

    Более узкая оценка, чем полярная: требует попадания по каждой координате
    отдельно, t in [y_lo / x_hi, y_hi / x_lo] пересечённое с тем же по y.
    """
    tx = Interval(y.x_lo / x.x_hi, y.x_hi / x.x_lo)
    ty = Interval(y.y_lo / x.y_hi, y.y_hi / x.y_lo)
    common = intersection(tx, ty)
    return common


def tolerance_scale_interval(x, y):
    """
    Множество масштабов, при которых t X целиком лежит внутри Y
    (толерантное решение уравнения t X = Y): пересечение условий по всем
    четырём граням.
    """
    bounds = [y.x_lo / x.x_lo, y.y_lo / x.y_lo,
              y.x_hi / x.x_hi, y.y_hi / x.y_hi]
    lo = max(bounds[0], bounds[1])
    hi = min(bounds[2], bounds[3])
    # допуск на плавающую точку: при точном масштабе lo и hi совпадают
    eps = 1e-9 * max(1.0, abs(lo))
    if lo > hi + eps:
        return None
    return Interval(min(lo, hi), max(lo, hi))


# ---------------------------------------------------------------------------
# Генерация данных
# ---------------------------------------------------------------------------
TRUE = {
    # а) объекты наложены друг на друга, размеры различаются
    "a": {
        "x": Box(1.0, 3.0, 1.0, 2.5),
        "y": Box(1.2, 4.0, 0.2, 2.3),
    },
    # б) объекты несовместны, сильно различны по размеру; малый у начала
    # координат, большой далеко: Y = 6 X
    "b": {
        "x": Box(0.4, 0.8, 0.2, 0.5),
        "y": Box(2.4, 4.8, 1.2, 3.0),
    },
}


def estimate_box(xs, ys, k=2.0):
    """
    Интервальный объект по выборке измерений координат.

    Границы интервала -- среднее плюс-минус k выборочных средних квадратичных
    отклонений: интервал покрытия отдельного измерения.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    return Box(xs.mean() - k * xs.std(ddof=1), xs.mean() + k * xs.std(ddof=1),
               ys.mean() - k * ys.std(ddof=1), ys.mean() + k * ys.std(ddof=1))


def generate_data(seed=7, n=2000, k=2.0):
    """
    Смоделировать измерения двух интервальных объектов для обоих размещений.

    Измерения равномерны внутри истинного объекта; интервальный объект
    восстанавливается как интервал покрытия среднего +- k СКО.
    """
    generator = np.random.default_rng(seed)
    data = {}
    for placement, boxes in TRUE.items():
        clouds, estimated = {}, {}
        for name in ("x", "y"):
            box = boxes[name]
            xs = generator.uniform(box.x_lo, box.x_hi, n)
            ys = generator.uniform(box.y_lo, box.y_hi, n)
            clouds[name] = (xs, ys)
            estimated[name] = estimate_box(xs, ys, k)
        data[placement] = {"true": boxes, "clouds": clouds,
                           "estimated": estimated}
    return data


def analyze(placement, boxes, gamma=0.9):
    """
    Полный анализ пары интервальных объектов для одного размещения.

    Возвращает коэффициент Жаккара самих объектов, точечные оценки и
    максимумы Жаккара обеих моделей, множества допустимых параметров при
    уровне gamma и полярные/декартовы оценки масштаба.
    """
    x, y = boxes["x"], boxes["y"]
    additive = additive_fit(x, y)
    multiplicative = multiplicative_fit(x, y)
    return {
        "placement": placement,
        "x": x,
        "y": y,
        "jaccard_objects": jaccard(x, y),
        "additive": additive,
        "additive_admissible": additive_admissible(x, y, gamma),
        "multiplicative": multiplicative,
        "multiplicative_admissible": multiplicative_admissible(x, y, gamma),
        "polar_ratio": polar_ratio_interval(x, y),
        "cartesian_ratio": cartesian_ratio_interval(x, y),
        "tolerance_scale": tolerance_scale_interval(x, y),
        "polar_angles_compatible": polar_angles_compatible(x, y),
        "gamma": gamma,
    }
