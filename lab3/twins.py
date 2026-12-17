"""
Анализ данных с интервальной неопределённостью. Лабораторная работа No 3.

Интервальная (твинная) регрессия: внутренние и внешние оценки.

По учебному пособию А. Н. Баженова, Т. О. Яворук «Внутренние и внешние оценки
в анализе данных. Твины и твинная регрессия» (СПбПУ, 2024).

Содержание модуля:

1. Твин (определение 2.5.1) -- пара интервалов T = (X_l, X), где X_l есть
   внутренняя (вложенная) оценка неизвестного интервала I, а X -- внешняя:
   X_l subset I subset X (2.17). Твинная арифметика Нестерова: числа p, q
   (2.21)--(2.22), функции phi, psi (2.25)--(2.26), сложение (2.27),
   умножение (2.28). Операции обязаны удовлетворять свойствам
   (2.18)--(2.19): согласованность оценок сохраняется при вычислениях.

2. Задача линейной регрессии по твинным данным. Данные -- пары (x_i, Y_i),
   где Y_i = [y_in_i, y_ex_i] -- твин измерения отклика. Матрица плана A
   точечная (строки (x_i, 1)), поэтому ТСЛАУ распадается на две ИСЛАУ:
   A theta = b_in (внутренняя) и A theta = b_ex (внешняя).

3. Исследование разрешимости: распознающий функционал (3.6)
   Tol(theta) = min_i ( rad b_i - | mid b_i - a_i theta | ),
   его максимум (точная задача линейного программирования), резервы
   совместности по уравнениям, множества решений
   Xi(b) = { theta : a_i theta in b_i } -- выпуклые многоугольники.

4. Коридор совместных зависимостей (определение 5.3.1):
   Upsilon(x) = union over theta in Xi of (alpha x + beta).
   Линейная функция на выпуклом многоугольнике достигается в вершинах,
   поэтому коридор считается точно. Внутренний и внешний коридоры вместе
   дают твин-функцию Y(x) = [Upsilon_in(x), Upsilon_ex(x)].

5. Уточнение внутренних оценок (параграф 6.1), два способа:
   * способ 1 -- для уравнений, несовместных с оптимальным точечным решением,
     внутренняя оценка заменяется внешней;
   * способ 2 -- расширенная система (6.3)--(6.4) с четырьмя комбинациями
     границ [y_in, y_in], [y_in, y_ex], [y_ex, y_in], [y_ex, y_ex], из которой
     удаляются несовместные уравнения.

Данные генерируются самостоятельно (generate_data): истинная прямая,
гетероскедастичный шум измерений, внутренние и внешние оценки -- двусторонние
ограничения погрешности; отдельный сценарий вносит «излом» в данные, при
котором внутренняя постановка становится неразрешимой.
"""

import math

import numpy as np
from intvalpy import Interval, intersection
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection


# ---------------------------------------------------------------------------
# Вспомогательные функции над интервалами
# ---------------------------------------------------------------------------
def iv(lo, hi):
    """Интервал по концам; меняет границы местами при неверном порядке."""
    return Interval(min(lo, hi), max(lo, hi))


def iwidth(interval):
    """Ширина интервала; -1 для отсутствующего (пустого)."""
    if interval is None:
        return -1.0
    return float(interval.b - interval.a)


def imid(interval):
    return 0.5 * float(interval.a + interval.b)


def irad(interval):
    return 0.5 * float(interval.b - interval.a)


def _as_interval(value):
    """Интервал из объекта интервального типа либо из пары чисел (lo, hi)."""
    if hasattr(value, "a") and hasattr(value, "b"):
        return value
    return iv(value[0], value[1])


# ---------------------------------------------------------------------------
# Твин
# ---------------------------------------------------------------------------
class Twin:
    """
    Твин -- составной интервальный объект T = (X_l, X) (определение 2.5.1).

    X_l -- внутренняя оценка (может отсутствовать), X -- внешняя оценка,
    X_l subset X. Пустая внутренняя оценка кодируется None и соответствует
    формальной записи |T|_l = -1.

    Твин оценивает неизвестный интервал I в смысле (2.17): X_l subset I
    subset X; в нотации модального анализа это интервал с интервальными
    концами [[a, a], [b, b]].
    """

    __slots__ = ("inner", "outer")

    def __init__(self, inner, outer):
        if outer is None:
            raise ValueError("внешняя оценка твина обязана существовать")
        if inner is not None and inner.a > inner.b + 1e-12:
            inner = None
        if inner is not None and not (inner.a >= outer.a - 1e-9
                                      and inner.b <= outer.b + 1e-9):
            raise ValueError(
                "требуется X_l subset X: inner=%s outer=%s" % (inner, outer))
        self.inner = inner
        self.outer = outer

    # ------------------------------------------------------------- свойства
    @property
    def width_inner(self):
        """Внутренняя длина |T|_l (ширина; -1 для вырожденного твина)."""
        return iwidth(self.inner)

    @property
    def width_outer(self):
        """Внешняя длина |T|."""
        return iwidth(self.outer)

    @property
    def degenerate(self):
        return self.inner is None

    def __repr__(self):
        if self.inner is None:
            return "Twin(empty, [%g, %g])" % (self.outer.a, self.outer.b)
        return "Twin([[%g, %g], [%g, %g]])" % (
            self.inner.a, self.inner.b, self.outer.a, self.outer.b)

    def __eq__(self, other):
        if not isinstance(other, Twin):
            return NotImplemented
        return (self.inner == other.inner and self.outer == other.outer)

    # --------------------------------------------------- дуализация (2.10)
    def dual_outer(self):
        """Дуальный интервал внешней оценки: dual[a, b] = [b, a]."""
        return iv(self.outer.b, self.outer.a)

    # -------------------------------------------------------------- сложение
    @staticmethod
    def _pq(t1, t2):
        """
        Числа p и q (2.21)--(2.22) для внутренней оценки суммы.

        p = min(a- + B+, b- + A+), q = max(a+ + B-, b+ + A-), где строчные
        буквы -- концы внутренней оценки, заглавные -- внешней.
        """
        a, A = t1.inner, t1.outer
        b, B = t2.inner, t2.outer
        if a is not None and b is not None:
            p = min(a.a + B.b, b.a + A.b)
            q = max(a.b + B.a, b.b + A.a)
        elif a is not None:
            p, q = a.a + B.b, a.b + B.a
        elif b is not None:
            p, q = b.a + A.b, b.b + A.a
        else:
            return None, None
        return float(p), float(q)

    def __add__(self, other):
        """Сложение твинов (2.27)."""
        outer = iv(self.outer.a + other.outer.a, self.outer.b + other.outer.b)
        # невырожденность внутренней оценки: |T1| <= |T2|_l или |T2| <= |T1|_l
        cond = (self.width_outer <= other.width_inner
                or other.width_outer <= self.width_inner)
        if not cond:
            return Twin(None, outer)
        p, q = Twin._pq(self, other)
        if p is None or p > q:
            return Twin(None, outer)
        return Twin(iv(p, q), outer)

    def __neg__(self):
        inner = None if self.inner is None else iv(-self.inner.b, -self.inner.a)
        return Twin(inner, iv(-self.outer.b, -self.outer.a))

    def __sub__(self, other):
        return self + (-other)

    # ------------------------------------------------------- масштабирование
    def scale(self, c):
        """
        Умножение твина на вещественное число c.

        При c > 0 это (c X_l, c X), при c < 0 границы переворачиваются.
        Свойство (2.18) выполняется точно.
        """
        if c == 0:
            return Twin(iv(0.0, 0.0), iv(0.0, 0.0))
        outer = iv(c * self.outer.a, c * self.outer.b)
        if self.inner is None:
            return Twin(None, outer)
        return Twin(iv(c * self.inner.a, c * self.inner.b), outer)

    # ------------------------------------------------------ умножение
    @staticmethod
    def _phi(i1, i2):
        """
        Функция phi (2.25): минимальный по включению интервал [c-, c+] с
        концами c- из одного интервала и c+ из другого. Пуст, если i1 и i2
        пересекаются на отрезке положительной длины (общий случай Z).

        Если I1 левее I2, минимум равен [sup I1, inf I2] -- «зазор» между
        интервалами; при касании он вырождается в точку.
        """
        if i1 is None or i2 is None:
            return None
        if i1.b <= i2.a + 1e-12:
            return iv(i1.b, i2.a)
        if i2.b <= i1.a + 1e-12:
            return iv(i2.b, i1.a)
        return None

    @staticmethod
    def _psi(i1, i2):
        """Функция psi (2.26): оболочка объединения, max по включению."""
        if i1 is None:
            return i2
        if i2 is None:
            return i1
        return iv(min(i1.a, i2.a), max(i1.b, i2.b))

    def __mul__(self, other):
        """
        Умножение твинов (2.28)--(2.31).

        Внешняя оценка -- классическое произведение внешних интервалов;
        внутренняя собирается из phi и psi по формулам пособия.
        """
        products = [self.outer.a * other.outer.a, self.outer.a * other.outer.b,
                    self.outer.b * other.outer.a, self.outer.b * other.outer.b]
        outer = iv(min(products), max(products))
        a, A = self.inner, self.outer
        b, B = other.inner, other.outer
        if a is None and b is None:
            return Twin(None, outer)
        if a is None:
            inner = Twin._phi(iv(b.a * A.a, b.a * A.b),
                             iv(b.b * A.a, b.b * A.b))
        elif b is None:
            inner = Twin._phi(iv(a.a * B.a, a.a * B.b),
                             iv(a.b * B.a, a.b * B.b))
        else:
            inner = Twin._psi(
                Twin._phi(iv(a.a * B.a, a.a * B.b), iv(a.b * B.a, a.b * B.b)),
                Twin._phi(iv(b.a * A.a, b.a * A.b), iv(b.b * A.a, b.b * A.b)),
            )
        if inner is None:
            return Twin(None, outer)
        inner = intersection(inner, outer)
        if inner is None or inner.a >= inner.b:
            return Twin(None, outer)
        return Twin(inner, outer)

    # ------------------------------------------------------- согласованность
    def contains_interval(self, value):
        """Оценивает ли твин интервал value в смысле (2.17)."""
        if value is None:
            return False
        if not (self.outer.a <= value.a + 1e-9 and value.b <= self.outer.b + 1e-9):
            return False
        if self.inner is None:
            return True
        return (self.inner.a <= value.a + 1e-9
                and value.b <= self.inner.b + 1e-9)


def twin_from_intervals(inner, outer):
    """Твин из пары интервалов; inner=None задаёт вырожденный твин."""
    return Twin(inner, outer)


# ---------------------------------------------------------------------------
# Твинные данные регрессии
# ---------------------------------------------------------------------------
class TwinData:
    """
    Набор твинных измерений (x_i, Y_i), Y_i = [y_in_i, y_ex_i].

    Матрица плана A состоит из строк (x_i, 1); неизвестные theta = (alpha,
    beta) -- наклон и сдвиг регрессионной прямой.
    """

    def __init__(self, xs, inners, outers):
        self.xs = np.asarray(xs, dtype=float)
        self.inners = [None if p is None else _as_interval(p) for p in inners]
        self.outers = [_as_interval(p) for p in outers]
        self.A = np.column_stack([self.xs, np.ones_like(self.xs)])
        self.twins = [Twin(i, o) for i, o in zip(self.inners, self.outers)]
        self.true = None

    def __len__(self):
        return self.xs.size

    def twin(self, index):
        return self.twins[index]

    def _items(self, which):
        if which == "outer":
            return list(self.outers)
        return [i if i is not None else o
                for i, o in zip(self.inners, self.outers)]

    def mids_rads(self, which="outer"):
        """Центры mid b_i и радиусы rad b_i вектора правых частей (3.6)."""
        items = self._items(which)
        mids = np.array([imid(v) for v in items])
        rads = np.array([irad(v) for v in items])
        return mids, rads

    def bounds(self, which="outer"):
        """Нижние и верхние границы правых частей."""
        items = self._items(which)
        lo = np.array([v.a for v in items])
        hi = np.array([v.b for v in items])
        return lo, hi

    def replaced(self, indices):
        """Копия данных, у которой для заданных номеров внутренняя оценка
        заменена внешней (способ 1 параграфа 6.1)."""
        inners = list(self.inners)
        for i in indices:
            inners[i] = self.outers[i]
        return TwinData(self.xs, inners, self.outers)


# ---------------------------------------------------------------------------
# Распознающий функционал и его максимум (3.6)
# ---------------------------------------------------------------------------
def tol_functional(theta, mids, rads, A):
    """
    Распознающий функционал (3.6):
    Tol(theta) = min_i ( rad b_i - | mid b_i - a_i theta | ).
    """
    residual = np.abs(mids - A @ np.asarray(theta, dtype=float))
    return float(np.min(rads - residual))


def tol_by_equation(theta, mids, rads, A):
    """Резервы совместности env_i по каждому уравнению."""
    residual = np.abs(mids - A @ np.asarray(theta, dtype=float))
    return rads - residual


def maximize_tol(mids, rads, A):
    """
    Точный максимум распознающего функционала.

    Функция min_i (rad_i - |mid_i - a_i theta|) вогнута по theta, поэтому её
    максимум находится линейным программированием над надграфиком:
    maximize t при a_i theta + t <= rad_i + mid_i и -a_i theta + t <= rad_i - mid_i.
    Возвращает (theta_max, tolmax, env).
    """
    m = A.shape[0]
    ineq = np.zeros((2 * m, 3))
    ineq[:m, :2] = A
    ineq[:m, 2] = 1.0
    ineq[m:, :2] = -A
    ineq[m:, 2] = 1.0
    rhs = np.concatenate([rads + mids, rads - mids])
    result = linprog(c=[0.0, 0.0, -1.0], A_ub=ineq, b_ub=rhs,
                     bounds=[(None, None), (None, None), (None, None)],
                     method="highs")
    if not result.success:
        raise RuntimeError("максимум распознающего функционала не найден: %s"
                           % result.message)
    theta = result.x[:2]
    tolmax = -result.fun
    return theta, float(tolmax), tol_by_equation(theta, mids, rads, A)


# ---------------------------------------------------------------------------
# Множества решений
# ---------------------------------------------------------------------------
def solution_polygon(A, lo, hi):
    """
    Множество решений Xi = { theta : lo_i <= a_i theta <= hi_i } как выпуклый
    многоугольник (пересечение полос). Возвращает вершины (N, 2) либо None,
    если множество пусто.

    Для точечной матрицы плана это одновременно допусковое и объединённое
    множество решений: ограничения на theta линейны и задают выпуклое
    компактное множество (параллелограмм при двух уравнениях).
    """
    m = A.shape[0]
    halfspaces = np.zeros((2 * m, 3))
    halfspaces[:m, :2] = A
    halfspaces[:m, 2] = -hi
    halfspaces[m:, :2] = -A
    halfspaces[m:, 2] = lo
    mids = 0.5 * (lo + hi)
    rads = 0.5 * (hi - lo)
    theta, tolmax, _ = maximize_tol(mids, rads, A)
    if tolmax <= 0:
        return None
    interior = np.array([theta[0], theta[1]])
    try:
        hs = HalfspaceIntersection(halfspaces, interior)
    except Exception:
        return None
    vertices = hs.intersections
    if vertices.size == 0:
        return None
    return vertices


def polygon_hull_box(vertices):
    """Интервальная оболочка многоугольника по координатам (alpha, beta)."""
    if vertices is None or len(vertices) == 0:
        return None, None
    return (iv(vertices[:, 0].min(), vertices[:, 0].max()),
            iv(vertices[:, 1].min(), vertices[:, 1].max()))


def twin_of_parameters(vertices_in, vertices_ex):
    """
    Твин-оценка вектора параметров регрессии.

    Обозначим через I множество параметров, согласованных с истинными данными.
    Тогда Xi_in subset I subset Xi_ex: всякий параметр, согласованный с
    внутренними (наиболее правдоподобными) значениями отклика, согласован и с
    внешними, поскольку b_in subset b_ex, а множество решений монотонно по
    правой части. Значит пара (Xi_in, Xi_ex) есть оценка неизвестного множества
    в смысле (2.17), а её покоординатные оболочки дают твин:

        X_l = оболочка Xi_in,   X = оболочка Xi_ex.

    Если внутренняя задача неразрешима (Xi_in пусто), твин вырождается в
    (empty, X) -- формальная запись |T|_l = -1. Именно этот случай устраняют
    методы уточнения параграфа 6.1.
    """
    inner_alpha, inner_beta = polygon_hull_box(vertices_in)
    outer_alpha, outer_beta = polygon_hull_box(vertices_ex)
    if outer_alpha is None:
        return None
    return (Twin(inner_alpha, outer_alpha), Twin(inner_beta, outer_beta))


# ---------------------------------------------------------------------------
# Коридор совместных зависимостей (определение 5.3.1)
# ---------------------------------------------------------------------------
def corridor(vertices, xs):
    """
    Сечения коридора совместных зависимостей
    Upsilon(x) = union over theta in Xi of (alpha x + beta).
    Линейная функция на выпуклом многоугольнике достигается в вершинах,
    поэтому ответ точен. Возвращает массив (len(xs), 2) границ или None.
    """
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    if vertices is None or len(vertices) == 0:
        return None
    values = np.outer(xs, vertices[:, 0]) + vertices[:, 1]
    return np.column_stack([values.min(axis=1), values.max(axis=1)])


def corridor_at(vertices, x):
    """Сечение коридора в одной точке как интервал."""
    cut = corridor(vertices, [x])
    if cut is None:
        return None
    return iv(float(cut[0, 0]), float(cut[0, 1]))


def twin_corridor(twin_alpha, twin_beta, xs):
    """
    Коридор, полученный твинной арифметикой по твинам параметров:
    Y(x) = x * T_alpha + T_beta. Это согласованная (по (2.19)) верхняя оценка
    точного коридора; сравнивается с точным в отчёте.
    """
    xs = np.atleast_1d(np.asarray(xs, dtype=float))
    outers, inners = [], []
    for x in xs:
        term = twin_alpha.scale(float(x)) + twin_beta
        outers.append((term.outer.a, term.outer.b))
        inners.append(None if term.inner is None else (term.inner.a,
                                                       term.inner.b))
    return xs, inners, outers


# ---------------------------------------------------------------------------
# Полный анализ твинной регрессии
# ---------------------------------------------------------------------------
def polygon_area(vertices):
    """
    Площадь многоугольника решений.

    HalfspaceIntersection возвращает вершины без гарантии порядка, поэтому
    площадь считается по выпуклой оболочке.
    """
    if vertices is None or len(vertices) < 3:
        return 0.0
    try:
        return float(ConvexHull(vertices).volume)
    except Exception:
        return 0.0


def analyze(data, x_probe=5.0):
    """
    Полный анализ твинной регрессии.

    Для внутренней (b_in) и внешней (b_ex) постановок строятся: максимум
    распознающего функционала, резервы совместности по уравнениям, множества
    решений Xi, сечения коридоров совместных зависимостей и твин-оценка
    вектора параметров (Xi_in, Xi_ex).

    Дополнительно возвращается твин коридора в точке x_probe:
    Y(x) = [Upsilon_in(x), Upsilon_ex(x)], -- это и есть твин-функция,
    одновременное описание внутренней и внешней оценки предсказания.
    """
    result = {"data": data, "x_probe": x_probe}
    for which in ("inner", "outer"):
        mids, rads = data.mids_rads(which)
        lo, hi = data.bounds(which)
        theta, tolmax, env = maximize_tol(mids, rads, data.A)
        vertices = solution_polygon(data.A, lo, hi)
        cut = corridor_at(vertices, x_probe)
        result[which] = {
            "theta": theta,
            "tolmax": tolmax,
            "env": env,
            "vertices": vertices,
            "solvable": tolmax >= -1e-9 and vertices is not None,
            "area": polygon_area(vertices),
            "cut": cut,
            "cut_width": iwidth(cut),
        }
    result["twins"] = twin_of_parameters(result["inner"]["vertices"],
                                         result["outer"]["vertices"])
    if result["outer"]["cut"] is None:
        result["corridor_twin"] = None
    elif result["inner"]["cut"] is None:
        result["corridor_twin"] = Twin(None, result["outer"]["cut"])
    else:
        result["corridor_twin"] = Twin(result["inner"]["cut"],
                                       result["outer"]["cut"])
    tin, tex = result["inner"]["tolmax"], result["outer"]["tolmax"]
    result["reserves_ratio"] = tex / tin if tin > 1e-12 else None
    win, wex = result["inner"]["cut_width"], result["outer"]["cut_width"]
    result["width_ratio"] = (wex / win
                             if win is not None and win > 1e-12 else None)
    return result


# ---------------------------------------------------------------------------
# Уточнение внутренних оценок (параграф 6.1)
# ---------------------------------------------------------------------------
def refine_method1(data, x_probe=5.0):
    """
    Способ 1: находятся уравнения, несовместные с оптимальным точечным
    решением внутренней задачи (отрицательный резерв), и для них внутренняя
    оценка заменяется внешней. Затем задача решается заново.
    """
    mids, rads = data.mids_rads("inner")
    theta, tolmax, env = maximize_tol(mids, rads, data.A)
    bad = [int(i) for i in np.nonzero(env < -1e-9)[0]]
    refined = data.replaced(bad)
    return {"replaced": bad, "data": refined, "result": analyze(refined, x_probe),
            "theta0": theta, "tolmax0": tolmax}


def extended_system(data):
    """
    Расширенная система (6.3)--(6.4): четыре комбинации внутренних и внешних
    границ правых частей. Возвращает матрицу плана и векторы границ.
    """
    lo_in, hi_in = data.bounds("inner")
    lo_ex, hi_ex = data.bounds("outer")
    A_rows, lo_rows, hi_rows = [], [], []
    for k in range(len(data)):
        lin, hin = lo_in[k], hi_in[k]
        lex, hex_ = lo_ex[k], hi_ex[k]
        for low, high in ((lin, hin), (lin, hex_), (lex, hin), (lex, hex_)):
            A_rows.append(data.A[k])
            lo_rows.append(min(low, high))
            hi_rows.append(max(low, high))
    return np.array(A_rows), np.array(lo_rows), np.array(hi_rows)


def refine_method2(data, x_probe=5.0):
    """
    Способ 2: решается расширенная система (6.4), затем из неё удаляются
    несовместные уравнения (отрицательный резерв при оптимальном theta), и
    система решается повторно. Множество решений уже, чем у способа 1,
    поскольку наложено больше ограничений.

    Удаление уравнений само по себе расширяет множество, поэтому за
    уточнённую (внутреннюю) грань твина берётся пересечение результата со
    множеством внешней постановки: все четыре комбинации границ вложены в
    [y_ex, y_ex], так что включение Xi subset Xi_ex выполняется по построению
    и пара граней согласована с (2.17).
    """
    A_ext, lo_ext, hi_ext = extended_system(data)
    mids = 0.5 * (lo_ext + hi_ext)
    rads = 0.5 * (hi_ext - lo_ext)
    theta, tolmax, env = maximize_tol(mids, rads, A_ext)
    keep = [int(i) for i in np.nonzero(env >= -1e-9)[0]]
    if not keep:
        keep = list(range(len(A_ext)))
    A_keep = A_ext[keep]
    lo_keep, hi_keep = lo_ext[keep], hi_ext[keep]
    mids_keep = 0.5 * (lo_keep + hi_keep)
    rads_keep = 0.5 * (hi_keep - lo_keep)
    theta2, tolmax2, env2 = maximize_tol(mids_keep, rads_keep, A_keep)
    vertices = solution_polygon(A_keep, lo_keep, hi_keep)
    lo_ex, hi_ex = data.bounds("outer")
    vertices_ex = solution_polygon(data.A, lo_ex, hi_ex)
    twins = twin_of_parameters(vertices, vertices_ex)
    cut = corridor_at(vertices, x_probe)
    return {"theta": theta2, "tolmax": tolmax2, "env": env2,
            "vertices": vertices, "vertices_ex": vertices_ex,
            "twins": twins,
            "dropped": len(A_ext) - len(keep), "total": len(A_ext),
            "kept": len(keep), "area": polygon_area(vertices),
            "cut": cut, "cut_width": iwidth(cut)}


# ---------------------------------------------------------------------------
# Генерация данных
# ---------------------------------------------------------------------------
def generate_data(seed=7, n=9, alpha=1.8, beta=3.5, noise=0.01,
                  inner_frac=0.02, outer_frac=0.10, kink_index=None,
                  kink_shift=0.0):
    """
    Смоделировать твинные измерения линейной зависимости.

    Истинная прямая y = alpha x + beta; отсчёты x равномёрны от 1 до n.
    Измерение содержит гетероскедастичную погрешность со средним квадратичным
    отклонением noise * y_i. Внутренняя оценка -- двустороннее ограничение
    +- inner_frac * y_i (наиболее правдоподобные значения), внешняя --
    +- outer_frac * y_i (гарантированные границы). Порядок величин (2 % и
    10 %) соответствует практическому примеру пособия.

    kink_index и kink_shift вносят «излом»: сдвиг одного измерения, при
    котором внутренняя постановка теряет разрешимость.
    """
    generator = np.random.default_rng(seed)
    xs = np.linspace(1.0, float(n), n)
    true_y = alpha * xs + beta
    sigma = noise * true_y
    measured = true_y + generator.normal(0.0, sigma)
    if kink_index is not None:
        measured[kink_index] += kink_shift * true_y[kink_index]
    inners = [(y - inner_frac * y, y + inner_frac * y) for y in measured]
    outers = [(y - outer_frac * y, y + outer_frac * y) for y in measured]
    data = TwinData(xs, inners, outers)
    data.true = {"alpha": alpha, "beta": beta, "measured": measured,
                 "sigma": sigma}
    return data


SCENARIOS = {
    # чистые данные: разрешима и внутренняя, и внешняя постановки
    "clean": dict(seed=7, n=9, alpha=1.8, beta=3.5),
    # «излом» в 4 %: внутренняя постановка ещё разрешима, но находится близко
    # к грани разрешимости -- отношение ширин коридоров велико
    "edge": dict(seed=7, n=9, alpha=1.8, beta=3.5, kink_index=5,
                 kink_shift=0.04),
    # «излом» в 6 %: вне внутренней оценки (+-2 %), но внутри внешней
    # (+-10 %), поэтому внутренняя постановка неразрешима, внешняя разрешима
    "kink": dict(seed=7, n=9, alpha=1.8, beta=3.5, kink_index=5,
                 kink_shift=0.06),
    # сильный излом в 45 %: выходит за внешние границы, неразрешима и
    # внешняя постановка
    "broken": dict(seed=7, n=9, alpha=1.8, beta=3.5, kink_index=5,
                   kink_shift=0.45),
}


def make_scenarios():
    """Сценарии данных: чистые, у грани разрешимости, неразрешимая
    внутренняя постановка, неразрешимая и внешняя постановка."""
    return {name: generate_data(**params) for name, params in SCENARIOS.items()}


def summary_row(data, x_probe=5.0):
    """Числовая строка сводной таблицы по набору твинных данных."""
    res = analyze(data, x_probe)
    row = {"tol_in": res["inner"]["tolmax"], "tol_ex": res["outer"]["tolmax"],
           "theta_in": res["inner"]["theta"], "theta_ex": res["outer"]["theta"],
           "wid_in": res["inner"]["cut_width"],
           "wid_ex": res["outer"]["cut_width"],
           "ratio": res["width_ratio"], "result": res}
    return row
