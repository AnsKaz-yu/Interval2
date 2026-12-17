"""
Иллюстрации и таблицы к лабораторной работе No 3 курса
«Анализ данных с интервальной неопределённостью»: твинная регрессия,
внутренние и внешние оценки.

Строятся:
* схема твина на вещественной оси (внутренняя и внешняя грань);
* твинные данные обоих содержательных сценариев;
* множества решений внутренней и внешней постановок на плоскости параметров
  с твинными гранями;
* коридоры совместных зависимостей;
* влияние «излома» в данных на резервы совместности и ширины коридоров;
* сравнение двух способов уточнения неразрешимой внутренней постановки;
* сводная таблица результатов.

Запуск:  python figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from twins import (Twin, analyze, corridor, corridor_at, generate_data, iv,
                   iwidth, make_scenarios, polygon_area, refine_method1,
                   refine_method2, solution_polygon, twin_corridor)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")

X_PROBE = 5.0
COLORS = {"inner": "tab:blue", "outer": "tab:orange"}


# ---------------------------------------------------------------------------
# Рис. 1. Схема твина
# ---------------------------------------------------------------------------
def twin_scheme_figure(filename="twin_scheme.pdf"):
    """Графическое представление твина как интервала с интервальными концами."""
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 3.6))

    ax = axes[0]
    outer = (-1.0, 6.0)
    inner = (0.0, 5.0)
    ax.plot(outer, [0, 0], color="0.3", lw=1.0, zorder=1)
    ax.add_patch(plt.Rectangle((inner[0], -0.16), inner[1] - inner[0], 0.32,
                               facecolor="0.35", edgecolor="none", zorder=3))
    ax.add_patch(plt.Rectangle((outer[0], -0.10), outer[1] - outer[0], 0.20,
                               facecolor="0.8", edgecolor="none", zorder=2))
    for value, name in ((inner[0], r"$a^-$"), (inner[1], r"$a^+$"),
                        (outer[0], r"$A^-$"), (outer[1], r"$A^+$")):
        ax.annotate(name, (value, 0.28), ha="center", fontsize=11)
    ax.annotate("твин $T=(X_{in},\\,X_{ex})$", (2.5, -0.45), ha="center",
                fontsize=10)
    ax.set_ylim(-0.7, 0.6)
    ax.set_xlim(-2.0, 7.2)
    ax.set_yticks([])
    ax.set_title("Твин: внутренняя $X_{in}=[a^-,a^+]$ и "
                 "внешняя $X_{ex}=[A^-,A^+]$ оценки", fontsize=10)

    ax = axes[1]
    A = Twin(iv(0, 5), iv(-1, 6))
    B = Twin(iv(2, 3), iv(1, 4))
    S = A + B
    rows = [(A, "tab:red", r"$T_1=[[0,5],[-1,6]]$"),
            (B, "tab:blue", r"$T_2=[[2,3],[1,4]]$"),
            (S, "tab:green", r"$T_1+T_2=[[4,6],[0,10]]$")]
    for k, (twin, color, label) in enumerate(rows):
        y = -k * 0.5
        ax.plot((twin.outer.a, twin.outer.b), [y, y], color=color, lw=8,
                alpha=0.30, solid_capstyle="butt")
        ax.plot((twin.inner.a, twin.inner.b), [y, y], color=color, lw=8,
                alpha=0.85, solid_capstyle="butt")
        ax.annotate(label, (6.6, y), va="center", fontsize=9.5, color=color)
    ax.set_xlim(-2.0, 12.6)
    ax.set_ylim(-1.35, 0.55)
    ax.set_yticks([])
    ax.set_xticks(np.arange(-1, 11, 1))
    ax.set_title("Пример 4 пособия: твинная сумма (2.27)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 2. Твинные данные
# ---------------------------------------------------------------------------
def data_figure(filename="data.pdf"):
    """Измерения с внутренней и внешней оценками для двух сценариев."""
    scenarios = make_scenarios()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    titles = {"clean": "чистые данные: внутренняя постановка разрешима",
              "kink": "данные с изломом: внутренняя постановка неразрешима"}
    for ax, name in zip(axes, ("clean", "kink")):
        data = scenarios[name]
        xs = data.xs
        for k in range(len(data)):
            outer = data.outers[k]
            inner = data.inners[k]
            ax.plot([xs[k], xs[k]], [outer.a, outer.b], color=COLORS["outer"],
                    lw=6, alpha=0.35, solid_capstyle="butt")
            ax.plot([xs[k], xs[k]], [inner.a, inner.b], color=COLORS["inner"],
                    lw=6, alpha=0.9, solid_capstyle="butt")
            ax.plot(xs[k], 0.5 * (outer.a + outer.b), ".", color="k", ms=4)
        true_y = data.true["alpha"] * xs + data.true["beta"]
        ax.plot(xs, true_y, "-", color="k", lw=1.0, label="истинная прямая")
        ax.set_title(titles[name], fontsize=9.5)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(alpha=0.3)
        handles = [plt.Line2D([], [], color=COLORS["inner"], lw=6,
                              label="внутренняя оценка $y_{in}$"),
                   plt.Line2D([], [], color=COLORS["outer"], lw=6, alpha=0.5,
                              label="внешняя оценка $y_{ex}$")]
        handles.append(plt.Line2D([], [], color="k", lw=1.0,
                                  label="истинная прямая"))
        ax.legend(handles=handles, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 3. Множества решений на плоскости параметров
# ---------------------------------------------------------------------------
def solution_sets_figure(filename="solution_sets.pdf"):
    """Множества решений Xi_in и Xi_ex с твинными гранями по координатам."""
    scenarios = make_scenarios()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for ax, name in zip(axes, ("clean", "kink")):
        res = analyze(scenarios[name])
        for which in ("outer", "inner"):
            vertices = res[which]["vertices"]
            if vertices is None:
                continue
            order = _cyclic_order(vertices)
            poly = vertices[order]
            ax.fill(poly[:, 0], poly[:, 1], color=COLORS[which], alpha=0.25,
                    label=("$\\Xi_{in}$" if which == "inner"
                           else "$\\Xi_{ex}$"))
            ax.plot(np.append(poly[:, 0], poly[0, 0]),
                    np.append(poly[:, 1], poly[0, 1]),
                    color=COLORS[which], lw=1.6)
        twins = res["twins"]
        if twins is not None:
            # покоординатные грани твина параметров: внешняя -- сплошная
            # рамка, внутренняя -- пунктир
            (ta, tb) = twins
            ax.add_patch(plt.Rectangle((ta.outer.a, tb.outer.a),
                                       ta.outer.b - ta.outer.a,
                                       tb.outer.b - tb.outer.a,
                                       fill=False, edgecolor="k", lw=1.0,
                                       ls="-", label="внешняя грань твина"))
            if ta.inner is not None and tb.inner is not None:
                ax.add_patch(plt.Rectangle((ta.inner.a, tb.inner.a),
                                           ta.inner.b - ta.inner.a,
                                           tb.inner.b - tb.inner.a,
                                           fill=False, edgecolor="k", lw=1.2,
                                           ls="--",
                                           label="внутренняя грань твина"))
        truth = scenarios[name].true
        ax.plot(truth["alpha"], truth["beta"], "x", color="k", ms=9,
                mew=2, label="истинные параметры")
        # add_patch не участвует в автоскейле: пределы задаются явно
        all_vertices = [v for v in (res["inner"]["vertices"],
                                    res["outer"]["vertices"])
                        if v is not None]
        if all_vertices:
            combined = np.vstack(all_vertices)
            pad = 0.08 * np.maximum(combined.max(axis=0) - combined.min(axis=0),
                                    1e-3)
            ax.set_xlim(combined[:, 0].min() - pad[0],
                        combined[:, 0].max() + pad[0])
            ax.set_ylim(combined[:, 1].min() - pad[1],
                        combined[:, 1].max() + pad[1])
        ax.set_xlabel("наклон $\\alpha$")
        ax.set_ylabel("сдвиг $\\beta$")
        ax.set_title("данные: %s" % name, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def _cyclic_order(vertices):
    center = vertices.mean(axis=0)
    angles = np.arctan2(vertices[:, 1] - center[1], vertices[:, 0] - center[0])
    return np.argsort(angles)


# ---------------------------------------------------------------------------
# Рис. 4. Коридоры совместных зависимостей
# ---------------------------------------------------------------------------
def corridor_figure(filename="corridors.pdf"):
    """Внутренний и внешний коридоры для двух сценариев."""
    scenarios = make_scenarios()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for ax, name in zip(axes, ("clean", "kink")):
        data = scenarios[name]
        res = analyze(data)
        xs = np.linspace(data.xs.min() - 0.4, data.xs.max() + 0.4, 200)
        for which in ("outer", "inner"):
            cut = corridor(res[which]["vertices"], xs)
            if cut is None:
                continue
            ax.fill_between(xs, cut[:, 0], cut[:, 1], color=COLORS[which],
                            alpha=0.30,
                            label=("внутренний коридор $\\Upsilon_{in}$"
                                   if which == "inner"
                                   else "внешний коридор $\\Upsilon_{ex}$"))
            ax.plot(xs, cut[:, 0], color=COLORS[which], lw=1.0)
            ax.plot(xs, cut[:, 1], color=COLORS[which], lw=1.0)
        for k in range(len(data)):
            outer = data.outers[k]
            inner = data.inners[k]
            ax.plot([data.xs[k], data.xs[k]], [outer.a, outer.b],
                    color=COLORS["outer"], lw=4, alpha=0.5,
                    solid_capstyle="butt")
            ax.plot([data.xs[k], data.xs[k]], [inner.a, inner.b],
                    color=COLORS["inner"], lw=4, solid_capstyle="butt")
        true_y = data.true["alpha"] * data.xs + data.true["beta"]
        ax.plot(data.xs, true_y, "k-", lw=0.9, label="истинная прямая")
        cut_in = res["inner"]["cut"]
        if cut_in is not None:
            ax.plot([X_PROBE] * 2, [cut_in.a, cut_in.b], color="k", lw=2.5,
                    solid_capstyle="butt")
        ax.set_title("данные %s: сечение при $x=%.1f$" % (name, X_PROBE),
                     fontsize=10)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 5. Влияние излома
# ---------------------------------------------------------------------------
def kink_scan_figure(filename="kink_scan.pdf"):
    """Резервы совместности и отношение ширин коридоров против величины излома."""
    shifts = np.linspace(0.0, 0.22, 111)
    tol_in, tol_ex, ratio, wid_ex = [], [], [], []
    for shift in shifts:
        data = generate_data(seed=7, n=9, alpha=1.8, beta=3.5, kink_index=5,
                             kink_shift=shift)
        res = analyze(data, x_probe=X_PROBE)
        tol_in.append(res["inner"]["tolmax"])
        tol_ex.append(res["outer"]["tolmax"])
        wid_ex.append(res["outer"]["cut_width"])
        ratio.append(res["width_ratio"] if res["width_ratio"] else np.nan)
    tol_in = np.array(tol_in)
    tol_ex = np.array(tol_ex)
    ratio = np.array(ratio)
    wid_ex = np.array(wid_ex)
    cross = np.interp(0.0, tol_in[::-1], shifts[::-1])

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    ax = axes[0]
    ax.plot(shifts, tol_in, color=COLORS["inner"], lw=1.8,
            label="$\\mathrm{Tol}_{in}$ (внутренняя)")
    ax.plot(shifts, tol_ex, color=COLORS["outer"], lw=1.8,
            label="$\\mathrm{Tol}_{ex}$ (внешняя)")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.axvline(cross, color="tab:red", lw=1.2, ls=":",
               label=f"граница разрешимости $\\approx {cross:.3f}$")
    ax.set_xlabel("величина излома $\\Delta / y$")
    ax.set_ylabel("максимум распознающего функционала")
    ax.set_title("потеря разрешимости внутренней постановки", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    ax.plot(shifts, ratio, color="tab:green", lw=1.8,
            label="$\\mathrm{wid}\\,\\Upsilon_{ex}/\\mathrm{wid}\\,\\Upsilon_{in}$")
    ax.plot(shifts, wid_ex, color=COLORS["outer"], lw=1.4, ls="--",
            label="$\\mathrm{wid}\\,\\Upsilon_{ex}$")
    ax.set_yscale("log")
    ax.set_xlabel("величина излома $\\Delta / y$")
    ax.set_ylabel("отношение ширин / ширина (лог)")
    ax.set_title("расхождение внутренних и внешних оценок", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)
    return cross


# ---------------------------------------------------------------------------
# Рис. 6. Уточнение внутренних оценок
# ---------------------------------------------------------------------------
def refinement_figure(filename="refinement.pdf"):
    """Множества решений: внешнее, способ 1, способ 2."""
    data = make_scenarios()["kink"]
    res = analyze(data)
    m1 = refine_method1(data, x_probe=X_PROBE)
    m2 = refine_method2(data, x_probe=X_PROBE)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    ax = axes[0]
    sets = [("внешнее $\\Xi_{ex}$", res["outer"]["vertices"], COLORS["outer"],
             0.20),
            ("способ 1", m1["result"]["inner"]["vertices"], "tab:purple", 0.30),
            ("способ 2", m2["vertices"], "tab:green", 0.40)]
    for label, vertices, color, alpha in sets:
        if vertices is None:
            continue
        order = _cyclic_order(vertices)
        poly = vertices[order]
        ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=alpha, label=label)
        ax.plot(np.append(poly[:, 0], poly[0, 0]),
                np.append(poly[:, 1], poly[0, 1]), color=color, lw=1.5)
    truth = data.true
    ax.plot(truth["alpha"], truth["beta"], "kx", ms=10, mew=2,
            label="истинные параметры")
    ax.set_xlabel("наклон $\\alpha$")
    ax.set_ylabel("сдвиг $\\beta$")
    ax.set_title("уточнение множества параметров", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    ax = axes[1]
    xs = np.linspace(data.xs.min() - 0.4, data.xs.max() + 0.4, 200)
    for label, vertices, color, alpha in sets:
        cut = corridor(vertices, xs)
        if cut is None:
            continue
        ax.fill_between(xs, cut[:, 0], cut[:, 1], color=color, alpha=alpha,
                        label=label.replace("$\\Xi_{ex}$", "коридор"))
    for k in range(len(data)):
        outer = data.outers[k]
        inner = data.inners[k]
        ax.plot([data.xs[k], data.xs[k]], [outer.a, outer.b],
                color=COLORS["outer"], lw=4, alpha=0.5, solid_capstyle="butt")
        ax.plot([data.xs[k], data.xs[k]], [inner.a, inner.b],
                color=COLORS["inner"], lw=4, solid_capstyle="butt")
    ax.plot(data.xs, truth["alpha"] * data.xs + truth["beta"], "k-", lw=0.9)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("коридоры совместных зависимостей", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 7. Твинная арифметика против точного коридора
# ---------------------------------------------------------------------------
def twin_corridor_figure(filename="twin_corridor.pdf"):
    """Сравнение коридора из твинной арифметики и точного вершинного коридора."""
    data = make_scenarios()["clean"]
    res = analyze(data)
    twins = res["twins"]
    xs = data.xs
    grid, inners, outers = twin_corridor(twins[0], twins[1], xs)
    exact = corridor(res["outer"]["vertices"], xs)

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.fill_between(grid, exact[:, 0], exact[:, 1], color="tab:blue",
                    alpha=0.35, label="точный коридор по вершинам $\\Xi_{ex}$")
    ax.plot(grid, exact[:, 0], color="tab:blue", lw=1.2)
    ax.plot(grid, exact[:, 1], color="tab:blue", lw=1.2)
    ax.plot(grid, [o[0] for o in outers], color="tab:red", lw=1.4, ls="--",
            label="твинная арифметика $x T_\\alpha + T_\\beta$")
    ax.plot(grid, [o[1] for o in outers], color="tab:red", lw=1.4, ls="--")
    truth = data.true
    ax.plot(xs, truth["alpha"] * xs + truth["beta"], "k-", lw=0.9,
            label="истинная прямая")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("твинная арифметика даёт согласованную верхнюю оценку "
                 "коридора", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Таблица результатов
# ---------------------------------------------------------------------------
def latex_results_table(filename="table_results.tex"):
    scenarios = make_scenarios()
    columns = ("clean", "edge", "kink", "broken")

    def fmt(value, digits=4):
        if value is None:
            return "---"
        if isinstance(value, (tuple, list, np.ndarray)):
            return "(%s)" % "; ".join(f"{v:.{digits}f}" for v in value)
        return f"{value:.{digits}f}"

    analyses = {name: analyze(scenarios[name], x_probe=X_PROBE)
                for name in columns}

    rows = []

    def row(label, getter, digits=4):
        cells = []
        for name in columns:
            cells.append(fmt(getter(analyses[name], scenarios[name]), digits))
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")

    def twin_text(twins, index):
        if twins is None:
            return "---"
        twin = twins[index]
        if twin.inner is None:
            return f"[{twin.outer.a:.3f}; {twin.outer.b:.3f}]"
        return (f"[{twin.inner.a:.3f}; {twin.inner.b:.3f}]"
                f" / [{twin.outer.a:.3f}; {twin.outer.b:.3f}]")

    row("$\\mathrm{Tol}_{in}$", lambda r, d: r["inner"]["tolmax"])
    row("$\\mathrm{Tol}_{ex}$", lambda r, d: r["outer"]["tolmax"])
    row("$\\mathrm{Tol}_{ex}/\\mathrm{Tol}_{in}$",
        lambda r, d: r["reserves_ratio"], 3)
    row("$\\hat\\theta_{in}$", lambda r, d: tuple(r["inner"]["theta"]))
    row("$\\hat\\theta_{ex}$", lambda r, d: tuple(r["outer"]["theta"]))
    row("$S(\\Xi_{in})$", lambda r, d: r["inner"]["area"])
    row("$S(\\Xi_{ex})$", lambda r, d: r["outer"]["area"])
    row("$\\widx\\Upsilon_{in}(5)$",
        lambda r, d: None if r["inner"]["cut"] is None
        else r["inner"]["cut_width"])
    row("$\\widx\\Upsilon_{ex}(5)$",
        lambda r, d: None if r["outer"]["cut"] is None
        else r["outer"]["cut_width"])
    row("$\\widx\\Upsilon_{ex}/\\widx\\Upsilon_{in}$",
        lambda r, d: r["width_ratio"], 3)

    head = ("\\begin{table}[htbp]\n\\centering\n\\small\n"
            "\\setlength{\\tabcolsep}{5pt}\n"
            "\\begin{tabular}{|l|cccc|}\n\\hline\n"
            "величина & \\texttt{clean} & \\texttt{edge} & \\texttt{kink} & "
            "\\texttt{broken} \\\\\n\\hline\\hline\n")
    body = "\n".join(rows) + "\n\\hline\n"
    footer = ("\\end{tabular}\n"
              "\\caption{Твинная регрессия по самостоятельно сгенерированным "
              "данным: резервы совместности, точечные оценки, множества "
              "решений и коридоры в четырёх сценариях}\n"
              "\\label{tab:twins}\n\\end{table}\n")
    with open(os.path.join(OUT, filename), "w", encoding="utf-8") as f:
        f.write(head + body + footer)

    twin_rows = []
    for index, symbol in ((0, "\\alpha"), (1, "\\beta")):
        cells = [twin_text(analyses[name]["twins"], index) for name in columns]
        twin_rows.append(f"$T_{symbol}$ & " + " & ".join(cells) + r" \\")
    head2 = ("\\begin{table}[htbp]\n\\centering\n\\small\n"
             "\\setlength{\\tabcolsep}{4pt}\n"
             "\\begin{tabular}{|l|cccc|}\n\\hline\n"
             " & \\texttt{clean} & \\texttt{edge} & \\texttt{kink} & "
             "\\texttt{broken} \\\\\n\\hline\\hline\n")
    body2 = "\n".join(twin_rows) + "\n\\hline\n"
    footer2 = ("\\end{tabular}\n"
               "\\caption{Твин-оценки параметров регрессии: внутренняя "
               "грань / внешняя грань. Прочерк означает вырожденный твин "
               "$(\\varnothing, X)$ --- внутренней оценки нет}\n"
               "\\label{tab:twins-params}\n\\end{table}\n")
    with open(os.path.join(OUT, "table_twins.tex"), "w", encoding="utf-8") as f:
        f.write(head2 + body2 + footer2)


def latex_refinement_table(filename="table_refinement.tex"):
    """Таблица сравнения двух способов уточнения неразрешимой постановки."""
    data = make_scenarios()["kink"]
    base = analyze(data, x_probe=X_PROBE)
    m1 = refine_method1(data, x_probe=X_PROBE)
    m2 = refine_method2(data, x_probe=X_PROBE)

    def twin_text(twins, index):
        if twins is None:
            return "---"
        twin = twins[index]
        if twin.inner is None:
            return f"[{twin.outer.a:.3f}; {twin.outer.b:.3f}]"
        return (f"[{twin.inner.a:.3f}; {twin.inner.b:.3f}]"
                f" / [{twin.outer.a:.3f}; {twin.outer.b:.3f}]")

    rows = [
        ("$\\mathrm{Tol}$", f"{base['inner']['tolmax']:.4f}",
         f"{m1['result']['inner']['tolmax']:.4f}", f"{m2['tolmax']:.4f}"),
        ("разрешима", "нет", "да", "да"),
        ("число уравнений", f"{len(data)}",
         f"{len(data)} (заменено {len(m1['replaced'])})",
         f"{m2['kept']} из {m2['total']}"),
        ("$S(\\Xi)$", "---", f"{m1['result']['inner']['area']:.5f}",
         f"{m2['area']:.5f}"),
        ("$\\mathrm{wid}\\,\\Upsilon(5)$", "---",
         f"{m1['result']['inner']['cut_width']:.4f}",
         f"{m2['cut_width']:.4f}"),
        ("$T_\\alpha$", twin_text(base["twins"], 0),
         twin_text(m1["result"]["twins"], 0), twin_text(m2["twins"], 0)),
        ("$T_\\beta$", twin_text(base["twins"], 1),
         twin_text(m1["result"]["twins"], 1), twin_text(m2["twins"], 1)),
    ]
    head = ("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
            "\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{|l|c|c|c|}\n\\hline\n"
            "величина & внутренняя & способ 1 & способ 2 \\\\\n\\hline\\hline\n")
    body = "\n".join(" & ".join(cells) + r" \\" for cells in rows) + "\n\\hline\n"
    footer = ("\\end{tabular}\n"
              "\\caption{Уточнение неразрешимой внутренней постановки "
              "(параграф 6.1 пособия): замена несовместных уравнений и "
              "расширенная система}\n"
              "\\label{tab:refinement}\n\\end{table}\n")
    with open(os.path.join(OUT, filename), "w", encoding="utf-8") as f:
        f.write(head + body + footer)


def main():
    os.makedirs(OUT, exist_ok=True)
    twin_scheme_figure()
    data_figure()
    solution_sets_figure()
    corridor_figure()
    cross = kink_scan_figure()
    refinement_figure()
    twin_corridor_figure()
    latex_results_table()
    latex_refinement_table()
    print("граница разрешимости по излому:", round(float(cross), 4))
    print("готово:", OUT)


if __name__ == "__main__":
    main()
