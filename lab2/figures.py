"""
Иллюстрации и таблицы к лабораторной работе No 2 курса
«Анализ данных с интервальной неопределённостью».

Строятся:
* схемы двух размещений интервальных объектов;
* карта коэффициента Жаккара аддитивной модели с плато и допустимым
  множеством;
* зависимость J(t X, Y) от масштаба с допустимыми интервалами;
* полярное представление размещения б);
* таблицы результатов по обоим размещениям.

Запуск:  python figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from objects import (TRUE, additive_admissible, additive_fit,
                     additive_fit_jk, cartesian_ratio_interval, generate_data,
                     jaccard, jk_vector, jk_min, multiplicative_admissible,
                     multiplicative_admissible_jk, multiplicative_fit,
                     multiplicative_fit_jk, multiplicative_jaccard,
                     multiplicative_jk, multiplicative_jk_vector,
                     polar_ratio_interval, tolerance_scale_interval, Box)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")

GAMMAS = (0.3, 0.5, 0.9)


def _draw_box(ax, box, color, label, linestyle="-"):
    ax.add_patch(plt.Rectangle((box.x_lo, box.y_lo), box.wx, box.wy,
                               fill=False, edgecolor=color, lw=1.8,
                               linestyle=linestyle, label=label))


# ---------------------------------------------------------------------------
# Рис. 1. Размещения объектов
# ---------------------------------------------------------------------------
def placements_figure(filename="placements.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    titles = {"a": "а) объекты наложены друг на друга",
              "b": "б) объекты несовместны и сильно различны по размеру"}
    for ax, placement in zip(axes, ("a", "b")):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        _draw_box(ax, x, "tab:blue", "объект X")
        _draw_box(ax, y, "tab:orange", "объект Y")
        j = jaccard(x, y)
        ax.set_title(f"{titles[placement]}\nJ(X, Y) = {j:.4f}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        lo_x = min(x.x_lo, y.x_lo) - 0.5
        hi_x = max(x.x_hi, y.x_hi) + 0.5
        lo_y = min(x.y_lo, y.y_lo) - 0.5
        hi_y = max(x.y_hi, y.y_hi) + 0.5
        ax.set_xlim(lo_x, hi_x)
        ax.set_ylim(lo_y, hi_y)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 2. Аддитивная модель: карта Жаккара и допустимое множество
# ---------------------------------------------------------------------------
def additive_map_figure(placement="a", filename="additive_map.pdf"):
    x, y = TRUE[placement]["x"], TRUE[placement]["y"]
    fit = additive_fit(x, y)

    a1 = np.linspace(-6, 6, 241)
    a2 = np.linspace(-6, 6, 241)
    field = np.empty((a2.size, a1.size))
    for i, v2 in enumerate(a2):
        for j, v1 in enumerate(a1):
            field[i, j] = jaccard(x.translate(v1, v2), y)

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    levels = np.linspace(0.0, field.max(), 13)
    contour = ax.contourf(a1, a2, field, levels=levels, cmap="viridis")
    fig.colorbar(contour, ax=ax, label="J(X + a, Y)")

    for gamma, color in zip(GAMMAS, ("white", "tab:red", "black")):
        ad = additive_admissible(x, y, gamma)
        if ad is None:
            continue
        ax.add_patch(plt.Rectangle((ad["a1"].a, ad["a2"].a),
                                   ad["a1"].b - ad["a1"].a,
                                   ad["a2"].b - ad["a2"].a,
                                   fill=False, edgecolor=color, lw=1.6,
                                   ls="--",
                                   label=f"J $\\geq$ {gamma}"))
    ax.plot(fit["a"][0], fit["a"][1], marker="x", ms=10, color="tab:red",
            label=f"максимум J = {fit['jaccard']:.3f}")
    ax.set_xlabel("$a_1$")
    ax.set_ylabel("$a_2$")
    ax.set_title("Аддитивная модель: J(X + a, Y) и допустимые сдвиги")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)
    return fit


# ---------------------------------------------------------------------------
# Рис. 3. Мультипликативная модель: J(t) и допустимые интервалы
# ---------------------------------------------------------------------------
def multiplicative_curve_figure(filename="multiplicative.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), sharey=True)
    for ax, placement in zip(axes, ("a", "b")):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        fit = multiplicative_fit(x, y)
        ts = np.linspace(0.2, 9.0, 1801)
        js = np.array([multiplicative_jaccard(t, x, y) for t in ts])
        ax.plot(ts, js, lw=1.6, color="tab:blue", label="J(t X, Y)")
        ax.plot(fit["t"], fit["jaccard"], marker="o", color="tab:red",
                label=f"максимум t = {fit['t']:.3f}, J = {fit['jaccard']:.3f}")
        for gamma, color in zip(GAMMAS, ("0.6", "tab:orange", "tab:green")):
            intervals = multiplicative_admissible(x, y, gamma)
            for interval in intervals:
                ax.axvspan(interval.a, interval.b, color=color, alpha=0.25,
                           label=f"J $\\geq$ {gamma}")
        pr = polar_ratio_interval(x, y)
        ax.axvline(pr.a, color="0.4", ls=":", lw=1.0)
        ax.axvline(pr.b, color="0.4", ls=":", lw=1.0,
                   label="полярная оценка масштаба")
        ax.set_xlabel("масштаб t")
        ax.set_title(f"размещение {placement})", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("коэффициент Жаккара")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 4. Полярное представление размещения б)
# ---------------------------------------------------------------------------
def polar_figure(filename="polar.pdf"):
    x, y = TRUE["b"]["x"], TRUE["b"]["y"]
    px, py = x.polar(), y.polar()
    fit = multiplicative_fit(x, y)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))

    ax = axes[0]
    _draw_box(ax, x, "tab:blue", "X")
    _draw_box(ax, y, "tab:orange", "Y")
    scaled = x.scale(fit["t"])
    _draw_box(ax, scaled, "tab:green", f"{fit['t']:.2f} X", linestyle="--")
    ax.plot([0, 0], [0, 0], marker="o", color="k", ms=4)
    for box, color in ((x, "tab:blue"), (y, "tab:orange")):
        cx, cy = box.center
        ax.plot([0, cx], [0, cy], color=color, lw=0.8, ls=":")
    ax.set_title("масштабирование от начала координат")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    hi = max(y.x_hi, scaled.x_hi) + 0.4
    ax.set_xlim(-0.4, hi)
    ax.set_ylim(-0.4, max(y.y_hi, scaled.y_hi) + 0.4)
    ax.set_aspect("equal")

    ax = axes[1]
    for name, p, color in (("X", px, "tab:blue"), ("Y", py, "tab:orange")):
        r = p["r"]
        phi = p["phi"]
        ax.add_patch(plt.Rectangle((np.degrees(phi.a), r.a),
                                   np.degrees(phi.b - phi.a), r.b - r.a,
                                   fill=False, edgecolor=color, lw=1.8,
                                   label=name))
    rx = px["r"]
    ax.add_patch(plt.Rectangle(
        (np.degrees(px["phi"].a), fit["t"] * rx.a),
        np.degrees(px["phi"].b - px["phi"].a), fit["t"] * (rx.b - rx.a),
        fill=False, edgecolor="tab:green", lw=1.8, ls="--",
        label=f"{fit['t']:.2f} X"))
    # add_patch не участвует в автоскейле: пределы задаются явно
    ax.set_xlim(0, 80)
    ax.set_ylim(0, fit["t"] * py["r"].b * 1.1)
    ax.set_xlabel("угол, град")
    ax.set_ylabel("радиус")
    ax.set_title("полярные координаты: масштаб умножает радиус, угол сохраняется",
                 fontsize=9.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 5. Сгенерированные данные и восстановленные объекты
# ---------------------------------------------------------------------------
def data_figure(filename="data.pdf"):
    data = generate_data(seed=7)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for ax, placement in zip(axes, ("a", "b")):
        clouds = data[placement]["clouds"]
        estimated = data[placement]["estimated"]
        ax.plot(clouds["x"][0], clouds["x"][1], ".", ms=1.2, color="tab:blue",
                alpha=0.5, label="измерения X")
        ax.plot(clouds["y"][0], clouds["y"][1], ".", ms=1.2,
                color="tab:orange", alpha=0.5, label="измерения Y")
        _draw_box(ax, estimated["x"], "tab:blue", "оценка X", linestyle="--")
        _draw_box(ax, estimated["y"], "tab:orange", "оценка Y", linestyle="--")
        ax.set_title(f"размещение {placement}): измерения и интервальные оценки")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, markerscale=6)
        xs = np.concatenate([clouds["x"][0], clouds["y"][0]])
        ys = np.concatenate([clouds["x"][1], clouds["y"][1]])
        ax.set_xlim(xs.min() - 0.3, xs.max() + 0.3)
        ax.set_ylim(ys.min() - 0.3, ys.max() + 0.3)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Таблица результатов
# ---------------------------------------------------------------------------
def latex_results_table(filename="table_results.tex"):
    head = ("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
            "\\begin{tabular}{|c|cc|}\n\\hline\n"
            "величина & размещение а) & размещение б) \\\\\n"
            "\\hline\\hline\n")
    rows = []
    values = {}
    for placement in ("a", "b"):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        af = additive_fit(x, y)
        mf = multiplicative_fit(x, y)
        ad = additive_admissible(x, y, 0.5)
        md = multiplicative_admissible(x, y, 0.5)
        pr = polar_ratio_interval(x, y)
        cr = cartesian_ratio_interval(x, y)
        ts = tolerance_scale_interval(x, y)
        values[placement] = {
            "J": jaccard(x, y),
            "Sx": x.area, "Sy": y.area,
            "a": af["a"], "Ja": af["jaccard"],
            "t": mf["t"], "Jm": mf["jaccard"],
            "ad": ad, "md": md, "pr": pr, "cr": cr, "ts": ts,
        }

    def fmt_interval(interval):
        if interval is None:
            return "---"
        return f"[{interval.a:.3f}, {interval.b:.3f}]"

    va, vb = values["a"], values["b"]
    rows.append(f"$J(X, Y)$ & {va['J']:.4f} & {vb['J']:.4f}")
    rows.append(f"$S_X$, $S_Y$ & {va['Sx']:.2f}, {va['Sy']:.2f} & "
                f"{vb['Sx']:.3f}, {vb['Sy']:.2f}")
    rows.append(f"$\\hat a$ аддитивной модели & "
                f"({va['a'][0]:.2f}, {va['a'][1]:.2f}) & "
                f"({vb['a'][0]:.2f}, {vb['a'][1]:.2f})")
    rows.append(f"$J(X + \\hat a, Y)$ & {va['Ja']:.4f} & {vb['Ja']:.4f}")
    rows.append(f"$\\hat t$ мультипликативной модели & {va['t']:.4f} & "
                f"{vb['t']:.4f}")
    rows.append(f"$J(\\hat t X, Y)$ & {va['Jm']:.4f} & {vb['Jm']:.4f}")
    rows.append("допустимое $a_1$ при $\\gamma = 0{,}5$ & "
                f"{fmt_interval(va['ad']['a1']) if va['ad'] else '---'} & "
                f"{fmt_interval(vb['ad']['a1']) if vb['ad'] else '---'}")
    rows.append("допустимое $a_2$ при $\\gamma = 0{,}5$ & "
                f"{fmt_interval(va['ad']['a2']) if va['ad'] else '---'} & "
                f"{fmt_interval(vb['ad']['a2']) if vb['ad'] else '---'}")
    rows.append("допустимое $t$ при $\\gamma = 0{,}5$ & "
                f"{fmt_interval(va['md'][0]) if va['md'] else '---'} & "
                f"{fmt_interval(vb['md'][0]) if vb['md'] else '---'}")
    rows.append(f"полярная оценка $t$ & {fmt_interval(va['pr'])} & "
                f"{fmt_interval(vb['pr'])}")
    rows.append(f"декартова оценка $t$ & {fmt_interval(va['cr'])} & "
                f"{fmt_interval(vb['cr'])}")
    rows.append(f"толерантное $t$ & {fmt_interval(va['ts'])} & "
                f"{fmt_interval(vb['ts'])}")

    body = "".join(row + " \\\\\n\\hline\n" for row in rows)
    tail = ("\\end{tabular}\n"
            "\\caption{Результаты анализа двух интервальных объектов: "
            "совместность и параметры обеих моделей зависимости}\n"
            "\\label{tab:objects}\n\\end{table}\n")
    with open(os.path.join(OUT, filename), "w", encoding="utf-8") as f:
        f.write(head + body + tail)


def jk_comparison_figure(filename="jk_comparison.pdf"):
    """
    Сравнение площадного коэффициента Жаккара и обобщённой меры JK
    для мультипликативной модели в обоих размещениях.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for ax, placement in zip(axes, ("a", "b")):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        ts = np.linspace(0.2, 9.0 if placement == "a" else 14.0, 1200)
        area = np.array([multiplicative_jaccard(t, x, y) for t in ts])
        jkx = np.array([multiplicative_jk_vector(t, x, y)[0] for t in ts])
        jky = np.array([multiplicative_jk_vector(t, x, y)[1] for t in ts])
        ax.plot(ts, area, color="0.4", lw=1.6, ls="--",
                label="площадной $J(tX, Y)$")
        ax.plot(ts, jkx, color="tab:blue", lw=1.2, alpha=0.8,
                label="$JK_x(tX, Y)$")
        ax.plot(ts, jky, color="tab:cyan", lw=1.2, alpha=0.8,
                label="$JK_y(tX, Y)$")
        ax.plot(ts, np.minimum(jkx, jky), color="tab:red", lw=1.8,
                label="$\\min_k JK_k$")
        ax.axhline(0.0, color="k", lw=0.7)
        ax.axhline(-1.0, color="k", lw=0.5, ls=":")
        fit = multiplicative_fit_jk(x, y)
        ax.plot(fit["t"], fit["jk_min"], "o", color="tab:red", ms=6)
        ax.set_xlabel("масштаб $t$")
        ax.set_title(f"размещение {placement})", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("мера совместности")
    axes[0].set_ylim(-1.05, 1.05)
    axes[1].set_ylim(-1.05, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def jk_vector_figure(filename="jk_vector.pdf"):
    """Покоординатный вектор JK до и после оптимального преобразования."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for ax, placement in zip(axes, ("a", "b")):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        before = jk_vector(x, y)
        if placement == "a":
            fit = additive_fit_jk(x, y)
            after = jk_vector(x.translate(*fit["a"]), y)
            label = f"после сдвига $\\hat a$ = ({fit['a'][0]:.2f}; {fit['a'][1]:.2f})"
        else:
            fit = multiplicative_fit_jk(x, y)
            after = jk_vector(x.scale(fit["t"]), y)
            label = f"после масштабирования $\\hat t$ = {fit['t']:.2f}"
        positions = np.arange(2)
        width = 0.35
        ax.bar(positions - width / 2, before, width, color="0.6",
               label="исходные объекты")
        ax.bar(positions + width / 2, after, width, color="tab:green",
               label=label)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(positions)
        ax.set_xticklabels(["$JK_x$", "$JK_y$"])
        ax.set_ylim(-1.0, 1.1)
        ax.set_title(f"размещение {placement})", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("обобщённая мера $JK$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def latex_jk_table(filename="table_jk.tex"):
    """Таблица сравнения площадного Жаккара и обобщённой меры JK."""
    rows = []
    for placement in ("a", "b"):
        x, y = TRUE[placement]["x"], TRUE[placement]["y"]
        area_add = additive_fit(x, y)
        jk_add = additive_fit_jk(x, y)
        area_mul = multiplicative_fit(x, y)
        jk_mul = multiplicative_fit_jk(x, y)
        vec = jk_vector(x, y)
        rows.append((
            f"размещение {placement})",
            f"{jaccard(x, y):.4f}",
            f"({vec[0]:.4f}; {vec[1]:.4f})",
            f"{area_add['jaccard']:.4f}",
            f"{jk_add['jk_min']:.4f}",
            f"{area_mul['t']:.4f} / {area_mul['jaccard']:.4f}",
            f"{jk_mul['t']:.4f} / {jk_mul['jk_min']:.4f}",
        ))
    head = ("\\begin{table}[htbp]\n\\centering\n\\small\n"
            "\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{|l|c|c|cc|cc|}\n\\hline\n"
            " & \\multicolumn{2}{c|}{объекты} & \\multicolumn{2}{c|}{аддитивная}"
            " & \\multicolumn{2}{c|}{мультипликативная} \\\\\n"
            " & $J$ & вектор $JK$ & $J_{\\max}$ & $\\min JK$ & "
            "$\\hat t$ / $J$ & $\\hat t$ / $\\min JK$ \\\\\n"
            "\\hline\\hline\n")
    body = "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n\\hline\n"
    tail = ("\\end{tabular}\n"
            "\\caption{Сравнение площадного коэффициента Жаккара и "
            "обобщённой меры $JK$ (пособие tr22-142): максимумы обеих "
            "моделей зависимости. Для аддитивной модели argmax совпадает, "
            "для мультипликативной различается}\n"
            "\\label{tab:jk}\n\\end{table}\n")
    with open(os.path.join(OUT, filename), "w", encoding="utf-8") as f:
        f.write(head + body + tail)


def main():
    os.makedirs(OUT, exist_ok=True)
    placements_figure()
    additive_map_figure("a")
    multiplicative_curve_figure()
    polar_figure()
    data_figure()
    latex_results_table()
    jk_comparison_figure()
    jk_vector_figure()
    latex_jk_table()
    print("готово:", OUT)


if __name__ == "__main__":
    main()
