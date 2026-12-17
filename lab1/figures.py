"""
Иллюстрации и таблицы к лабораторной работе по дисциплине
«Анализ данных с интервальной неопределённостью».

Все рисунки строятся по реальным прогонам методов: спектр и АКФ -- по
записи варианта, кривые обнаружения и покрытия -- по ансамблю синтетических
реализаций, ансамбль интервалов -- по окнам реальной записи.

Запуск:  python figures.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from signal_methods import (SNR_VALUES, aggregate, analyze_pattern,
                            autocorrelation, chi_square, detect_segments,
                            estimate, linear_fit, load_variant,
                            reference_period, robust_sigma, sweep_pattern,
                            sweep_snr, synthesize, windows, zero_crossing)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig")

METHOD_NAMES = {
    "zero_crossing": "пересечения нуля",
    "autocorrelation": "автокорреляция",
    "chi_square": "хи-квадрат",
}
METHOD_COLORS = {
    "zero_crossing": "tab:blue",
    "autocorrelation": "tab:orange",
    "chi_square": "tab:green",
}


# ---------------------------------------------------------------------------
# Рис. 1. Запись и её сегменты
# ---------------------------------------------------------------------------
def record_figure(t, y, segments, period, filename="record.pdf"):
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 4.6))
    axes[0].plot(t, y, lw=0.35, color="0.35")
    for boundary in [b for a, b in segments[:-1]]:
        axes[0].axvline(t[boundary], color="tab:red", lw=1.0, ls="--")
    axes[0].set_ylabel("напряжение, мВ")
    axes[0].set_title("запись варианта 8 целиком; пунктиром -- граница "
                      "сегментов с разным смещением")
    axes[0].grid(alpha=0.3)

    a, b = segments[1]
    # синусоида проступает только после усреднения по многим периодам:
    # сворачиваем запись сегмента по фазе опорного периода. Шум усредняется
    # как sigma / sqrt(число периодов в бине), поэтому профиль читается
    dt = t[1] - t[0]
    phase = ((t[a:b] % period) / period)
    bins = np.linspace(0.0, 1.0, 41)
    index = np.digitize(phase, bins) - 1
    centers = 0.5 * (bins[:-1] + bins[1:])
    means = np.array([y[a:b][index == i].mean() if (index == i).any() else np.nan
                      for i in range(len(bins) - 1)])
    errors = np.array([y[a:b][index == i].std(ddof=1) /
                       np.sqrt(max((index == i).sum(), 1))
                       if (index == i).any() else np.nan
                       for i in range(len(bins) - 1)])
    axes[1].errorbar(centers, means - np.nanmean(means), yerr=errors,
                     fmt="o", ms=3, color="0.45", lw=0.8,
                     label="фазовая свёртка записи")
    omega = 2 * np.pi / period
    coef = linear_fit(t[a:b], y[a:b], period)
    axes[1].plot(centers, coef[1] * np.sin(omega * period * centers) +
                 coef[2] * np.cos(omega * period * centers), lw=1.6,
                 color="tab:blue", label="МНК-синусоида того же периода")
    # в свёртке видны высшие гармоники записи: для наглядности поверх
    # кладётся МНК-аппроксимация тремя гармониками
    phases = omega * period * centers
    design_h = np.column_stack([np.sin(k * phases) for k in (1, 2, 3)] +
                               [np.cos(k * phases) for k in (1, 2, 3)])
    target = means - np.nanmean(means)
    coef_h, *_ = np.linalg.lstsq(design_h, target, rcond=None)
    axes[1].plot(centers, design_h @ coef_h, lw=1.0, color="tab:orange",
                 ls="--", label="МНК по трём гармоникам")
    axes[1].set_xlabel("фаза периода")
    axes[1].set_ylabel("напряжение, мВ")
    axes[1].set_title("фазовая свёртка второго сегмента по опорному периоду: "
                      "синусоида проступает из-под шума")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(alpha=0.3)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 2. Спектр с детрендированием и без
# ---------------------------------------------------------------------------
def spectrum_figure(t, y, segments, period, filename="spectrum.pdf"):
    dt = t[1] - t[0]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 4.8), sharex=True)

    for ax, detrend, title in (
            (axes[0], False, "исходная запись: максимум спектра приходится "
                             "на нулевую частоту --- скачок смещения B, "
                             "наивная оценка периода по нему ошибается"),
            (axes[1], True, "после вычитания кусочно-постоянного тренда "
                            "максимум спектра --- линия сигнала 1/T")):
        signal = y.copy()
        if detrend:
            for a, b in segments:
                signal[a:b] -= y[a:b].mean()
        spectrum = np.abs(np.fft.rfft(signal, n=len(signal) * 16))
        freqs = np.fft.rfftfreq(len(signal) * 16, dt)
        ax.plot(freqs, spectrum, lw=0.5, color="0.65")
        # линия сигнала подсвечена: она занимает один бин, без подсветки её
        # не отличить от маркера частоты
        line = np.abs(freqs - 1.0 / period) < 3.0 / (len(signal) * dt)
        ax.plot(freqs[line], spectrum[line], lw=1.4, color="tab:red",
                label="линия сигнала")
        ax.axvline(1.0 / period, color="tab:red", lw=0.8, ls="--")
        if detrend:
            ax.set_xlim(0.9, 1.6)
            ax.set_ylim(0, spectrum.max() * 1.05)
        else:
            ax.set_xlim(0, 3)
        ax.grid(alpha=0.3)
        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=8)
    axes[1].set_xlabel("частота, 1/мкс")
    axes[0].set_ylabel("|FFT|")
    axes[1].set_ylabel("|FFT|")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 3. АКФ окна и её сглаженная версия
# ---------------------------------------------------------------------------
def acf_figure(t, y, period, filename="acf.pdf"):
    a, b = 19000, 20000
    yy = y[a:b]
    n = len(yy)
    dt = t[1] - t[0]
    x = yy - yy.mean()
    transform = np.fft.rfft(x, n=2 * n)
    acf = np.fft.irfft(transform * np.conjugate(transform))[:n]
    acf /= acf[0]

    half = min(n // 4, int(4 * period / dt))
    sigma_lags = max(0.05 * period / dt, 1.0)
    padded = np.concatenate([acf[half:0:-1], acf, acf[1:half + 1][::-1]])
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_lags) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(padded, kernel, mode="same")[half:half + n]

    lags = np.arange(n) * dt
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    ax.plot(lags, acf, lw=0.6, color="0.6", label="АКФ окна N = 1000")
    ax.plot(lags, smooth, lw=1.4, color="tab:blue", label="сглаженная АКФ")
    ax.axvline(period, color="tab:red", ls="--", lw=1.0,
               label=f"априорный период {period:.4f} мкс")
    ax.set_xlim(0, 4)
    ax.set_xlabel("запаздывание, мкс")
    ax.set_ylabel("нормированная АКФ")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 4-6. Серии по SNR: обнаружение, покрытие, ширина
# ---------------------------------------------------------------------------
def sweep_figures(rows_by_method, filename_detection="detection.pdf",
                  filename_coverage="coverage.pdf",
                  filename_width="width.pdf"):
    snr_index = [1.0 / s for s in SNR_VALUES]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4), sharey=True)
    for name, rows in rows_by_method.items():
        for ax, n in zip(axes, (100, 1000)):
            sub = [r for r in rows if r["n"] == n]
            ax.plot([1.0 / r["snr"] for r in sub],
                    [r["detection"] for r in sub], marker="o",
                    color=METHOD_COLORS[name], label=METHOD_NAMES[name])
    for ax, n in zip(axes, (100, 1000)):
        ax.set_title(f"N = {n}")
        ax.set_xlabel("1 / SNR (отношение Signal/Noise = 1/k)")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("доля окон с обнаружением сигнала")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename_detection))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4), sharey=True)
    for name, rows in rows_by_method.items():
        for ax, n in zip(axes, (100, 1000)):
            sub = [r for r in rows if r["n"] == n]
            ax.plot([1.0 / r["snr"] for r in sub],
                    [r["coverage_T"] for r in sub], marker="o",
                    color=METHOD_COLORS[name], label=METHOD_NAMES[name])
            ax.axhline(0.95, color="0.4", lw=0.8, ls=":")
    for ax, n in zip(axes, (100, 1000)):
        ax.set_title(f"N = {n}")
        ax.set_xlabel("1 / SNR")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("покрытие интервалом истинного T")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename_coverage))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4))
    for name, rows in rows_by_method.items():
        for ax, n in zip(axes, (100, 1000)):
            sub = [r for r in rows if r["n"] == n]
            ax.semilogy([1.0 / r["snr"] for r in sub],
                        [r["width_T"] for r in sub], marker="o",
                        color=METHOD_COLORS[name], label=METHOD_NAMES[name])
    for ax, n in zip(axes, (100, 1000)):
        ax.set_title(f"N = {n}")
        ax.set_xlabel("1 / SNR")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("средняя ширина интервала T, мкс")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename_width))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Рис. 7. Ансамбль интервалов по окнам реальной записи
# ---------------------------------------------------------------------------
def ensemble_figure(t, y, period, filename="ensemble.pdf"):
    a, b = 19000, 50000
    reference = chi_square(t[a:b], y[a:b], period_guess=period)
    reference_T = 0.5 * (reference["T"].a + reference["T"].b)

    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.4))

    for row, name in zip(axes, ("chi_square", "zero_crossing")):
        intervals = []
        total = 0
        for (s, e) in windows(a, b, 1000, count=40):
            total += 1
            res = estimate(name, t[s:e], y[s:e], period_hint=period)
            if res.get("detected", False):
                intervals.append(res["T"])
        for i, iv in enumerate(intervals):
            row.plot([iv.a, iv.b], [i, i], lw=1.6, color=METHOD_COLORS[name])
            row.plot(0.5 * (iv.a + iv.b), i, marker="|",
                     color=METHOD_COLORS[name])
        row.axvline(period, color="tab:red", ls="--", lw=1.0,
                    label="опорный период всей записи")
        row.axvline(reference_T, color="0.3", ls=":", lw=1.2,
                    label="хи-квадрат по всему сегменту")
        row.set_ylabel(f"{METHOD_NAMES[name]}\nинтервалы T по окнам")
        row.set_title(f"{METHOD_NAMES[name]}: обнаружено {len(intervals)} "
                      f"из {total} окон N = 1000", fontsize=9.5)
        row.grid(alpha=0.3)
        row.legend(fontsize=8, loc="lower right")
    axes[1].set_xlabel("номер окна с обнаружением")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def pattern_profile_figure(t, y, segments, results, filename="pattern.pdf"):
    """
    Профиль паттерна: непараметрическая фазовая свёртка с ошибками бинов и
    модель Фурье с доверительной полосой, по панели на сегмент.
    """
    fig, axes = plt.subplots(len(segments), 1,
                             figsize=(9.6, 3.0 * len(segments)), sharex=True)
    if len(segments) == 1:
        axes = [axes]
    for ax, (a, b), res in zip(axes, segments, results):
        ax.errorbar(res["fold_centers"], res["fold_means"],
                    yerr=res["fold_errors"], fmt="o", ms=3, lw=0.8,
                    color="0.45", label="фазовая свёртка записи")
        ax.plot(res["phases"], res["profile"] - res["offset"], lw=1.6,
                color="tab:blue", label="модель паттерна")
        ax.fill_between(res["phases"],
                        res["profile"] - res["offset"] - res["profile_error"],
                        res["profile"] - res["offset"] + res["profile_error"],
                        color="tab:blue", alpha=0.18, lw=0,
                        label="доверительная полоса 95%")
        ax.set_title(f"сегмент {a}--{b}: профиль паттерна, "
                     f"$T = {res['period']:.6f}$ мкс", fontsize=9.5)
        ax.set_ylabel("сигнал без смещения, мВ")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("фаза периода")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def pattern_harmonics_figure(results, filename="harmonics.pdf"):
    """Амплитуды гармоник паттерна с интервалами по двум сегментам."""
    k_max = max(h["k"] for res in results for h in res["harmonics"])
    ks = np.arange(1, k_max + 1)
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    for shift, res, label, color in ((-width / 2, results[0], "сегмент 1",
                                      "tab:blue"),
                                     (width / 2, results[1], "сегмент 2",
                                      "tab:orange")):
        amps = np.zeros(k_max)
        errs = np.zeros(k_max)
        for h in res["harmonics"]:
            amps[h["k"] - 1] = h["amplitude"]
            errs[h["k"] - 1] = h["amplitude_error"]
        ax.bar(ks + shift, amps, width=width, yerr=errs, color=color,
               alpha=0.85, capsize=2, label=label)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(ks)
    ax.set_xlabel("номер гармоники $k$")
    ax.set_ylabel("амплитуда, мВ")
    ax.set_title("Спектр паттерна: четвёртая гармоника отсутствует в обоих "
                 "сегментах")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


def pattern_detection_figure(rows, filename="pattern_detection.pdf"):
    """Обнаружение несинусоидальности в зависимости от Signal/Noise."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4), sharey=True)
    for ax, key, title in ((axes[0], "f_reject",
                            "доля прогонов, где F-тест отверг синусоидальную "
                            "модель"),
                           (axes[1], "coverage_rms",
                            "покрытие интервалом rms-амплитуды паттерна")):
        for n, marker in ((100, "o"), (1000, "s")):
            sub = [r for r in rows if r["n"] == n]
            ax.plot([1.0 / r["snr"] for r in sub], [r[key] for r in sub],
                    marker=marker, label=f"N = {n}")
        ax.axhline(0.95, color="0.4", lw=0.8, ls=":")
        ax.set_xlabel("1 / SNR (отношение Signal/Noise = 1/k)")
        ax.set_title(title, fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("доля прогонов")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Таблицы
# ---------------------------------------------------------------------------
def latex_pattern_table(results, caption=None, label="tab:pattern"):
    """Таблица гармоник паттерна по сегментам записи."""
    caption = caption or ("Гармонический состав паттерна записи варианта 8: "
                          "амплитуды и фазы гармоник с 95\\% интервалами")
    head = ("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
            "\\begin{tabular}{|c|cc|cc|}\n\\hline\n"
            "& \\multicolumn{2}{c|}{сегмент 1} & "
            "\\multicolumn{2}{c|}{сегмент 2} \\\\\n\\hline\n"
            "$k$ & $A_k$, мВ & $\\varphi_k$, рад & $A_k$, мВ & "
            "$\\varphi_k$, рад \\\\\n\\hline\\hline\n")
    k_max = max(h["k"] for res in results for h in res["harmonics"])
    body = []
    for k in range(1, k_max + 1):
        cells = []
        for res in results:
            info = next((h for h in res["harmonics"] if h["k"] == k), None)
            if info is None:
                cells += ["--", "--"]
            else:
                cells += [f"{info['amplitude']:.3f} $\\pm$ "
                          f"{info['amplitude_error']:.3f}",
                          f"{info['phase']:.3f} $\\pm$ "
                          f"{info['phase_error']:.3f}"]
        body.append(f"{k} & " + " & ".join(cells) + " \\\\\n\\hline\n")
    return head + "".join(body) + \
        f"\\end{{tabular}}\n\\caption{{{caption}}}\n" \
        f"\\label{{{label}}}\n\\end{{table}}\n"


def latex_detection_table(rows_by_method, caption, label):
    head = ("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
            "\\begin{tabular}{|c|c|ccc|ccc|}\n\\hline\n"
            "& & \\multicolumn{3}{c|}{$N = 100$} & "
            "\\multicolumn{3}{c|}{$N = 1000$} \\\\\n\\hline\n"
            "Signal/Noise & метод & обн. & покр. $T$ & "
            "покр. $A$ & обн. & покр. $T$ & покр. $A$ \\\\\n"
            "\\hline\\hline\n")
    body = []
    for i, snr in enumerate(SNR_VALUES):
        for name in ("zero_crossing", "autocorrelation", "chi_square"):
            rows = {r["n"]: r for r in rows_by_method[name]
                    if abs(r["snr"] - snr) < 1e-12}
            if not rows:
                continue
            cells = []
            for n in (100, 1000):
                r = rows.get(n)
                if r is None:
                    cells += ["--", "--", "--"]
                else:
                    cells += [f"{r['detection']:.2f}",
                              f"{r['coverage_T']:.2f}",
                              f"{r['coverage_A']:.2f}"]
            snr_cell = f"1/{round(1 / snr)}" if i else "1"
            name_cell = METHOD_NAMES[name] if name == "zero_crossing" else \
                ("\\quad " + METHOD_NAMES[name])
            body.append((snr_cell if name == "zero_crossing" else "") +
                        f" & {name_cell} & " + " & ".join(cells) +
                        " \\\\\n\\hline\n")
    return head + "".join(body) + f"\\end{{tabular}}\n\\caption{{{caption}}}\n" \
        f"\\label{{{label}}}\n\\end{{table}}\n"


def main():
    os.makedirs(OUT, exist_ok=True)
    t, y = load_variant(8)
    segments = detect_segments(y)
    period = reference_period(t, y)
    print(f"сегменты: {segments}, опорный период {period:.6f}")

    record_figure(t, y, segments, period)
    spectrum_figure(t, y, segments, period)
    acf_figure(t, y, period)
    ensemble_figure(t, y, period)

    print("анализ паттерна ...")
    results = [analyze_pattern(t[a:b], y[a:b], harmonics=list(range(1, 10)))
               for a, b in segments]
    pattern_profile_figure(t, y, segments, results)
    pattern_harmonics_figure(results)

    print("серия по SNR ...")
    rows_by_method = {}
    for name in ("zero_crossing", "autocorrelation", "chi_square"):
        rows_by_method[name] = sweep_snr(name, SNR_VALUES,
                                         n_values=(100, 1000), repeats=100,
                                         period=period, amplitude=2.0,
                                         phase=1.0, offset=15.0)
    sweep_figures(rows_by_method)

    print("серия по SNR для модели паттерна ...")
    pattern = [(h["k"], h["amplitude"], h["phase"])
               for h in results[1]["harmonics"] if h["significance"] > 2.5]
    # отбор гармоник выполняется внутри каждого прогона: только так доля
    # обнаружений несинусоидальности содержательна
    rows_pattern = sweep_pattern(SNR_VALUES, n_values=(100, 1000),
                                 repeats=60, pattern=pattern, period=period,
                                 k_max=8, grid_size=201)
    pattern_detection_figure(rows_pattern)

    with open(os.path.join(OUT, "table_detection.tex"), "w",
              encoding="utf-8") as f:
        f.write(latex_detection_table(
            rows_by_method,
            "Доля обнаружений и покрытие интервалами истинных значений "
            "периода и амплитуды (ансамбль из 100 реализаций, "
            "параметры варианта 8)",
            "tab:detection"))
    with open(os.path.join(OUT, "table_pattern.tex"), "w",
              encoding="utf-8") as f:
        f.write(latex_pattern_table(results))
    print("готово:", OUT)


if __name__ == "__main__":
    main()
