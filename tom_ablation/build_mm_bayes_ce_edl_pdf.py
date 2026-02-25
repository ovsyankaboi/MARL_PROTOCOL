import os
import textwrap
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_hex, to_rgb


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BAYES_SEEDS = os.path.join(ROOT, "runs", "bayes_strong_400k_5seed", "seed_results.csv")
LEARNED_SEEDS = os.path.join(
    ROOT, "runs", "learned_ce_edl_strong_400k_5seed", "seed_results.csv"
)
PLOTS_DIR = os.path.join(ROOT, "plots", "belief_methods_400k_5seed")
OUT_DIR = os.path.join(ROOT, "reports")
OUT_PDF = os.path.join(OUT_DIR, "MM_bayes_ce_edl_5seed.pdf")
ENV_ENTITIES = os.path.join(ROOT, "plots", "env_panels_paper", "env_entities_annotated.png")
ENV_STRICT = os.path.join(ROOT, "plots", "env_panels_paper", "env_strict_success_schemas.png")


def _fmt_pm(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def _lighten(color: str, factor: float = 0.58) -> str:
    r, g, b = to_rgb(color)
    lr = 1 - (1 - r) * (1 - factor)
    lg = 1 - (1 - g) * (1 - factor)
    lb = 1 - (1 - b) * (1 - factor)
    return to_hex((lr, lg, lb))


def _draw_wrapped(
    ax,
    text: str,
    y: float,
    x: float = 0.05,
    width: int = 115,
    size: float = 10.5,
    gap: float = 0.024,
    bold: bool = False,
) -> float:
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    for line in lines:
        ax.text(
            x,
            y,
            line,
            fontsize=size,
            ha="left",
            va="top",
            fontweight="bold" if bold else "normal",
            transform=ax.transAxes,
        )
        y -= gap
    return y


def _load_data() -> pd.DataFrame:
    bayes = pd.read_csv(BAYES_SEEDS).copy()
    bayes["method"] = "Bayes"

    learned = pd.read_csv(LEARNED_SEEDS).copy()
    learned = learned[learned["variant"].isin(["learned_ce", "learned_edl"])].copy()
    learned["method"] = learned["variant"].map({"learned_ce": "CE", "learned_edl": "EDL"})

    cols = [
        "seed",
        "env",
        "mode",
        "method",
        "delta_success",
        "normal_success",
        "clamp_success",
        "delta_reward",
    ]
    return pd.concat([bayes[cols], learned[cols]], ignore_index=True)


def _stats(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["method", "env", "mode"], as_index=False)
        .agg(
            n=("seed", "count"),
            delta_success_mean=("delta_success", "mean"),
            delta_success_std=("delta_success", "std"),
            success_normal_mean=("normal_success", "mean"),
            success_normal_std=("normal_success", "std"),
            success_clamp_mean=("clamp_success", "mean"),
            success_clamp_std=("clamp_success", "std"),
        )
        .sort_values(["mode", "env", "method"])
        .reset_index(drop=True)
    )
    return out


def _build_success_method_figure(df: pd.DataFrame, out_png: str) -> None:
    env_order = ["predator", "button", "overcooked"]
    mode_order = ["simple", "strict"]
    method_order = ["Bayes", "CE", "EDL"]
    env_labels = {
        "predator": "Predator-Prey",
        "button": "Button-Door",
        "overcooked": "Overcooked-mini",
    }

    long_df = df.melt(
        id_vars=["seed", "env", "mode", "method"],
        value_vars=["normal_success", "clamp_success"],
        var_name="regime",
        value_name="success",
    ).copy()
    long_df["regime"] = long_df["regime"].map(
        {"normal_success": "normal", "clamp_success": "clamp"}
    )
    long_df["env_label"] = long_df["env"].map(env_labels)

    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Serif")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
    regime_palette = {"normal": "#1f77b4", "clamp": "#ff7f0e"}

    for r, mode in enumerate(mode_order):
        for c, method in enumerate(method_order):
            ax = axes[r, c]
            sub = long_df[(long_df["mode"] == mode) & (long_df["method"] == method)].copy()
            sns.boxplot(
                data=sub,
                x="env_label",
                y="success",
                hue="regime",
                order=[env_labels[e] for e in env_order],
                hue_order=["normal", "clamp"],
                palette=regime_palette,
                width=0.65,
                fliersize=0,
                linewidth=1.2,
                ax=ax,
            )
            sns.stripplot(
                data=sub,
                x="env_label",
                y="success",
                hue="regime",
                order=[env_labels[e] for e in env_order],
                hue_order=["normal", "clamp"],
                palette=regime_palette,
                dodge=True,
                jitter=0.08,
                size=4,
                alpha=0.75,
                linewidth=0.3,
                edgecolor="white",
                ax=ax,
            )
            ax.set_title(f"{method} — {'Simple' if mode == 'simple' else 'Strict'}")
            ax.set_xlabel("")
            ax.set_ylim(0.0, 1.02)
            ax.tick_params(axis="x", rotation=15)
            if r == 1:
                ax.set_xlabel("Environment")
            if c == 0:
                ax.set_ylabel("Success")
            else:
                ax.set_ylabel("")
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        uniq: Dict[str, object] = {}
        for h, l in zip(handles, labels):
            if l in ("normal", "clamp") and l not in uniq:
                uniq[l] = h
        fig.legend(
            [uniq["normal"], uniq["clamp"]],
            ["normal (belief update)", "clamp (belief fixed)"],
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 1.03),
        )

    fig.suptitle(
        "Success distributions by method, environment and cooperation mode (5 seeds, 400k steps)",
        y=1.07,
        fontsize=20,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _format_table_df(stats: pd.DataFrame, mode: str) -> pd.DataFrame:
    env_ru = {
        "predator": "Predator-Prey",
        "button": "Button-Door",
        "overcooked": "Overcooked-mini",
    }
    method_ru = {"Bayes": "Bayes", "CE": "CE", "EDL": "EDL"}
    t = stats[stats["mode"] == mode].copy()
    t["method"] = t["method"].map(method_ru)
    t["env"] = t["env"].map(env_ru)
    t = t.sort_values(["env", "method"]).reset_index(drop=True)
    t["success(normal)"] = [
        _fmt_pm(m, s) for m, s in zip(t["success_normal_mean"], t["success_normal_std"])
    ]
    t["success(clamp)"] = [
        _fmt_pm(m, s) for m, s in zip(t["success_clamp_mean"], t["success_clamp_std"])
    ]
    t["Delta success"] = [
        _fmt_pm(m, s) for m, s in zip(t["delta_success_mean"], t["delta_success_std"])
    ]
    return t[["env", "method", "success(normal)", "success(clamp)", "Delta success"]]


def _render_table(ax, table_df: pd.DataFrame, title: str, y_top: float) -> None:
    ax.text(
        0.05,
        y_top,
        title,
        fontsize=12.5,
        fontweight="bold",
        ha="left",
        va="top",
        transform=ax.transAxes,
    )
    tbl = ax.table(
        cellText=table_df.values.tolist(),
        colLabels=list(table_df.columns),
        cellLoc="center",
        colLoc="center",
        bbox=[0.05, y_top - 0.42, 0.90, 0.38],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f0f0f0")


def _make_pdf(
    stats: pd.DataFrame,
    delta_plot: str,
    success_plot: str,
    env_entities_plot: str,
    env_strict_plot: str,
    out_pdf: str,
) -> None:
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        # Page 1: methods
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        y = 0.97
        y = _draw_wrapped(
            ax,
            "Когда belief полезен для кооперации? Сравнение Bayes, CE и EDL в MARL",
            y,
            size=16,
            bold=True,
            width=65,
            gap=0.034,
            x=0.05,
        )
        y -= 0.005
        y = _draw_wrapped(ax, "2. Методы и материалы", y, size=13.5, bold=True, gap=0.03)
        y = _draw_wrapped(
            ax,
            "2.1. Общая постановка. Мы решаем кооперативные задачи в частично наблюдаемом gridworld с двумя обучаемыми агентами. В начале каждого эпизода выбирается латентный тип z партнера (роль партнера в текущем эпизоде), который остается фиксированным до конца эпизода. Агент 2 получает z как вход, агент 1 его не видит и должен восстановить по действиям партнера через belief. Важно: это не означает, что второй агент «стационарный» или не обучается. Оба агента обучаются, а z задает контекст текущего эпизода.",
            y,
        )
        y = _draw_wrapped(
            ax,
            "2.2. Действия и наблюдения. Действия дискретные: вверх, вниз, влево, вправо, стоять. Наблюдение — локальный патч (2R+1)x(2R+1) с тремя каналами (агент 1, агент 2, объекты среды). Эпизод заканчивается при успехе или по тайм-ауту t_max. Один шаг среды — это один совместный выбор действий и переход в следующее состояние.",
            y,
        )
        y = _draw_wrapped(
            ax,
            "2.3. Среды и режимы кооперации. Predator-Prey: в Strict успех только при структурной ловушке (агенты на противоположных позициях вокруг добычи), в Simple достаточно близости к добыче. Button-Door: в Strict один агент должен удерживать кнопку, второй одновременно стоять на цели; в Simple достаточно дойти до цели без обязательной координации. Overcooked-mini: в Strict доставка засчитывается только при правильной одновременной роли у выдачи и кастрюли; в Simple достаточно дойти до выдачи.",
            y,
        )
        y = _draw_wrapped(
            ax,
            "2.4. Архитектура агентов. Для обоих агентов используется одна и та же policy/value сеть: Conv2D(3->32) + ReLU, затем adaptive average pooling до 3x3, далее полносвязный слой, GRU(128), и две головы (policy и value). Это обеспечивает обработку пространственной карты, памяти по времени и обучение действий.",
            y,
        )
        y = _draw_wrapped(
            ax,
            "2.5. Варианты belief. Bayes: аналитическое обновление апостериорного распределения по наблюдаемому действию партнера. CE: нейросетевой belief (softmax) с loss = cross-entropy. EDL: нейросетевой belief с softplus-активацией evidence-головы и evidential loss (Dirichlet-параметризация неопределенности).",
            y,
        )
        y = _draw_wrapped(
            ax,
            "2.6. Обучение и протокол. A2C: gamma=0.99, lr=3e-4, ent=0.01, vf=0.5, episodes_per_update=20. Для устойчивости strict-режимов использовались BC-инициализация партнера, KL к BC-политике, временная заморозка и opp-penalty. Для каждого метода/среды/режима выполнено 5 seed, обучение 400k шагов, оценка 2000 эпизодов на конфигурацию.",
            y,
        )
        y = _draw_wrapped(
            ax,
            "2.7. Метрики. Основная метрика: Delta success = success(normal) - success(clamp). Здесь normal означает обновляемый belief, clamp — belief фиксируется и не меняется. Дополнительно анализировались сами success(normal) и success(clamp), чтобы понимать источник изменения Delta success.",
            y,
        )
        y = _draw_wrapped(ax, "3. Результаты и обсуждение", y - 0.005, size=13.5, bold=True, gap=0.03)
        _draw_wrapped(
            ax,
            "Мы анализируем два уровня: (1) распределение Delta success по seed, (2) распределения success(normal) и success(clamp) по каждому методу. Это позволяет отделить реальный эффект belief от случайных флуктуаций одного запуска.",
            y,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: delta boxplot + interpretation
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(
            0.05,
            0.97,
            "Рис. 1. Delta success: Bayes vs CE vs EDL (boxplot по 5 seed)",
            fontsize=13.5,
            fontweight="bold",
            ha="left",
            va="top",
            transform=ax.transAxes,
        )
        img_ax = fig.add_axes([0.07, 0.40, 0.86, 0.50])
        img_ax.axis("off")
        img_ax.imshow(plt.imread(delta_plot))

        y = 0.35
        y = _draw_wrapped(
            ax,
            "Интерпретация: в Simple кооперация структурно не обязательна, поэтому Delta success остается близкой к нулю для всех методов. Это ожидаемый контрольный результат: belief в этом режиме не должен существенно менять успех.",
            y,
            gap=0.026,
        )
        y = _draw_wrapped(
            ax,
            "В Strict появляется каузальный эффект от belief. Самый сильный эффект наблюдается в Button-Door: Bayes 0.2359 ± 0.0642, CE 0.1992 ± 0.1080, EDL 0.1169 ± 0.0515. На Overcooked-mini все три метода близки (около 0.10). На Predator-Prey эффект небольшой, а CE близок к нулю.",
            y,
            gap=0.026,
        )
        _draw_wrapped(
            ax,
            "Практический вывод: когда структура задачи требует явной синхронизации ролей, belief приносит выигрыш. Когда синхронизация не требуется (Simple), выигрыш почти исчезает независимо от конкретного варианта belief.",
            y,
            gap=0.026,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 3: success boxplot + interpretation
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(
            0.05,
            0.97,
            "Рис. 2. Распределения success(normal) и success(clamp) по методам",
            fontsize=13.5,
            fontweight="bold",
            ha="left",
            va="top",
            transform=ax.transAxes,
        )
        img_ax = fig.add_axes([0.05, 0.37, 0.90, 0.52])
        img_ax.axis("off")
        img_ax.imshow(plt.imread(success_plot))

        y = 0.33
        y = _draw_wrapped(
            ax,
            "Что именно показывает этот график: для каждого метода отдельно сравниваются success(normal) и success(clamp). Если normal стабильно выше clamp в strict-режиме, значит обновление belief дает реальный вклад в достижение цели, а не просто случайный шум.",
            y,
            gap=0.025,
        )
        y = _draw_wrapped(
            ax,
            "В strict Button-Door у Bayes и CE разрыв между normal и clamp самый заметный. У EDL разрыв есть, но меньше, то есть модель learned belief стала полезной, но пока уступает Bayes в этой среде.",
            y,
            gap=0.025,
        )
        _draw_wrapped(
            ax,
            "В simple-режиме почти везде видно насыщение по успеху (около 1.0), поэтому улучшать там практически нечего: это объясняет, почему Delta success в Simple мал.",
            y,
            gap=0.025,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 4: environment visuals
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(
            0.05,
            0.97,
            "Рис. 3. Визуализация сред и структур strict-успеха",
            fontsize=13.5,
            fontweight="bold",
            ha="left",
            va="top",
            transform=ax.transAxes,
        )
        img1_ax = fig.add_axes([0.06, 0.52, 0.88, 0.34])
        img1_ax.axis("off")
        img1_ax.imshow(plt.imread(env_entities_plot))

        img2_ax = fig.add_axes([0.06, 0.16, 0.88, 0.30])
        img2_ax.axis("off")
        img2_ax.imshow(plt.imread(env_strict_plot))

        y = 0.12
        y = _draw_wrapped(
            ax,
            "Верхняя схема показывает ключевые сущности сред (агенты, объекты, целевые клетки). Нижняя схема показывает именно те структурные условия, которые должны одновременно выполниться для strict-успеха. Это важно для чтения результатов: высокий Delta success в strict означает, что метод belief лучше улавливает требуемую совместную структуру, а не просто ускоряет движение к цели.",
            y,
            gap=0.026,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 5: tables + final discussion
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(
            0.05,
            0.97,
            "Таблица 1. Сводные метрики (mean ± std) для 5 seed",
            fontsize=13.5,
            fontweight="bold",
            ha="left",
            va="top",
            transform=ax.transAxes,
        )

        simple_tbl = _format_table_df(stats, mode="simple")
        strict_tbl = _format_table_df(stats, mode="strict")
        _render_table(ax, simple_tbl, "Simple cooperation", y_top=0.91)
        _render_table(ax, strict_tbl, "Strict cooperation", y_top=0.46)

        y = 0.03
        y = _draw_wrapped(
            ax,
            "Итог по эксперименту. 1) Гипотеза подтверждается: польза belief проявляется именно там, где кооперация каузально необходима (Strict). 2) Bayes остается самым сильным baseline в Button-Door, но CE и EDL тоже дают положительный эффект. 3) В Overcooked-mini CE и EDL сопоставимы с Bayes в strict-режиме. 4) В Simple различия малы и статистически близки к нулю, что является корректным контрольным результатом, а не проблемой.",
            y,
            gap=0.024,
            width=115,
            size=10.2,
        )
        _draw_wrapped(
            ax,
            "Ограничения и следующий шаг. Для полной статистической уверенности полезно увеличить число seed и добавить доверительные интервалы/тесты значимости по Delta success. Текущая версия уже подходит как понятный и воспроизводимый раздел Methods+Results для статьи.",
            y,
            gap=0.024,
            width=115,
            size=10.2,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    df = _load_data()
    stats = _stats(df)
    stats.to_csv(os.path.join(PLOTS_DIR, "summary_methods_env_mode_full.csv"), index=False)

    delta_plot = os.path.join(PLOTS_DIR, "delta_success_methods_boxplot.png")
    success_plot = os.path.join(PLOTS_DIR, "success_by_method_mode_boxplots.png")
    _build_success_method_figure(df, success_plot)

    _make_pdf(stats, delta_plot, success_plot, ENV_ENTITIES, ENV_STRICT, OUT_PDF)
    print(f"PDF written: {OUT_PDF}")


if __name__ == "__main__":
    main()
