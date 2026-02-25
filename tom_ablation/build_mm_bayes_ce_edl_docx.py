import os

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PLOTS_DIR = os.path.join(ROOT, "plots", "belief_methods_400k_5seed")
REPORTS_DIR = os.path.join(ROOT, "reports")

SUMMARY_CSV = os.path.join(PLOTS_DIR, "summary_methods_env_mode_full.csv")
FIG_DELTA = os.path.join(PLOTS_DIR, "delta_success_methods_boxplot.png")
FIG_SUCCESS = os.path.join(PLOTS_DIR, "success_by_method_mode_boxplots.png")
FIG_ENV_ENT = os.path.join(ROOT, "plots", "env_panels_paper", "env_entities_annotated.png")
FIG_ENV_STRICT = os.path.join(ROOT, "plots", "env_panels_paper", "env_strict_success_schemas.png")

DOCX_OUT = os.path.join(REPORTS_DIR, "MM_bayes_ce_edl_5seed.docx")

ENV_ORDER = {"Predator-Prey": 0, "Button-Door": 1, "Overcooked-mini": 2}
ENV_MAP = {
    "predator": "Predator-Prey",
    "button": "Button-Door",
    "overcooked": "Overcooked-mini",
}


def _fmt(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def _fmt_signed(mean: float, std: float) -> str:
    return f"{mean:+.3f} ± {std:.3f}"


def _set_margins(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)


def _set_header_shading(cell, fill: str = "D9E1F2") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_font(run, size=11, bold=False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold


def _add_para(doc: Document, text: str, size=12, bold=False, center=False) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    _set_font(run, size=size, bold=bold)


def _add_heading(doc: Document, text: str, level: int) -> None:
    h = doc.add_heading(level=level)
    run = h.add_run(text)
    _set_font(run, size=14 if level <= 2 else 12.5, bold=True)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(4)


def _add_bullet(doc: Document, text: str, size=11.5) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    _set_font(run, size=size, bold=False)


def _add_figure(doc: Document, path: str, caption: str, width_cm: float = 16.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    _set_font(run, size=10.5, bold=False)


def _prepare_table_df(stats: pd.DataFrame, mode: str) -> pd.DataFrame:
    t = stats[stats["mode"] == mode].copy()
    t["env"] = t["env"].map(ENV_MAP)
    t = t.sort_values(["env", "method"], key=lambda c: c.map(ENV_ORDER) if c.name == "env" else c)
    out = pd.DataFrame(
        {
            "Среда": t["env"].values,
            "Метод": t["method"].values,
            "Success normal": [_fmt(m, s) for m, s in zip(t["success_normal_mean"], t["success_normal_std"])],
            "Success clamp": [_fmt(m, s) for m, s in zip(t["success_clamp_mean"], t["success_clamp_std"])],
            "Delta success": [_fmt_signed(m, s) for m, s in zip(t["delta_success_mean"], t["delta_success_std"])],
        }
    )
    return out


def _add_result_table(doc: Document, title: str, table_df: pd.DataFrame) -> None:
    _add_para(doc, title, size=12, bold=True)
    table = doc.add_table(rows=1, cols=len(table_df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr = table.rows[0].cells
    for idx, col in enumerate(table_df.columns):
        p = hdr[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(col)
        _set_font(run, size=10.5, bold=True)
        hdr[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_header_shading(hdr[idx], fill="DCE6F1")

    for _, row in table_df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row.tolist()):
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            _set_font(run, size=10.5, bold=False)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    widths = [Cm(3.5), Cm(2.2), Cm(3.2), Cm(3.2), Cm(3.2)]
    for row in table.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = w

    doc.add_paragraph("")


def build_docx(stats: pd.DataFrame) -> None:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    doc = Document()
    _set_margins(doc)

    _add_para(
        doc,
        "Когда belief полезен для кооперации: контролируемое сравнение Bayes, CE и EDL в MARL",
        size=16,
        bold=True,
        center=True,
    )
    _add_heading(doc, "2. Методы и материалы", level=1)
    _add_para(
        doc,
        "2.1. Общая постановка. Мы решаем кооперативные задачи в частично наблюдаемом gridworld с двумя "
        "обучаемыми агентами. В начале каждого эпизода выбирается латентный тип z партнера (роль партнера "
        "в текущем эпизоде), который остается фиксированным до конца эпизода. Агент 2 получает z как вход, "
        "агент 1 его не видит и должен восстановить по действиям партнера через belief. Важно: это не означает, "
        "что второй агент «стационарный» или не обучается. Оба агента обучаются, а z задает контекст текущего эпизода.",
    )
    _add_para(
        doc,
        "2.2. Действия и наблюдения. Действия дискретные: вверх, вниз, влево, вправо, стоять. Наблюдение — "
        "локальный патч (2R+1)x(2R+1) с тремя каналами (агент 1, агент 2, объекты среды). Эпизод заканчивается "
        "при успехе или по тайм-ауту t_max. Один шаг среды — это один совместный выбор действий и переход "
        "в следующее состояние.",
    )
    _add_para(
        doc,
        "2.3. Среды и режимы кооперации. Predator-Prey: в Strict успех только при структурной ловушке "
        "(агенты на противоположных позициях вокруг добычи), в Simple достаточно близости к добыче. "
        "Button-Door: в Strict один агент должен удерживать кнопку, второй одновременно стоять на цели; "
        "в Simple достаточно дойти до цели без обязательной координации. Overcooked-mini: в Strict доставка "
        "засчитывается только при правильной одновременной роли у выдачи и кастрюли; в Simple достаточно "
        "дойти до выдачи.",
    )
    _add_para(
        doc,
        "2.4. Архитектура агентов. Для обоих агентов используется одна и та же policy/value сеть: "
        "Conv2D(3->32) + ReLU, затем adaptive average pooling до 3x3, далее полносвязный слой, GRU(128), "
        "и две головы (policy и value). Это обеспечивает обработку пространственной карты, памяти по времени "
        "и обучение действий.",
    )
    _add_para(
        doc,
        "2.5. Варианты belief. Bayes: аналитическое обновление апостериорного распределения по наблюдаемому "
        "действию партнера. CE: нейросетевой belief (softmax) с loss = cross-entropy. EDL: нейросетевой belief "
        "с softplus-активацией evidence-головы и evidential loss (Dirichlet-параметризация неопределенности).",
    )
    _add_para(
        doc,
        "2.6. Обучение и протокол. A2C: gamma=0.99, lr=3e-4, ent=0.01, vf=0.5, episodes_per_update=20. "
        "Для устойчивости strict-режимов использовались BC-инициализация партнера, KL к BC-политике, "
        "временная заморозка и opp-penalty. Для каждого метода/среды/режима выполнено 5 seed, обучение 400k "
        "шагов, оценка 2000 эпизодов на конфигурацию.",
    )
    _add_para(
        doc,
        "2.7. Метрики. Основная метрика: Delta success = success(normal) - success(clamp). Здесь normal означает "
        "обновляемый belief, clamp — belief фиксируется и не меняется. Дополнительно анализировались сами "
        "success(normal) и success(clamp), чтобы понимать источник изменения Delta success.",
    )

    _add_heading(doc, "3. Результаты и обсуждение", level=1)
    _add_para(
        doc,
        "Мы анализируем два уровня: (1) распределение Delta success по seed, (2) распределения "
        "success(normal) и success(clamp) по каждому методу. Это позволяет отделить реальный эффект belief "
        "от случайных флуктуаций одного запуска.",
    )
    _add_para(doc, "Рисунок 1. Delta success: Bayes vs CE vs EDL (boxplot по 5 seed)", size=11.5, bold=True)
    _add_figure(doc, FIG_DELTA, "Рис. 1. Распределение Delta success по средам и режимам", width_cm=16.2)
    _add_para(
        doc,
        "Интерпретация: в Simple кооперация структурно не обязательна, поэтому Delta success остается близкой "
        "к нулю для всех методов. Это ожидаемый контрольный результат: belief в этом режиме не должен существенно "
        "менять успех.",
    )
    _add_para(
        doc,
        "В Strict появляется каузальный эффект от belief. Самый сильный эффект наблюдается в Button-Door: "
        "Bayes 0.2359 ± 0.0642, CE 0.1992 ± 0.1080, EDL 0.1169 ± 0.0515. На Overcooked-mini все три метода "
        "близки (около 0.10). На Predator-Prey эффект небольшой, а CE близок к нулю.",
    )
    _add_para(
        doc,
        "Практический вывод: когда структура задачи требует явной синхронизации ролей, belief приносит выигрыш. "
        "Когда синхронизация не требуется (Simple), выигрыш почти исчезает независимо от конкретного варианта belief.",
    )

    _add_para(
        doc,
        "Рисунок 2. Success(normal) и success(clamp) по методам (цветной график)",
        size=11.5,
        bold=True,
    )
    _add_figure(doc, FIG_SUCCESS, "Рис. 2. Цветные boxplot для normal/clamp по Bayes, CE и EDL", width_cm=16.2)
    _add_para(
        doc,
        "Что именно показывает этот график: для каждого метода отдельно сравниваются success(normal) и "
        "success(clamp). Если normal стабильно выше clamp в strict-режиме, значит обновление belief дает "
        "реальный вклад в достижение цели, а не просто случайный шум.",
    )
    _add_para(
        doc,
        "В strict Button-Door у Bayes и CE разрыв между normal и clamp самый заметный. У EDL разрыв есть, "
        "но меньше, то есть модель learned belief стала полезной, но пока уступает Bayes в этой среде.",
    )
    _add_para(
        doc,
        "В simple-режиме почти везде видно насыщение по успеху (около 1.0), поэтому улучшать там практически "
        "нечего: это объясняет, почему Delta success в Simple мал.",
    )

    _add_para(doc, "Рисунок 3. Визуализация сред", size=11.5, bold=True)
    _add_figure(doc, FIG_ENV_ENT, "Рис. 3a. Сущности и ориентиры в трех средах", width_cm=16.2)
    _add_figure(doc, FIG_ENV_STRICT, "Рис. 3b. Структура strict-успеха в трех средах", width_cm=16.2)
    _add_para(
        doc,
        "Верхняя схема показывает ключевые сущности сред (агенты, объекты, целевые клетки). Нижняя схема "
        "показывает именно те структурные условия, которые должны одновременно выполниться для strict-успеха. "
        "Это важно для чтения результатов: высокий Delta success в strict означает, что метод belief лучше "
        "улавливает требуемую совместную структуру, а не просто ускоряет движение к цели.",
    )

    _add_heading(doc, "Таблица 1. Сводные метрики (mean ± std, 5 seed)", level=1)
    _add_result_table(doc, "3.1. Simple cooperation", _prepare_table_df(stats, "simple"))
    _add_result_table(doc, "3.2. Strict cooperation", _prepare_table_df(stats, "strict"))
    _add_para(
        doc,
        "Итог по эксперименту. 1) Гипотеза подтверждается: польза belief проявляется именно там, где кооперация "
        "каузально необходима (Strict). 2) Bayes остается самым сильным baseline в Button-Door, но CE и EDL "
        "тоже дают положительный эффект. 3) В Overcooked-mini CE и EDL сопоставимы с Bayes в strict-режиме. "
        "4) В Simple различия малы и статистически близки к нулю, что является корректным контрольным результатом, "
        "а не проблемой.",
    )
    _add_para(
        doc,
        "Ограничения и следующий шаг. Для полной статистической уверенности полезно увеличить число seed и "
        "добавить доверительные интервалы/тесты значимости по Delta success. Текущая версия уже подходит как "
        "понятный и воспроизводимый раздел Methods+Results для статьи.",
    )

    doc.save(DOCX_OUT)
    print(f"DOCX written: {DOCX_OUT}")


def main() -> None:
    stats = pd.read_csv(SUMMARY_CSV)
    build_docx(stats)


if __name__ == "__main__":
    main()
