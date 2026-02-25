from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT_DOCX = ROOT / "reports" / "MM_5seed_uai.docx"

BASE_SUMMARY = ROOT / "plots" / "belief_methods_400k_5seed" / "summary_methods_env_mode_full.csv"
ECE_CSV = ROOT / "runs" / "uai_uncertainty_5seed" / "ece_summary.csv"
OOD_CSV = ROOT / "runs" / "uai_uncertainty_5seed" / "ood_summary_strict.csv"
MI_CORR_CSV = ROOT / "runs" / "uai_uncertainty_5seed" / "mi_reward_correlations.csv"
ACT_CSV = ROOT / "runs" / "uai_uncertainty_5seed" / "active_sensing_proxy.csv"
EPISODE_CSV = ROOT / "runs" / "uai_uncertainty_5seed" / "episode_records.csv"
ENT_CSV = ROOT / "runs" / "uai_uncertainty_5seed" / "entropy_decay_id.csv"

FIG_DELTA = ROOT / "plots" / "belief_methods_400k_5seed" / "delta_success_methods_boxplot.png"
FIG_SUCCESS = ROOT / "plots" / "belief_methods_400k_5seed" / "success_by_method_mode_boxplots.png"
FIG_ENV = ROOT / "plots" / "env_panels_paper" / "env_entities_annotated.png"
FIG_REL = ROOT / "plots" / "uai_uncertainty_5seed" / "reliability_diagram_simple_strict.png"
FIG_OOD = ROOT / "plots" / "uai_uncertainty_5seed" / "ood_id_vs_noise_strict.png"
FIG_MI = ROOT / "plots" / "uai_uncertainty_5seed" / "mi_vs_reward_episode_scatter.png"
FIG_ENT = ROOT / "plots" / "uai_uncertainty_5seed" / "belief_entropy_decay_id.png"
FIG_ACT = ROOT / "plots" / "uai_uncertainty_5seed" / "active_sensing_proxy_time_to_0p9.png"


def _set_font(run, size=11.5, bold=False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def _set_header_shading(cell, fill: str = "DCE6F1") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _add_par(doc: Document, text: str, size=11.5, bold=False, center=False, space_after=6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    _set_font(run, size=size, bold=bold)


def _add_heading(doc: Document, text: str, level=1) -> None:
    h = doc.add_heading(level=level)
    run = h.add_run(text)
    _set_font(run, size=14 if level <= 2 else 12.5, bold=True)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(4)


def _add_bullet(doc: Document, text: str, size=11.2) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    _set_font(run, size=size, bold=False)


def _add_figure(doc: Document, path: Path, caption: str, width_cm=16.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(caption)
    _set_font(r, size=10.5, bold=False)


def _fmt_pm(mean: float, std: float, signed=False) -> str:
    if signed:
        return f"{mean:+.3f} +- {std:.3f}"
    return f"{mean:.3f} +- {std:.3f}"


def _add_table(doc: Document, title: str, headers: List[str], rows: List[List[str]], widths_cm: List[float]) -> None:
    _add_par(doc, title, size=12, bold=True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        _set_font(r, size=10.5, bold=True)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_header_shading(hdr[i])

    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            _set_font(r, size=10.5, bold=False)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    for r in t.rows:
        for i, w in enumerate(widths_cm):
            r.cells[i].width = Cm(w)
    doc.add_paragraph("")


def _base_rows(summary: pd.DataFrame, mode: str) -> List[List[str]]:
    env_map = {"predator": "Predator-Prey", "button": "Button-Door", "overcooked": "Overcooked-mini"}
    sub = summary[summary["mode"] == mode].copy()
    sub["env"] = sub["env"].map(env_map)
    sub = sub.sort_values(["env", "method"])
    out = []
    for _, r in sub.iterrows():
        out.append(
            [
                r["env"],
                r["method"],
                _fmt_pm(float(r["success_normal_mean"]), float(r["success_normal_std"])),
                _fmt_pm(float(r["success_clamp_mean"]), float(r["success_clamp_std"])),
                _fmt_pm(float(r["delta_success_mean"]), float(r["delta_success_std"]), signed=True),
            ]
        )
    return out


def _pick(df: pd.DataFrame, cond: dict, col: str) -> float:
    sub = df.copy()
    for k, v in cond.items():
        sub = sub[sub[k] == v]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0][col])


def _mi_per_env(episode_df: pd.DataFrame) -> pd.DataFrame:
    id_df = episode_df[episode_df["scenario"] == "id"].copy()
    rows = []
    for mode in ["simple", "strict"]:
        for env in ["predator", "button", "overcooked"]:
            for method in ["Bayes", "CE", "EDL"]:
                sub = id_df[(id_df["mode"] == mode) & (id_df["env"] == env) & (id_df["method"] == method)]
                if len(sub) < 2:
                    continue
                r = float(sub["mi_belief_vs_act"].corr(sub["reward_sum"]))
                rows.append(
                    {
                        "mode": mode,
                        "env": env,
                        "method": method,
                        "pearson_r": r,
                        "n_episodes": int(len(sub)),
                        "mi_mean": float(sub["mi_belief_vs_act"].mean()),
                        "reward_mean": float(sub["reward_sum"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    summary = pd.read_csv(BASE_SUMMARY)
    ece = pd.read_csv(ECE_CSV)
    ood = pd.read_csv(OOD_CSV)
    mi = pd.read_csv(MI_CORR_CSV)
    act = pd.read_csv(ACT_CSV)
    episode_df = pd.read_csv(EPISODE_CSV)
    ent = pd.read_csv(ENT_CSV)
    mi_env = _mi_per_env(episode_df)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(2.0)

    _add_par(
        doc,
        "Когда belief полезен для кооперации: Bayes vs CE vs EDL в MARL с акцентом на неопределенность (UAI-фокус)",
        size=15.5,
        bold=True,
        center=True,
    )

    _add_heading(doc, "1. UAI-фрейм неопределенности", level=1)
    _add_bullet(
        doc,
        "Epistemic uncertainty — главный объект анализа: агент 1 не знает тип партнера из-за нехватки информации, "
        "а не из-за чистой стохастики среды.",
    )
    _add_bullet(
        doc,
        "Мы разделяем partial observability среды и intent uncertainty партнера. Ключевой вопрос: как снижение "
        "неопределенности по намерениям партнера влияет на вероятность провала в strict-задачах.",
    )
    _add_bullet(
        doc,
        "Мы рассматриваем Recursive Probabilistic Inference при скрытых параметрах и сравниваем аналитический Bayes "
        "с learned belief (CE, EDL).",
    )
    _add_bullet(
        doc,
        "EDL рассматривается как механизм Second-order Uncertainty Quantification через параметры Дирихле: "
        "высокая неопределенность сигнализирует, что модель не должна быть излишне уверенной.",
    )

    _add_heading(doc, "2. Методы и материалы", level=1)
    _add_par(
        doc,
        "Две политики (agent1, agent2) обучаются в gridworld-средах Predator-Prey, Button-Door, Overcooked-mini. "
        "Режимы: simple (кооперация не обязательна) и strict (кооперация каузально обязательна).",
    )
    _add_par(
        doc,
        "Архитектура: Conv2D(3->32) + ReLU, adaptive pooling 3x3, FC, GRU(128), policy/value heads. "
        "A2C-параметры: gamma=0.99, lr=3e-4, ent=0.01, vf=0.5, episodes_per_update=20.",
    )
    _add_par(
        doc,
        "Belief-варианты: Bayes (аналитический постериор), CE (softmax + cross-entropy), "
        "EDL (softplus evidence + evidential loss).",
    )
    _add_par(
        doc,
        "Основная метрика: Delta success = success(normal) - success(clamp). "
        "normal: belief обновляется, clamp: belief фиксирован.",
    )

    _add_heading(doc, "3. Базовые результаты (5 seed, 400k)", level=1)
    _add_figure(doc, FIG_DELTA, "Рис. 1. Delta success по средам и режимам", width_cm=16.2)
    _add_par(
        doc,
        "Как читать Рис. 1. По оси Y — Delta success = success(normal) - success(clamp). "
        "Положительное значение означает, что обновление belief приносит реальную практическую пользу, "
        "отрицательное — что clamp не хуже normal в данной конфигурации.",
    )
    strict_sub = summary[summary["mode"] == "strict"].copy()
    top_strict = strict_sub.sort_values("delta_success_mean", ascending=False).iloc[0]
    _add_par(
        doc,
        "Ключевое наблюдение по strict: максимальный эффект дает {} ({}) = {:+.3f} +- {:.3f}. "
        "Это количественное подтверждение, что именно в структурно-кооперативном режиме belief критичен.".format(
            top_strict["env"],
            top_strict["method"],
            float(top_strict["delta_success_mean"]),
            float(top_strict["delta_success_std"]),
        ),
    )
    _add_par(
        doc,
        "Ключевое наблюдение по simple: все Delta success близки к нулю (порядка 10^-3...10^-2), "
        "то есть когда кооперация каузально не требуется, информация о типе партнера почти не влияет на успех.",
    )
    _add_figure(doc, FIG_SUCCESS, "Рис. 2. Success(normal/clamp) по Bayes, CE, EDL", width_cm=16.2)
    _add_par(
        doc,
        "Как читать Рис. 2. Для каждого метода и среды показаны распределения success в normal и clamp. "
        "Если normal системно выше clamp, значит выигрыш Delta success появляется из реального улучшения решения задачи, "
        "а не из случайной флуктуации по seed.",
    )
    _add_par(
        doc,
        "Наиболее большой разрыв между normal и clamp наблюдается в Button-Door strict. "
        "В Overcooked strict разрыв стабильно положительный у всех методов. "
        "В Predator strict разрыв небольшой, что объясняет почти нулевой Delta success в этой среде.",
    )
    _add_figure(doc, FIG_ENV, "Рис. 3. Ключевые сущности трех сред", width_cm=16.2)
    _add_par(
        doc,
        "Рис. 3 нужен как семантическая карта к Рис. 1-2: в strict-режимах успех определяется не просто "
        "достижением точки, а правильной одновременной конфигурацией ролей. Именно из-за этого ошибки в inference "
        "намерений партнера приводят к резкому падению success.",
    )

    _add_table(
        doc,
        "Таблица 1a. Базовые метрики (Simple)",
        ["Среда", "Метод", "Success normal", "Success clamp", "Delta success"],
        _base_rows(summary, "simple"),
        [3.2, 2.0, 3.0, 3.0, 3.0],
    )
    _add_table(
        doc,
        "Таблица 1b. Базовые метрики (Strict)",
        ["Среда", "Метод", "Success normal", "Success clamp", "Delta success"],
        _base_rows(summary, "strict"),
        [3.2, 2.0, 3.0, 3.0, 3.0],
    )

    _add_heading(doc, "4. Дополнительные анализы неопределенности (UAI)", level=1)
    _add_par(
        doc,
        "Все анализы ниже выполнены без дообучения (только дооценка уже обученных 90 чекпойнтов: "
        "3 среды x 2 режима x 3 метода x 5 seed). Для ID и OOD использовано по 60 эпизодов на конфигурацию.",
    )

    _add_heading(doc, "4.1 Calibration: Reliability diagrams + ECE", level=2)
    _add_figure(doc, FIG_REL, "Рис. 4. Reliability diagrams (ID) для simple/strict", width_cm=16.2)
    ece_id = ece[ece["scenario"] == "id"].copy().sort_values(["mode", "method"])
    ece_rows = [
        [
            r["mode"],
            r["method"],
            f"{float(r['ece']):.3f}",
            f"{float(r['mean_confidence']):.3f}",
            f"{float(r['mean_accuracy']):.3f}",
        ]
        for _, r in ece_id.iterrows()
    ]
    _add_table(
        doc,
        "Таблица 2. Калибровка на ID (ниже ECE лучше)",
        ["Mode", "Method", "ECE", "Mean confidence", "Mean accuracy"],
        ece_rows,
        [2.1, 2.0, 2.1, 2.7, 2.7],
    )
    _add_par(
        doc,
        "Интерпретация: CE и EDL показывают заметно меньший ECE, чем Bayes, особенно в strict. "
        "Это означает более согласованную связь между заявленной уверенностью и фактической точностью.",
    )
    _add_par(
        doc,
        "Подробно по strict-ID: Bayes ECE={:.3f}, CE ECE={:.3f}, EDL ECE={:.3f}. "
        "То есть у Bayes в этом наборе наблюдается сильная переуверенность "
        "(mean confidence {:.3f} при accuracy {:.3f}), тогда как CE и EDL дают более «честные» вероятности.".format(
            _pick(ece, {"scenario": "id", "mode": "strict", "method": "Bayes"}, "ece"),
            _pick(ece, {"scenario": "id", "mode": "strict", "method": "CE"}, "ece"),
            _pick(ece, {"scenario": "id", "mode": "strict", "method": "EDL"}, "ece"),
            _pick(ece, {"scenario": "id", "mode": "strict", "method": "Bayes"}, "mean_confidence"),
            _pick(ece, {"scenario": "id", "mode": "strict", "method": "Bayes"}, "mean_accuracy"),
        ),
    )
    _add_par(
        doc,
        "Важно: лучшая калибровка не всегда автоматически дает лучший success. "
        "Это два разных свойства: calibration описывает качество вероятностной уверенности, "
        "а success — итоговое выполнение задачи.",
    )

    _add_heading(doc, "4.2 OOD: шумный партнер", level=2)
    _add_figure(doc, FIG_OOD, "Рис. 5. ID vs OOD (strict): успех и неопределенность", width_cm=16.2)
    ood_rows = [
        [
            r["method"],
            f"{float(r['success_id']):.3f}",
            f"{float(r['success_ood']):.3f}",
            f"{float(r['success_drop']):.3f}",
            f"{float(r['entropy_id']):.3f}",
            f"{float(r['entropy_ood']):.3f}",
        ]
        for _, r in ood.sort_values("method").iterrows()
    ]
    _add_table(
        doc,
        "Таблица 3. OOD-устойчивость в strict (noise_p=0.30)",
        ["Method", "Success ID", "Success OOD", "Drop", "Entropy ID", "Entropy OOD"],
        ood_rows,
        [2.1, 2.2, 2.2, 1.9, 2.2, 2.2],
    )
    _add_par(
        doc,
        "Интерпретация: при нетипичном партнере успех падает у всех методов. "
        "EDL сохраняет наиболее высокий абсолютный уровень энтропии belief, то есть менее склонен к "
        "псевдоуверенным предсказаниям в нештатном сценарии.",
    )
    _add_par(
        doc,
        "Детализация OOD (strict): падение success относительно ID составляет "
        "Bayes {:.3f}, CE {:.3f}, EDL {:.3f}. То есть деградация наблюдается у всех. "
        "При этом EDL имеет самую высокую абсолютную энтропию belief и на ID, и на OOD, "
        "что согласуется с более консервативным поведением по уверенности.".format(
            _pick(ood, {"method": "Bayes"}, "success_drop"),
            _pick(ood, {"method": "CE"}, "success_drop"),
            _pick(ood, {"method": "EDL"}, "success_drop"),
        ),
    )
    _add_par(
        doc,
        "Ограничение текущего OOD-теста: мы анализируем энтропию вероятностей, но для EDL полезно дополнительно "
        "смотреть evidential-массу (сумму alpha), чтобы отдельно оценить истинное «не знаю» состояние.",
    )

    _add_heading(doc, "4.3 Information vs Success", level=2)
    _add_figure(doc, FIG_MI, "Рис. 6. Episode reward как функция MI(belief, a2)", width_cm=16.2)
    mi_rows = [
        [r["mode"], r["method"], f"{float(r['pearson_r']):.3f}", str(int(r["n_episodes"]))]
        for _, r in mi.sort_values(["mode", "method"]).iterrows()
    ]
    _add_table(
        doc,
        "Таблица 4. Корреляция Reward ~ MI(belief, a2)",
        ["Mode", "Method", "Pearson r", "N episodes"],
        mi_rows,
        [2.0, 2.0, 2.0, 2.1],
    )
    _add_par(
        doc,
        "Интерпретация: в simple связь информации и награды слабая, в strict — заметно выше (особенно у CE), "
        "что поддерживает тезис о каузальной необходимости информации о партнере в структурно-кооперативных режимах.",
    )
    mi_env_rows = [
        [
            r["mode"],
            r["env"],
            r["method"],
            f"{float(r['pearson_r']):+.3f}",
            str(int(r["n_episodes"])),
        ]
        for _, r in mi_env.sort_values(["mode", "env", "method"]).iterrows()
    ]
    _add_table(
        doc,
        "Таблица 4b. Корреляция Reward ~ MI(belief, a2) по средам",
        ["Mode", "Env", "Method", "Pearson r", "N episodes"],
        mi_env_rows,
        [1.8, 2.3, 1.8, 2.0, 2.0],
    )
    _add_par(
        doc,
        "Подробная интерпретация по средам: зависимость Reward~MI гетерогенна. "
        "В strict Predator корреляция положительная (особенно CE), в strict Button у Bayes она отрицательная. "
        "Это показывает, что текущая MI-метрика не всегда монотонно отражает «полезность» информации для reward "
        "и должна интерпретироваться вместе с правилами конкретной среды.",
    )

    _add_heading(doc, "4.4 Динамика неопределенности и proxy active sensing", level=2)
    _add_figure(doc, FIG_ENT, "Рис. 7. Скорость снижения энтропии belief (ID)", width_cm=16.2)
    _add_figure(doc, FIG_ACT, "Рис. 8. Proxy active sensing: time-to-0.9 posterior", width_cm=15.0)
    act_rows = [
        [
            r["mode"],
            r["method"],
            f"{float(r['time_to_0p9_mean']):.2f}",
            f"{float(r['time_to_0p9_std']):.2f}",
            str(int(r["n"])),
        ]
        for _, r in act.sort_values(["mode", "method"]).iterrows()
    ]
    _add_table(
        doc,
        "Таблица 5. Proxy active sensing по скорости достижения высокой уверенности",
        ["Mode", "Method", "Mean time_to_0.9", "Std", "N"],
        act_rows,
        [2.0, 2.0, 3.0, 2.0, 1.2],
    )
    _add_par(
        doc,
        "Этот proxy не доказывает стратегическое active sensing напрямую, но показывает, как быстро агент "
        "получает информативный belief в разных режимах и методах.",
    )
    e_s1 = _pick(ent, {"mode": "strict", "method": "EDL", "step": 1}, "mean_entropy")
    e_s40 = _pick(ent, {"mode": "strict", "method": "EDL", "step": 40}, "mean_entropy")
    b_s1 = _pick(ent, {"mode": "strict", "method": "Bayes", "step": 1}, "mean_entropy")
    b_s40 = _pick(ent, {"mode": "strict", "method": "Bayes", "step": 40}, "mean_entropy")
    _add_par(
        doc,
        "Динамика энтропии (strict): Bayes снижает uncertainty с {:.3f} до {:.3f}, "
        "EDL — с {:.3f} до {:.3f}. EDL уменьшает неопределенность заметно медленнее, "
        "что согласуется с более осторожной (консервативной) оценкой уверенности.".format(
            b_s1, b_s40, e_s1, e_s40
        ),
    )
    _add_par(
        doc,
        "По time_to_0.9: EDL в данной дооценке почти не достигает порога 0.9, поэтому в таблице 5 представлены "
        "Bayes и CE. Это не обязательно означает «хуже», а скорее указывает на различие шкалы уверенности. "
        "Для корректного сравнения стоит дополнительно анализировать time_to_0.7 и/или evidential-threshold.",
    )

    _add_heading(doc, "5. Вывод", level=1)
    _add_par(
        doc,
        "Работа теперь включает UAI-ориентированный слой анализа неопределенности: calibration (ECE), "
        "OOD-стресс-тест, Information-vs-Success и динамику belief-энтропии. Это переводит сравнение "
        "из плоскости только accuracy/success в плоскость качества вероятностной неопределенности.",
    )
    _add_par(
        doc,
        "Практический тезис: в strict-задачах снижение epistemic uncertainty по намерениям партнера связано "
        "с уменьшением риска провала; в simple-задачах тот же эффект слабее, потому что структура кооперации "
        "не является необходимой.",
    )
    _add_par(
        doc,
        "Итог для подачи на UAI: сильная сторона работы — не только сравнение success, но и анализ качества "
        "самой неопределенности (calibration, OOD-поведение, динамика entropy). Это делает выводы устойчивее и "
        "более релевантными для задач безопасного многоагентного взаимодействия.",
    )

    REPORT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(REPORT_DOCX))
    print(f"Saved DOCX: {REPORT_DOCX}")


if __name__ == "__main__":
    main()
