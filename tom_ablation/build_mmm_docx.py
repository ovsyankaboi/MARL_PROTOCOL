from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT_DOCX = ROOT / "reports" / "MMM.docx"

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


def _header_fill(cell, fill="DCE6F1") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _p(doc: Document, text: str, size=11.5, bold=False, center=False, space_after=6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    _set_font(run, size=size, bold=bold)


def _h(doc: Document, text: str, level=1) -> None:
    h = doc.add_heading(level=level)
    run = h.add_run(text)
    _set_font(run, size=14 if level <= 2 else 12.5, bold=True)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(4)


def _bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    _set_font(run, size=11.2, bold=False)


def _fig(doc: Document, path: Path, caption: str, width_cm=16.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(caption)
    _set_font(r, size=10.5, bold=False)


def _table(doc: Document, title: str, headers: List[str], rows: List[List[str]], widths_cm: List[float]) -> None:
    _p(doc, title, size=12, bold=True)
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
        _header_fill(hdr[i])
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


def _fmt(mean: float, std: float, signed=False) -> str:
    if signed:
        return f"{mean:+.3f} +- {std:.3f}"
    return f"{mean:.3f} +- {std:.3f}"


def _pick(df: pd.DataFrame, cond: dict, col: str) -> float:
    sub = df.copy()
    for k, v in cond.items():
        sub = sub[sub[k] == v]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0][col])


def _base_table_rows(base: pd.DataFrame, mode: str) -> List[List[str]]:
    env_map = {"predator": "Predator-Prey", "button": "Button-Door", "overcooked": "Overcooked-mini"}
    sub = base[base["mode"] == mode].copy()
    sub["env"] = sub["env"].map(env_map)
    sub = sub.sort_values(["env", "method"])
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            [
                r["env"],
                r["method"],
                _fmt(float(r["success_normal_mean"]), float(r["success_normal_std"])),
                _fmt(float(r["success_clamp_mean"]), float(r["success_clamp_std"])),
                _fmt(float(r["delta_success_mean"]), float(r["delta_success_std"]), signed=True),
            ]
        )
    return rows


def _mi_per_env(ep: pd.DataFrame) -> pd.DataFrame:
    id_df = ep[ep["scenario"] == "id"].copy()
    rows = []
    for mode in ["simple", "strict"]:
        for env in ["predator", "button", "overcooked"]:
            for method in ["Bayes", "CE", "EDL"]:
                s = id_df[(id_df["mode"] == mode) & (id_df["env"] == env) & (id_df["method"] == method)]
                if len(s) < 2:
                    continue
                rows.append(
                    {
                        "mode": mode,
                        "env": env,
                        "method": method,
                        "pearson_r": float(s["mi_belief_vs_act"].corr(s["reward_sum"])),
                        "n": int(len(s)),
                    }
                )
    return pd.DataFrame(rows)


def build_doc() -> None:
    base = pd.read_csv(BASE_SUMMARY)
    ece = pd.read_csv(ECE_CSV)
    ood = pd.read_csv(OOD_CSV)
    mi = pd.read_csv(MI_CORR_CSV)
    act = pd.read_csv(ACT_CSV)
    ep = pd.read_csv(EPISODE_CSV)
    ent = pd.read_csv(ENT_CSV)
    mi_env = _mi_per_env(ep)

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.0)
    sec.right_margin = Cm(2.0)

    _p(
        doc,
        "Когда belief полезен для кооперации: подробный разбор экспериментов Bayes, CE и EDL",
        size=16,
        bold=True,
        center=True,
    )
    _p(
        doc,
        "Методы, материалы и результаты с акцентом на неопределенность в мультиагентном взаимодействии",
        size=12,
        bold=False,
        center=False,
    )
    _p(
        doc,
        "Этот текст сделан как самодостаточная версия для читателя, который не знаком с предыдущими итерациями "
        "эксперимента: сначала даются определения, затем протокол, после этого — графики с подробной интерпретацией.",
        size=11.5,
        bold=False,
        center=False,
    )

    _h(doc, "0. Расшифровка обозначений", level=1)
    _bullet(doc, "UAI (Uncertainty in Artificial Intelligence) — конференция по неопределенности в искусственном интеллекте.")
    _bullet(doc, "MAS (Multi-Agent Systems) — мультиагентные системы.")
    _bullet(doc, "ID (In-Distribution) — тест в том же распределении, что и обучающие данные.")
    _bullet(doc, "OOD (Out-of-Distribution) — тест вне обучающего распределения (нетипичное поведение партнера).")
    _bullet(doc, "ECE (Expected Calibration Error) — ожидаемая ошибка калибровки вероятностной уверенности.")
    _bullet(doc, "MI (Mutual Information) — взаимная информация между двумя величинами.")
    _bullet(doc, "CE (Cross-Entropy) — кросс-энтропия; в этой работе CE-belief означает learned belief с softmax и CE-loss.")
    _bullet(doc, "EDL (Evidential Deep Learning) — evidential-подход с параметрами распределения Дирихле.")
    _bullet(doc, "A2C (Advantage Actor-Critic) — on-policy алгоритм обучения политики и value-функции.")
    _bullet(doc, "Belief — апостериорное распределение вероятностей по типам партнера.")
    _bullet(doc, "z — латентный (скрытый) тип партнера в текущем эпизоде.")
    _bullet(doc, "Delta success = success(normal) - success(clamp).")
    _p(
        doc,
        "Дальше в тексте сначала дается полное название, затем сокращение в скобках.",
    )

    _h(doc, "1. Мотивация в терминах неопределенности (UAI framing)", level=1)
    _p(
        doc,
        "В конференциях уровня UAI (Uncertainty in Artificial Intelligence) ключевая ценность — не просто показать, "
        "что метод решает задачу, а строго показать, какую именно неопределенность метод оценивает, как она "
        "меняется во времени и как это влияет на риск ошибки.",
    )
    _bullet(
        doc,
        "Epistemic uncertainty (эпистемическая неопределенность): незнание из-за неполной информации. "
        "В нашей постановке агент 1 не наблюдает латентный тип партнера напрямую.",
    )
    _bullet(
        doc,
        "Aleatoric uncertainty (алеаторная неопределенность): внутренняя стохастичность динамики и политики; "
        "она не исчезает даже при полном знании параметров.",
    )
    _bullet(
        doc,
        "Partial observability (частичная наблюдаемость) и intent uncertainty (неопределенность намерений партнера) "
        "накладываются друг на друга в Multi-Agent Systems (мультиагентных системах).",
    )
    _bullet(
        doc,
        "EDL (Evidential Deep Learning) интерпретируется как инструмент second-order uncertainty quantification "
        "(второго уровня квантификации неопределенности) через параметры распределения Дирихле.",
    )

    _h(doc, "2. Формализация задачи и протокол", level=1)
    _p(
        doc,
        "Мы рассматриваем две обучаемые политики в gridworld (клеточная среда): Agent 1 и Agent 2. "
        "В каждом эпизоде семплируется латентный тип z партнера, фиксированный до конца эпизода. "
        "Agent 2 получает z как вход, Agent 1 должен восстановить z из косвенных наблюдений по действиям партнера.",
    )
    _p(
        doc,
        "Таким образом, inference по z — это Recursive Probabilistic Inference в условиях скрытого параметра "
        "(латентная роль партнера), а не просто классификация на статичных данных.",
    )
    _p(
        doc,
        "Режим normal: belief обновляется онлайн. Режим clamp: belief фиксирован (контрольная конфигурация). "
        "Главная метрика: Delta success = success(normal) - success(clamp).",
    )
    _p(
        doc,
        "Базовый обучающий протокол: 5 seed, 400k шагов обучения на конфигурацию. "
        "Модели сравнения belief: Bayes, CE (Cross-Entropy), EDL (Evidential loss).",
    )
    _p(
        doc,
        "Дополнительный UAI-протокол (дооценка без переобучения): 90 чекпойнтов "
        "(3 среды x 2 режима x 3 метода x 5 seed), для ID (In-Distribution) и OOD "
        "(Out-of-Distribution) по 120 эпизодов на конфигурацию.",
    )

    _h(doc, "3. Среды и смысл strict/simple", level=1)
    _fig(doc, FIG_ENV, "Рис. 1. Объекты и ориентиры трех сред", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: этот график задает физический смысл всех последующих метрик. В каждой среде показаны агенты и "
        "ключевые объекты, которые определяют условие успеха. В Simple кооперация структурно не обязательна: часто "
        "достаточно локального достижения цели. В Strict успех зависит от правильной совместной конфигурации ролей "
        "(одновременное и согласованное поведение двух агентов). Практический вывод: если модель ошибается в оценке "
        "намерений партнера, цена ошибки в Strict выше, чем в Simple, поэтому анализ неопределенности обязателен.",
    )

    _h(doc, "4. Базовые результаты: где belief каузально важен", level=1)
    _fig(doc, FIG_DELTA, "Рис. 2. Delta success по методам, средам и режимам", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: в Simple кооперация структурно не обязательна, поэтому Delta success остается близкой к нулю "
        "для всех методов. Это ожидаемый контрольный результат: belief в этом режиме не должен существенно менять "
        "успех. В Strict появляется каузальный эффект от belief. Самый сильный эффект наблюдается в Button-Door: "
        "Bayes +0.2359 +- 0.0642, CE +0.1992 +- 0.1080, EDL +0.1169 +- 0.0515. На Overcooked-mini все три метода "
        "близки (около +0.10). На Predator-Prey эффект небольшой, а CE близок к нулю. Практический вывод: когда "
        "структура задачи требует явной синхронизации ролей, belief приносит выигрыш. Когда синхронизация не "
        "требуется (Simple), выигрыш почти исчезает независимо от конкретного варианта belief.",
    )
    _fig(doc, FIG_SUCCESS, "Рис. 3. Success(normal) и Success(clamp) по методам", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: этот график показывает источник Delta success на уровне самих частот успеха. Для каждого "
        "метода сравниваются normal (belief обновляется) и clamp (belief фиксирован). В Strict нормальный режим "
        "системно выше clamp: например, в Button-Door Bayes 0.6488 против 0.4129, CE 0.5756 против 0.3764, "
        "EDL 0.5965 против 0.4796. В Overcooked strict разрыв стабильно положительный у всех методов "
        "(порядка +0.10). В Simple все значения высокие и близкие, поэтому пространство для улучшения небольшое. "
        "Практический вывод: прирост в Delta success возникает из реального разрыва между normal и clamp в "
        "структурно-кооперативных сценариях.",
    )

    _table(
        doc,
        "Таблица 1a. Базовые метрики (Simple)",
        ["Environment", "Method", "Success normal", "Success clamp", "Delta success"],
        _base_table_rows(base, "simple"),
        [3.3, 2.1, 3.0, 3.0, 3.0],
    )
    _table(
        doc,
        "Таблица 1b. Базовые метрики (Strict)",
        ["Environment", "Method", "Success normal", "Success clamp", "Delta success"],
        _base_table_rows(base, "strict"),
        [3.3, 2.1, 3.0, 3.0, 3.0],
    )

    _h(doc, "5. Calibration: Reliability diagrams и ECE", level=1)
    _fig(doc, FIG_REL, "Рис. 4. Reliability diagrams на ID", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: reliability diagram сравнивает заявленную моделью уверенность и фактическую точность. "
        "Идеал — диагональ y=x; отклонение от диагонали означает некорректную калибровку. На strict-ID: "
        "Bayes ECE=0.331, CE ECE=0.052, EDL ECE=0.121. У Bayes выраженная переуверенность "
        "(mean confidence 0.894 при mean accuracy 0.591). CE наиболее калиброван в этом протоколе, "
        "EDL занимает промежуточную позицию. Практический вывод: чем меньше ECE (Expected Calibration Error), "
        "тем надежнее вероятностная уверенность, и это отдельная ось качества, не сводимая к success.",
    )

    ece_id = ece[ece["scenario"] == "id"].sort_values(["mode", "method"])
    ece_rows = [
        [
            r["mode"],
            r["method"],
            f"{float(r['ece']):.3f}",
            f"{float(r['mean_confidence']):.3f}",
            f"{float(r['mean_accuracy']):.3f}",
            str(int(r["n_steps"])),
        ]
        for _, r in ece_id.iterrows()
    ]
    _table(
        doc,
        "Таблица 2. Calibration на ID (Expected Calibration Error, ECE; меньше лучше)",
        ["Mode", "Method", "ECE", "Mean confidence", "Mean accuracy", "N steps"],
        ece_rows,
        [1.8, 1.8, 1.8, 2.4, 2.4, 1.8],
    )

    _h(doc, "6. OOD и робастность: шумный партнер", level=1)
    _fig(doc, FIG_OOD, "Рис. 5. OOD (noise) в strict: success и entropy", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: мы создаем OOD-сценарий (Out-of-Distribution), где действия партнера зашумляются, и сравниваем "
        "его с ID (In-Distribution). В strict success падает у всех: Bayes 0.489 -> 0.184 (drop 0.306), "
        "CE 0.444 -> 0.162 (drop 0.282), EDL 0.472 -> 0.196 (drop 0.276). По энтропии belief: Bayes повышает "
        "неопределенность (0.156 -> 0.200), CE немного снижает (0.726 -> 0.687), EDL остается высоко-неопределенным "
        "и на ID, и на OOD (1.080 -> 1.065). Практический вывод: все методы деградируют в OOD, но EDL сохраняет "
        "наиболее консервативный режим уверенности; для полного вывода по EDL полезно дополнительно анализировать "
        "evidence mass (вакуумную неопределенность).",
    )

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
    _table(
        doc,
        "Таблица 3. OOD-результаты (strict)",
        ["Method", "Success ID", "Success OOD", "Drop", "Entropy ID", "Entropy OOD"],
        ood_rows,
        [2.0, 2.2, 2.2, 1.8, 2.2, 2.2],
    )

    _h(doc, "7. Information Gain Analysis: связь информации и награды", level=1)
    _fig(doc, FIG_MI, "Рис. 6. Reward как функция MI (Mutual Information) между belief и действиями партнера", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: по оси X показана MI (Mutual Information) между belief и действиями партнера, по оси Y — "
        "reward_sum эпизода. В агрегированном виде связь в Simple слабая "
        "(Bayes r=0.052, CE r=0.039, EDL r=0.026), а в Strict выраженнее "
        "(Bayes r=0.090, CE r=0.119, EDL r=0.059). Это подтверждает идею каузальной необходимости информации о "
        "партнере в строгих режимах кооперации. При этом по средам корреляция неоднородна, поэтому итоговый вывод "
        "делается по агрегату + покомпонентному анализу среды, а не по одной усредненной цифре.",
    )

    mi_rows = [
        [r["mode"], r["method"], f"{float(r['pearson_r']):+.3f}", str(int(r["n_episodes"]))]
        for _, r in mi.sort_values(["mode", "method"]).iterrows()
    ]
    _table(
        doc,
        "Таблица 4a. Reward~MI (агрегировано по средам)",
        ["Mode", "Method", "Pearson r", "N episodes"],
        mi_rows,
        [1.8, 1.8, 2.0, 2.2],
    )

    env_map = {"predator": "Predator-Prey", "button": "Button-Door", "overcooked": "Overcooked-mini"}
    mi_env["env"] = mi_env["env"].map(env_map)
    mi_env_rows = [
        [r["mode"], r["env"], r["method"], f"{float(r['pearson_r']):+.3f}", str(int(r["n"]))]
        for _, r in mi_env.sort_values(["mode", "env", "method"]).iterrows()
    ]
    _table(
        doc,
        "Таблица 4b. Reward~MI (по средам)",
        ["Mode", "Environment", "Method", "Pearson r", "N episodes"],
        mi_env_rows,
        [1.6, 2.6, 1.6, 2.0, 2.0],
    )

    _h(doc, "8. Динамика неопределенности и Active Sensing proxy", level=1)
    _fig(doc, FIG_ENT, "Рис. 7. Entropy decay: как быстро падает неопределенность по шагам", width_cm=16.0)
    _p(
        doc,
        "Интерпретация: график показывает, как быстро belief становится информативным внутри эпизода. "
        "В strict Bayes снижает энтропию с 0.472 до 0.155 (drop 0.317), CE — с 1.078 до 0.647 (drop 0.431), "
        "EDL — с 1.146 до 1.027 (drop 0.120). В simple Bayes и CE также снижают энтропию, а EDL удерживает "
        "высокую энтропию дольше. Практический вывод: EDL в этом протоколе ведет себя более консервативно "
        "по уверенности и медленнее «схлопывает» неопределенность.",
    )

    _fig(doc, FIG_ACT, "Рис. 8. Active sensing proxy: время до достижения порога уверенности 0.9", width_cm=14.8)
    _p(
        doc,
        "Интерпретация: proxy active sensing оценивает, за сколько шагов posterior_true достигает 0.9. "
        "В Simple Bayes достигает порога быстрее CE (2.67 против 5.34 шага), в Strict разрыв еще больше "
        "(8.01 против 23.16 шага). Для EDL порог 0.9 почти не достигается в этом протоколе, что указывает на "
        "другую шкалу уверенности (более осторожную), а не автоматически на худшее качество. Практический вывод: "
        "для корректного сравнения EDL следует дополнить анализ порогами 0.7/0.8 и evidential-метриками.",
    )

    act_rows = [
        [r["mode"], r["method"], f"{float(r['time_to_0p9_mean']):.2f}", f"{float(r['time_to_0p9_std']):.2f}", str(int(r["n"]))]
        for _, r in act.sort_values(["mode", "method"]).iterrows()
    ]
    _table(
        doc,
        "Таблица 5. Active sensing proxy (time_to_0.9)",
        ["Mode", "Method", "Mean steps", "Std", "N episodes"],
        act_rows,
        [1.8, 1.8, 2.4, 2.0, 2.2],
    )

    _h(doc, "9. Ограничения, корректность и позиционирование для UAI", level=1)
    _bullet(
        doc,
        "OOD-сценарий реализован как шум в действиях партнера; это корректный стресс-тест, но не полный тест "
        "на unseen intents. Для более сильного вывода стоит добавить «новый тип партнера» вне обучающего набора.",
    )
    _bullet(
        doc,
        "Для EDL желательно дополнить анализ метриками evidence mass (например сумма alpha), иначе часть second-order "
        "эффекта видна косвенно через entropy и calibration.",
    )
    _bullet(
        doc,
        "Текущая версия уже удовлетворяет требованию UAI по переходу от «инженерной эффективности» к "
        "«управлению неопределенностью»: calibration + OOD + information-vs-success + dynamics.",
    )

    _h(doc, "10. Заключение", level=1)
    _p(
        doc,
        "Ключевой научный вывод: в условиях partial observability и intent uncertainty кооперативная "
        "успешность в strict-режимах связана с качеством вероятностного inference о партнере. "
        "При этом метрики неопределенности (ECE, entropy dynamics, OOD response) дают дополнительную "
        "информацию о надежности метода, которую нельзя заменить одним success.",
    )
    _p(
        doc,
        "Итоговая формулировка для UAI: мы демонстрируем, что Recursive Probabilistic Inference в скрытых "
        "мультиагентных параметрах должно оцениваться одновременно по utility-метрикам и по uncertainty-метрикам, "
        "а EDL предоставляет полезный механизм second-order quantification для safety-aware кооперации.",
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"Saved: {OUT_DOCX}")


if __name__ == "__main__":
    build_doc()
