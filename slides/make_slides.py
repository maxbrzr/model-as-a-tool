"""Builds slides/time_series_tools.pptx on the KIT template. Content comes from STORY.md.

uv run --no-project --with python-pptx --with pillow python slides/make_slides.py
"""

import copy
import csv
import io
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_THEME_COLOR as T
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
OUT = HERE / "time_series_tools.pptx"

TEMPLATE = HERE / "KIT_PPT Template_EN.potx"
FOOTER = "Maximilian Burzer - Time Series Tool Suite for Agents in Manufacturing"
DATE = "10.12.2026"

# Colours of the KIT template. Green = classical / main colour, blue = foundation models / emphasis.
# A tuple is a theme colour with a brightness.
INK, WHITE, PETROL, TINT = T.TEXT_1, T.BACKGROUND_1, T.ACCENT_2, (T.TEXT_2, 0.45)
AMBER, GREY, SAND, LINE = T.ACCENT_4, (T.BACKGROUND_2, -0.5), (T.ACCENT_3, 0.8), T.BACKGROUND_2


def paint(color, value):
    theme, brightness = value if isinstance(value, tuple) else (value, 0)
    color.theme_color = theme
    if brightness:
        color.brightness = brightness


def set_up():
    # python-pptx can't open .potx, so change the content type in memory
    buf = io.BytesIO()
    with zipfile.ZipFile(TEMPLATE) as src, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst:
        for n in src.namelist():
            data = src.read(n)
            if n == "[Content_Types].xml":
                data = data.replace(b"presentationml.template.main", b"presentationml.presentation.main")
            dst.writestr(n, data)
    prs = Presentation(buf)
    ids = prs.slides._sldIdLst
    for sld in list(ids):  # the template's sample slides
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    return prs, next(l for l in prs.slide_layouts if l.name == "Titel und Text")


def title_picture(path, w=898, h=1500):
    """Signals of the dosing line as a picture for the title slide."""
    img = Image.new("RGB", (w * 2, h * 2), "#009682")
    d = ImageDraw.Draw(img)
    with open(HERE.parent / "data/dosing_sensor_drift.csv") as f:
        rows = list(csv.DictReader(f))[::6]
    for i, (col, color) in enumerate([("FT_A", "#FFFFFF"), ("SC_B", "#B2DFDA"), ("FT_B", "#FFFFFF"), ("AT_F2", "#B2DFDA")]):
        v = [float(x[col]) for x in rows]
        lo, hi = min(v), max(v)
        top = h * 2 * (0.12 + 0.21 * i)
        d.line([(k * w * 2 / (len(v) - 1), top + (hi - y) / (hi - lo) * h * 0.28) for k, y in enumerate(v)], fill=color, width=7, joint="curve")
    img.resize((w, h), Image.LANCZOS).save(path)


def slide(prs, layout, title, notes):
    s = prs.slides.add_slide(layout)
    s.shapes.title.text_frame.text = title
    for ph in list(s.placeholders):
        if ph.placeholder_format.type == PP_PLACEHOLDER.BODY:
            ph._element.getparent().remove(ph._element)
    for ph in layout.placeholders:  # python-pptx doesn't copy date, footer and slide number
        kind = ph.placeholder_format.type
        if kind in (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER, PP_PLACEHOLDER.SLIDE_NUMBER):
            s.shapes._spTree.append(copy.deepcopy(ph._element))
            if kind != PP_PLACEHOLDER.SLIDE_NUMBER:
                new = s.shapes[-1].text_frame
                for child in list(new.paragraphs[0]._p):
                    new.paragraphs[0]._p.remove(child)
                new.paragraphs[0].add_run().text = DATE if kind == PP_PLACEHOLDER.DATE else FOOTER
    s.notes_slide.notes_text_frame.text = notes.strip()
    return s


def fit_to_grid(prs):
    """Stretch the content to the template's margins and move it up a little, away from the footer."""
    k, x0 = 12.52 / 12.13, Inches(0.6)
    for s in list(prs.slides)[1:]:
        for sh in s.shapes:
            if sh.is_placeholder:
                continue
            if sh.has_table:
                for c in sh.table.columns:
                    c.width = int(c.width * k)
            sh.left, sh.width = int(Inches(0.41) + (sh.left - x0) * k), int(sh.width * k)
            sh.top = sh.top - Inches(0.1)


def fill(tf, paras, size=16, color=INK, align=None, after=0):
    """paras: list of paragraphs; a paragraph is a string or a list of (text, {bold, color, size, italic})."""
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(after)
        if align:
            p.alignment = align
        for text, o in [(para, {})] if isinstance(para, str) else para:
            r = p.add_run()
            r.text = text
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold")
            r.font.italic = o.get("italic")
            paint(r.font.color, o.get("color", color))


def text(s, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, **kw):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    fill(tf, paras, **kw)


def box(s, x, y, w, h, paras="", bg=TINT, line=None, anchor=MSO_ANCHOR.MIDDLE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        pad=0.15, dashed=False, align=PP_ALIGN.LEFT, **kw):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = min(0.08 / min(w, h), 0.5)
    b.shadow.inherit = False
    b.fill.solid()
    paint(b.fill.fore_color, bg)
    if line:
        paint(b.line.color, line)
        b.line.width = Pt(1.25)
        if dashed:
            b.line.dash_style = 4
    else:
        b.line.fill.background()
    tf = b.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = Inches(pad)
    tf.margin_top = tf.margin_bottom = Inches(pad if anchor == MSO_ANCHOR.TOP else 0.05)
    if paras:
        fill(tf, paras, align=align, **kw)


def arrow(s, x, y, w=0.4, h=0.3, shape=MSO_SHAPE.RIGHT_ARROW):
    box(s, x, y, w, h, bg=LINE, shape=shape)


def table(s, x, y, widths, heights, rows, size=14, header=PETROL, pad=0.1):
    """rows: list of rows; a cell is (paras, {bg, color, align}) or plain paras."""
    shape = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)), Inches(sum(heights)))
    t = shape.table
    t._tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # no style, no grid
    t.horz_banding = False
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(heights[r])
        for c, cell in enumerate(row):
            paras, o = cell if isinstance(cell, tuple) else (cell, {})
            k = t.cell(r, c)
            k.vertical_anchor = MSO_ANCHOR.MIDDLE
            k.margin_left = k.margin_right = Inches(pad)
            k.margin_top = k.margin_bottom = Inches(0.02)
            bg = o.get("bg", header if r == 0 else (TINT if r % 2 == 0 else None))
            if bg is not None:
                k.fill.solid()
                paint(k.fill.fore_color, bg)
            fill(k.text_frame, paras, size=o.get("size", size), align=o.get("align"),
                 color=o.get("color", WHITE if r == 0 else INK))


def style_axis(axis, title=None, grid=False):
    axis.tick_labels.font.size = Pt(12)
    paint(axis.tick_labels.font.color, GREY)
    paint(axis.format.line.color, LINE)
    axis.has_major_gridlines = grid
    if grid:
        paint(axis.major_gridlines.format.line.color, TINT)
    axis.has_title = bool(title)
    if title:
        fill(axis.axis_title.text_frame, title, size=12, color=GREY)


def chart_title(chart, title):
    chart.has_title = True
    chart.chart_title.include_in_layout = False
    fill(chart.chart_title.text_frame, [[(title, {"bold": True})]], size=14, color=INK)


B = {"bold": True}
prs, layout = set_up()

# ---------------------------------------------------------------- 1 title
s = prs.slides.add_slide(next(l for l in prs.slide_layouts if l.name == "Titelfolie"))
s.shapes.title.text_frame.text = "Time Series Tool Suite for Agents in Manufacturing"
title_picture(HERE / "title_picture.png")
for ph in list(s.placeholders):
    kind = ph.placeholder_format.type
    if kind == PP_PLACEHOLDER.SUBTITLE:
        ph.text_frame.text = "Maximilian Burzer, KIT\neuroFMX WP4, coordination meeting T4.2\n10 December 2026"
    elif kind == PP_PLACEHOLDER.PICTURE:
        ph.insert_picture(str(HERE / "title_picture.png"))._element.nvPicPr.cNvPr.set("descr", "Sensor signals of the dosing line")
    elif kind == PP_PLACEHOLDER.OBJECT:  # partner logo, not used
        ph._element.getparent().remove(ph._element)
s.notes_slide.notes_text_frame.text = ("Short introduction: who I am, and that this is an update on what we have been working on "
                                       "at KIT since the WP4 meeting in November.")

# ---------------------------------------------------------------- 2 SUPSI example
s = slide(prs, layout, "Starting point: SUPSI's fault diagnosis agent", """
SUPSI built an LLM agent for a syrup dosing line. When bottles fail the sugar check, it looks for the cause. It can query a plant model, read signals and run its own Python (p. 11 in their slides). Time-series models as tools are listed as an open point (p. 15), and we want to work on that.
Chart: the root cause is the syrup flow meter, which slowly starts to read too high.
1. The recipe needs 1 part syrup to 5 parts water, so the controller wants the meter to show 0.2 m³/h.
2. The meter reads too high, so the controller thinks there is too much syrup and slows the pump down.
3. The meter shows 0.2 again and looks fine. This is why it stays constant in the chart.
4. Less syrup is really flowing, so the drink has too little sugar.
Numbers: pump speed 50 to about 42 %, sugar 10.8 to about 9.3 °Bx, meter still 0.2 m³/h. The real syrup flow is about 0.17 m³/h (rough estimate, it is not measured).
Comparison: a speedometer that reads too high with cruise control on. It stays at 100 km/h, but the car is slower.
Tasks: the sensor check shows no errors such as frozen values, so the low sugar is real. It does not find the faulty meter, because its signal looks normal. Change detection shows what changed and when. The relation check gives the decisive clue.
How to find it: a slower pump should give less flow, but the meter shows the same flow. The relation check finds that the two no longer fit. It does not say which one is wrong. For this you also need the direction of the change and the sugar value.
If asked "could it be the pump?": with a worn pump the controller would speed it up, and the sugar would stay normal as long as the pump can keep up. Here the pump is slower and the sugar is too low, which points to the meter.
The data in the chart is from our own simulation, which is modelled on SUPSI's line.
In SUPSI's test the two local Qwen models did not find this fault (0 of 3 attempts each). Claude Opus found it in its only attempt (p. 14). We have not solved their case, so don't say that.
Their slides say "Explorative experiments, not an official project result". Ask them before reusing figures.
""")
names = [("FT_B", 0.2, "Syrup flow meter", AMBER), ("SC_B", 50, "Pump speed", PETROL), ("AT_F2", 10.8, "Sugar content", GREY)]
bins = {}
with open(HERE.parent / "data/dosing_sensor_drift.csv") as f:
    for row in csv.DictReader(f):
        bins.setdefault(int(float(row["time"]) * 12 + 1e-6), []).append(row)  # 5-minute means
cd = XyChartData()
for col, normal, label, _ in names:
    ser = cd.add_series(label)
    for k in sorted(bins):
        ser.add_data_point((k + 0.5) / 12, sum(float(r[col]) for r in bins[k]) / len(bins[k]) / normal * 100)
ch = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.5), Inches(1.3), Inches(6.5), Inches(3.45), cd).chart
chart_title(ch, "Dosing line with a faulty syrup flow meter")
ch.has_legend, ch.legend.position, ch.legend.include_in_layout = True, XL_LEGEND_POSITION.BOTTOM, False
ch.legend.font.size = Pt(14)
for ser, (_, _, _, color) in zip(ch.plots[0].series, names):
    paint(ser.format.line.color, color)
    ser.format.line.width = Pt(2.75)
    ser.smooth, ser.marker.style = False, XL_MARKER_STYLE.NONE
style_axis(ch.value_axis, "% of normal value", grid=True)
style_axis(ch.category_axis, "Hours")
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 80, 110, 10
ch.category_axis.minimum_scale, ch.category_axis.maximum_scale, ch.category_axis.major_unit = 0, 4, 1
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0", False
ch.category_axis.tick_labels.number_format, ch.category_axis.tick_labels.number_format_is_linked = "0", False
text(s, 0.6, 4.78, 6.4, 0.3, "Our own simulation, modelled on SUPSI's dosing line. 5-minute averages.", size=12, color=GREY)
text(s, 7.4, 1.35, 5.33, 0.4, [[("Why is the drink too weak?", B)]], size=20, color=PETROL)
for i, (step, bg) in enumerate([("Syrup flow meter reads too high (the fault)", SAND), ("Controller slows the pump down", TINT),
                                ("Meter shows the normal value again", TINT), ("Too little syrup, so the sugar is too low", TINT)]):
    box(s, 7.4, 1.85 + i * 0.76, 5.33, 0.56, [[(f"{i + 1}  ", {**B, "color": AMBER}), (step, {"bold": i == 0})]], bg=bg, size=16)
    if i < 3:
        arrow(s, 9.97, 2.43 + i * 0.76, 0.2, 0.16, shape=MSO_SHAPE.DOWN_ARROW)
text(s, 0.6, 5.25, 8.9, 0.4, [[("Time-series tasks to find the cause", B)]], size=20, color=PETROL)
for i, (head, sub) in enumerate([("Sensor check", "No sensor errors found, sugar is really too low"),
                                 ("Change detection", "Pump and sugar drop after 1:00, meter does not"),
                                 ("Relation check", "Meter no longer fits the pump speed")]):
    last = i == 2
    box(s, 0.6 + i * 3.1, 5.75, 2.8, 1.15, [[(head, {**B, "size": 16, "color": AMBER if last else PETROL})], sub],
        bg=SAND if last else TINT, size=14, after=2)
box(s, 9.9, 5.75, 2.83, 1.15, [[("Open point at SUPSI", {**B, "size": 16})], "Time-series models as tools for the agent"],
    bg=PETROL, color=WHITE, size=14, after=2)

# ---------------------------------------------------------------- 3 motivation
s = slide(prs, layout, "Problems in manufacturing and their tasks", """
There is a lot of time-series data in manufacturing and many different problems. The dosing line is one of them and mainly needs three tasks (first row). With tools for this example only, we could not forecast or estimate remaining life.
So we collected other problems and the tasks they need.
Examples to read out: "When will this machine fail?" needs remaining-life estimation. "Is this a known fault?" needs classification or similarity search.
The next slide explains the tasks.
Possible question: how did we find these problems? (TODO: literature, pilots, experience?)
""")
tasks = ["Sensor check", "Filling gaps", "Anomaly detection", "Change detection", "Relation check", "Classify",
         "Similarity search", "Remaining life", "Forecast", "Soft sensor", "Optimise"]
problems = [("Product out of spec. Why?  (SUPSI)", [0, 3, 4]), ("Is a sensor wrong?", [0, 4]), ("Sensor data has gaps", [1]),
            ("A machine behaves strangely", [2, 3]), ("Is this a known fault?", [5, 6]), ("When will this machine fail?", [7]),
            ("Will quality leave its limits soon?", [8]), ("How much energy tomorrow?", [8]),
            ("Quality is rarely measured", [9]), ("Which setting should we try next?", [10])]
rows = [["Problem in the plant"] + [(t, {"align": PP_ALIGN.CENTER, "size": 11}) for t in tasks]]
for i, (p, hit) in enumerate(problems):
    o = {"bg": SAND} if i == 0 else {}
    dot = {**o, "align": PP_ALIGN.CENTER, "size": 20, "color": AMBER if i == 0 else PETROL}
    rows.append([([[(p, {"bold": i == 0})]], o)] + [("●" if j in hit else "", dot) for j in range(len(tasks))])
table(s, 0.6, 1.4, [3.33] + [0.8] * 11, [0.6] + [0.42] * 10, rows, pad=0.03)
text(s, 0.6, 6.6, 12.13, 0.4, [[("The dosing line needs three of these tasks. ", B),
     ("We want to build tools for all of them.", {})]], size=18, color=PETROL)

# ---------------------------------------------------------------- 4 tasks explained
s = slide(prs, layout, "Time-series tasks explained", """
Explain two or three rows, for example relation check, classification and remaining life.
Some tasks are easy to mix up. Example dosing line with the flow meter that reads too high: the sensor check finds nothing because the meter looks fine. Anomaly detection finds that something is different. Change detection finds that it started shortly after 1:00. The relation check finds that the meter no longer fits the pump speed, and this points to the cause.
We checked this on our own dosing data with the tools only. The relation check gave a warning that the normal relation is weak (R² 0.16), because the pump speed hardly changes in normal operation.
Anomaly detection needs data from normal operation. Classification needs labelled examples. Remaining life needs data from similar machines that failed.
The answers are examples of what the agent should be able to say. The ones with * are invented, the others are based on our test cases.
""")
rows = [["Task", "Question", "Example answer"]]
for a, q, e in [
        ("Sensor check", "Is the data itself usable?", "“The flow meter is frozen since 1:00. Don't trust it.”"),
        ("Filling gaps", "What was probably measured here?", "“The temperature was probably around 60 °C.” *"),
        ("Anomaly detection", "Is it different from normal?", "“Yes, unusual since about hour 8.”"),
        ("Change detection", "When did it change, and how?", "“Flow drops at 13:25 and recovers at 13:31.”"),
        ("Relation check", "Do the signals still fit together?", "“Meter and pump stopped matching after 1:00.”"),
        ("Classification", "Which known type is this?", "“Outer ring damage in the bearing.”"),
        ("Similarity search", "Where did it look like this before?", "“On 3 March and 12 May.” *"),
        ("Remaining life", "How long until the machine fails?", "“About 10 cycles left.” *"),
        ("Forecasting", "How will it continue?", "“Tomorrow 160 kW, probably 150 to 170.” *"),
        ("Soft sensor", "What would the lab measure now?", "“Sugar is probably 10.7 °Bx.” *"),
        ("Optimisation", "Which setting should we try next?", "“Try 182 °C next.” *")]:
    rows.append([[[(a, B)]], q, e])
table(s, 0.6, 1.4, [2.45, 4.2, 5.48], [0.42] + [0.42] * 11, rows)
text(s, 0.6, 6.6, 12.13, 0.35, "* Invented example. The others are based on our test cases.", size=12, color=GREY)

# ---------------------------------------------------------------- 5 foundation models and licences
s = slide(prs, layout, "Time-series foundation models and licences", """
A time-series foundation model is similar to an LLM, but for number sequences. It is pretrained on many series and can be used on our plant without training. The models here are small and run locally.
Licences are important if industry partners want to use the tools later. The licences were checked on the Hugging Face model pages on 3 December 2026. This is not legal advice.
Chronos-2, TiRex-2, Toto 2 and TimesFM 2.5 are under Apache 2.0, so commercial use is allowed.
Timestral has a modified MIT licence. Companies with more than 20 million dollars of monthly revenue worldwide get no rights under it, and the licence also counts the revenue of the employer. So larger partners, and maybe KIT too, need to check this or ask Mistral. The tool suite can hide models with such limits (MAT_ALLOW_RESTRICTED=0).
TiRex-2: the model page says that high-risk applications under the EU AI Act are outside the intended purpose.
TabPFN is a model for tables, not only for time series. Version 2 has an Apache-based licence with extra attribution. TabPFN 2.5 and 3.5 are non-commercial.
TimesFM 3.0 and Moirai 2.0 are non-commercial, so we do not use them.
""")
text(s, 0.6, 1.4, 12.13, 0.4, "Pretrained on many time series, so they can be used without training on our plant. All run locally.", size=16)
rows = [["Model", "From", "Parameters", "Licence", "Commercial use"]]
for m, org, size, lic, com, kind in [
        ("Chronos-2", "Amazon", "119 M", "Apache 2.0", "yes", "built"),
        ("TiRex-2", "NX-AI", "83 M", "Apache 2.0", "yes", "built"),
        ("Toto 2", "Datadog", "22 M", "Apache 2.0", "yes", "built"),
        ("TimesFM 2.5", "Google", "231 M", "Apache 2.0", "yes", "built"),
        ("Timestral", "Mistral", "28 M", "Modified MIT", "only up to $20 M monthly revenue", "built"),
        ("MOMENT (large)", "Auton Lab, CMU", "346 M", "MIT", "yes", "planned"),
        ("TSPulse", "IBM", "1 M", "Apache 2.0", "yes", "planned"),
        ("TabPFN v2", "Prior Labs", "", "Apache 2.0 with attribution", "yes (versions 2.5 and 3.5: no)", "planned"),
        ("TimesFM 3.0, Moirai 2.0", "Google, Salesforce", "", "Non-commercial", "no", "not used")]:
    o = {"italic": True, "color": GREY} if kind != "built" else {}
    c = {**B, "color": AMBER} if m == "Timestral" else o
    rows.append([[[(m, o or B)]], [[(org, o)]], [[(size, o)]], [[(lic, o)]], [[(com, c)]]])
table(s, 0.6, 1.95, [2.6, 2.1, 1.35, 2.6, 3.48], [0.42] + [0.42] * 9, rows)
text(s, 0.6, 6.4, 12.13, 0.35, [[("Bold", B), (" = built    ", {}), ("Grey italic", {"italic": True, "color": GREY}),
     (" = planned, last row not used.    Source: Hugging Face model pages, 3 December 2026", {})]], size=14)

# ---------------------------------------------------------------- 6 models per task
s = slide(prs, layout, "Models for each task", """
For each task we looked at which classical models and which foundation models could be used. Bold means built, grey italic means planned.
We need both types. Foundation models fit well for forecasting, and newer ones can also be used for gaps, anomalies and classification. Classical models are useful when the reason has to be clear, for example for relations, changes and sensor checks.
Most tasks have candidates of both types, so we can compare them for each task.
Forecasting with a plan means that something about the future is already known, for example shifts or a maintenance stop.
The planned models still have to be checked (papers, licences). The full list is in STORY.md, section 3 and appendix C.
""")


def models(built="", planned=""):
    parts = []
    if built:
        parts.append((built, B))
    if planned:
        parts.append(((" · " if built else "") + planned, {"italic": True, "color": GREY}))
    return [parts or [("–", {"color": GREY})]]


M = [("Sensor check", ("Rules", "CUSUM, EWMA"), ("", "MOMENT, TSPulse")),
     ("Filling gaps", ("", "Kalman filter, Gaussian process"), ("", "MOMENT, TSPulse")),
     ("Anomaly detection", ("Z-score, Hotelling T², isolation forest", ""), ("Forecast band", "MOMENT, TSPulse")),
     ("Change detection", ("PELT, pattern rules", ""), ("", "")),
     ("Relation check", ("Ridge, Gaussian process, cross-correlation", ""), ("", "Chronos-2, TiRex-2")),
     ("Classification", ("k-NN on features", "MiniRocket"), ("k-NN on Chronos-2 embeddings", "TabPFN")),
     ("Similarity search", ("Feature or shape distance", "matrix profile"), ("Chronos-2 embeddings", "TSPulse")),
     ("Remaining life", ("Ridge + similarity to failed machines", ""), ("", "Forecast the wear curve")),
     ("Forecasting", ("ETS, seasonal naive", "SARIMAX"), ("Chronos-2, TiRex-2, Toto 2, TimesFM 2.5, Timestral", "")),
     ("Forecasting with a plan", ("", "SARIMAX, gradient boosting"), ("Chronos-2, TiRex-2, Timestral", "TabPFN")),
     ("Soft sensor", ("", "Gaussian process, PLS"), ("", "TabPFN")),
     ("Optimisation", ("", "Bayesian optimisation"), ("", "TabPFN"))]
rows = [["Task", "Classical models", ("Foundation models", {"bg": AMBER})]] + \
       [[[[(t, {})]], models(*c), models(*f)] for t, c, f in M]
table(s, 0.6, 1.4, [2.45, 4.6, 5.08], [0.42] + [0.385] * 12, rows)
text(s, 0.6, 6.6, 12.13, 0.35, [[("Bold", B), (" = built    ", {}), ("Grey italic", {"italic": True, "color": GREY}),
     (" = planned    – = no clear role.    This is a selection.", {})]], size=14)

# ---------------------------------------------------------------- 7 tool suite
s = slide(prs, layout, "Tools for each task", """
Each task has one or more tools. The agent chooses the tool, and the models from the previous slide run inside it.
The right column is the kind of information the agent gets from the tool descriptions and the skill.
Example with the flow meter: the agent first used check_quality. Then compare_windows showed that the pump slowed down and the meter did not change. Then relation_check showed that the two no longer fit. This is from one of our runs. The agent also found this fault with basic viewing tools, so don't say that the tools solved it.
There are 12 tools for the tasks and 7 helper tools (look at data, load data, list models), so 19 in total. Three more are planned.
""")
rows = [["Task", "Tool", "Use it when ..."]]
for a, tool, when in [
        ("Sensor check", "check_quality", "you want to use a signal and need to know if it is OK"),
        ("Anomaly detection", "detect_anomalies", "you want to know if something is abnormal, and since when"),
        ("Change detection", "detect_change_points", "you need the time of a change, or suspect drift or wear"),
        ("", "compare_windows", "you want to know what changed between normal and now"),
        ("", "characterize_change", "you need to tell similar faults apart"),
        ("Relation check", "relation_check", "each signal looks normal, but one may be wrong"),
        ("", "lagged_correlation", "you want to know which signal moves first"),
        ("Classification", "classify_window", "there are a few labelled example periods"),
        ("Similarity search", "find_similar", "the operator says “it looked like this last Tuesday”"),
        ("Remaining life", "estimate_rul", "there are histories of similar machines that failed"),
        ("Forecasting", "backtest_compare", "you want to find the best forecasting model for a signal"),
        ("", "forecast", "you want to know what comes next (can use a plan)")]:
    rows.append([a, [[(tool, {**B, "color": PETROL})]], when])
for a, tool, when in [("Filling gaps", "fill_gaps", "another tool needs complete data"),
                      ("Soft sensor", "estimate_quality", "a value is rarely measured, but needed now"),
                      ("Optimisation", "suggest_next_setpoint", "each trial is expensive")]:
    rows.append([[[(v, {"italic": True, "color": GREY})]] for v in (a, tool, when)])
table(s, 0.6, 1.4, [2.45, 3.2, 6.48], [0.4] + [0.315] * 15, rows)
text(s, 0.6, 6.65, 12.13, 0.35, [[("Grey italic", {"italic": True, "color": GREY}),
     (" = planned.    Plus 7 helper tools, e.g. view_series and list_models.", {})]], size=14)

# ---------------------------------------------------------------- 8 why predefined tools
s = slide(prs, layout, "Advantages of predefined tools", """
The agent could also write its own Python code, and this is our baseline. But then the method, the parameters and the checks can be different each time, and nobody has tested the code.
With predefined tools the LLM understands the question, chooses a tool and explains the answer. The calculation is done by tested models.
We expect these advantages, but we still have to test if they lead to more correct answers.
Today we guide the agent with tool descriptions, a skill (which tool for which question, and in which order), default models and warnings. The agent can still choose a wrong tool.
We plan to add fixed checks. Tool cards list conditions that the server checks. Fixed rules are for example "no diagnosis without a sensor check".
This is related to SUPSI's open point "framed autonomy" (p. 15).
""")
rows = [["", ("Agent writes its own Python", {"bg": GREY}), "Agent calls a predefined tool"],
        [[[("Method", B)]], "new code each time", "chosen and tested by us"],
        [[[("Mistakes", B)]], "may go unnoticed", "wrong arguments rejected, weak fits flagged"],
        [[[("Repeatable", B)]], "differs from run to run", "same call, same method"],
        [[[("Foundation models", B)]], "must be set up first", "ready to call, running locally"]]
table(s, 0.6, 1.4, [2.5, 4.0, 5.63], [0.45] + [0.46] * 4, rows, size=16, pad=0.15)
text(s, 0.6, 4.0, 12.13, 0.4, [[("Guiding the agent", B)]], size=20, color=PETROL)
steps = [("Tool descriptions", "purpose and when to use the tool"), ("Skill", "which tool for which question"),
         ("Defaults", "a suitable model is already set"), ("Feedback", "hints and warnings in each result"),
         ("Tool cards", "server checks if the tool fits the data"), ("Fixed rules", "e.g. no diagnosis without a sensor check")]
w, gap = 1.855, 0.2
for i, (head, sub) in enumerate(steps):
    planned = i > 3
    box(s, 0.6 + i * (w + gap), 5.0, w, 1.6, [[(head, {**B, "size": 16, "color": AMBER if planned else PETROL})], sub],
        bg=WHITE if planned else TINT, line=AMBER if planned else None, dashed=planned, size=14, after=3, pad=0.12,
        anchor=MSO_ANCHOR.TOP)
text(s, 0.6, 4.55, 8, 0.35, [[("Available today", B)]], size=16, color=PETROL)
text(s, 0.6 + 4 * (w + gap), 4.55, 4, 0.35, [[("Planned: fixed checks", B)]], size=16, color=AMBER)

# ---------------------------------------------------------------- 9 suite and evaluation
s = slide(prs, layout, "Tool suite and evaluation", """
Top: the agent sends the name of a signal and gets a short result back, so the raw values stay on the server. The tools are offered through an MCP server, which is a standard way to give tools to an agent. SUPSI also use MCP, so both can be combined. We have 19 tools and 5 foundation models, each model in its own container, and everything runs locally.
9 of the 12 tasks on the model slide have at least one working tool.
Middle: four agents get the same tasks and use the same LLM. Only the tools are different. Agents 2 to 4 can also list and view signals, but they can't write Python.
The correct answer is known and hidden from the agent. We compare afterwards, like SUPSI.
We also want to see which type of tool helps for which task.
""")
y = 1.45
box(s, 0.6, y, 2.2, 1.5, [[("Operator", {**B, "size": 18})], "“Why is the drink too weak?”"], size=14, after=3)
arrow(s, 2.95, y + 0.6)
box(s, 3.5, y, 2.5, 1.5, [[("LLM agent", {**B, "size": 18})], "picks the tool, explains the result"], size=14, after=3)
arrow(s, 6.15, y + 0.6, shape=MSO_SHAPE.LEFT_RIGHT_ARROW)
box(s, 6.7, y, 2.5, 1.5, [[("MCP server", {**B, "size": 18})], "19 tools so far, e.g. relation_check"], bg=PETROL, color=WHITE, size=14, after=3)
arrow(s, 9.35, y + 0.6, shape=MSO_SHAPE.LEFT_RIGHT_ARROW)
box(s, 9.9, y, 2.83, 0.67, [[("Classical models", B)]], size=16, color=PETROL)
box(s, 9.9, y + 0.83, 2.83, 0.67, [[("5 foundation models", B)]], size=16, bg=SAND, color=AMBER)
text(s, 0.6, 3.3, 12.13, 0.4, [[("Four agents with the same tasks and the same LLM", B)]], size=20, color=PETROL)
agents = [("Python only", "writes its own code (baseline)", WHITE, GREY), ("Classical tools", "our tools with classical models", TINT, None),
          ("Foundation models", "our tools with foundation models", SAND, None), ("Both", "all our tools", PETROL, None)]
for i, (head, sub, bg, line) in enumerate(agents):
    c = WHITE if bg == PETROL else INK
    box(s, 0.6 + i * 3.11, 3.8, 2.8, 1.15, [[(f"{i + 1}  {head}", {**B, "size": 16})], sub], bg=bg, line=line, color=c, size=14, after=2)
text(s, 0.6, 5.3, 12.13, 0.4, [[("Metrics", B)]], size=20, color=PETROL)
for i, (head, sub) in enumerate([("Correct answers", "The true answer is known and hidden from the agent"),
                                 ("Error", "For numbers, e.g. remaining life in cycles"),
                                 ("Effort", "Tool calls and tokens per case")]):
    text(s, 0.6 + i * 4.15, 5.8, 3.8, 1.1, [[(head, B)], sub], size=16, after=2)

# ---------------------------------------------------------------- 10 datasets
s = slide(prs, layout, "Datasets for the evaluation", """
One dataset would only show that the tools work for one problem. So we use several datasets for different problems from the problem slide.
Dosing line: our simulation, modelled on SUPSI's. Tennessee Eastman: simulated chemical plant with 52 signals, a common benchmark. SKAB: a pump moves water around a circuit in a lab, with faults caused on purpose, e.g. a closed valve. CWRU: a motor with damaged bearings, vibration measured 12,000 times per second. C-MAPSS: simulated jet engines from NASA that run until they fail. Steel plant: electricity use every 15 minutes, our only data from a real plant. Machine energy: our simulation with a production plan.
Limits: most of the data is simulated or from a lab, and the public datasets are cleaner than data from a real plant. The LLM may also know the public datasets from its training.
There is no test data yet for filling gaps, soft sensor and optimisation. These tools are also still planned. Similarity search has a tool but no own test case.
In the future we want to use data from a pilot. Question to the pilot partners: which problems do you have, and can you share data where the cause is known?
""")
rows = [["Problem", "Dataset", "Source", "Tasks tested"]]
for prob, ds, src, tk in [
        ("Product out of spec. Why?", "Dosing line (water and syrup)", "Own simulation", "Sensor, change, relation check"),
        ("A machine behaves strangely", "Tennessee Eastman (chemical plant)", "Public simulation", "Anomaly, change detection"),
        ("A machine behaves strangely", "SKAB (water pump circuit)", "Lab test rig", "Anomaly, change detection"),
        ("Is this a known fault?", "CWRU (damaged motor bearings)", "Lab test rig", "Classification"),
        ("When will this machine fail?", "C-MAPSS (jet engines)", "Public simulation", "Remaining life"),
        ("Will quality leave its limits soon?", "Dosing line, early warning", "Own simulation", "Forecasting"),
        ("How much energy tomorrow?", "Steel plant (electricity use)", "Real plant", "Forecasting"),
        ("How much energy tomorrow?", "Machine energy", "Own simulation", "Forecasting with a plan")]:
    real = src == "Real plant"
    rows.append([prob, [[(ds, B)]], [[(src, {"bold": real, "color": AMBER if real else INK})]], tk])
table(s, 0.6, 1.4, [3.5, 3.75, 1.9, 2.98], [0.42] + [0.385] * 8, rows)
box(s, 0.6, 5.2, 5.9, 1.65, [[("Current datasets", {**B, "size": 20, "color": PETROL})],
    "They cover several problems and tasks. Data for filling gaps, soft sensor and optimisation is still missing."],
    after=4, pad=0.25)
box(s, 6.83, 5.2, 5.9, 1.65, [[("Future: data from a pilot", {**B, "size": 20})],
    "Signals and faults from a real plant, ideally with known causes."],
    bg=PETROL, color=WHITE, after=4, pad=0.25)

# ---------------------------------------------------------------- 11 remaining life
s = slide(prs, layout, "Result: remaining life of jet engines", """
The agent gets this question: an engine has run a number of cycles, and there is data from six engines of the same type that ran until failure. How many cycles are left?
Data: NASA C-MAPSS FD003, all 94 test engines with at least 60 cycles. Two kinds of damage. Nobody looked at this dataset while building the tools, so this is a fair test.
Left: one real case. The agent lists the data, calls estimate_rul once and answers 32 cycles. The true value is 31.
Right: correct means at most 20 cycles off. The agent gets 56 of 94, mean error 22 cycles. The tool alone, without an LLM, gets 58. Two simple methods: the mean life of the six known engines gets 29, a pandas method we wrote by hand gets 41.
The agent reports the tool's estimate, so here the accuracy comes from the tool. The agent's part is to find the right tool and the right data.
LLM: Mistral Small 4, open weights, hosted at KIT. About 1.4 tool calls per engine, one attempt each.
""")
text(s, 0.6, 1.45, 6.0, 0.4, [[("Example with one engine", B)]], size=20, color=PETROL)
for i, (head, sub, bg, c) in enumerate([
        ("Question", "Engine has run 169 cycles. Six others ran until failure. How many cycles are left?", TINT, INK),
        ("list_datasets", "Finds the engine and the six failed ones", TINT, INK),
        ("estimate_rul", "Recommended estimate: 32 cycles", PETROL, WHITE),
        ("Answer: 32 cycles", "The true value is 31 cycles", SAND, INK)]):
    box(s, 0.6, 1.95 + i * 1.22, 5.7, 0.95, [[(head, {**B, "size": 16})], sub], bg=bg, color=c, size=14, after=2, pad=0.2)
    if i < 3:
        arrow(s, 3.33, 2.93 + i * 1.22, 0.24, 0.21, shape=MSO_SHAPE.DOWN_ARROW)
cd = CategoryChartData()
cd.categories = ["Mean life of known engines", "Hand-written pandas method", "Tool alone, no LLM", "Agent with tools"]
cd.add_series("Correct answers out of 94", (29, 41, 58, 56))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.7), Inches(1.4), Inches(6.1), Inches(4.0), cd).chart
chart_title(ch, "Correct answers for 94 engines")
ch.has_legend = False
plot = ch.plots[0]
plot.gap_width, plot.has_data_labels = 60, True
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size, plot.data_labels.font.bold = Pt(20), True
paint(plot.data_labels.font.color, INK)
for i, c in enumerate([LINE, LINE, LINE, PETROL]):
    pf = plot.series[0].points[i].format.fill
    pf.solid()
    paint(pf.fore_color, c)
style_axis(ch.category_axis)
ch.category_axis.tick_labels.font.size = Pt(14)
style_axis(ch.value_axis, "Engines (of 94)", grid=True)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 94, 20
text(s, 6.8, 5.45, 5.93, 0.5, "Correct means at most 20 cycles off. NASA C-MAPSS FD003, not used for development. LLM: Mistral Small 4 (KIT).",
     size=12, color=GREY)
box(s, 6.8, 6.0, 5.93, 0.85, [[("Unseen data: ", B), ("FD003 was not used while building the tools", {})]],
    bg=WHITE, line=AMBER, dashed=True, size=16, pad=0.2)

# ---------------------------------------------------------------- 12 tools alone vs agent
s = slide(prs, layout, "Tools alone and agent: what we compare", """
Tools alone means a short script that calls our tools in a fixed order, without an LLM. We wrote one for each dataset, knowing the task and which tool fits. It shows how good the tools are when someone who knows the task uses them correctly.
In practice somebody has to know which tool to call, with which arguments, for which question. The agent does this itself: it reads the question and the data and finds the right calls.
So the agent does not have to beat the tools alone. The goal is to get close to them on many kinds of questions without anybody writing a script. The gap between the two is the cost of not having an expert.
Two limits. First: for one question that comes up again and again, like remaining life of the same fleet every day, a fixed script is cheaper, faster and more predictable than an agent. The agent pays off when the questions change, the data is new or nobody knows which method fits.
Second: we use tools on purpose, not only for accuracy. The method is tested, the result can be traced, and the agent needs few calls (about 1.4 per engine for remaining life) instead of writing and debugging code each time.
""")
for i, (head, sub, bg, c) in enumerate([
        ("Tools alone", "A fixed script per task, written by us, no LLM. Shows what the tools can do when used correctly.", TINT, INK),
        ("Agent", "Gets only the question and the data. Has to find the right tools and arguments itself.", PETROL, WHITE),
        ("Gap", "Where the agent is worse than tools alone, it picked the wrong tool or arguments: the cost of not having an expert.", SAND, INK)]):
    box(s, 0.6 + i * 4.143, 1.5, 3.843, 2.2, [[(head, {**B, "size": 20})], sub], bg=bg, color=c, size=16, after=6, pad=0.25)
text(s, 0.6, 4.05, 12.13, 0.5, [[("The goal: ", B), ("close to tools alone on many kinds of questions, without anybody writing a script", {})]],
     size=20, color=PETROL)
for i, (head, sub) in enumerate([
        ("One fixed question", "A script is cheaper, faster and more predictable. The agent pays off when questions change, the data is new or nobody knows the method."),
        ("Why tools anyway", "Tested methods, traceable results and few calls per question, instead of new code every time.")]):
    box(s, 0.6 + i * 6.215, 4.8, 5.915, 1.9, [[(head, {**B, "size": 16})], sub], bg=WHITE, line=AMBER, dashed=True,
        size=15, after=4, pad=0.25, color=INK)

# ---------------------------------------------------------------- 13 results on all datasets
s = slide(prs, layout, "Results on all datasets: agent and baselines", """
One run on 9 December: all seven tasks, Mistral Small 4 hosted at KIT, foundation models available, the same skill for the agent everywhere, one attempt per case. About 25 minutes.
Tools alone means a fixed script of tool calls without an LLM. Simple rule means a one-line method without our tools.
Remaining life and bearings: the agent is as good as the tools alone. Remaining life is the only unseen dataset.
Energy: the agent now passes the calendar in 53 of 60 cases, but gets 16; the misses are mostly holidays and unusual days, which the tools alone also miss.
Anomaly timing: 12 of 21, close to the fixed script (13).
Which fault on the chemical plant: the cases now include a log of past faults. The agent always used classify_window and gets 5 of 10; the fixed script 7.
Dosing root cause: 7 of 27. When nothing is wrong, the agent still blames a component, and it mixes up the flow meter and the pump. That's the next thing to improve.
Except for remaining life, these cases were used while we improved the tools, so the numbers are optimistic.
""")
rows = [["Task", "Agent", "Tools alone", "Simple rule"],
        ["Bearings (CWRU)", ("39/40", {"bg": SAND}), "40/40 Chronos-2", "–"],
        ["Remaining life (C-MAPSS FD003, unseen)", ("58/94", {"bg": SAND}), "58/94", "29/94 mean life"],
        ["Energy tomorrow (steel)", ("16/60", {"bg": SAND}), "20/60 Chronos-2", "15/60 last week"],
        ["Anomaly timing (SKAB)", ("12/21", {"bg": SAND}), "13/21", "10/21 z-score"],
        ["Which fault (Tennessee Eastman)", ("5/10", {"bg": SAND}), "7/10 fault log", "–"],
        ["Root cause (dosing simulator)", ("7/27", {"bg": SAND}), "–", "–"],
        ["Forecast questions (simulators)", ("10/18", {"bg": SAND}), "–", "–"]]
table(s, 0.6, 1.45, [4.6, 1.6, 2.9, 3.03], [0.46] + [0.46] * 7, rows, size=15, pad=0.12)
text(s, 0.6, 5.2, 12.13, 0.4, "Mistral Small 4 (KIT), one run on 9 Dec 2026, one attempt per case. Only remaining life is on unseen data.",
     size=12, color=GREY)
for i, (head, sub, bg, c) in enumerate([
        ("Agent as good as tools alone", "bearings, remaining life, anomaly timing", TINT, INK),
        ("Agent below tools alone", "which fault, energy: improve skill and descriptions", TINT, INK),
        ("No baseline yet", "root cause: the agent blames parts when all is fine", PETROL, WHITE)]):
    box(s, 0.6 + i * 4.143, 5.75, 3.843, 1.05, [[(head, {**B, "size": 16})], sub], bg=bg, color=c, size=14, after=2, pad=0.15)

# ---------------------------------------------------------------- 13b classical vs foundation models
s = slide(prs, layout, "Classical or foundation models: tools alone", """
Same cases, same fixed script, only the model inside the tool changes. No LLM, so this shows what the models can do, not what the agent picks.
Bearings: classify_window with Chronos-2 embeddings gets all 40 right, with hand-made features 38. Shape alone 29.
Energy tomorrow: foundation models get 14 to 19 of 60, with the calendar as known future input up to 21 (TiRex-2). The best classical method, the same day last week, gets 15; ETS 10.
Fault detection on the chemical plant: here the classical methods compare with a separate normal run and find all faults with the right onset in 8 of 9 cases (z-score). The forecast band only knows the signal's own past: Chronos-2 gets the onset right in 5 of 9, ETS in none, and both raise an alarm in the normal run.
Anomaly interval on the water pump: a forecast band only flags the jump at the start and then follows the new level, so it misses the interval: 0 or 1 of 21, with ETS too. The z-score against a normal reference gets 13.
So: foundation models help where the task is forecasting or comparing patterns. For finding anomalies, a comparison with a normal reference is better than a forecast band, classical or foundation.
Timestral was included for the comparison; its licence for KIT is still open.
""")
rows = [["Task (tools alone)", "Classical", "Foundation model", "Better"],
        ["Bearing condition (40)", "38 features", "40 Chronos-2 embeddings", ("foundation", {"bg": SAND})],
        ["Energy tomorrow (60)", "15 same day last week, 10 ETS", "21 TiRex-2 with calendar, 19 Chronos-2", ("foundation", {"bg": SAND})],
        ["Fault onset ±0.5 h (9 faults)", "8 z-score vs normal run", "5 Chronos-2 band, false alarm in normal run", "classical"],
        ["Anomaly interval (21)", "13 z-score vs normal", "0 Chronos-2 band, 1 TiRex-2 band", "classical"]]
table(s, 0.6, 1.5, [3.3, 3.2, 4.0, 1.63], [0.5] + [0.7] * 4, rows, size=15, pad=0.12)
text(s, 0.6, 4.95, 12.13, 0.4, "Correct cases per task. Same cases and script for both; no LLM. Bearings, energy, anomaly interval: held-out cases; fault onset: cases with 8 h of normal history.",
     size=12, color=GREY)
for i, (head, sub, bg, c) in enumerate([
        ("Forecasting, patterns", "foundation models help, more with known future inputs", PETROL, WHITE),
        ("Finding anomalies", "compare with a normal reference; a forecast band only sees the jump", TINT, INK),
        ("Next", "check if the agent picks the better model by itself", TINT, INK)]):
    box(s, 0.6 + i * 4.143, 5.6, 3.843, 1.2, [[(head, {**B, "size": 16})], sub], bg=bg, color=c, size=14, after=2, pad=0.15)

# ---------------------------------------------------------------- 14 what we learn
s = slide(prs, layout, "Improving the tools with agent runs", """
We run agents on the datasets, look at where they fail, improve the tools and run again.
The table shows typical problems and what we can change.
Example for wrong arguments: in earlier runs about one in six tool calls failed, mainly because the agent could not see the arguments. We fixed this and replayed 1123 logged calls. Rejected calls went from 190 to 93, and silently misread calls from 17 to 0.
Example for tool results: engines with more than 100 cycles left are often wrong. They still look healthy, so this is difficult.
Overfitting: if we improve the tools on the same tasks that we report, they may only get better on our own tests. This is why we need many datasets and held-out data. With many datasets we see if a change helps on several tasks. With held-out cases we see if it works on new cases of the same kind. With held-out datasets we see if it works on a plant that we did not use before. Pilot data would be the best test for this.
The skill text and the tool descriptions can be overfitted too.
For remaining life we used a separate dataset (FD003) that nobody looked at during development.
If asked: in a small earlier comparison on the dosing line, all tools got 7 of 15 and basic viewing tools 9 of 15. This is too small to say if the tools help.
""")
for i, (head, sub) in enumerate([("Run agents", "on many datasets"), ("Find failures", "in logs and answers"), ("Improve tools", "interface and models"), ("Run again", "on fresh cases")]):
    box(s, 0.6 + i * 3.17, 1.45, 2.62, 1.15, [[(head, {**B, "size": 18, "color": PETROL})], sub], size=14, after=2)
    if i < 3:
        arrow(s, 3.3 + i * 3.17, 1.89, 0.38, 0.28)
rows = [["Problem in the agent run", "Possible improvement"],
        ["Agent chooses the wrong tool", "Tool descriptions and skill"],
        ["Agent calls a tool with wrong arguments", "Tool interface and error messages"],
        ["Tool result is not good enough", "Models and default settings in the tool"]]
table(s, 0.6, 3.0, [6.065, 6.065], [0.45] + [0.5] * 3, rows, size=16, pad=0.15)
text(s, 0.6, 5.4, 12.13, 0.4, [[("Avoiding overfitting", B)]], size=20, color=PETROL)
for i, (head, sub, bg, c) in enumerate([
        ("Many datasets", "a change should help on several tasks", TINT, INK),
        ("Held-out cases", "improve on some cases, test on others", TINT, INK),
        ("Held-out datasets", "not used during development (FD003 done), later pilot data", PETROL, WHITE)]):
    box(s, 0.6 + i * 4.143, 5.9, 3.843, 1.0, [[(head, {**B, "size": 16})], sub], bg=bg, color=c, size=14, after=2, pad=0.15)

# ---------------------------------------------------------------- 15 status and next steps
s = slide(prs, layout, "Status and next steps", """
A large part of the tool suite is built. 9 of the 12 tasks on the model slide have at least one working tool. We continue to improve the tools with agent runs on the datasets.
On 9 December the agent ran with foundation models on all seven tasks (previous slides). Next we want to make the dosing root cause better, and build new held-out cases to measure the next improvements. We also want to try weaker LLMs such as SUPSI's Qwen, because we expect that tools help them most. In parallel we build the planned tools and fixed checks.
Later we want to combine our tools with SUPSI's plant model. It knows which signals belong together, and our tools can check if they still match. We also want to use pilot data.
About results: the agent reaches the level of the tools alone on three datasets and beats the simple rules on most. Foundation models help for forecasting and bearings, not for finding anomaly intervals.
""")
for i, (head, items, bg, c) in enumerate([
        ("Done", ["Analysis of problems, tasks and models", "19 tools behind an MCP server", "9 of 12 tasks have a working tool", "Agent run on all seven tasks"], TINT, INK),
        ("Next", ["Root cause: agent blames parts when all is fine", "Try weaker LLMs, e.g. SUPSI's Qwen", "Build the planned tools", "Add tool cards and fixed rules"], PETROL, WHITE),
        ("Later", ["Combine with SUPSI's plant model", "Test on data from a pilot"], SAND, INK)]):
    box(s, 0.6 + i * 4.215, 1.45, 3.7, 3.3, [[(head, {**B, "size": 24})]] + items, bg=bg, color=c, size=16, after=9,
        pad=0.25, anchor=MSO_ANCHOR.TOP)
    if i < 2:
        arrow(s, 4.36 + i * 4.215, 2.95)
text(s, 0.6, 5.15, 12.13, 0.4, [[("Combination with SUPSI", B)]], size=20, color=PETROL)
for x, head, sub in [(0.6, "SUPSI's plant model", "knows which signals belong together"),
                     (6.83, "Our time-series tools", "check if they still match")]:
    box(s, x, 5.7, 5.9, 1.05, [[(head, {**B, "size": 18})], sub], bg=WHITE, line=PETROL, size=16, after=2, pad=0.25)

fit_to_grid(prs)
prs.core_properties.title = "Time-series models as tools for LLM agents"
prs.core_properties.author = ""
prs.save(OUT)
print(OUT)
