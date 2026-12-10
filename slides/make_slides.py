"""Builds slides/time_series_tools.pptx on the KIT template. Content comes from STORY.md.

uv run --no-project --with python-pptx --with pillow python slides/make_slides.py
uv run --no-project --with python-pptx --with pillow python slides/make_slides.py eurofmx
  (euroFMX template, taken from the Pilot 6 Bilbao deck; writes time_series_tools_eurofmx.pptx)
"""

import copy
import csv
import io
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import (
    XL_CHART_TYPE,
    XL_LABEL_POSITION,
    XL_LEGEND_POSITION,
    XL_MARKER_STYLE,
)
from pptx.enum.dml import MSO_THEME_COLOR as T
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
THEME = sys.argv[1] if len(sys.argv) > 1 else "kit"
assert THEME in ("kit", "eurofmx"), THEME
EUROFMX = THEME == "eurofmx"
OUT = HERE / ("time_series_tools_eurofmx.pptx" if EUROFMX else "time_series_tools.pptx")

TEMPLATE = HERE / (
    "euroFMX_Pilot6_UC2B_GHI_Bilbao_Oct_2026_final.pptx"
    if EUROFMX
    else "KIT_PPT Template_EN.potx"
)
FOOTER = "Maximilian Burzer - Time Series Tool Suite for Agents in Manufacturing"
DATE = "10.12.2026"

# Colours of the KIT template. Green = classical / main colour, blue = foundation models / emphasis.
# A tuple is a theme colour with a brightness.
INK, WHITE, PETROL, TINT = T.TEXT_1, T.BACKGROUND_1, T.ACCENT_2, (T.TEXT_2, 0.45)
AMBER, GREY, SAND, LINE = (
    T.ACCENT_4,
    (T.BACKGROUND_2, -0.5),
    (T.ACCENT_3, 0.8),
    T.BACKGROUND_2,
)
if EUROFMX:
    # euroFMX theme: tx1 grey 666666, dk2 grey-blue 879296, accent1 green 73B730, accent3 navy 2F465E,
    # accent6 light grey C1C1C1. Green = classical / main colour (darkened for text), navy = emphasis.
    INK, WHITE, PETROL, TINT = (
        T.TEXT_1,
        T.BACKGROUND_1,
        (T.ACCENT_1, -0.25),
        (T.TEXT_2, 0.8),
    )
    AMBER, GREY, SAND, LINE = (
        T.ACCENT_3,
        (T.TEXT_2, -0.25),
        (T.ACCENT_1, 0.8),
        T.ACCENT_6,
    )


def paint(color, value):
    theme, brightness = value if isinstance(value, tuple) else (value, 0)
    color.theme_color = theme
    if brightness:
        color.brightness = brightness


def open_template(path):
    # python-pptx can't open .potx, so change the content type in memory
    buf = io.BytesIO()
    with (
        zipfile.ZipFile(path) as src,
        zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as dst,
    ):
        for n in src.namelist():
            data = src.read(n)
            if n == "[Content_Types].xml":
                data = data.replace(
                    b"presentationml.template.main", b"presentationml.presentation.main"
                )
            dst.writestr(n, data)
    return Presentation(buf)


def kit_logo(s, x, y, w):
    """The coloured KIT logo (vector shapes) from the KIT template, with fixed colours."""
    kit = open_template(HERE / "KIT_PPT Template_EN.potx")
    src = next(
        sh
        for l in kit.slide_layouts
        for sh in l.shapes
        if sh.shape_type == 6 and "000000" in sh._element.xml and "accent1" in sh._element.xml
    )
    g = copy.deepcopy(src._element)
    for c in g.iter(qn("a:schemeClr")):  # KIT green, not the theme's accent colour
        c.tag, c.attrib["val"] = qn("a:srgbClr"), "009682"
        for child in list(c):
            c.remove(child)
    next_id = max(int(e.get("id")) for e in s.shapes._spTree.iter(qn("p:cNvPr"))) + 1
    for i, e in enumerate(g.iter(qn("p:cNvPr"))):
        e.set("id", str(next_id + i))
    g.find(qn("p:nvGrpSpPr")).find(qn("p:cNvPr")).set("descr", "KIT logo")
    s.shapes._spTree.append(g)
    logo = s.shapes[-1]
    logo.left, logo.top = Inches(x), Inches(y)
    logo.width, logo.height = Inches(w), int(Inches(w) * src.height / src.width)


def set_up():
    prs = open_template(TEMPLATE)
    ids = prs.slides._sldIdLst
    for sld in list(ids):  # the template's sample slides
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)
    name = "1_Título y texto una columna" if EUROFMX else "Titel und Text"
    return prs, next(l for l in prs.slide_layouts if l.name == name)


def title_picture(path, w=898, h=1500):
    """Signals of the dosing line as a picture for the title slide."""
    img = Image.new("RGB", (w * 2, h * 2), "#009682")
    d = ImageDraw.Draw(img)
    with open(HERE.parent / "data/dosing_sensor_drift.csv") as f:
        rows = list(csv.DictReader(f))[::6]
    for i, (col, color) in enumerate(
        [
            ("FT_A", "#FFFFFF"),
            ("SC_B", "#B2DFDA"),
            ("FT_B", "#FFFFFF"),
            ("AT_F2", "#B2DFDA"),
        ]
    ):
        v = [float(x[col]) for x in rows]
        lo, hi = min(v), max(v)
        top = h * 2 * (0.12 + 0.21 * i)
        d.line(
            [
                (k * w * 2 / (len(v) - 1), top + (hi - y) / (hi - lo) * h * 0.28)
                for k, y in enumerate(v)
            ],
            fill=color,
            width=7,
            joint="curve",
        )
    img.resize((w, h), Image.LANCZOS).save(path)


def slide(prs, layout, title, notes):
    s = prs.slides.add_slide(layout)
    s.shapes.title.text_frame.text = title
    if EUROFMX and layout.name == "1_Título y texto una columna":
        # the layout's title is narrow, between the logos; use one wider line under the top logo
        t = s.shapes.title
        t.left, t.top, t.width, t.height = (
            Inches(0.6),
            Inches(0.68),
            Inches(12.13),
            Inches(0.45),
        )
        t.text_frame.margin_top = t.text_frame.margin_bottom = 0
        t.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        t.text_frame.paragraphs[0].runs[0].font.size = Pt(28)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type in (PP_PLACEHOLDER.BODY, PP_PLACEHOLDER.OBJECT):  # empty boxes
            ph._element.getparent().remove(ph._element)
    for (
        ph
    ) in layout.placeholders:  # python-pptx doesn't copy date, footer and slide number
        kind = ph.placeholder_format.type
        if kind in (
            (
                PP_PLACEHOLDER.SLIDE_NUMBER,
            )  # date and footer would sit on the template's logos
            if EUROFMX
            else (
                PP_PLACEHOLDER.DATE,
                PP_PLACEHOLDER.FOOTER,
                PP_PLACEHOLDER.SLIDE_NUMBER,
            )
        ):
            s.shapes._spTree.append(copy.deepcopy(ph._element))
            if kind != PP_PLACEHOLDER.SLIDE_NUMBER:
                new = s.shapes[-1].text_frame
                for child in list(new.paragraphs[0]._p):
                    new.paragraphs[0]._p.remove(child)
                new.paragraphs[0].add_run().text = (
                    DATE if kind == PP_PLACEHOLDER.DATE else FOOTER
                )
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
            sh.left, sh.width = (
                int(Inches(0.41) + (sh.left - x0) * k),
                int(sh.width * k),
            )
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


def box(
    s,
    x,
    y,
    w,
    h,
    paras="",
    bg=TINT,
    line=None,
    anchor=MSO_ANCHOR.MIDDLE,
    shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    pad=0.15,
    dashed=False,
    align=PP_ALIGN.LEFT,
    **kw,
):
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
    shape = s.shapes.add_table(
        len(rows),
        len(widths),
        Inches(x),
        Inches(y),
        Inches(sum(widths)),
        Inches(sum(heights)),
    )
    t = shape.table
    t._tbl.tblPr.find(
        qn("a:tableStyleId")
    ).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # no style, no grid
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
            fill(
                k.text_frame,
                paras,
                size=o.get("size", size),
                align=o.get("align"),
                color=o.get("color", WHITE if r == 0 else INK),
            )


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
SETUP = "LLM: Mistral Small 4 (KIT). Harness: Inspect AI agent loop with our MCP tools."  # on every slide with agent results
prs, layout = set_up()

# ---------------------------------------------------------------- 1 title
if (
    EUROFMX
):  # the template's title slide has a subtitle (big line) and one text line, no title
    s = prs.slides.add_slide(
        next(l for l in prs.slide_layouts if l.name == "Diapositiva de título")
    )
    for ph in s.placeholders:
        if ph.placeholder_format.type == PP_PLACEHOLDER.SUBTITLE:
            ph.text_frame.text = "Time Series Tool Suite for Agents in Manufacturing"
            ph.left, ph.top, ph.width, ph.height = Inches(1.67), Inches(4.15), Inches(10.0), Inches(0.84)
        else:
            # as wide as the title line above; set all four, or python-pptx puts it at the top
            ph.left, ph.top, ph.width, ph.height = Inches(1.67), Inches(5.6), Inches(10.0), Inches(0.72)
            fill(
                ph.text_frame,
                [
                    "Maximilian Burzer, Till Riedel · KIT",
                    "euroFMX WP4, coordination meeting T4.2 · 10 December 2026",
                ],
                size=18,
                color=T.TEXT_2,
                align=PP_ALIGN.CENTER,
            )
    kit_logo(s, 11.54, 6.67, 1.34)  # bottom right, where the euroFMX deck has its partner logos
else:
    s = prs.slides.add_slide(
        next(l for l in prs.slide_layouts if l.name == "Titelfolie")
    )
    s.shapes.title.text_frame.text = (
        "Time Series Tool Suite for Agents in Manufacturing"
    )
    title_picture(HERE / "title_picture.png")
for ph in [] if EUROFMX else list(s.placeholders):
    kind = ph.placeholder_format.type
    if kind == PP_PLACEHOLDER.SUBTITLE:
        ph.text_frame.text = "Maximilian Burzer, Till Riedel, KIT\neuroFMX WP4, coordination meeting T4.2\n10 December 2026"
    elif kind == PP_PLACEHOLDER.PICTURE:
        ph.insert_picture(str(HERE / "title_picture.png"))._element.nvPicPr.cNvPr.set(
            "descr", "Sensor signals of the dosing line"
        )
    elif kind == PP_PLACEHOLDER.OBJECT:  # partner logo, not used
        ph._element.getparent().remove(ph._element)
s.notes_slide.notes_text_frame.text = (
    "Short introduction: who I am, and that this is an update on what we have been working on "
    "at KIT since the WP4 meeting in November."
)

# ---------------------------------------------------------------- 2 SUPSI example
s = slide(
    prs,
    layout,
    "Starting point: SUPSI's fault diagnosis agent",
    """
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
""",
)
names = [
    ("FT_B", 0.2, "Syrup flow meter", AMBER),
    ("SC_B", 50, "Pump speed", PETROL),
    ("AT_F2", 10.8, "Sugar content", GREY),
]
bins = {}
with open(HERE.parent / "data/dosing_sensor_drift.csv") as f:
    for row in csv.DictReader(f):
        bins.setdefault(int(float(row["time"]) * 12 + 1e-6), []).append(
            row
        )  # 5-minute means
cd = XyChartData()
for col, normal, label, _ in names:
    ser = cd.add_series(label)
    for k in sorted(bins):
        ser.add_data_point(
            (k + 0.5) / 12,
            sum(float(r[col]) for r in bins[k]) / len(bins[k]) / normal * 100,
        )
ch = s.shapes.add_chart(
    XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS,
    Inches(0.5),
    Inches(1.3),
    Inches(6.5),
    Inches(3.45),
    cd,
).chart
chart_title(ch, "Dosing line with a faulty syrup flow meter")
ch.has_legend, ch.legend.position, ch.legend.include_in_layout = (
    True,
    XL_LEGEND_POSITION.BOTTOM,
    False,
)
ch.legend.font.size = Pt(14)
for ser, (_, _, _, color) in zip(ch.plots[0].series, names):
    paint(ser.format.line.color, color)
    ser.format.line.width = Pt(2.75)
    ser.smooth, ser.marker.style = False, XL_MARKER_STYLE.NONE
style_axis(ch.value_axis, "% of normal value", grid=True)
style_axis(ch.category_axis, "Hours")
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = (
    80,
    110,
    10,
)
(
    ch.category_axis.minimum_scale,
    ch.category_axis.maximum_scale,
    ch.category_axis.major_unit,
) = 0, 4, 1
(
    ch.value_axis.tick_labels.number_format,
    ch.value_axis.tick_labels.number_format_is_linked,
) = "0", False
(
    ch.category_axis.tick_labels.number_format,
    ch.category_axis.tick_labels.number_format_is_linked,
) = "0", False
text(
    s,
    0.6,
    4.78,
    6.4,
    0.3,
    "Our own simulation, modelled on SUPSI's dosing line. 5-minute averages.",
    size=12,
    color=GREY,
)
text(
    s,
    7.4,
    1.35,
    5.33,
    0.4,
    [[("Why is the drink too weak?", B)]],
    size=20,
    color=PETROL,
)
for i, (step, bg) in enumerate(
    [
        ("Syrup flow meter reads too high (the fault)", SAND),
        ("Controller slows the pump down", TINT),
        ("Meter shows the normal value again", TINT),
        ("Too little syrup, so the sugar is too low", TINT),
    ]
):
    box(
        s,
        7.4,
        1.85 + i * 0.76,
        5.33,
        0.56,
        [[(f"{i + 1}  ", {**B, "color": AMBER}), (step, {"bold": i == 0})]],
        bg=bg,
        size=16,
    )
    if i < 3:
        arrow(s, 9.97, 2.43 + i * 0.76, 0.2, 0.16, shape=MSO_SHAPE.DOWN_ARROW)
text(
    s,
    0.6,
    5.25,
    8.9,
    0.4,
    [[("Time-series tasks to find the cause", B)]],
    size=20,
    color=PETROL,
)
for i, (head, sub) in enumerate(
    [
        ("Sensor check", "No sensor errors found, sugar is really too low"),
        ("Change detection", "Pump and sugar drop after 1:00, meter does not"),
        ("Relation check", "Meter no longer fits the pump speed"),
    ]
):
    last = i == 2
    box(
        s,
        0.6 + i * 3.1,
        5.75,
        2.8,
        1.15,
        [[(head, {**B, "size": 16, "color": AMBER if last else PETROL})], sub],
        bg=SAND if last else TINT,
        size=14,
        after=2,
    )
box(
    s,
    9.9,
    5.75,
    2.83,
    1.15,
    [
        [("Open point at SUPSI", {**B, "size": 16})],
        "Time-series models as tools for the agent",
    ],
    bg=PETROL,
    color=WHITE,
    size=14,
    after=2,
)

# ---------------------------------------------------------------- 3 motivation
s = slide(
    prs,
    layout,
    "Problems in manufacturing and their tasks",
    """
There is a lot of time-series data in manufacturing and many different problems. The dosing line is one of them and mainly needs three tasks (first row). With tools for this example only, we could not forecast or estimate remaining life.
So we collected other problems and the tasks they need.
Examples to read out: "When will this machine fail?" needs remaining-life estimation. "Is this a known fault?" needs classification or similarity search.
Next: why the agent should call predefined tools for these tasks, then how it reaches them. What each task needs as data: backup slide.
Possible question: how did we find these problems? (TODO: literature, pilots, experience?)
""",
)
tasks = [
    "Sensor check",
    "Filling gaps",
    "Anomaly detection",
    "Change detection",
    "Relation check",
    "Classify",
    "Similarity search",
    "Remaining life",
    "Forecast",
    "Soft sensor",
    "Optimise",
]
problems = [
    ("Product out of spec. Why?  (SUPSI)", [0, 3, 4]),
    ("Is a sensor wrong?", [0, 4]),
    ("Sensor data has gaps", [1]),
    ("A machine behaves strangely", [2, 3]),
    ("Is this a known fault?", [5, 6]),
    ("When will this machine fail?", [7]),
    ("Will quality leave its limits soon?", [8]),
    ("How much energy tomorrow?", [8]),
    ("Quality is rarely measured", [9]),
    ("Which setting should we try next?", [10]),
]
rows = [
    ["Problem in the plant"]
    + [(t, {"align": PP_ALIGN.CENTER, "size": 11}) for t in tasks]
]
for i, (p, hit) in enumerate(problems):
    o = {"bg": SAND} if i == 0 else {}
    dot = {
        **o,
        "align": PP_ALIGN.CENTER,
        "size": 20,
        "color": AMBER if i == 0 else PETROL,
    }
    rows.append(
        [([[(p, {"bold": i == 0})]], o)]
        + [("●" if j in hit else "", dot) for j in range(len(tasks))]
    )
table(s, 0.6, 1.4, [3.33] + [0.8] * 11, [0.6] + [0.42] * 10, rows, pad=0.03)
text(
    s,
    0.6,
    6.6,
    12.13,
    0.4,
    [
        [
            ("The dosing line needs three of these tasks. ", B),
            ("We want to build tools for all of them.", {}),
        ]
    ],
    size=18,
    color=PETROL,
)

# ---------------------------------------------------------------- 4 tasks explained
s = slide(
    prs,
    layout,
    "Time-series tasks and the data they need",
    """
Explain two or three rows, for example relation check, classification and remaining life.
Some tasks are easy to mix up. Example dosing line with the flow meter that reads too high: the sensor check finds nothing because the meter looks fine. Anomaly detection finds that something is different. Change detection finds that it started shortly after 1:00. The relation check finds that the meter no longer fits the pump speed, and this points to the cause.
The third column is new: each task needs specific data besides the signal itself. Anomaly detection needs data from normal operation. Classification needs labelled examples. Remaining life needs histories of similar machines that failed.
This links to WP3's Manufacturing Memory Fabric, the knowledge graph that describes the shop floor. In the future the agent should ask it for the data a task needs: which machines are similar, where the normal runs and the labelled incidents are. This could be a query interface or another agent that the time-series agent talks to (agent-to-agent protocol).
The answers are examples of what the agent should be able to say. The ones with * are invented, the others are based on our test cases.
""",
)
rows = [["Task", "Question", "Data needed (besides the signal)", "Example answer"]]
for a, q, d, e in [
    (
        "Sensor check",
        "Is the data itself usable?",
        "valid range of the sensor",
        "“The flow meter is frozen since 1:00.”",
    ),
    (
        "Filling gaps",
        "What was probably measured here?",
        "related signals",
        "“Probably around 60 °C.” *",
    ),
    (
        "Anomaly detection",
        "Is it different from normal?",
        "data from normal operation",
        "“Yes, unusual since about hour 8.”",
    ),
    (
        "Change detection",
        "When did it change, and how?",
        "a period before the change",
        "“Flow drops at 13:25.”",
    ),
    (
        "Relation check",
        "Do the signals still fit together?",
        "related signals, normal data",
        "“Meter and pump stopped matching.”",
    ),
    (
        "Classification",
        "Which known type is this?",
        "labelled examples of each type",
        "“Outer ring damage in the bearing.”",
    ),
    (
        "Similarity search",
        "Where did it look like this before?",
        "long history of the same machine",
        "“On 3 March and 12 May.” *",
    ),
    (
        "Remaining life",
        "How long until the machine fails?",
        "similar machines that ran until failure",
        "“About 10 cycles left.” *",
    ),
    (
        "Forecasting",
        "How will it continue?",
        "history, known plans (shifts, calendar)",
        "“Tomorrow 160 kW, 150 to 170.” *",
    ),
    (
        "Soft sensor",
        "What would the lab measure now?",
        "past lab values with process data",
        "“Sugar is probably 10.7 °Bx.” *",
    ),
    (
        "Optimisation",
        "Which setting should we try next?",
        "past trials: settings and results",
        "“Try 182 °C next.” *",
    ),
]:
    rows.append([[[(a, B)]], q, [[(d, {"color": PETROL})]], e])
table(s, 0.6, 1.4, [2.05, 3.05, 3.6, 3.43], [0.42] + [0.4] * 11, rows, size=13)
text(
    s,
    0.6,
    6.32,
    12.13,
    0.35,
    [
        [
            ("Data needed: ", B),
            ("from WP3's Manufacturing Memory Fabric, a knowledge graph of the shop floor.", {}),
        ]
    ],
    size=15,
    color=PETROL,
)
text(
    s,
    0.6,
    6.72,
    12.13,
    0.25,
    "* Invented example. The others are based on our test cases.",
    size=12,
    color=GREY,
)

# ---------------------------------------------------------------- 7 tool suite
s = slide(
    prs,
    layout,
    "Tools around the agent",
    """
The operator asks a question. The agent in the middle picks tools; each box around it is a task with its tools. The models inside the tools come on the next slides.
Example with the flow meter: the agent first used check_quality. Then compare_windows showed that the pump slowed down and the meter did not change. Then relation_check showed that the two no longer fit. This is from one of our runs.
There are 12 tools for the tasks and 7 helper tools (look at data, load data, list models), so 19 in total. Three more are planned: fill_gaps, estimate_quality (soft sensor) and suggest_next_setpoint (optimisation).
All tools are offered through an MCP server, a standard way to give tools to an agent. SUPSI also use MCP.
Data: each task needs data besides the current signal (backup slide): normal operation for anomaly detection, labelled examples for classification, failed machines for remaining life. Today we simplify: the agent gets this data as named datasets and finds it with list_datasets. The vision is that the agent asks WP3's Manufacturing Memory Fabric where the current series is and where the data for the task is, because the Memory Fabric is a knowledge graph of the shop floor. It is not available yet.
""",
)
TASKS = [
    ("Sensor check", "check_quality", "Is the signal usable?"),
    ("Anomaly detection", "detect_anomalies", "Abnormal? Since when?"),
    (
        "Change detection",
        "detect_change_points, compare_windows, characterize_change",
        "When and how did it change?",
    ),
    (
        "Relation check",
        "relation_check, lagged_correlation",
        "Do signals still fit together?",
    ),
    ("Classification", "classify_window", "Which known condition is this?"),
    ("Similarity search", "find_similar", "Where did it look like this?"),
    ("Remaining life", "estimate_rul", "How long until failure?"),
    ("Forecasting", "backtest_compare, forecast", "What comes next?"),
]
for i, (task, tools, q) in enumerate(TASKS):
    x = 0.6 if i < 4 else 8.53
    y = 1.4 + (i % 4) * 1.13
    box(
        s,
        x,
        y,
        4.2,
        0.98,
        [
            [(task, {**B, "size": 15})],
            [(tools, {"color": PETROL, "size": 12, "bold": True})],
            [(q, {"size": 13})],
        ],
        bg=TINT,
        size=13,
        pad=0.15,
        after=1,
    )
    x0, x1 = (4.8, 5.35) if i < 4 else (7.98, 8.53)
    c = s.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x0 if i < 4 else x1),
        Inches(y + 0.49),
        Inches(x1 if i < 4 else x0),
        Inches(3.35),
    )
    paint(c.line.color, LINE)
    c.line.width = Pt(1.5)
box(
    s,
    5.35,
    1.4,
    2.63,
    0.95,
    [[("Operator", {**B, "size": 15})], "“Why is the drink too weak?”"],
    bg=WHITE,
    line=PETROL,
    size=13,
    after=1,
    align=PP_ALIGN.CENTER,
)
arrow(s, 6.54, 2.4, 0.25, 0.3, shape=MSO_SHAPE.DOWN_ARROW)
box(
    s,
    5.35,
    2.75,
    2.63,
    1.2,
    [[("LLM agent", {**B, "size": 20})], "picks tools, explains the result"],
    bg=PETROL,
    color=WHITE,
    size=14,
    after=2,
    align=PP_ALIGN.CENTER,
)
box(
    s,
    5.35,
    4.15,
    2.63,
    1.2,
    [
        [("MCP server", {**B, "size": 15})],
        "19 tools, classical and 5 foundation models",
    ],
    bg=SAND,
    size=13,
    after=1,
    align=PP_ALIGN.CENTER,
)
c = s.shapes.add_connector(
    MSO_CONNECTOR.STRAIGHT, Inches(5.9), Inches(5.35), Inches(5.9), Inches(5.9)
)
paint(c.line.color, LINE)
c.line.width = Pt(1.5)
box(
    s,
    0.6,
    5.9,
    5.9,
    0.9,
    [
        [
            ("Data today: ", B),
            (
                "the data a task needs is given as named datasets, e.g. normal runs, labelled faults, failed engines",
                {},
            ),
        ]
    ],
    bg=WHITE,
    line=PETROL,
    size=14,
    pad=0.15,
)
box(
    s,
    6.83,
    5.9,
    5.9,
    0.9,
    [
        [
            ("Vision: ", {**B, "color": AMBER}),
            ("the agent asks WP3's Memory Fabric, a knowledge graph, where this data is. ", {}),
            ("Planned tools: ", {**B, "color": AMBER}),
            ("gap filling, soft sensor, optimisation", {}),
        ]
    ],
    bg=WHITE,
    line=AMBER,
    dashed=True,
    size=14,
    pad=0.15,
)

# ---------------------------------------------------------------- 5 foundation models and licences
s = slide(
    prs,
    layout,
    "Foundation models for time series and tables",
    """
A time-series foundation model is similar to an LLM, but for number sequences. It is pretrained on many series and can be used on our plant without training. Tabular foundation models like TabPFN do the same for tables: they predict from a few example rows in one pass, without training. The models here are small and run locally.
How they work, in one line each: Chronos-2 is a transformer encoder that reads the series in patches and links related series and known future inputs (group attention). TiRex is an xLSTM, a recurrent network. Toto is a decoder transformer from Datadog, trained on monitoring metrics. TimesFM is a decoder-only transformer on patches, like an LLM for numbers. MOMENT is a T5 encoder that learns by filling in masked parts. TSPulse is a very small mixer network from IBM. TabPFN is a transformer trained on synthetic tables. For Timestral see the model page. (TiRex-2 and Toto 2: check the model pages if asked about changes from version 1.)
Plug and play: each task has one standard interface, and the model is only a parameter. So the tools are model-agnostic: if a better model comes along, we add it and the agent and the tasks stay the same. We built several models on purpose, to compare them per task.
Licences matter if industry partners want to use the tools later. Checked on the Hugging Face model pages on 3 December 2026, not legal advice. Timestral: companies with more than 20 million dollars of monthly revenue get no rights, so larger partners, and maybe KIT, need to check this. The tool suite can hide such models (MAT_ALLOW_RESTRICTED=0). TiRex-2: high-risk applications under the EU AI Act are outside its intended purpose. TabPFN 2.5 and 3.5 are non-commercial; TimesFM 3.0 and Moirai 2.0 too, so we do not use them.
""",
)
text(
    s,
    0.6,
    1.4,
    12.13,
    0.4,
    [
        [
            ("Pretrained, used without training on our plant, all run locally.  ", {}),
            ("Bold", B),
            (" = built,  ", {}),
            ("grey italic", {"italic": True, "color": GREY}),
            (" = planned", {}),
        ]
    ],
    size=15,
)
rows = [["Model", "From", "How it works", "Size", "Licence (commercial use)"]]
for m, kind_, how, size, lic, built in [
    (
        "Chronos-2",
        "Amazon",
        "transformer encoder on patches, links related series",
        "119 M",
        "Apache 2.0 (yes)",
        True,
    ),
    (
        "TiRex-2",
        "NX-AI",
        "xLSTM, a recurrent network",
        "83 M",
        "Apache 2.0 (yes)",
        True,
    ),
    (
        "Toto 2",
        "Datadog",
        "decoder transformer, trained on monitoring data",
        "22 M",
        "Apache 2.0 (yes)",
        True,
    ),
    (
        "TimesFM 2.5",
        "Google",
        "decoder-only transformer on patches",
        "231 M",
        "Apache 2.0 (yes)",
        True,
    ),
    (
        "Timestral",
        "Mistral AI",
        "see the model page",
        "28 M",
        "modified MIT (up to $20 M revenue/month)",
        True,
    ),
    (
        "MOMENT",
        "CMU Auton Lab",
        "T5 encoder, learns by filling in masked parts",
        "346 M",
        "MIT (yes)",
        False,
    ),
    (
        "TSPulse",
        "IBM",
        "very small mixer network",
        "1 M",
        "Apache 2.0 (yes)",
        False,
    ),
    (
        "TabPFN v2",
        "Prior Labs",
        "transformer trained on synthetic tables, predicts from example rows",
        "",
        "Apache 2.0 + attribution (yes)",
        False,
    ),
]:
    o = {} if built else {"italic": True, "color": GREY}
    lo = {**B, "color": AMBER} if m == "Timestral" else o
    rows.append(
        [[[(m, o or B)]], [[(kind_, o)]], [[(how, o)]], [[(size, o)]], [[(lic, lo)]]]
    )
table(s, 0.6, 1.9, [1.75, 1.45, 4.75, 0.85, 3.33], [0.4] + [0.4] * 8, rows, size=13)
box(
    s,
    0.6,
    5.65,
    12.13,
    1.1,
    [
        [
            ("Plug and play: ", {**B, "size": 18}),
            (
                "every task has one standard interface, the model is a parameter. "
                "A better model can replace one without changing the agent. We built several to compare them per task.",
                {"size": 16},
            ),
        ]
    ],
    bg=PETROL,
    color=WHITE,
    pad=0.3,
)

# ---------------------------------------------------------------- 6 models per task
s = slide(
    prs,
    layout,
    "Models for each task",
    """
For each task we looked at which classical models and which foundation models could be used. Bold means built, grey italic means planned.
We need both types. Foundation models fit well for forecasting, and newer ones can also be used for gaps, anomalies and classification. Classical models are useful when the reason has to be clear, for example for relations, changes and sensor checks.
Most tasks have candidates of both types, so we can compare them for each task.
Forecasting with a plan means that something about the future is already known, for example shifts or a maintenance stop.
The planned models still have to be checked (papers, licences). The full list is in STORY.md, section 3 and appendix C.
Transition: we now have tools and models for most tasks. Do they help an agent? That is what we test next.
""",
)


def models(built="", planned=""):
    parts = []
    if built:
        parts.append((built, B))
    if planned:
        parts.append(
            ((" · " if built else "") + planned, {"italic": True, "color": GREY})
        )
    return [parts or [("–", {"color": GREY})]]


M = [
    ("Sensor check", ("Rules", "CUSUM, EWMA"), ("", "MOMENT, TSPulse")),
    ("Filling gaps", ("", "Kalman filter, Gaussian process"), ("", "MOMENT, TSPulse")),
    (
        "Anomaly detection",
        ("Z-score, Hotelling T², isolation forest", ""),
        ("Forecast band", "MOMENT, TSPulse"),
    ),
    ("Change detection", ("PELT, pattern rules", ""), ("", "")),
    (
        "Relation check",
        ("Ridge, Gaussian process, cross-correlation", ""),
        ("", "Chronos-2, TiRex-2"),
    ),
    (
        "Classification",
        ("k-NN on features", "MiniRocket"),
        ("k-NN on Chronos-2 embeddings", "TabPFN"),
    ),
    (
        "Similarity search",
        ("Feature or shape distance", "matrix profile"),
        ("Chronos-2 embeddings", "TSPulse"),
    ),
    (
        "Remaining life",
        ("Ridge + similarity to failed machines", ""),
        ("", "Forecast the wear curve"),
    ),
    (
        "Forecasting",
        ("ETS, seasonal naive", "SARIMAX"),
        ("Chronos-2, TiRex-2, Toto 2, TimesFM 2.5, Timestral", ""),
    ),
    (
        "Forecasting with a plan",
        ("", "SARIMAX, gradient boosting"),
        ("Chronos-2, TiRex-2, Timestral", "TabPFN"),
    ),
    ("Soft sensor", ("", "Gaussian process, PLS"), ("", "TabPFN")),
    ("Optimisation", ("", "Bayesian optimisation"), ("", "TabPFN")),
]
rows = [["Task", "Classical models", ("Foundation models", {"bg": AMBER})]] + [
    [[[(t, {})]], models(*c), models(*f)] for t, c, f in M
]
table(s, 0.6, 1.4, [2.45, 4.6, 5.08], [0.42] + [0.385] * 12, rows)
text(
    s,
    0.6,
    6.6,
    12.13,
    0.35,
    [
        [
            ("Bold", B),
            (" = built    ", {}),
            ("Grey italic", {"italic": True, "color": GREY}),
            (" = planned    – = no clear role.    This is a selection.", {}),
        ]
    ],
    size=14,
)

# ---------------------------------------------------------------- 8 why predefined tools
s = slide(
    prs,
    layout,
    "Advantages of predefined tools",
    """
The agent could also write its own Python code. But then the method, the parameters and the checks can be different each time, and nobody has tested the code.
With predefined tools the LLM understands the question, chooses a tool and explains the answer. The calculation is done by tested models.
Efficiency, measured on remaining life (C-MAPSS FD003, Mistral Small 4, the same 20 engines): with our tool the agent needs 1.6 calls and about 27 000 tokens per engine. Writing its own Python it needs 5.1 calls and 36 000 tokens, and it is much less accurate (5 instead of 15 of 20 correct). The token difference is moderate here because the Python agent often stops after a quick estimate; the main gain is accuracy per call.
The agent becomes an orchestrator: it picks the tool, the data and the model or method where the tool offers one, and the tool does the heavy lifting. In the 9 December run it named a model itself in most forecast calls (mostly Chronos-2) and sometimes compared models with backtest_compare first; whether its choices are the best ones is not tested yet. It does not have to implement the method, so a smaller and faster LLM may be enough. We still have to test this with weaker LLMs (later).
All agent numbers: LLM: Mistral Small 4 (KIT). Harness: Inspect AI agent loop with our MCP tools.
""",
)
rows = [
    [
        "",
        ("Agent writes its own Python", {"bg": GREY}),
        "Agent calls a predefined tool",
    ],
    [[[("Method", B)]], "new code each time", "chosen and tested by us"],
    [[[("Mistakes", B)]], "may go unnoticed", "rejected or flagged by the tool"],
    [[[("Repeatable", B)]], "differs from run to run", "same call, same method"],
    [
        [[("Efficiency", B)]],
        "more calls and tokens",
        "fewer calls and tokens",
    ],
    [
        [[("The LLM has to", B)]],
        "implement the method",
        "orchestrate: pick tool, data and model",
    ],
]
table(s, 0.6, 1.4, [3.2, 4.2, 4.73], [0.5] + [0.5] * 5, rows, size=16, pad=0.12)
box(
    s,
    0.6,
    5.95,
    12.13,
    0.85,
    [
        [
            (
                "The agent orchestrates, the tool does the heavy lifting: ",
                {**B, "size": 18},
            ),
            (
                "the LLM does not implement the method, so a smaller and faster one may be enough.",
                {"size": 16},
            ),
        ]
    ],
    bg=PETROL,
    color=WHITE,
    pad=0.25,
)

# ---------------------------------------------------------------- 9 suite and evaluation
s = slide(
    prs,
    layout,
    "Do the tools help an agent? What we compare",
    """
Three setups on the same cases. The correct answer is known and hidden from the agent; we compare afterwards, like SUPSI.
No tools: either a simple rule without our tools and without an LLM (e.g. the mean life of the known engines), or the LLM writes its own Python in a sandbox. This shows what you get without our tools.
Tool alone: a short script that calls our tools in a fixed order, without an LLM. We wrote one per dataset, knowing the task and which tool fits. It shows how good the tools are when an expert uses them correctly.
Agent + tools: the LLM gets only the question and the data and has to find the right tools and arguments itself.
The goal is not that the agent beats the tool alone. The goal is to get close to it on many kinds of questions without anybody writing a script. The gap between the two is the cost of not having an expert.
For one question that comes up again and again, a fixed script is cheaper and more predictable. The agent pays off when questions change, the data is new or nobody knows which method fits.
Metrics: correct answers; the error for numbers, because "correct" hides how far off a wrong answer is; and the effort (tool calls, tokens).
""",
)
for i, (head, sub, bg, c, line) in enumerate(
    [
        (
            "No tools",
            "a simple rule, or the LLM writes its own Python",
            WHITE,
            INK,
            GREY,
        ),
        (
            "Tool alone",
            "a fixed script of our tools per task, no LLM: what the tools can do",
            TINT,
            INK,
            None,
        ),
        (
            "Agent + tools",
            "the LLM finds the right tools and arguments itself",
            PETROL,
            WHITE,
            None,
        ),
    ]
):
    box(
        s,
        0.6 + i * 4.143,
        1.45,
        3.843,
        1.75,
        [[(f"{i + 1}  {head}", {**B, "size": 20})], sub],
        bg=bg,
        color=c,
        line=line,
        size=16,
        after=6,
        pad=0.25,
    )
    if i < 2:
        arrow(s, 4.47 + i * 4.143, 2.18, 0.24, 0.3)
text(
    s,
    0.6,
    3.55,
    12.13,
    0.5,
    [
        [
            ("Goal: ", B),
            (
                "agent + tools close to the tool alone, without anybody writing a script",
                {},
            ),
        ]
    ],
    size=19,
    color=PETROL,
)
text(s, 0.6, 4.35, 12.13, 0.4, [[("Metrics", B)]], size=20, color=PETROL)
for i, (head, sub) in enumerate(
    [
        ("Correct answers", "true answer known, hidden from the agent"),
        ("Error", "for numbers: how far off, also when wrong"),
        ("Effort", "tool calls and tokens per question"),
    ]
):
    box(
        s,
        0.6 + i * 4.143,
        4.85,
        3.843,
        1.2,
        [[(head, {**B, "size": 17})], sub],
        bg=TINT,
        size=15,
        after=3,
        pad=0.2,
    )
text(
    s,
    0.6,
    6.35,
    12.13,
    0.4,
    "Same setup for all agent runs. " + SETUP,
    size=14,
    color=GREY,
)

# ---------------------------------------------------------------- 10 datasets
s = slide(
    prs,
    layout,
    "Datasets for the evaluation",
    """
One dataset would only show that the tools work for one problem. So we use several datasets for different problems from the problem slide.
Dosing line: our simulation, modelled on SUPSI's. Tennessee Eastman: simulated chemical plant with 52 signals, a common benchmark. SKAB: a pump moves water around a circuit in a lab, with faults caused on purpose, e.g. a closed valve. CWRU: a motor with damaged bearings, vibration measured 12,000 times per second. C-MAPSS: simulated jet engines from NASA that run until they fail. Steel plant: electricity use every 15 minutes, our only data from a real plant. Machine energy: our simulation with a production plan.
Limits: most of the data is simulated or from a lab, and the public datasets are cleaner than data from a real plant. The LLM may also know the public datasets from its training.
There is no test data yet for filling gaps, soft sensor and optimisation. These tools are also still planned. Similarity search has a tool but no own test case.
In the future we want to use data from a pilot. Question to the pilot partners: which problems do you have, and can you share data where the cause is known?
Next: we start with remaining life, the only dataset nobody tuned the tools on, then all datasets at once.
""",
)
rows = [["Problem", "Dataset", "Source", "Tasks tested"]]
for prob, ds, src, tk in [
    (
        "Product out of spec. Why?",
        "Dosing line (water and syrup)",
        "Own simulation",
        "Sensor, change, relation check",
    ),
    (
        "A machine behaves strangely",
        "Tennessee Eastman (chemical plant)",
        "Public simulation",
        "Anomaly, change detection",
    ),
    (
        "A machine behaves strangely",
        "SKAB (water pump circuit)",
        "Lab test rig",
        "Anomaly, change detection",
    ),
    (
        "Is this a known fault?",
        "CWRU (damaged motor bearings)",
        "Lab test rig",
        "Classification",
    ),
    (
        "When will this machine fail?",
        "C-MAPSS (jet engines)",
        "Public simulation",
        "Remaining life",
    ),
    (
        "Will quality leave its limits soon?",
        "Dosing line, early warning",
        "Own simulation",
        "Forecasting",
    ),
    (
        "How much energy tomorrow?",
        "Steel plant (electricity use)",
        "Real plant",
        "Forecasting",
    ),
    (
        "How much energy tomorrow?",
        "Machine energy",
        "Own simulation",
        "Forecasting with a plan",
    ),
]:
    real = src == "Real plant"
    rows.append(
        [
            prob,
            [[(ds, B)]],
            [[(src, {"bold": real, "color": AMBER if real else INK})]],
            tk,
        ]
    )
table(s, 0.6, 1.4, [3.5, 3.75, 1.9, 2.98], [0.42] + [0.385] * 8, rows)
box(
    s,
    0.6,
    5.2,
    5.9,
    1.65,
    [
        [("Current datasets", {**B, "size": 20, "color": PETROL})],
        "They cover several problems and tasks. Data for filling gaps, soft sensor and optimisation is still missing.",
    ],
    after=4,
    pad=0.25,
)
box(
    s,
    6.83,
    5.2,
    5.9,
    1.65,
    [
        [("Future: data from a pilot", {**B, "size": 20})],
        "Signals and faults from a real plant, ideally with known causes.",
    ],
    bg=PETROL,
    color=WHITE,
    after=4,
    pad=0.25,
)

# ---------------------------------------------------------------- 10b agent and LLM for the tests
s = slide(
    prs,
    layout,
    "Agent Harness and LLM for Experiments",
    """
Two choices sit around our tools: the agent harness (the loop that sends the question to the LLM, runs the tool calls and feeds back the results) and the LLM. Both are exchangeable: the tools are an MCP server, and the LLM is any OpenAI-compatible endpoint.
Harness: we focus on the tools, not on the harness. So for the tests we use the simplest one: the agent loop of Inspect AI, our evaluation framework. It sends the question to the LLM, runs the tool calls it asks for and feeds back the results, until the LLM answers. The same loop runs every baseline, including "LLM + Python", so only the tools differ. SUPSI also ran their agent loop in Inspect AI.
Exchangeable: pi and OpenCode are connected too. For a real harness, the Hugging Face Harness Leaderboard is a good guide: it compares coding-agent harnesses with the same open models on Terminal-Bench 2.1 and DeepSWE v1.1. In version v0.1.16 (9 December 2026) OpenCode is tied first with 52.9 % and on the accuracy-cost frontier; pi, our first choice, is 7th with 51.1 % at the same cost. The leaderboard also shows that the harness matters less than the model: swapping the harness flips 27.6 % of tasks, swapping the model 32.6 %, and re-running the same harness already 24.4 %. Caveat: it measures coding tasks, not time-series analysis.
If asked about pi: we tried it on 9 December. pi has its own shell, and on remaining life it first read the raw files instead of calling our tools in 29 of 94 cases (36/94 correct, error 37). With an instruction to use only the tools: 0 skipped, 43/94, error 26. It still guessed tool names in some cases, because it has to look the tools up, while Inspect's loop gets them directly. Inspect's loop: 58/94, error 22.
LLM: Mistral Small 4 from Mistral AI in Paris, released in March 2026 under Apache 2.0, so it fits a European project. 119 billion parameters, but a mixture of experts with only about 6.5 billion active per token, so it is fast. 256k context and native function calling, which Mistral advertises for agentic use. It is hosted at KIT, so the data stays at KIT. In our runs it called the right tool reliably: estimate_rul for all 94 engines, classify_window in all 10 TEP cases.
Other LLMs are one setting away: GWDG SAIA and Helmholtz Blablador are set up too, e.g. Mistral Large 4. Next we want to test weaker LLMs, because the agent mainly orchestrates.
""",
)
for i, (head, lines, bg, c) in enumerate(
    [
        (
            "Agent Harness: Inspect AI loop",
            [
                [
                    ("Focus on tools: ", B),
                    ("a plain loop, the LLM calls tools until it answers", {}),
                ],
                [
                    ("Fair: ", B),
                    ("the same loop for every baseline, as at SUPSI", {}),
                ],
            ],
            TINT,
            INK,
        ),
        (
            "LLM: Mistral Small 4",
            [
                [
                    ("European: ", B),
                    ("Mistral AI, Paris; open weights, Apache 2.0", {}),
                ],
                [("Fast: ", B), ("119 B parameters, about 6.5 B active per token", {})],
                [("Agentic: ", B), ("native function calling, 256k context", {})],
                [("Hosted at KIT: ", B), ("the data stays at KIT", {})],
            ],
            SAND,
            INK,
        ),
    ]
):
    box(
        s,
        0.6 + i * 6.215,
        1.45,
        5.915,
        3.35,
        [[(head, {**B, "size": 22, "color": PETROL})]] + lines,
        bg=bg,
        color=c,
        size=15,
        after=8,
        pad=0.3,
        anchor=MSO_ANCHOR.TOP,
    )
box(
    s,
    0.6,
    5.05,
    12.13,
    0.95,
    [
        [
            ("Both exchangeable: ", {**B, "size": 18}),
            (
                "the tools are an MCP server, the LLM any OpenAI-compatible endpoint",
                {"size": 16},
            ),
        ]
    ],
    bg=PETROL,
    color=WHITE,
    pad=0.3,
)

# ---------------------------------------------------------------- 11 remaining life
s = slide(
    prs,
    layout,
    "Result: remaining life of jet engines (unseen data)",
    """
This is where the claim on the advantages slide comes from: the agent orchestrates, the tool does the heavy lifting.
Question: an engine has run a number of cycles, and there is data from six engines of the same type that ran until failure. How many cycles are left?
Data: NASA C-MAPSS FD003, all 94 test engines with at least 60 cycles. Nobody looked at this dataset while building the tools, so this is a fair test.
Example: an engine has run 169 cycles. The agent lists the data, calls estimate_rul once and answers 32 cycles. The true value is 31.
The charts compare all four setups on the same 20 engines (the LLM writing Python was only run on 20, to save requests). Left the mean error in cycles, right the share of engines with at most 20 cycles error. The error is the more informative number: "correct" counts an answer 21 cycles off as wrong, just like one 100 cycles off.
No tools: the mean life of the six known engines is 54 cycles off on average; the LLM writing its own Python 58 (5 of 20 correct, 5.1 calls). Tool alone: 17 cycles. Agent + tool: 17 cycles; the agent reports the tool's estimate.
On all 94 engines: agent + tool 58 correct, mean error 22; tool alone 58, error 21; mean life 29, error 46; a hand-written pandas method 41, error 37.
Interpretation: the tool is needed and sets the accuracy. The agent reported the tool's estimate in all 94 cases (92 exactly, 2 rounded). The agent's part is to orchestrate: find the right tool, data and model. For remaining life estimate_rul has no model choice, so here it is tool and data. Mistral Small 4 did this for all 94 engines with about 1.6 calls. Without the tool, the same LLM writing Python is no better than the mean life. So the agent has to be good enough to pick the tool, but the heavy lifting is in the tool: the LLM does not have to implement the method, so a smaller and faster LLM may be enough. We want to test this with weaker LLMs.
LLM: Mistral Small 4 (KIT). Harness: Inspect AI agent loop with our MCP tools. One attempt per engine.
""",
)
cats = ["No tools: mean life", "No tools: LLM + Python", "Tool alone", "Agent + tool"]
for j, (title, vals, axis_title, maxv, unit) in enumerate(
    [
        (
            "Mean error in cycles (lower is better)",
            (54.3, 57.6, 16.8, 16.6),
            "Cycles",
            70,
            10,
        ),
        ("Correct: at most 20 cycles off", (25, 25, 70, 75), "% of engines", 100, 20),
    ]
):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series(title, vals)
    ch = s.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.5 + j * 6.2),
        Inches(1.35),
        Inches(6.0),
        Inches(3.9),
        cd,
    ).chart
    chart_title(ch, title)
    ch.has_legend = False
    plot = ch.plots[0]
    plot.gap_width, plot.has_data_labels = 50, True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.number_format, plot.data_labels.number_format_is_linked = (
        "0",
        False,
    )
    plot.data_labels.font.size, plot.data_labels.font.bold = Pt(18), True
    paint(plot.data_labels.font.color, INK)
    for i, c in enumerate([LINE, LINE, TINT, PETROL]):
        pf = plot.series[0].points[i].format.fill
        pf.solid()
        paint(pf.fore_color, c)
    style_axis(ch.category_axis)
    ch.category_axis.tick_labels.font.size = Pt(12)
    style_axis(ch.value_axis, axis_title, grid=True)
    (
        ch.value_axis.minimum_scale,
        ch.value_axis.maximum_scale,
        ch.value_axis.major_unit,
    ) = 0, maxv, unit
text(
    s,
    0.6,
    5.28,
    12.13,
    0.3,
    "Same 20 FD003 engines for all bars." + SETUP,
    size=12,
    color=GREY,
)
for i, (head, sub, bg, c) in enumerate(
    [
        (
            "Tools are needed",
            "without them the error is about three times as large",
            TINT,
            INK,
        ),
        (
            "The tool sets the accuracy",
            "the agent reports its estimate: same error as the tool",
            TINT,
            INK,
        ),
        (
            "The agent orchestrates",
            "it picks tool, data and model, the tool does the heavy lifting",
            PETROL,
            WHITE,
        ),
    ]
):
    box(
        s,
        0.6 + i * 4.143,
        5.75,
        3.843,
        1.05,
        [[(head, {**B, "size": 16})], sub],
        bg=bg,
        color=c,
        size=14,
        after=2,
        pad=0.15,
    )

# ---------------------------------------------------------------- 13 results on all datasets
s = slide(
    prs,
    layout,
    "Results on all datasets: agent and baselines",
    """
One run on 9 December: all seven tasks, Mistral Small 4 hosted at KIT, foundation models available, the same skill for the agent everywhere, one attempt per case. About 25 minutes.
Simple rule: a rule without our tools and without an LLM, e.g. the mean life of the known engines or the same day last week. For remaining life the cell also has the LLM writing its own Python: only run on 20 engines (previous slide), so 5/20.
How to read the cells: correct cases out of all cases. Correct means: bearings the right state of 4; remaining life at most 20 cycles off (error = mean distance in cycles); energy within 10 % of the true daily kWh; anomaly timing: the answered interval overlaps the true one by at least half (intersection over union ≥ 0.5); Tennessee Eastman the right fault id from the list, or none (the onset is not scored); dosing the right component, or none; forecast questions within 10 % of the kWh, or for the early warning yes/no right and the time within 15 minutes. Tool alone: a fixed script of tool calls without an LLM. Agent + tools: the LLM picks the tools.
Remaining life and bearings: the agent is as good as the tools alone. Remaining life is the only unseen dataset.
Energy: the agent now passes the calendar in 53 of 60 cases, but gets 16; the misses are mostly holidays and unusual days, which the tools alone also miss.
Anomaly timing: 12 of 21, close to the fixed script (13).
Which fault on the chemical plant: the cases now include a log of past faults. The agent always used classify_window and gets 5 of 10; the fixed script 7.
Dosing root cause: 7 of 27. When nothing is wrong, the agent still blames a component, and it mixes up the flow meter and the pump. That's the next thing to improve.
Except for remaining life, these cases were used while we improved the tools, so the numbers are optimistic.
How to read the baselines: tool alone is not a fair competitor. We wrote the script knowing the task and which tool fits, so it is a reference. Tool alone against the simple rule shows how good the tools are. Agent against tool alone shows how well the agent picks the tools and arguments by itself.
LLM: Mistral Small 4 (KIT). Harness: Inspect AI agent loop with our MCP tools.
""",
)
rows = [
    ["Task", "Correct if", "Simple rule", "Tool alone", "Agent + tools"],
    ["Bearings (CWRU)", "right state (of 4)", "–", "40/40 Chronos-2", ("39/40", {"bg": SAND})],
    [
        "Remaining life (C-MAPSS FD003, unseen)",
        "within ±20 cycles",
        ["29/94 mean life", "5/20 LLM + Python"],
        "58/94, error 21",
        ("58/94, error 22", {"bg": SAND}),
    ],
    [
        "Energy tomorrow (steel)",
        "within ±10 % kWh",
        "15/60 last week",
        "20/60 Chronos-2",
        ("16/60", {"bg": SAND}),
    ],
    ["Anomaly timing (SKAB)", "overlap ≥ 50 %", "10/21 z-score", "13/21", ("12/21", {"bg": SAND})],
    ["Which fault (Tennessee Eastman)", "right fault or none", "–", "7/10 fault log", ("5/10", {"bg": SAND})],
    ["Root cause (dosing simulator)", "right component", "–", "–", ("7/27", {"bg": SAND})],
    ["Forecast questions (simulators)", "±10 % kWh or ±15 min", "–", "–", ("10/18", {"bg": SAND})],
]
table(
    s,
    0.6,
    1.45,
    [3.55, 2.43, 2.45, 1.85, 1.85],
    [0.46, 0.42, 0.7] + [0.42] * 5,
    rows,
    size=14,
    pad=0.12,
)
text(
    s,
    0.6,
    5.17,
    12.13,
    0.5,
    [
        "Cells: correct cases / all cases. Error: mean distance from the true value, in cycles.",
        SETUP + "  Classical or foundation models per task: backup slide.",
    ],
    size=12,
    color=GREY,
)
for i, (head, sub, bg, c) in enumerate(
    [
        (
            "Tool alone vs simple rule",
            "how good the tools are, e.g. remaining life: error 46 → 21 cycles",
            TINT,
            INK,
        ),
        (
            "Agent vs tool alone",
            "how well the agent picks tools: close on 3 tasks, below on fault and energy",
            TINT,
            INK,
        ),
        (
            "Tool alone is not fair",
            "our script knows the task and the right tool: a reference, not a competitor",
            PETROL,
            WHITE,
        ),
    ]
):
    box(
        s,
        0.6 + i * 4.143,
        5.75,
        3.843,
        1.05,
        [[(head, {**B, "size": 16})], sub],
        bg=bg,
        color=c,
        size=14,
        after=2,
        pad=0.15,
    )

# ---------------------------------------------------------------- 13b classical vs foundation models
s = slide(
    prs,
    layout,
    "Classical or foundation models: tools alone",
    """
Same cases, same fixed script, only the model inside the tool changes. No LLM, so this shows what the models can do, not what the agent picks.
Bearings: classify_window with Chronos-2 embeddings gets all 40 right, with hand-made features 38. Shape alone 29.
Energy tomorrow: foundation models get 14 to 19 of 60, with the calendar as known future input up to 21 (TiRex-2). The best classical method, the same day last week, gets 15; ETS 10.
Fault detection on the chemical plant: here the classical methods compare with a separate normal run and find all faults with the right onset in 8 of 9 cases (z-score). The forecast band only knows the signal's own past: Chronos-2 gets the onset right in 5 of 9, ETS in none, and both raise an alarm in the normal run.
Anomaly interval on the water pump: a forecast band only flags the jump at the start and then follows the new level, so it misses the interval: 0 or 1 of 21, with ETS too. The z-score against a normal reference gets 13.
So: foundation models help where the task is forecasting or comparing patterns. For finding anomalies, a comparison with a normal reference is better than a forecast band, classical or foundation.
Timestral was included for the comparison; its licence for KIT is still open.
""",
)
rows = [
    ["Task (tools alone)", "Classical", "Foundation model", "Better"],
    [
        "Bearing condition (40)",
        "38 features",
        "40 Chronos-2 embeddings",
        ("foundation", {"bg": SAND}),
    ],
    [
        "Energy tomorrow (60)",
        "15 same day last week, 10 ETS",
        "21 TiRex-2 with calendar, 19 Chronos-2",
        ("foundation", {"bg": SAND}),
    ],
    [
        "Fault onset ±0.5 h (9 faults)",
        "8 z-score vs normal run",
        "5 Chronos-2 band, false alarm in normal run",
        "classical",
    ],
    [
        "Anomaly interval (21)",
        "13 z-score vs normal",
        "0 Chronos-2 band, 1 TiRex-2 band",
        "classical",
    ],
]
table(s, 0.6, 1.5, [3.3, 3.2, 4.0, 1.63], [0.5] + [0.7] * 4, rows, size=15, pad=0.12)
text(
    s,
    0.6,
    4.95,
    12.13,
    0.4,
    "Correct cases per task. Same cases and script for both; tools alone, no LLM and no agent. Bearings, energy, anomaly interval: held-out cases; fault onset: cases with 8 h of normal history.",
    size=12,
    color=GREY,
)
for i, (head, sub, bg, c) in enumerate(
    [
        (
            "Forecasting, patterns",
            "foundation models help, more with known future inputs",
            PETROL,
            WHITE,
        ),
        (
            "Finding anomalies",
            "compare with a normal reference; a forecast band only sees the jump",
            TINT,
            INK,
        ),
        ("Next", "check if the agent picks the better model by itself", TINT, INK),
    ]
):
    box(
        s,
        0.6 + i * 4.143,
        5.6,
        3.843,
        1.2,
        [[(head, {**B, "size": 16})], sub],
        bg=bg,
        color=c,
        size=14,
        after=2,
        pad=0.15,
    )

# ---------------------------------------------------------------- 15 status and next steps
s = slide(
    prs,
    layout,
    "Status and next steps",
    """
A large part of the tool suite is built. 9 of the 12 tasks on the model slide have at least one working tool. We improve the tools with agent runs: run, find where the agent fails (wrong tool, wrong arguments, weak tool result), fix the descriptions, interface or models, run again. To avoid overfitting to our own tests we use many datasets, held-out cases and held-out datasets (FD003); pilot data would be the best test.
On 9 December the agent ran with foundation models on all seven tasks (previous slides).
Next: connect the agent to WP3's Manufacturing Memory Fabric, a knowledge graph of the shop floor, so that it knows where to fetch the current series and the data each task needs (normal operation for anomaly detection, labelled examples for classification, failed machines for remaining life). Today we hand this data over as named datasets. Then test on real pilot data, build the planned tools (gap filling, soft sensor, optimisation), and build better benchmarks: new held-out cases, so that we don't overfit the tools to our own tests. Back to SUPSI's dosing case from the start: our agent finds the root cause in 7 of 27 cases so far. It blames a component when nothing is wrong and mixes up the flow meter and the pump. This is the next thing to improve.
Later: smaller LLMs as the agent, because it mainly orchestrates; tool cards and fixed rules.
Model choice today: each tool call uses one model, named by the agent or picked by a fixed preference ('auto'); the agent can compare models with backtest_compare first. An idea for later: run several models inside one tool and combine them, e.g. the median of several forecasts or a vote of several classifiers, and use their disagreement as uncertainty.
About results: the agent reaches the level of the tools alone on three datasets and beats the simple rules on most. Foundation models help for forecasting and bearings, not for finding anomaly intervals (backup slide, classical or foundation).
""",
)
for i, (head, items, bg, c) in enumerate(
    [
        (
            "Done",
            [
                "Analysis of problems, tasks and models",
                "19 tools behind an MCP server",
                "9 of 12 tasks have a working tool",
                "Agent run on all seven tasks",
            ],
            TINT,
            INK,
        ),
        (
            "Next",
            [
                "Build the planned tools",
                "Better benchmarks: new held-out cases",
                "Several models per tool, combined (ensemble)",
                "Test on real pilot data",
                "SUPSI's dosing case: root cause in 7 of 27 so far",
            ],
            PETROL,
            WHITE,
        ),
        (
            "Later",
            [
                "Connect to WP3's Memory Fabric",
                "Smaller LLMs as the agent",
                "Tool cards and fixed rules",
            ],
            SAND,
            INK,
        ),
    ]
):
    box(
        s,
        0.6 + i * 4.215,
        1.45,
        3.7,
        3.55,
        [[(head, {**B, "size": 24})]] + items,
        bg=bg,
        color=c,
        size=16,
        after=6,
        pad=0.25,
        anchor=MSO_ANCHOR.TOP,
    )
    if i < 2:
        arrow(s, 4.36 + i * 4.215, 3.07)  # middle of the taller boxes
text(
    s,
    0.6,
    5.15,
    12.13,
    0.4,
    [[("Vision: the agent finds its data in WP3's Memory Fabric", B)]],
    size=20,
    color=PETROL,
)
for x, head, sub in [
    (
        0.6,
        "WP3 Memory Fabric: knowledge graph",
        "knows where the series, normal runs and labelled cases are",
    ),
    (6.83, "Our agent with tools", "fetches that data and analyses it"),
]:
    box(
        s,
        x,
        5.7,
        5.9,
        1.05,
        [[(head, {**B, "size": 18})], sub],
        bg=WHITE,
        line=PETROL,
        size=16,
        after=2,
        pad=0.25,
    )

# ---------------------------------------------------------------- backup: divider, then these slides
BACKUP = [
    "Time-series tasks and the data they need",
    "Classical or foundation models: tools alone",
]
if EUROFMX:  # the template's section divider
    s = slide(
        prs,
        next(l for l in prs.slide_layouts if l.name == "Encabezado de sección"),
        "Backup",
        "Extra slides for questions.",
    )
else:
    s = slide(prs, layout, "Backup", "Extra slides for questions.")
    text(
        s,
        0.6,
        3.2,
        12.13,
        0.8,
        [[("Backup slides", {**B, "size": 28, "color": PETROL})]],
        size=28,
    )
ids = prs.slides._sldIdLst
by_title = {
    sl.shapes.title.text: sid
    for sl, sid in zip(prs.slides, list(ids))
    if sl.shapes.title is not None
}
for title in BACKUP:  # move to the end, after the divider, in this order
    sid = by_title[title]
    ids.remove(sid)
    ids.append(sid)
# talk order: why predefined tools comes right after the problems and their tasks
MOVE_AFTER = [
    ("Advantages of predefined tools", "Problems in manufacturing and their tasks"),
    ("Agent Harness and LLM for Experiments", "Do the tools help an agent? What we compare"),
]
for title, after in MOVE_AFTER:
    sid = by_title[title]
    ids.remove(sid)
    by_title[after].addnext(sid)

if EUROFMX:  # keep the authored width (0.6 in margins), move up, clear of the logos at the bottom
    for sl in list(prs.slides)[1:]:
        for sh in sl.shapes:
            if not sh.is_placeholder:
                sh.top = sh.top - Inches(0.17)
else:
    fit_to_grid(prs)
prs.core_properties.title = "Time-series models as tools for LLM agents"
prs.core_properties.author = ""
prs.save(OUT)
print(OUT)
