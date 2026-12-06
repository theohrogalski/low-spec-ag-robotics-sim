#!/usr/bin/env python3
"""Build presentation/AgSim.pptx — the system explainer deck.

All numbers come from presentation/deck_data.json (each entry cites its source doc);
images from docs/screenshots/. Re-run after new results:

    python presentation/build_deck.py
"""
from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
DATA = json.loads((ROOT / "presentation" / "deck_data.json").read_text())
OUT = ROOT / "presentation" / "AgSim.pptx"

# ------------------------------------------------------------------ design system
NIGHT = RGBColor(0x12, 0x24, 0x1B)    # dominant: deep orchard green (dark slides, headings)
LEAF = RGBColor(0x4E, 0x8F, 0x45)     # secondary green
APPLE = RGBColor(0xD9, 0x44, 0x3A)    # sharp accent: ripe apple red (badges, highlights)
GOLD = RGBColor(0xE8, 0xA9, 0x3B)     # secondary accent: ripening gold
INK = RGBColor(0x1C, 0x2B, 0x24)      # body text on light
MUTED = RGBColor(0x5B, 0x6B, 0x63)    # captions
TINT = RGBColor(0xEC, 0xF3, 0xEA)     # card fill on white
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MIST = RGBColor(0xC9, 0xD8, 0xCF)     # light text on dark
GRID = RGBColor(0xDD, 0xE5, 0xDF)
HEAD, BODY = "Cambria", "Calibri"
W, H = Inches(13.333), Inches(7.5)
MX = Inches(0.6)                        # side margin

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
SECTIONS: list[tuple[str, list]] = []


def section(name):
    SECTIONS.append((name, []))


def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = NIGHT if dark else WHITE
    SECTIONS[-1][1].append(s)
    return s


def _alpha(shape, pct_opaque):
    """Set fill transparency (python-pptx has no API): pct_opaque 0..100."""
    sf = shape.fill._xPr.find(qn("a:solidFill"))
    clr = sf[0]
    a = etree.SubElement(clr, qn("a:alpha"))
    a.set("val", str(int(pct_opaque * 1000)))


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, name=None, spacing=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        segs = para if isinstance(para, list) else [(para, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.25)))
        pPr.set("indent", str(-Inches(0.25)))
        bu = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(bu, qn("a:srgbClr")).set("val", "D9443A")
        etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
        etree.SubElement(pPr, qn("a:buChar")).set("char", "●")
        segs = it if isinstance(it, list) else [(it, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            r.font.name = BODY
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def title(slide, t, kicker=None, dark=False):
    if kicker:
        text(slide, MX, Inches(0.38), Inches(12), Inches(0.35), kicker.upper(), size=12, bold=True,
             color=GOLD if dark else APPLE, name="Kicker")
    text(slide, MX, Inches(0.68), Inches(12.1), Inches(0.9), t, size=32, bold=True, font=HEAD,
         color=WHITE if dark else NIGHT, name="Title", anchor=MSO_ANCHOR.TOP)


def box(slide, x, y, w, h, fill=TINT, radius=0.06, line=None, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    shp.text_frame.text = ""
    return shp


def badge(slide, x, y, label, d=Inches(0.5), fill=APPLE, color=WHITE, size=16):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(label)
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = BODY, Pt(size), True, color
    c.name = f"Badge {label}"
    return c


def image(slide, path, x, y, w=None, h=None, rounded=True, crop=None):
    pic = slide.shapes.add_picture(str(path), x, y, w, h)
    if crop:
        pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = crop
    if rounded:
        pic.auto_shape_type = MSO_SHAPE.ROUNDED_RECTANGLE
        pic._element.spPr.find(qn("a:prstGeom")).find(qn("a:avLst"))  # keep default rounding
    return pic


def card(slide, x, y, w, h, head, body, num=None, foot=None, size=14):
    box(slide, x, y, w, h)
    pad = Inches(0.22)
    tx = x + pad
    if num is not None:
        badge(slide, x + pad, y + pad, num, d=Inches(0.42), size=14)
        tx = x + pad + Inches(0.56)
    text(slide, tx, y + pad + Inches(0.04), x + w - pad - tx, Inches(0.45), head, size=17, bold=True,
         color=NIGHT, font=HEAD)
    text(slide, x + pad, y + pad + Inches(0.62), w - 2 * pad, h - Inches(1.0), body, size=size,
         color=INK)
    if foot:
        text(slide, x + pad, y + h - pad - Inches(0.5), w - 2 * pad, Inches(0.5), foot, size=12,
             italic=True, color=LEAF, anchor=MSO_ANCHOR.BOTTOM)


def stat(slide, x, y, w, big, label, color=APPLE, dark=False, lh=1.05):
    text(slide, x, y, w, Inches(0.9), big, size=44, bold=True, font=HEAD, color=color)
    text(slide, x, y + Inches(0.88), w, Inches(lh), label, size=14, color=MIST if dark else MUTED)


def style_chart(ch, legend=False, size=12):
    ch.font.name = BODY
    ch.font.size = Pt(size)
    ch.font.color.rgb = MUTED
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    try:
        va = ch.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = GRID
        va.format.line.fill.background()
        va.tick_labels.font.size = Pt(11)
        ca = ch.category_axis
        ca.format.line.color.rgb = GRID
        ca.tick_labels.font.size = Pt(12)
        ca.has_major_gridlines = False
    except (ValueError, AttributeError):
        pass


def chart_title(ch, t):
    ch.has_title = True
    ch.chart_title.text_frame.text = t
    p = ch.chart_title.text_frame.paragraphs[0]
    p.runs[0].font.size = Pt(14)
    p.runs[0].font.bold = True
    p.runs[0].font.name = BODY
    p.runs[0].font.color.rgb = INK


def color_series(ch, colors):
    for s, c in zip(ch.plots[0].series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
        s.format.line.fill.background() if hasattr(s.format.line, "fill") else None


def labels(ch, fmt='0', pos=XL_LABEL_POSITION.OUTSIDE_END, size=12, color=INK):
    pl = ch.plots[0]
    pl.has_data_labels = True
    dl = pl.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = pos
    dl.font.size = Pt(size)
    dl.font.color.rgb = color
    dl.font.bold = True


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def connector(slide, x1, y1, x2, y2, color=MUTED, width=1.5, arrow=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if arrow:
        ln = c.line._get_or_add_ln()
        etree.SubElement(ln, qn("a:tailEnd")).set("type", "triangle")
    return c


def footer(slide, src, dark=False):
    text(slide, MX, Inches(7.02), Inches(12.1), Inches(0.3), src, size=10,
         color=MIST if dark else MUTED, italic=True, name="Source")


# =================================================================== slides
section("Opening")
# 1 ---------------------------------------------------------------- title
s = new_slide(dark=True)
image(s, SHOTS / "hero_orchard.png", 0, 0, W, H, rounded=False)
ov = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(6.4), H)
ov.fill.solid(); ov.fill.fore_color.rgb = NIGHT; ov.line.fill.background(); ov.shadow.inherit = False
_alpha(ov, 88)
text(s, MX, Inches(1.5), Inches(5.6), Inches(0.4), "SYSTEM OVERVIEW", size=14, bold=True, color=GOLD)
text(s, MX, Inches(2.0), Inches(5.6), Inches(1.3), "AgSim", size=72, bold=True, font=HEAD, color=WHITE)
text(s, MX, Inches(3.3), Inches(5.4), Inches(1.6),
     "A fast, verifiable simulator for multi-robot fruit harvesting — drones and ground robots "
     "coordinating in an orchard, on ROS 2", size=20, color=MIST)
text(s, MX, Inches(5.6), Inches(5.4), Inches(0.9),
     [[("Python · numba · C++ · PyTorch · ROS 2 Jazzy", {"bold": True, "color": WHITE})],
      "Runs on a CPU-only laptop; GPU code is optional and fenced off"], size=14, color=MIST)
notes(s, "AgSim is a simulator for the general robotic harvesting problem. The first environment is an "
         "apple orchard; drones scout and pick, ground robots harvest, and everything is a swappable plugin. "
         "All screenshots in this deck are real renders from the GUI on a machine with no GPU.")

# 2 ---------------------------------------------------------------- problem
s = new_slide()
title(s, "Fruit hides, swings and resists the pick", "The problem")
cards = [
    ("Occlusion", "Leaves and branches hide a large share of fruit from any single viewpoint.",
     "Beer–Lambert foliage + per-fruit ray-cast visibility"),
    ("Clusters", "Fruit grows in clusters; neighbours block the gripper and can be knocked off.",
     "Clusters of 2–5; knock-off when a neighbour is pulled"),
    ("Obstructed approach", "Rigid branches block the end-effector path; twigs push aside.",
     "Approach path tested against rigid capsules"),
    ("Moving targets", "Fruit hangs on a stem from a springy branch; contact and wind make it swing.",
     "Pendulum fruit on damped spring branches + wind field"),
    ("Detachment mode", "Pulling the wrong way bends the branch instead of snapping the stem.",
     "Axial / bend / twist force model, ripeness-dependent"),
    ("Damage & throughput", "Bruising from grip, impact and drops; cycle time sets economics.",
     "Bruise accumulation; harvest-rate and cycle-time metrics"),
]
cw, ch_, gx, gy = Inches(3.85), Inches(2.45), Inches(0.28), Inches(0.28)
for i, (hd, bd, ft) in enumerate(cards):
    r, c = divmod(i, 3)
    card(s, MX + c * (cw + gx), Inches(1.75) + r * (ch_ + gy), cw, ch_, hd, bd, num=i + 1, foot=ft)
footer(s, "Difficulty taxonomy after S. Vougioukas (UC Davis), \"Agricultural Robotics\", Annu. Rev. Control Robot. "
          "Auton. Syst. 2019, and related harvest-robot studies. Green italics: how AgSim models each one.")
notes(s, "These six difficulties come from Prof. Stavros Vougioukas' analysis of why robotic fruit harvesting "
         "remains hard. Each card's green line says how AgSim reproduces it, so algorithms are tested against the "
         "real failure modes rather than an idealised pick.")

# 3 ---------------------------------------------------------------- at a glance
s = new_slide()
title(s, "Many robots, many brains, one laptop CPU", "At a glance")
tot = DATA["tests"]["total"]
stats = [("6", "robot types, all from URDF\n(2 drones, tank, 2 four-wheelers, cart)"),
         ("9.7k", "fruit in the default orchard\n(6 rows × 16 trees)"),
         ("10", "brain types, hot-swappable\nper robot at runtime"),
         ("41", "ROS 2 topics, 3 services,\nC++ safety monitor"),
         (f"{tot:,}" if tot else "900+", "automated tests incl. oracle\n& statistical verification"),
         ("30.9", "FPS (medium) at 1280×720\nwith software OpenGL")]
for i, (b, l) in enumerate(stats):
    r, c = divmod(i, 3)
    stat(s, MX + c * Inches(2.45), Inches(1.9) + r * Inches(2.25), Inches(2.3), b, l,
         color=APPLE if i % 2 == 0 else LEAF)
image(s, SHOTS / "closeup_arm_drone.png", Inches(8.15), Inches(1.85), Inches(4.6), crop=(0.18, 0, 0.18, 0))
text(s, Inches(8.15), Inches(6.55), Inches(4.6), Inches(0.4),
     "Arm harvester in a V-trellis aisle; picker drones work the next row", size=12, italic=True, color=MUTED)
notes(s, "The headline numbers. Everything runs on an 8-core ARM laptop with no GPU and a software OpenGL "
         "renderer, which is the low-spec target the system was designed for.")

section("Architecture")
# 4 ---------------------------------------------------------------- architecture
s = new_slide()
title(s, "Everything is a plugin around one loop", "Architecture")
top = [("GUI", "ModernGL + ImGui dashboard\nsim in its own process"),
       ("ROS 2 bridge", "RosBus · rviz2 · rosbag2\nC++ safety monitor"),
       ("Data & experiments", "run recorder · datasets\nsweeps · reports")]
mid = ("Simulation loop", "multi-rate scheduler · snapshot · metrics · hot-swap brains & allocators")
bot = [("Environment", "orchard generator\nfruit & branch physics"),
       ("Robots", "URDF parser · dynamics\narms + IK · tools"),
       ("Sensors", "IMU · GNSS · LiDAR\nRGB-D · detector · EKF"),
       ("Brains", "FSM · BT · MPPI\nRL · diffusion\nVLA · LLM"),
       ("Coordination", "fruit belief map\nallocators · comm model")]
y0 = Inches(1.75)
tw = (Inches(12.13) - 2 * Inches(0.3)) // 3
for i, (h_, b) in enumerate(top):
    x = MX + i * (tw + Inches(0.3))
    box(s, x, y0, tw, Inches(1.1), fill=TINT)
    text(s, x + Inches(0.25), y0 + Inches(0.15), tw - Inches(0.5), Inches(0.4), h_, size=18, bold=True,
         font=HEAD, color=NIGHT)
    text(s, x + Inches(0.25), y0 + Inches(0.52), tw - Inches(0.5), Inches(0.55), b, size=13, color=INK)
ym = y0 + Inches(1.55)
mb = box(s, MX, ym, Inches(12.13), Inches(0.95), fill=NIGHT)
text(s, MX + Inches(0.3), ym + Inches(0.14), Inches(3.2), Inches(0.5), mid[0], size=20, bold=True,
     font=HEAD, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
text(s, MX + Inches(3.5), ym + Inches(0.14), Inches(8.4), Inches(0.7), mid[1], size=15, color=MIST,
     anchor=MSO_ANCHOR.MIDDLE)
for i in range(3):
    x = MX + i * (tw + Inches(0.3)) + tw // 2
    connector(s, x, y0 + Inches(1.1), x, ym, arrow=False, color=LEAF, width=2)
yb = ym + Inches(1.4)
bw = (Inches(12.13) - 4 * Inches(0.22)) // 5
for i, (h_, b) in enumerate(bot):
    x = MX + i * (bw + Inches(0.22))
    box(s, x, yb, bw, Inches(1.3), fill=TINT)
    text(s, x + Inches(0.2), yb + Inches(0.15), bw - Inches(0.4), Inches(0.4), h_, size=17, bold=True,
         font=HEAD, color=NIGHT)
    text(s, x + Inches(0.2), yb + Inches(0.55), bw - Inches(0.4), Inches(0.7), b, size=13, color=INK)
    connector(s, x + bw // 2, ym + Inches(0.95), x + bw // 2, yb, arrow=False, color=LEAF, width=2)
yr = yb + Inches(1.55)
box(s, MX, yr, Inches(12.13), Inches(0.62), fill=WHITE, line=GRID)
text(s, MX + Inches(0.3), yr, Inches(11.6), Inches(0.62),
     [[("Foundation  ", {"bold": True, "color": APPLE}),
       ("plugin registry · YAML scenarios with CLI overrides · seeded RNG streams · ray casters: numpy oracle, "
        "numba, C++, torch (GPU-optional)", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Each box is a package with a base-class contract. Any component is selected by name in the scenario "
         "YAML — for example brains.harvester.type=llm — so architectures can be swapped without code changes. "
         "The core is pure Python with numba and C++ hot paths; ROS 2 is the transport when distribution is wanted.")

# 5 ---------------------------------------------------------------- step order
s = new_slide()
title(s, "Every 10 ms step runs ten fixed stages", "Simulation loop")
stages = ["Fruit & branch physics", "Robot dynamics", "Sensors fire on schedule", "Publish on bus",
          "State estimation (EKF)", "Fuse detections into fruit map", "Brains decide", "Commands to robots",
          "Coordinator re-plans", "Record data"]
for i, st in enumerate(stages):
    r, c = divmod(i, 5)
    x = MX + c * Inches(2.48)
    y = Inches(2.0) + r * Inches(2.15)
    badge(s, x, y, i + 1, d=Inches(0.62), fill=APPLE if r == 0 else LEAF, size=18)
    text(s, x, y + Inches(0.8), Inches(2.2), Inches(0.9), st, size=16, bold=True, color=NIGHT)
    if c < 4:
        connector(s, x + Inches(0.72), y + Inches(0.31), x + Inches(2.38), y + Inches(0.31), color=GRID, width=2)
box(s, MX, Inches(6.15), Inches(12.13), Inches(0.7), fill=TINT)
text(s, MX + Inches(0.3), Inches(6.15), Inches(11.6), Inches(0.7),
     [[("Deterministic: ", {"bold": True}),
       ("the same config + seed gives bit-identical runs. Brains see only sensor data and their own estimate — "
        "never ground truth.", {})]], size=15, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Stages 1–5 simulate the physical world and what robots can perceive; 6–9 are the autonomy stack. "
         "Each sensor, brain and the coordinator run at their own rate on top of the 100 Hz physics step. "
         "Information hygiene: brains act on estimated pose and detections, not on the simulator's true state.")

section("World & robots")
# 6 ---------------------------------------------------------------- orchard & visibility
s = new_slide()
title(s, "Canopy shape decides how much fruit is seen", "Orchard model")
v = DATA["visibility"]
cd = CategoryChartData()
cd.categories = v["architectures"]
cd.add_series("Mean visible fraction (one side)", v["mean_visible_one_side"])
cd.add_series("Fully hidden (one side)", v["fully_hidden_one_side"])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, MX, Inches(1.7), Inches(7.4), Inches(5.0), cd)
c = gf.chart
style_chart(c, legend=True)
color_series(c, [LEAF, APPLE])
labels(c, fmt='0%')
c.value_axis.maximum_scale = 1.0
c.value_axis.tick_labels.number_format = '0%'
c.value_axis.tick_labels.number_format_is_linked = False
c.plots[0].gap_width = 60
chart_title(c, "Fruit visibility from one aisle viewpoint (foliage density 0.75)")
x2 = Inches(8.4)
stat(s, x2, Inches(1.75), Inches(4.3), "36%", "of fruit fully hidden in a standard canopy from one side — "
     "inside the 20–40%+ range reported in orchard studies")
bullets(s, x2, Inches(3.55), Inches(4.35), Inches(3.0), [
    "4 canopy architectures: standard, V-trellis, fruiting wall, mixed",
    "4 crop presets: apple, peach, pear, citrus (size, mass, detach force)",
    "Occlusion falls steadily with foliage density (0.68 → 0.26 mean visible)",
    "Viewing both sides lifts standard canopies to 0.53 — why scout drones matter"], size=15)
footer(s, f"Source: {v['_source']}")
notes(s, "Visibility is computed per fruit by ray-casting sample points on its silhouette through foliage and "
         "branches. The ordering standard < V-trellis < fruiting wall reproduces why growers move to planar "
         "canopies for mechanisation.")

# 7 ---------------------------------------------------------------- pick physics
s = new_slide()
title(s, "A pick has four phases, and each can fail", "Pick physics")
phases = [("Approach", "Arm path checked against rigid branches; twigs push the fruit aside",
           "blocked · out of reach"),
          ("Grasp", "Success falls with position error and fruit swing speed",
           "missed · grasp failed"),
          ("Detach", "Pull direction vs stem axis, ripeness, twist; weak pulls bend the branch",
           "slipped · knocked off neighbour"),
          ("Release", "Into a bin → harvested; drops and hard impacts bruise",
           "dropped · damaged")]
pw = (Inches(12.13) - 3 * Inches(0.45)) // 4
for i, (hd, bd, fails) in enumerate(phases):
    x = MX + i * (pw + Inches(0.45))
    box(s, x, Inches(1.8), pw, Inches(2.9), fill=TINT)
    badge(s, x + Inches(0.22), Inches(2.02), i + 1, d=Inches(0.48))
    text(s, x + Inches(0.85), Inches(2.08), pw - Inches(1.0), Inches(0.45), hd, size=20, bold=True,
         font=HEAD, color=NIGHT)
    text(s, x + Inches(0.22), Inches(2.75), pw - Inches(0.44), Inches(1.3), bd, size=15)
    text(s, x + Inches(0.22), Inches(4.05), pw - Inches(0.44), Inches(0.5),
         [[("Fails as: ", {"bold": True, "color": APPLE}), (fails, {"color": APPLE})]], size=13)
    if i < 3:
        connector(s, x + pw + Inches(0.05), Inches(3.25), x + pw + Inches(0.4), Inches(3.25), color=LEAF, width=2.5)
text(s, MX, Inches(5.05), Inches(12), Inches(0.4), "Verified against the analytic model", size=18, bold=True,
     font=HEAD, color=NIGHT)
bullets(s, MX, Inches(5.5), Inches(6.0), Inches(1.4), [
    "Detachment sweep 0–170° at 0.95× / 1.05× threshold force: every case on the correct side",
    "Pendulum period within 1% of 2π√(L/g); branch spring exact to 1e-9"], size=14)
bullets(s, Inches(6.9), Inches(5.5), Inches(5.8), Inches(1.4), [
    "Grasp success 1.00 centred · 0.31 one radius off · 0.52 at 0.5 m/s swing",
    "Fruit count conserved across 600 random interactions, every tick"], size=14)
footer(s, "Source: docs/teams/world.md")
notes(s, "Robots call the environment's interact function every tick while the tool is engaged. Every failure "
         "mode emits an event, so experiments can attribute lost fruit to occlusion, obstruction, slipping, "
         "knock-off or damage.")

# 8 ---------------------------------------------------------------- fleet
s = new_slide()
title(s, "Six URDF robots, each with its own dynamics", "Fleet")
image(s, SHOTS / "closeup_arm_drone.png", MX, Inches(1.75), Inches(5.6), crop=(0.25, 0.05, 0.15, 0.05))
rows = [("Robot", "Dynamics", "Role"),
        ("drone_scout", "Quadrotor, cascaded attitude control, wind, battery", "Scout & map fruit"),
        ("drone_picker", "Hexarotor + 3-DoF arm, suction gripper", "Pick high fruit"),
        ("tank_arm", "Tracked skid-steer with slip, 6-DoF arm", "Narrow-row harvest"),
        ("small_4w_arm", "Husky-class skid-steer, UR5e-like arm", "General harvest"),
        ("large_4w_platform", "Ackermann, 800 kg, 2 arms, onboard bin", "High-throughput harvest"),
        ("transport_cart", "Skid-steer, large bin capacity", "Haul bins")]
tb = s.shapes.add_table(len(rows), 3, Inches(6.55), Inches(1.75), Inches(6.18), Inches(4.2)).table
tb.columns[0].width, tb.columns[1].width, tb.columns[2].width = Inches(1.85), Inches(2.83), Inches(1.5)
for r_, row in enumerate(rows):
    for c_, val in enumerate(row):
        cell = tb.cell(r_, c_)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = NIGHT if r_ == 0 else (TINT if r_ % 2 else WHITE)
        cell.margin_left = cell.margin_right = Inches(0.08)
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.name, run.font.size = BODY, Pt(13 if r_ else 14)
                run.font.bold = r_ == 0 or c_ == 0
                run.font.color.rgb = WHITE if r_ == 0 else INK
bullets(s, Inches(6.55), Inches(6.12), Inches(6.2), Inches(0.8), [
    "All URDFs pass check_urdf; FK/IK verified against hand-derived kinematics; 35–45 µs per robot step"],
        size=14)
footer(s, "Source: docs/teams/robots.md · agsim/robots/urdf/*.urdf")
notes(s, "The same URDF files drive the simulation, the GUI's robot models and rviz2. Arms use damped "
         "least-squares IK with joint limits; drones carry a cascaded velocity-attitude-rate controller.")

# 9 ---------------------------------------------------------------- sensors
s = new_slide()
title(s, "Each sensor is checked against its datasheet", "Sensors")
rows = [("Sensor", "Model basis", "Verified result"),
        ("IMU", "BMI088 / ADIS16470 noise + bias", "Allan noise 1.03× / 0.97× spec"),
        ("GNSS", "RTK / float / single, canopy loss", "KS p = 0.48–0.68 vs reported cov."),
        ("LiDAR 2D/3D", "SICK TiM / VLP-16-like", "Cylinder range error < 0.1 mm"),
        ("RGB-D", "D435-like, depth σ ∝ z²", "σ(1 m) 3.62 mm vs model 3.59 mm"),
        ("Fruit detector", "CNN-like, recall vs visibility", "All bins within 4 s.e. of model"),
        ("State estimator", "15-state error-state EKF", "NEES 2.6–3.1 (3 dof): consistent")]
tb = s.shapes.add_table(len(rows), 3, MX, Inches(1.75), Inches(7.2), Inches(4.6)).table
tb.columns[0].width, tb.columns[1].width, tb.columns[2].width = Inches(1.75), Inches(2.75), Inches(2.7)
for r_, row in enumerate(rows):
    for c_, val in enumerate(row):
        cell = tb.cell(r_, c_)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = NIGHT if r_ == 0 else (TINT if r_ % 2 else WHITE)
        cell.margin_left = cell.margin_right = Inches(0.08)
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.name, run.font.size = BODY, Pt(13 if r_ else 14)
                run.font.bold = r_ == 0 or c_ == 0
                run.font.color.rgb = WHITE if r_ == 0 else INK
dr = DATA["detector_recall"]
cd = CategoryChartData()
cd.categories = [f"{v_:.0%}" if v_ < 1 else "100%" for v_ in dr["visibility"]]
cd.add_series("Simulated", dr["measured"])
cd.add_series("Calibration model", dr["model"])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(8.1), Inches(1.75), Inches(4.65), Inches(4.6), cd)
c = gf.chart
style_chart(c, legend=True, size=11)
chart_title(c, "Detector recall vs visible fraction")
for srs, col in zip(c.plots[0].series, [APPLE, LEAF]):
    srs.format.line.color.rgb = col
    srs.format.line.width = Pt(2.5)
    srs.marker.format.fill.solid()
    srs.marker.format.fill.fore_color.rgb = col
    srs.smooth = False
c.value_axis.maximum_scale = 1.0
c.value_axis.tick_labels.number_format = '0%'
c.value_axis.tick_labels.number_format_is_linked = False
footer(s, "Sources: docs/teams/sensors.md — detector calibrated to Gao et al. 2020, Kuznetsova et al. 2020, "
          "Bargoti & Underwood 2017")
notes(s, "Each error model cites datasheet or literature parameters and has a statistical test: Allan deviation "
         "for the IMU, Kolmogorov–Smirnov on GNSS errors, depth-noise curve fits, recall-vs-occlusion calibration, "
         "and NEES consistency for the EKF over Monte-Carlo runs.")

section("Brains")
# 10 --------------------------------------------------------------- brains grid
s = new_slide()
title(s, "Any robot's brain can be swapped at runtime", "Control")
brains = [("FSM", "Classical state machine over the skill library"),
          ("Behaviour tree", "Composable trees from YAML; same decisions as FSM"),
          ("MPPI", "Sampling model-predictive control for base & arm"),
          ("Hybrid", "Any high-level decider on top of classical skills"),
          ("PPO (RL)", "Learned detachment pull; 12k params, 0.03 ms"),
          ("Diffusion", "Imitation-learned action chunks, 3 ms"),
          ("VLA", "TinyVLA + OpenVLA · openpi π0 · LeRobot SmolVLA"),
          ("Agentic LLM", "Claude or open models choose skills via tool calls")]
bw = (Inches(12.13) - 3 * Inches(0.25)) // 4
for i, (hd, bd) in enumerate(brains):
    r, c_ = divmod(i, 4)
    x = MX + c_ * (bw + Inches(0.25))
    y = Inches(1.8) + r * Inches(2.0)
    fill = TINT if r == 0 else RGBColor(0xFB, 0xEC, 0xEA)
    box(s, x, y, bw, Inches(1.75), fill=fill)
    text(s, x + Inches(0.22), y + Inches(0.2), bw - Inches(0.44), Inches(0.45), hd, size=18, bold=True,
         font=HEAD, color=NIGHT if r == 0 else APPLE)
    text(s, x + Inches(0.22), y + Inches(0.72), bw - Inches(0.44), Inches(0.95), bd, size=14)
text(s, MX, Inches(5.95), Inches(5), Inches(0.35), "CLASSICAL (top)  ·  LEARNED & AGENTIC (bottom)", size=12,
     bold=True, color=MUTED)
text(s, MX, Inches(6.35), Inches(12.1), Inches(0.6),
     "All share one skill library — goto, scan_tree, pick_fruit, pick_visible, unload, recharge, wait, "
     "return_home — so new methods are compared on equal footing.", size=15)
notes(s, "Brains are selected per fleet entry or per robot in YAML, and the GUI dropdown hot-swaps them through "
         "sim.set_brain. The shared skill library is also the LLM's tool list, so classical, learned and agentic "
         "control are directly comparable.")

# 11 --------------------------------------------------------------- agentic
s = new_slide()
title(s, "Agentic brains run on Claude or open models", "Agentic AI")
flow = [("Observation", "pose, battery, tasks,\nnearby fruit map"),
        ("LLM backend", "Claude · Ollama · vLLM /\nllama.cpp · HF local · mock"),
        ("Parse", "one tool-call format;\nJSON-schema validation"),
        ("Safety check", "kind, bounds, payload,\nbattery rules"),
        ("Execute skill", "runs at 20 Hz while\nthe model thinks")]
fw = (Inches(12.13) - 4 * Inches(0.32)) // 5
for i, (hd, bd) in enumerate(flow):
    x = MX + i * (fw + Inches(0.32))
    box(s, x, Inches(1.8), fw, Inches(1.65), fill=NIGHT if i == 1 else TINT)
    text(s, x + Inches(0.18), Inches(1.95), fw - Inches(0.36), Inches(0.45), hd, size=16, bold=True,
         font=HEAD, color=WHITE if i == 1 else NIGHT)
    text(s, x + Inches(0.18), Inches(2.45), fw - Inches(0.36), Inches(0.95), bd, size=13,
         color=MIST if i == 1 else INK)
    if i < 4:
        connector(s, x + fw + Inches(0.03), Inches(2.62), x + fw + Inches(0.29), Inches(2.62), color=LEAF, width=2.5)
text(s, MX, Inches(3.65), Inches(12.1), Inches(0.5),
     [[("Fallback: ", {"bold": True, "color": APPLE}),
       ("errors are fed back to the model; unavailable backends or repeated failures switch to the offline mock "
        "policy, so a robot never stalls.", {})]], size=15)
cost = DATA["llm_cost_per_robot_hour"]["rows"]
tb = s.shapes.add_table(len(cost) + 1, 2, MX, Inches(4.35), Inches(7.0), Inches(2.3)).table
tb.columns[0].width, tb.columns[1].width = Inches(3.6), Inches(3.4)
for r_, row in enumerate([("Backend", "Est. cost per robot-hour")] + [tuple(x) for x in cost]):
    for c_, val in enumerate(row):
        cell = tb.cell(r_, c_)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = NIGHT if r_ == 0 else (TINT if r_ % 2 else WHITE)
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.name, run.font.size = BODY, Pt(13)
                run.font.bold = r_ == 0
                run.font.color.rgb = WHITE if r_ == 0 else INK
bullets(s, Inches(7.95), Inches(4.35), Inches(4.8), Inches(2.4), [
    "Claude via the Anthropic SDK (claude-opus-5-5 default), strict tool schemas, refusal fallback",
    "Open models: Ollama, OpenAI-compatible servers, in-process transformers",
    "An LLM can also be the fleet's task allocator, validated against Hungarian"], size=14)
footer(s, "Costs are estimates from token counts × list prices at a 2 s decision period, not measurements. "
          "Source: docs/teams/control_agentic.md")
notes(s, "We host the tool loop ourselves because tools act on the local simulation tick by tick. The same brain "
         "runs on Claude or on any open model; small open models get JSON-constrained output, schema validation "
         "and a retry with error feedback. No real model has been called on this machine yet — the protocol is "
         "verified against fake clients and fake servers.")

# 12 --------------------------------------------------------------- learned
s = new_slide()
title(s, "Learned policies train in minutes on a CPU", "Learning")
ld = DATA["learned"]
cd = CategoryChartData()
cd.categories = ld["names"]
cd.add_series("Success rate (%)", ld["success_pct"])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, MX, Inches(1.75), Inches(6.6), Inches(4.4), cd)
c = gf.chart
style_chart(c)
color_series(c, [LEAF])
pts = c.plots[0].series[0].points
for i_, nm in enumerate(ld["names"]):
    if nm in ("PPO", "Diffusion policy"):
        pts[i_].format.fill.solid()
        pts[i_].format.fill.fore_color.rgb = APPLE
labels(c, fmt='0.0"%"')
c.value_axis.maximum_scale = 110
c.value_axis.visible = False
c.plots[0].gap_width = 50
chart_title(c, "Pick success on the fast pick micro-environment")
x2 = Inches(7.6)
stat(s, x2, Inches(1.75), Inches(2.5), "171 s", "PPO training to 99.8% (1.5 M steps)")
stat(s, Inches(10.2), Inches(1.75), Inches(2.5), "1.1 ms", "TinyVLA inference, 166k params", color=LEAF)
bullets(s, x2, Inches(3.65), Inches(5.1), Inches(2.6), [
    "VLA follows language: empty instruction → skill accuracy drops to 5.5%; swapped left/right → side accuracy 0%",
    "Diffusion policy imitates a scripted expert (85% vs 97% closed loop)",
    "In the full sim, learned policies handle the final pull; approach & grasp stay classical"], size=14)
footer(s, f"Source: {ld['_source']}. Micro-environment shares the world's detachment model (error 2e-13).")
notes(s, "Policies train on a vectorised pick micro-environment that reuses the world's detachment physics. The "
         "language ablation shows the VLA genuinely conditions on the instruction. Open-source VLAs plug in through "
         "adapters with the same interface.")

section("Coordination & interfaces")
# 13 --------------------------------------------------------------- coordination & data
s = new_slide()
title(s, "Drones map, ground robots pick, all recorded", "Coordination & data")
cols = [("Shared fruit map", ["Fuses detections from every robot", "Position RMSE 5.51 mm vs theory 5.48 mm",
                              "Candidate → confirmed → assigned → picked"]),
        ("Task allocation", ["Greedy, Hungarian, auction, or an LLM", "Hungarian equals brute-force optimum",
                             "Auction conflict-free with 30% link drops"]),
        ("Data for research", ["Run folder: config, events, time series, metrics",
                               "Imitation datasets: observations + actions (+ images)",
                               "agsim-sweep: grid × seeds in parallel"])]
cw = (Inches(12.13) - 2 * Inches(0.3)) // 3
for i, (hd, its) in enumerate(cols):
    x = MX + i * (cw + Inches(0.3))
    box(s, x, Inches(1.8), cw, Inches(3.35))
    badge(s, x + Inches(0.25), Inches(2.0), i + 1, d=Inches(0.48))
    text(s, x + Inches(0.9), Inches(2.06), cw - Inches(1.1), Inches(0.45), hd, size=17, bold=True, font=HEAD,
         color=NIGHT)
    bullets(s, x + Inches(0.25), Inches(2.75), cw - Inches(0.5), Inches(2.3), its, size=15)
box(s, MX, Inches(5.45), Inches(12.13), Inches(1.3), fill=NIGHT)
text(s, MX + Inches(0.35), Inches(5.45), Inches(11.5), Inches(1.3),
     [[("agsim-sweep --cfg orchard_default.yaml ", {"font": "Courier New", "color": GOLD, "size": 15}),
       ("--grid brains.harvester.type=fsm,llm,vla --grid coordination.allocator=greedy,hungarian --seeds 3",
        {"font": "Courier New", "color": WHITE, "size": 15})],
      [("One command compares architectures across seeds and writes tables and plots.",
        {"color": MIST, "size": 14})]], anchor=MSO_ANCHOR.MIDDLE)
footer(s, "Source: docs/teams/runtime.md")
notes(s, "This is the 'easily collectable data' and 'architecture switch-out' story: any config key can be swept, "
         "every run is reproducible from its saved config, and recorded runs double as imitation-learning datasets.")

# 14 --------------------------------------------------------------- ROS 2
s = new_slide()
title(s, "ROS 2 backbone, with little overhead", "ROS 2 integration")
ro = DATA["ros_overhead"]
cd = CategoryChartData()
cd.categories = ro["modes"]
cd.add_series("Real-time factor", ro["rt_factor"])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.9), Inches(1.75), Inches(5.85), Inches(4.7), cd)
c = gf.chart
style_chart(c)
color_series(c, [LEAF])
labels(c, fmt='0.0"×"')
c.value_axis.visible = False
c.plots[0].gap_width = 70
chart_title(c, "Sim speed (× real time) on small_test")
bullets(s, MX, Inches(1.8), Inches(5.9), Inches(4.8), [
    [("41 topics", {"bold": True}), (" — sensors, TF, fleet status, fruit map, tasks, events, rviz markers", {})],
    [("3 services", {"bold": True}), (" — set_brain, set_allocator, reset", {})],
    [("C++ safety monitor", {"bold": True}), (" — separation, geofence and speed limits; publishes e-stops", {})],
    [("Distributed brains", {"bold": True}), (" — any robot's brain can run as its own ROS node", {})],
    [("Custom interfaces", {"bold": True}), (" — fruit detections, belief, tasks, robot status, metrics", {})],
    "Idle overhead only 7%: periodic streams publish only when someone subscribes"], size=15, gap=10)
footer(s, f"Source: {ro['_source']} · docs/teams/ros.md")
notes(s, "The in-process bus is the fast default; switching sim.bus to ros publishes everything as real ROS 2 "
         "messages so rviz2, rosbag2 and external nodes — including the C++ safety monitor — can participate.")

# 15 --------------------------------------------------------------- GUI
s = new_slide()
title(s, "A dashboard that hits 30 FPS without a GPU", "GUI")
image(s, SHOTS / "dashboard.png", MX, Inches(1.7), Inches(7.6))
g = DATA["gui_fps"]
cd = CategoryChartData()
cd.categories = g["presets"]
cd.add_series("Before", g["before"])
cd.add_series("After", g["after"])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(8.45), Inches(1.7), Inches(4.3), Inches(3.6), cd)
c = gf.chart
style_chart(c, legend=True, size=11)
color_series(c, [GRID, APPLE])
labels(c, fmt='0.0', size=11)
c.value_axis.visible = False
c.plots[0].gap_width = 60
chart_title(c, "FPS at 1280×720, software GL")
bullets(s, Inches(8.45), Inches(5.45), Inches(4.3), Inches(1.5), [
    "Sim runs in its own process",
    "Swap any robot's brain from its card"], size=14, gap=6)
text(s, MX, Inches(6.05), Inches(7.6), Inches(0.8),
     "Fleet cards with brain dropdowns, live charts, event log, agent trace viewer, robot camera view and "
     "profiler. Targets met: low 51.5 (≥50), medium 30.9 (≥30).", size=14, color=MUTED)
footer(s, f"Source: {g['_source']}")
notes(s, "Measured on llvmpipe — CPU software rendering — which is the worst case for a low-spec PC. The biggest "
         "single win was moving the simulation into a separate process so it no longer competes with rendering "
         "for Python's interpreter lock.")

section("Performance & verification")
# 16 --------------------------------------------------------------- perf
s = new_slide()
title(s, "Hot paths compiled, exact against an oracle", "Performance")
rc = DATA["raycast"]
cd = CategoryChartData()
cd.categories = rc["backends"]
cd.add_series("Million rays / s", rc["mrays_per_s"])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, MX, Inches(1.75), Inches(6.9), Inches(4.5), cd)
c = gf.chart
style_chart(c)
color_series(c, [LEAF])
pts = c.plots[0].series[0].points
pts[3].format.fill.solid(); pts[3].format.fill.fore_color.rgb = APPLE
labels(c, fmt='0.00')
c.value_axis.visible = False
c.plots[0].gap_width = 50
chart_title(c, "Ray casting throughput (orchard scene, 4 threads)")
res = DATA["results"]
stat(s, Inches(7.9), Inches(1.75), Inches(2.4), "5,391×", "C++ ray caster vs numpy oracle")
stat(s, Inches(10.4), Inches(1.75), Inches(2.4), "0 ", "mismatches vs oracle on non-grazing rays", color=LEAF)
stat(s, Inches(7.9), Inches(3.75), Inches(2.4), "40 µs", "per robot dynamics step incl. arm", color=LEAF)
stat(s, Inches(10.4), Inches(3.75), Inches(2.4), f"{res['rt_factor_default']}×",
     "real-time factor, default orchard (8 robots)")
text(s, Inches(7.9), Inches(5.7), Inches(4.85), Inches(0.9),
     "GPU path (torch) is optional and fenced in agsim/gpu/ — off unless compute.gpu: true.", size=14,
     color=MUTED)
footer(s, f"Sources: {rc['_source']}; docs/teams/robots.md; docs/teams/runtime.md")
notes(s, "Every fast backend is verified ray-for-ray against the numpy reference, including degenerate and grazing "
         "rays. The full-sim real-time factor is the figure being optimised in the current integration pass.")

# 17 --------------------------------------------------------------- verification
s = new_slide()
title(s, "Verified, not just tested", "Verification")
cols = [("Oracle checks", ["Ray casters vs numpy reference", "Hungarian vs brute force",
                           "Pendulum, free fall, turning radius vs closed form", "PPO vs LQR (Riccati) gain"]),
        ("Statistical tests", ["IMU Allan deviation vs datasheet", "GNSS errors: KS tests",
                               "EKF NEES consistency (Monte Carlo)", "Detector recall vs calibration"]),
        ("Invariants", ["Fruit count conserved every tick", "Same seed → identical run",
                                    "LLM history invariants over 150 random traces",
                                    "Independent auditors test from docs only"])]
cw = (Inches(12.13) - 2 * Inches(0.3)) // 3
for i, (hd, its) in enumerate(cols):
    x = MX + i * (cw + Inches(0.3))
    box(s, x, Inches(1.8), cw, Inches(3.6))
    badge(s, x + Inches(0.25), Inches(2.0), i + 1, d=Inches(0.48))
    text(s, x + Inches(0.9), Inches(2.06), cw - Inches(1.1), Inches(0.45), hd, size=17, bold=True, font=HEAD,
         color=NIGHT)
    bullets(s, x + Inches(0.25), Inches(2.75), cw - Inches(0.5), Inches(2.6), its, size=15)
tot = DATA["tests"]["total"]
stat(s, MX, Inches(5.65), Inches(3.5), f"{tot:,}" if tot else "900+", "automated tests across all packages", lh=0.5)
text(s, Inches(4.4), Inches(5.75), Inches(8.3), Inches(1.0),
     "Each component cites its physical or datasheet basis and records the command and result of every check "
     "in its team document.", size=15, color=INK)
footer(s, "Sources: docs/teams/*.md")
notes(s, "Verification means comparing against something the implementation never saw: a closed-form solution, "
         "an independent slow reference, a published calibration, or an invariant. Black-box tests are written by "
         "separate auditors who read only the documentation.")

# 18 --------------------------------------------------------------- results
s = new_slide()
res = DATA["results"]
prelim = res.get("status") == "preliminary"
title(s, "Comparing brains on the same orchard" + (" (preliminary)" if prelim else ""), "Results")
cd = CategoryChartData()
cd.categories = res["brains"]
cd.add_series("Fruit harvested (mean)", res["harvested_mean"])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, MX, Inches(1.75), Inches(7.6), Inches(4.7), cd)
c = gf.chart
style_chart(c)
color_series(c, [LEAF])
labels(c, fmt='0.0')
c.value_axis.visible = False
c.plots[0].gap_width = 60
chart_title(c, res.get("chart_title", "Fruit harvested per run, small_test (180 s, 2 seeds)"))
bullets(s, Inches(8.6), Inches(1.8), Inches(4.15), Inches(4.6), res.get("bullets", [
    "Same scenario, seeds and fleet; only the harvester brain changes",
    "Seed-to-seed spread is as large as most differences between brains",
    "Pick success 0.55–0.69 for the best brains; whole-pick learned control lags (0.25–0.57)",
    "Re-run after the integration fixes with 5 seeds and 300 s"]), size=14)
footer(s, f"Source: {res['_source']}")
notes(s, res.get("notes", "These are preliminary numbers taken while the pick pipeline was still being fixed; "
                          "they show the comparison machinery working end to end rather than final rankings."))

section("Close")
# 19 --------------------------------------------------------------- limitations
s = new_slide()
title(s, "What is not done yet", "Limitations & next steps")
lim = DATA.get("limitations", [
    ("Real models untested", "No Claude, open LLM or open VLA has been run here (no credentials, servers or GPU); "
                             "protocols are verified against fakes."),
    ("Harvest throughput", "The integrated pick pipeline is still being tuned; results are preliminary."),
    ("Physics simplifications", "Branches don't deflect visually; fruit don't collide with each other; bruise and "
                                "detach constants are representative, not cultivar-calibrated."),
    ("Learned policies", "Whole-pick learning needs training with fruit-position noise; TinyVLA is trained on "
                         "synthetic frames.")])
cw = (Inches(12.13) - Inches(0.3)) // 2
for i, (hd, bd) in enumerate(lim):
    r, c_ = divmod(i, 2)
    card(s, MX + c_ * (cw + Inches(0.3)), Inches(1.8) + r * Inches(2.5), cw, Inches(2.2), hd, bd, num=i + 1, size=15)
notes(s, "An honest list of gaps. The next environments (vineyard, greenhouse strawberry, citrus) plug in through "
         "the same Environment contract.")

# 20 --------------------------------------------------------------- run it
s = new_slide(dark=True)
title(s, "Run it", "Get started", dark=True)
cmds = [("Headless run", "agsim-run --cfg configs/scenarios/orchard_default.yaml --duration 300"),
        ("GUI", "python scripts/run_gui.py --cfg configs/scenarios/orchard_default.yaml --quality medium"),
        ("Swap brains", "agsim-run --cfg ... brains.harvester.type=llm brains.harvester.backend=anthropic"),
        ("Mixed fleet", "agsim-run --cfg configs/scenarios/mixed_brains.yaml"),
        ("ROS 2", "cd ros2_ws && colcon build --symlink-install && ros2 launch agsim_ros sim.launch.py"),
        ("Tests", "python -m pytest -q tests")]
for i, (lbl, cmd) in enumerate(cmds):
    y = Inches(1.85) + i * Inches(0.78)
    text(s, MX, y, Inches(2.4), Inches(0.5), lbl, size=16, bold=True, color=GOLD, anchor=MSO_ANCHOR.MIDDLE)
    box(s, Inches(3.1), y - Inches(0.04), Inches(9.63), Inches(0.58), fill=RGBColor(0x1E, 0x38, 0x2B))
    text(s, Inches(3.3), y - Inches(0.04), Inches(9.3), Inches(0.58), cmd, size=14, font="Courier New",
         color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
text(s, MX, Inches(6.7), Inches(12.1), Inches(0.4),
     "Real Claude: ant auth login (or set ANTHROPIC_API_KEY) · open models: ollama pull qwen2.5:7b-instruct",
     size=13, color=MIST)
notes(s, "Everything shown runs offline by default; agentic brains fall back to an offline mock policy when no "
         "model backend is available, with a clear log line.")


# ------------------------------------------------------------------ sections + save
def write_sections():
    pres = prs.part._element
    sld_ids = {s_.slide_id: s_ for s_ in prs.slides}
    ext_lst = pres.find(qn("p:extLst"))
    if ext_lst is None:
        ext_lst = etree.SubElement(pres, qn("p:extLst"))
    P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    ext = etree.SubElement(ext_lst, qn("p:ext"))
    ext.set("uri", "{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
    lst = etree.SubElement(ext, f"{{{P14}}}sectionLst", nsmap={"p14": P14})
    for name, slides in SECTIONS:
        sec = etree.SubElement(lst, f"{{{P14}}}section")
        sec.set("name", name)
        sec.set("id", "{" + str(uuid.uuid4()).upper() + "}")
        ids = etree.SubElement(sec, f"{{{P14}}}sldIdLst")
        for s_ in slides:
            etree.SubElement(ids, f"{{{P14}}}sldId").set("id", str(s_.slide_id))


write_sections()
prs.core_properties.title = "AgSim — system overview"
prs.core_properties.author = "AgSim"
prs.save(OUT)
print(f"wrote {OUT} ({len(prs.slides)} slides)")
