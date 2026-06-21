"""
report_agent.py
A SEPARATE agent from the chat agent (agent.py). Its only job: run a fixed
battery of analyses across all experiments and compile the findings into a
downloadable PDF report. Triggered by a button in the Streamlit UI, not by
conversation.

This does NOT use the LLM to decide what to investigate (unlike the chat
agent) - it runs a deterministic, repeatable analysis pass so the report is
consistent every time you generate it. The LLM IS used for one thing: to
write the natural-language "Executive Summary" and per-experiment
observations, given the real computed numbers (it cannot invent numbers,
only describe them).
"""

import io
import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

from tools import (
    list_experiments,
    get_experiment_stats,
    get_segment_stats,
    detect_outlier_segments,
    compare_experiments,
    fit_gab_isotherm,
)


# ---------------------------------------------------------------------------
# Step 1: run the fixed analysis battery (deterministic, no LLM)
# ---------------------------------------------------------------------------
def run_full_analysis(experiments):
    n = len(experiments)
    all_indices = list(range(n))

    results = {
        "summary": list_experiments(experiments),
        "comparison": compare_experiments(experiments, all_indices),
        "per_experiment": [],
    }

    for i in range(n):
        results["per_experiment"].append({
            "exp_index": i,
            "stats": get_experiment_stats(experiments, i),
            "segments": get_segment_stats(experiments, i),
            "outliers": detect_outlier_segments(experiments, i),
            "gab_fit": fit_gab_isotherm(experiments, i),
        })

    return results


# ---------------------------------------------------------------------------
# Step 2: generate charts (matplotlib -> in-memory PNG buffers)
# ---------------------------------------------------------------------------
def make_overview_chart(experiments):
    """One chart: Nw vs time for every experiment, colored by temperature."""
    fig, ax = plt.subplots(figsize=(7, 4))
    temps = sorted(set(e["T_C"] for e in experiments))
    cmap = plt.get_cmap("viridis")
    temp_colors = {t: cmap(i / max(1, len(temps) - 1)) for i, t in enumerate(temps)}

    for i, e in enumerate(experiments):
        ax.plot(e["t_min"], e["Nw"], color=temp_colors[e["T_C"]], alpha=0.7,
                 label=f"exp {i} ({e['T_C']:.0f}C)" if i < len(experiments) else None,
                 linewidth=1)

    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Nw (normalized moisture uptake)")
    ax.set_title("Moisture uptake over time, all experiments")
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf


def make_gab_summary_chart(per_experiment_results):
    """Bar chart of GAB fit R-squared per experiment, to visualize fit quality."""
    indices, r2_vals, temps = [], [], []
    for r in per_experiment_results:
        fit = r["gab_fit"]
        if fit.get("fit_success"):
            indices.append(r["exp_index"])
            r2_vals.append(fit["r_squared"])
            temps.append(fit["T_C"])

    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.bar([str(i) for i in indices], r2_vals, color="steelblue")
    ax.axhline(0.9, color="red", linestyle="--", linewidth=1, label="R²=0.90 reference")
    ax.set_xlabel("Experiment index")
    ax.set_ylabel("GAB fit R²")
    ax.set_title("GAB isotherm fit quality per experiment")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Step 3: LLM writes narrative text from the REAL computed numbers
# ---------------------------------------------------------------------------
NARRATIVE_PROMPT = """You are writing the Executive Summary section of a technical \
report on DVS (Dynamic Vapor Sorption) moisture uptake experiments.

You are given REAL computed results below - do not invent any numbers not \
present in this data. Write 2-3 paragraphs in plain, technical-but-readable \
English, in the following order:
1. A brief overview: how many experiments, what temperature/RH range.
2. The most notable finding(s) - e.g. any clear temperature trend in moisture \
uptake, any outlier segments worth flagging, any GAB isotherm fits that were \
poor or hit parameter bounds (and what that implies).
3. One sentence on what a researcher should look at next, based on what you \
observed.

Be specific - reference actual experiment indices, temperatures, and numbers \
from the data below. Do not pad with generic filler about "DVS being an \
important technique."

DATA:
{data_summary}
"""


def generate_narrative(llm, analysis_results: dict) -> str:
    """Calls the LLM once with a compact summary of the real findings, asking
    it to write the executive summary text. The LLM only describes numbers
    that are handed to it - it does not run any analysis itself."""

    # Build a compact, LLM-friendly summary (not the full raw arrays)
    lines = []
    lines.append(f"Number of experiments: {len(analysis_results['per_experiment'])}")
    for r in analysis_results["per_experiment"]:
        s = r["stats"]
        out = r["outliers"]
        fit = r["gab_fit"]
        line = (
            f"- exp {r['exp_index']} (T={s['T_C']}C): Nw_max={s['Nw_stats']['max']:.4f}, "
            f"{len(out['outliers'])} outlier segment(s)"
        )
        if fit.get("fit_success"):
            line += f", GAB R²={fit['r_squared']:.3f}"
            for pname, pval in fit["gab_params"].items():
                if pval >= 0.999:
                    line += f" (NOTE: {pname} hit upper bound, fit may be unreliable)"
        else:
            line += ", GAB fit failed"
        lines.append(line)

    data_summary = "\n".join(lines)
    prompt = NARRATIVE_PROMPT.format(data_summary=data_summary)

    response = llm.chat([{"role": "user", "content": prompt}], tools=None)
    return response["content"] or "(no narrative generated)"


# ---------------------------------------------------------------------------
# Step 4: assemble everything into a PDF
# ---------------------------------------------------------------------------
def build_pdf_report(experiments, analysis_results: dict, narrative_text: str, output_path: str):
    styles = getSampleStyleSheet()
    body_style = ParagraphStyle("body", parent=styles["Normal"], spaceAfter=8, leading=14)

    doc = SimpleDocTemplate(output_path, pagesize=letter,
                             topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    story = []

    # --- Title page ---
    story.append(Paragraph("DVS Moisture Uptake Analysis Report", styles["Title"]))
    story.append(Paragraph(
        f"Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles["Normal"]
    ))
    story.append(Spacer(1, 16))

    # --- Executive summary ---
    story.append(Paragraph("Executive Summary", styles["Heading1"]))
    for para in narrative_text.split("\n\n"):
        if para.strip():
            story.append(Paragraph(para.strip(), body_style))
    story.append(Spacer(1, 12))

    # --- Overview chart ---
    story.append(Paragraph("Overview: Moisture Uptake Across All Experiments", styles["Heading1"]))
    overview_buf = make_overview_chart(experiments)
    story.append(Image(overview_buf, width=6.5 * inch, height=3.7 * inch))
    story.append(Spacer(1, 12))

    # --- Summary table ---
    story.append(Paragraph("Experiment Summary Table", styles["Heading2"]))
    small_style = ParagraphStyle("small", parent=styles["Normal"], fontSize=8, textColor=colors.white)
    header_row = ["Idx", "T (C)", "N pts", "N segs", "Nw max", "Outliers",
                  Paragraph("GAB R<super>2</super>", small_style)]
    table_data = [header_row]
    for r in analysis_results["per_experiment"]:
        s = r["stats"]
        fit = r["gab_fit"]
        r2_str = f"{fit['r_squared']:.3f}" if fit.get("fit_success") else "n/a"
        table_data.append([
            str(r["exp_index"]), f"{s['T_C']:.0f}", str(s["n_points"]),
            str(len(r["segments"]["segments"])), f"{s['Nw_stats']['max']:.4f}",
            str(len(r["outliers"]["outliers"])), r2_str,
        ])
    table = Table(table_data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f0f0")]),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))

    # --- GAB fit quality chart ---
    story.append(Paragraph("GAB Isotherm Fit Quality", styles["Heading2"]))
    gab_buf = make_gab_summary_chart(analysis_results["per_experiment"])
    story.append(Image(gab_buf, width=6 * inch, height=3 * inch))
    story.append(PageBreak())

    # --- Per-experiment detail pages ---
    story.append(Paragraph("Per-Experiment Details", styles["Heading1"]))
    for r in analysis_results["per_experiment"]:
        s = r["stats"]
        fit = r["gab_fit"]
        out = r["outliers"]["outliers"]

        story.append(Paragraph(f"Experiment {r['exp_index']}: {s['exp_id']}", styles["Heading2"]))
        story.append(Paragraph(
            f"Temperature: {s['T_C']}°C | Points: {s['n_points']} | "
            f"Nw range: [{s['Nw_stats']['min']:.4f}, {s['Nw_stats']['max']:.4f}] | "
            f"RH range: [{min(s['rh_steps_pct']):.0f}%, {max(s['rh_steps_pct']):.0f}%]",
            body_style
        ))

        if fit.get("fit_success"):
            p = fit["gab_params"]
            story.append(Paragraph(
                f"GAB isotherm fit: m0={p['m0']:.4f}, C={p['C']:.4f}, K={p['K']:.4f}, "
                f"R²={fit['r_squared']:.4f}",
                body_style
            ))
        else:
            story.append(Paragraph("GAB isotherm fit: failed or insufficient data.", body_style))

        if out:
            outlier_desc = "; ".join(
                f"segment {o['segment_index']} (RH={o['rh_pct']}%, z={o['z_score']:.2f})"
                for o in out
            )
            story.append(Paragraph(f"Outlier segments detected: {outlier_desc}", body_style))
        else:
            story.append(Paragraph("No outlier segments detected.", body_style))

        story.append(Spacer(1, 10))

    doc.build(story)
    return output_path


# ---------------------------------------------------------------------------
# Top-level entry point used by the Streamlit app
# ---------------------------------------------------------------------------
def generate_report(experiments, llm, output_path: str = "dvs_report.pdf") -> str:
    """Runs the full deterministic analysis, generates the LLM narrative,
    and writes the final PDF. Returns the output path."""
    analysis_results = run_full_analysis(experiments)
    narrative_text = generate_narrative(llm, analysis_results)
    return build_pdf_report(experiments, analysis_results, narrative_text, output_path)
