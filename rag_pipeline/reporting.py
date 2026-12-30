import html
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

logger = logging.getLogger(__name__)

PDF_FIELDS = (
    "Official Title (en)", "Main Title", "Official Title (ja)", "Synopsis",
    "Type", "Season", "Year", "filter_type", "filter_year", "Tags",
    "Char Tags", "Max Rating", "Animation Work", "Direction",
    "Original Work", "Music", "Cast",
)


def write_anime_catalog_pdf(
    rows: list[dict[str, Any]],
    path: str | Path,
    dataset_handle: str,
    license_name: str,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CatalogTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#28234a"),
        spaceAfter=12,
    )
    heading_style = ParagraphStyle(
        "AnimeHeading",
        parent=styles["Heading3"],
        textColor=colors.HexColor("#4a367c"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = styles["BodyText"]
    source_url = f"https://www.kaggle.com/datasets/{html.escape(dataset_handle)}"
    story = [
        Paragraph("Anime Catalog", title_style),
        Paragraph(
            "Dataset of 8248 Anime RAG Pipeline (Sample), by Divyanshu Singh369. "
            f"Source: <a href='{source_url}'>{html.escape(dataset_handle)}</a>. "
            f"Licensed under {html.escape(license_name)}.",
            body_style,
        ),
        Spacer(1, 0.15 * inch),
    ]
    for index, row in enumerate(rows, start=1):
        title = html.escape(
            str(row.get("Official Title (en)") or row.get("Main Title") or "Untitled anime")
            .encode("ascii", "backslashreplace")
            .decode("ascii")
        )
        story.append(Paragraph(f"ANIME-{index:05d} - {title}", heading_style))
        for field in PDF_FIELDS:
            value = row.get(field)
            if value is None or (
                not isinstance(value, (list, tuple, dict)) and pd.isna(value)
            ):
                continue
            rendered = html.escape(
                str(value).encode("ascii", "backslashreplace").decode("ascii")
            ).replace("\n", "<br/>")
            if rendered:
                story.append(Paragraph(f"<b>{html.escape(field)}:</b> {rendered}", body_style))
        story.append(Spacer(1, 0.08 * inch))
        if index % 5 == 0 and index < len(rows):
            story.append(PageBreak())

    SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Anime Catalog Sample",
        author="RAG evaluation pipeline",
    ).build(story)
    logger.info("Wrote %s anime records to %s", len(rows), output_path)
    return output_path


def write_evaluation_reports(
    results: pd.DataFrame,
    output_directory: str | Path = "artifacts",
) -> tuple[Path, Path]:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / "anime_rag_evaluation.csv"
    chart_path = output_path / "anime_rag_evaluation.png"
    results.to_csv(csv_path, index=False)

    metric_columns = ["retrieval_title_hit_at_k", "groundedness", "citation_validity"]
    metric_means = results[metric_columns].mean().dropna()
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(
        metric_means.index.str.replace("_", " ").str.title(),
        metric_means.values,
        color=["#5a4b9c", "#2d9c8a", "#e5a640"],
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean score")
    axis.set_title("Anime RAG evaluation")
    axis.grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, metric_means.values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(chart_path, dpi=160)
    plt.close(figure)
    logger.info("Wrote evaluation CSV and chart to %s", output_path)
    return csv_path, chart_path
