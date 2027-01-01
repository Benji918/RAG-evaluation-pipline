import html
import json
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
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from rag_pipeline.data_source import (
    ANIME_ID_COLUMN,
    ANIME_JAPANESE_TITLE_COLUMN,
    ANIME_TITLE_COLUMN,
)

logger = logging.getLogger(__name__)


def _pdf_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return html.escape(
        str(value).encode("ascii", "backslashreplace").decode("ascii")
    ).replace("\n", "<br/>")


def write_anime_catalog_csv(
    rows: list[dict[str, Any]],
    path: str | Path,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ids = [str(row[ANIME_ID_COLUMN]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Anime catalog rows must have unique mal_id values")
    detail_fields = list(
        dict.fromkeys(
            field
            for row in rows
            for field in row["details"]
            if field not in {ANIME_ID_COLUMN, ANIME_TITLE_COLUMN}
        )
    )
    combined_rows = []
    for row in rows:
        details = row["details"]
        combined_rows.append(
            {
                ANIME_ID_COLUMN: row[ANIME_ID_COLUMN],
                ANIME_TITLE_COLUMN: (
                    details.get(ANIME_TITLE_COLUMN)
                    or details.get(ANIME_JAPANESE_TITLE_COLUMN)
                    or "Untitled anime"
                ),
                **{
                    f"details__{field}": details.get(field)
                    for field in detail_fields
                },
                "character_anime_works_json": json.dumps(
                    row["character_anime_works"], ensure_ascii=False, default=str
                ),
                "characters_json": json.dumps(
                    row["characters"], ensure_ascii=False, default=str
                ),
            }
        )
    columns = [
        ANIME_ID_COLUMN,
        ANIME_TITLE_COLUMN,
        *(f"details__{field}" for field in detail_fields),
        "character_anime_works_json",
        "characters_json",
    ]
    pd.DataFrame(
        combined_rows,
        columns=columns,
    ).to_csv(output_path, index=False)
    logger.info("Wrote %s combined anime records to %s", len(rows), output_path)
    return output_path


def write_anime_catalog_pdf(
    rows: list[dict[str, Any]],
    path: str | Path,
    dataset_handle: str,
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
    section_style = ParagraphStyle(
        "AnimeSection",
        parent=styles["Heading4"],
        textColor=colors.HexColor("#5a4b9c"),
        spaceBefore=5,
        spaceAfter=2,
    )
    source_url = f"https://www.kaggle.com/datasets/{html.escape(dataset_handle)}"
    story = [
        Paragraph("Anime Catalog", title_style),
        Paragraph(
            "Anime metadata, character work links, and character profiles, joined by MyAnimeList IDs. "
            f"Source: <a href='{source_url}'>{html.escape(dataset_handle)}</a>. "
            "Consult the Kaggle dataset page for current attribution and usage terms.",
            body_style,
        ),
        Spacer(1, 0.15 * inch),
    ]
    for row in rows:
        details = row["details"]
        title = (
            details.get(ANIME_TITLE_COLUMN)
            or details.get(ANIME_JAPANESE_TITLE_COLUMN)
            or "Untitled anime"
        )
        story.append(
            Paragraph(
                f"ANIME-{_pdf_text(row[ANIME_ID_COLUMN])} - {_pdf_text(title)}",
                heading_style,
            )
        )
        for section_name, section_rows in (
            ("Anime Details", [details]),
            ("Character Anime Works", row["character_anime_works"]),
            ("Characters", row["characters"]),
        ):
            story.append(Paragraph(section_name, section_style))
            for record_index, section_row in enumerate(section_rows, start=1):
                if len(section_rows) > 1:
                    story.append(Paragraph(f"Record {record_index}", styles["Heading5"]))
                for field, value in section_row.items():
                    rendered = _pdf_text(value)
                    if rendered:
                        story.append(
                            Paragraph(
                                f"<b>{html.escape(str(field))}:</b> {rendered}",
                                body_style,
                            )
                        )
        story.append(Spacer(1, 0.08 * inch))

    SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="Anime Catalog",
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

    metric_columns = [
        "retrieval_title_hit_at_k",
        "ground_truth_match",
        "groundedness",
        "citation_validity",
    ]
    metric_means = results[metric_columns].mean().dropna()
    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(
        metric_means.index.str.replace("_", " ").str.title(),
        metric_means.values,
        color=["#5a4b9c", "#2d9c8a", "#e5a640", "#3d83b8"],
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
