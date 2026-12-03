"""PDF report rendering helpers."""

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from model import FEATURES

FEATURE_LABELS = {
    "age": "Age (years)",
    "sex": "Sex code",
    "cp": "Chest pain type code",
    "trestbps": "Resting blood pressure",
    "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar flag",
    "restecg": "Resting ECG code",
    "thalach": "Maximum heart rate",
    "exang": "Exercise-induced angina flag",
    "oldpeak": "ST depression",
    "slope": "ST slope code",
    "ca": "Major vessels code",
    "thal": "Thalassemia code",
}


def create_prediction_report(
    user_name: str,
    features: dict[str, Any],
    result: dict[str, Any],
    explanation: dict[str, Any],
    created_at: str,
) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=48,
        leftMargin=48,
        topMargin=46,
        bottomMargin=48,
        title="Heart Disease Prediction - Educational Report",
        author="Heart Disease Prediction Using Explainable AI",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Heart Disease Prediction Using Explainable AI", styles["Title"]),
        Spacer(1, 8),
        Paragraph("Educational model report - not a medical diagnosis", styles["Heading2"]),
        Spacer(1, 8),
        Paragraph(f"Account: {escape(user_name)}", styles["BodyText"]),
        Paragraph(f"Prediction date (UTC): {created_at}", styles["BodyText"]),
        Paragraph(f"Model: {escape(str(result['model_name']))}", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("Model output", styles["Heading2"]),
        Paragraph(escape(str(result["label"])), styles["BodyText"]),
    ]
    probability = result.get("positive_probability")
    if probability is not None:
        story.append(
            Paragraph(
                f"Positive-class model score: {probability * 100:.1f}% "
                "(not a clinically calibrated probability).",
                styles["BodyText"],
            )
        )

    feature_rows = [["Input feature", "Submitted value"]]
    feature_rows.extend(
        [FEATURE_LABELS[feature], str(features[feature])] for feature in FEATURES
    )
    feature_table = Table(feature_rows, colWidths=[310, 160], repeatRows=1)
    feature_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2f8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#183b56")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d5e0e8")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([Spacer(1, 18), Paragraph("Input summary", styles["Heading2"]), feature_table])

    contribution_rows = [["Feature", "Value", "SHAP contribution"]]
    for item in explanation["contributions"][:5]:
        contribution_rows.append(
            [
                FEATURE_LABELS[item["feature"]],
                str(item["value"]),
                f"{item['contribution']:+.5f}",
            ]
        )
    contribution_table = Table(contribution_rows, colWidths=[230, 100, 140], repeatRows=1)
    contribution_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf2f8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d5e0e8")),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 18),
            Paragraph("Top SHAP contributions", styles["Heading2"]),
            Paragraph(
                f"Values are in {explanation['output']}. Positive contributions "
                "push toward the model's positive class; negative contributions "
                "push away. SHAP explains model behavior, not medical causation.",
                styles["BodyText"],
            ),
            Spacer(1, 8),
            _contribution_chart(explanation["contributions"][:5]),
            Spacer(1, 8),
            contribution_table,
            Spacer(1, 20),
            Paragraph(
                "<b>Medical disclaimer:</b> This report is generated for "
                "educational and research purposes only. This model has not "
                "been clinically validated and must not be used to diagnose, "
                "screen, treat, or guide healthcare decisions. Consult a "
                "qualified healthcare professional for medical concerns.",
                styles["BodyText"],
            ),
        ]
    )
    document.build(story)
    return buffer.getvalue()


def _contribution_chart(contributions: list[dict[str, Any]]) -> Drawing:
    width = 460
    chart = Drawing(width, max(80, 28 * len(contributions) + 22))
    center = 300
    chart.add(Line(center, 10, center, chart.height - 8, strokeColor=colors.HexColor("#9aabb8")))
    max_value = max((abs(item["contribution"]) for item in contributions), default=0) or 1
    for index, item in enumerate(contributions):
        y = chart.height - 23 - index * 27
        label = FEATURE_LABELS[item["feature"]][:31]
        value = float(item["contribution"])
        bar_width = min(130, abs(value) / max_value * 130)
        chart.add(String(0, y + 3, label, fontSize=8, fillColor=colors.HexColor("#43596b")))
        chart.add(
            Rect(
                center if value >= 0 else center - bar_width,
                y,
                bar_width,
                12,
                fillColor=colors.HexColor("#c44f5a" if value >= 0 else "#3979a8"),
                strokeColor=None,
            )
        )
        chart.add(
            String(
                center + bar_width + 4 if value >= 0 else center - bar_width - 35,
                y + 2,
                f"{value:+.3f}",
                fontSize=7,
                fillColor=colors.HexColor("#43596b"),
            )
        )
    return chart
