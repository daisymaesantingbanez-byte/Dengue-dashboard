"""
rules.py
Alert levels and recommended actions (Figure 5 - Decision Support).
The actions are suggestions only. Final decisions belong to the
Municipal Health Office, the MDRRMC and the Mayor.
"""
import math

LEVELS = ["Normal", "Watch", "Alert", "Epidemic"]

COLORS = {
    "Normal": "#2e7d32",
    "Watch": "#f9a825",
    "Alert": "#ef6c00",
    "Epidemic": "#c62828",
}

ACTIONS = {
    "Normal": [
        "Keep the weekly case count and rainfall record up to date.",
        "Continue regular information campaigns (4S: Search and destroy, Self-protection, Seek early consultation, Support safe fogging only when needed).",
        "Check that clean-up drive schedules for the next month are ready.",
    ],
    "Watch": [
        "Tell barangay health workers to check for stagnant water and breeding sites.",
        "Schedule a clean-up drive in the barangays with the highest case rate.",
        "Check stock of test kits, IV fluids and paracetamol at the Rural Health Unit.",
    ],
    "Alert": [
        "Hold clean-up drives and search and destroy activities in priority barangays this week.",
        "Do house-to-house information drives about early signs and when to go to the clinic.",
        "Prepare extra staff and a referral plan for severe cases.",
        "Send a short report to the Provincial Health Office.",
    ],
    "Epidemic": [
        "Call a meeting of the MDRRMC and the Municipal Health Office right away.",
        "Do targeted fogging only in barangays with clustered cases, as advised by the health office.",
        "Open extra consultation hours and prepare beds and referral transport.",
        "Coordinate daily with the Provincial Health Office and DOH-CHD Caraga.",
        "Ask the Mayor about emergency supplies and funds.",
    ],
}


def level_from_z(z, thr=1.5):
    """Turn a z-score into an alert level.
    Watch = half of the threshold, Alert = the threshold, Epidemic = twice the threshold."""
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "Normal"
    if z >= 2 * thr:
        return "Epidemic"
    if z >= thr:
        return "Alert"
    if z >= thr / 2:
        return "Watch"
    return "Normal"


def badge_html(level, note=""):
    color = COLORS.get(level, "#555")
    text = "#000" if level == "Watch" else "#fff"
    small = f"<div style='font-size:11px;color:#888;margin-top:2px'>{note}</div>" if note else ""
    return (
        "<div style='font-size:12px;color:#888;margin-bottom:2px'>Current alert level</div>"
        f"<div style='background:{color};color:{text};padding:6px 12px;border-radius:8px;"
        f"font-weight:700;text-align:center'>{level.upper()}</div>{small}"
    )
