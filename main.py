from fastapi import FastAPI, UploadFile, File, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import io
import math
from datetime import datetime

app = FastAPI(title="AttendSure Pro — Single Day Audit")
templates = Jinja2Templates(directory="templates")


# ---------- Helpers ----------
def normalize_status(value: str) -> str:
    s = str(value).strip().lower()
    if s in {"p", "present", "1", "yes", "y", "true"}:
        return "P"
    if s in {"a", "absent", "0", "no", "n", "false"}:
        return "A"
    if s.startswith("p"):
        return "P"
    if s.startswith("a"):
        return "A"
    return "U"


def safe_col(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns


def parse_time_col(series: pd.Series):
    # accepts "09:30" or "09:30:00" etc.
    return pd.to_datetime(series.astype(str), errors="coerce").dt.time


def clamp(x, lo=0, hi=100):
    return max(lo, min(hi, x))


def z_score(x, mean, std):
    if std is None or std == 0 or (isinstance(std, float) and math.isclose(std, 0.0)):
        return 0.0
    return (x - mean) / std


def pct(n, d):
    return 0.0 if d == 0 else (n / d) * 100.0


# ---------- Core analysis ----------
def single_day_audit(df: pd.DataFrame, audit_date: str):
    """
    Returns:
      - class_table: list[dict] per class group
      - faculty_table: list[dict]
      - overlaps: list[dict] temporal overlap violations (optional)
      - day_summary: dict (overall stats + risk)
      - chart_data: dict for frontend charts
    """
    # Required minimal columns
    required = {"student_id", "subject", "date", "status"}
    missing = required - set(df.columns)
    if missing:
        return None, f"Missing required columns: {sorted(list(missing))}"

    # Clean
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    df = df.dropna(subset=["date"])

    # Normalize status
    df["status_norm"] = df["status"].apply(normalize_status)
    df = df[df["status_norm"].isin(["P", "A"])]

    # Optional columns
    if not safe_col(df, "faculty_id"):
        df["faculty_id"] = "NA"
    if not safe_col(df, "section"):
        df["section"] = "NA"
    if not safe_col(df, "department"):
        df["department"] = "NA"

    # Filter one day
    try:
        day = pd.to_datetime(audit_date).date()
    except Exception:
        return None, "Invalid date. Use YYYY-MM-DD."

    day_df = df[df["date"] == day].copy()
    if day_df.empty:
        return None, f"No records found for {audit_date}. Check your CSV date format."

    # Define "class session" grouping key
    # You can customize later (e.g., include period_no)
    group_cols = ["department", "section", "subject", "faculty_id"]
    day_df["class_key"] = (
        day_df["department"].astype(str)
        + " | " + day_df["section"].astype(str)
        + " | " + day_df["subject"].astype(str)
        + " | " + day_df["faculty_id"].astype(str)
    )

    # --- Overall day stats ---
    total_marks = len(day_df)
    present_marks = int((day_df["status_norm"] == "P").sum())
    absent_marks = total_marks - present_marks
    overall_present_rate = pct(present_marks, total_marks)

    # --- Class-level attendance rates ---
    class_stats = (
        day_df.groupby(group_cols)
        .agg(
            total=("status_norm", "size"),
            present=("status_norm", lambda s: int((s == "P").sum())),
            students=("student_id", lambda s: s.nunique()),
        )
        .reset_index()
    )
    class_stats["present_rate"] = class_stats.apply(lambda r: pct(r["present"], r["total"]), axis=1)

    # Distribution stats for outlier detection (across classes that day)
    mean_rate = float(class_stats["present_rate"].mean()) if len(class_stats) else overall_present_rate
    std_rate = float(class_stats["present_rate"].std(ddof=0)) if len(class_stats) else 0.0

    class_stats["z"] = class_stats["present_rate"].apply(lambda x: z_score(x, mean_rate, std_rate))
    class_stats["abs_z"] = class_stats["z"].abs()

    # --- Department baseline (same day) ---
    dept_stats = (
        day_df.groupby("department")
        .agg(dept_total=("status_norm", "size"),
             dept_present=("status_norm", lambda s: int((s == "P").sum())))
        .reset_index()
    )
    dept_stats["dept_present_rate"] = dept_stats.apply(lambda r: pct(r["dept_present"], r["dept_total"]), axis=1)

    class_stats = class_stats.merge(dept_stats[["department", "dept_present_rate"]], on="department", how="left")
    class_stats["dept_delta"] = (class_stats["present_rate"] - class_stats["dept_present_rate"]).abs()

    # --- Faculty same-day deviation ---
    # For each faculty, compare their classes' present_rate within the day
    faculty_class = (
        class_stats.groupby("faculty_id")
        .agg(
            classes=("present_rate", "size"),
            fac_mean=("present_rate", "mean"),
            fac_std=("present_rate", lambda s: float(pd.Series(s).std(ddof=0)) if len(s) > 1 else 0.0),
        )
        .reset_index()
    )
    class_stats = class_stats.merge(faculty_class, on="faculty_id", how="left")
    class_stats["fac_z"] = class_stats.apply(lambda r: z_score(r["present_rate"], r["fac_mean"], r["fac_std"]), axis=1)
    class_stats["fac_abs_z"] = class_stats["fac_z"].abs()

    # --- Single-day risk scoring (professional style) ---
    # Signals used (single-day only):
    # 1) Class outlier intensity (abs z across classes)
    # 2) Department deviation magnitude
    # 3) Faculty within-day deviation
    #
    # Risk is computed per class, plus an overall day risk.

    def class_risk(row):
        # Scale signals into 0-100 contributions
        # - abs_z: 0.. (3+ is strong)
        outlier_score = clamp((row["abs_z"] / 3.0) * 100.0, 0, 100)
        dept_score = clamp((row["dept_delta"] / 30.0) * 100.0, 0, 100)  # 30% gap = strong
        fac_score = clamp((row["fac_abs_z"] / 2.5) * 100.0, 0, 100)     # 2.5 std dev = strong

        # Weighted sum
        # Outlier across classes: 45, Dept deviation: 30, Faculty deviation: 25
        return clamp(0.45 * outlier_score + 0.30 * dept_score + 0.25 * fac_score)

    class_stats["risk"] = class_stats.apply(class_risk, axis=1)

    # Severity label
    def severity(score):
        if score >= 81: return "Critical"
        if score >= 61: return "High"
        if score >= 31: return "Review"
        return "Normal"

    class_stats["severity"] = class_stats["risk"].apply(severity)

    # --- Faculty-level risk (aggregate) ---
    faculty_summary = (
        class_stats.groupby("faculty_id")
        .agg(
            classes=("risk", "size"),
            avg_risk=("risk", "mean"),
            max_risk=("risk", "max"),
        )
        .reset_index()
    )
    faculty_summary["severity"] = faculty_summary["max_risk"].apply(severity)

    # --- Optional: Temporal overlap violations (if schedule columns exist) ---
    overlaps = []
    if safe_col(day_df, "start_time") and safe_col(day_df, "end_time"):
        # Parse times
        tmp = day_df.copy()
        tmp["start_t"] = parse_time_col(tmp["start_time"])
        tmp["end_t"] = parse_time_col(tmp["end_time"])
        tmp = tmp.dropna(subset=["start_t", "end_t"])

        # Only check overlaps for students marked Present
        tmp = tmp[tmp["status_norm"] == "P"].copy()

        # Create a per-student list of intervals and check overlaps
        # Note: For a true timetable audit, you'd want a class_session_id too.
        for sid, g in tmp.groupby("student_id"):
            g = g.sort_values(["start_t", "end_t"])
            intervals = list(zip(
                g["start_t"].tolist(),
                g["end_t"].tolist(),
                g["subject"].astype(str).tolist(),
                g["faculty_id"].astype(str).tolist(),
                g["section"].astype(str).tolist(),
                g["department"].astype(str).tolist(),
            ))
            for i in range(len(intervals) - 1):
                s1, e1, sub1, f1, sec1, dep1 = intervals[i]
                s2, e2, sub2, f2, sec2, dep2 = intervals[i + 1]
                # overlap if next starts before current ends
                if s2 < e1:
                    overlaps.append({
                        "student_id": str(sid),
                        "a_subject": sub1, "a_start": str(s1), "a_end": str(e1),
                        "b_subject": sub2, "b_start": str(s2), "b_end": str(e2),
                        "note": "Overlapping present marks"
                    })

    # --- Overall day risk (aggregate) ---
    # Use weighted mix:
    # - fraction of classes with High/Critical
    # - mean class risk
    # - std dev of class present rates (weird days often have spikes)
    high_frac = pct(int((class_stats["severity"].isin(["High", "Critical"])).sum()), len(class_stats))
    mean_risk = float(class_stats["risk"].mean()) if len(class_stats) else 0.0
    spread_score = clamp((std_rate / 20.0) * 100.0)  # 20% std dev is big

    day_risk = clamp(0.45 * mean_risk + 0.35 * high_frac + 0.20 * spread_score)
    day_sev = severity(day_risk)

    # Prepare tables for UI
    class_stats = class_stats.sort_values(["risk", "present_rate"], ascending=[False, False])

    class_table = []
    for _, r in class_stats.iterrows():
        class_table.append({
            "department": str(r["department"]),
            "section": str(r["section"]),
            "subject": str(r["subject"]),
            "faculty_id": str(r["faculty_id"]),
            "students": int(r["students"]),
            "present": int(r["present"]),
            "total": int(r["total"]),
            "present_rate": round(float(r["present_rate"]), 1),
            "dept_present_rate": round(float(r["dept_present_rate"]), 1),
            "dept_delta": round(float(r["dept_delta"]), 1),
            "risk": round(float(r["risk"]), 1),
            "severity": str(r["severity"]),
        })

    faculty_summary = faculty_summary.sort_values(["max_risk", "avg_risk"], ascending=[False, False])
    faculty_table = []
    for _, r in faculty_summary.iterrows():
        faculty_table.append({
            "faculty_id": str(r["faculty_id"]),
            "classes": int(r["classes"]),
            "avg_risk": round(float(r["avg_risk"]), 1),
            "max_risk": round(float(r["max_risk"]), 1),
            "severity": str(r["severity"]),
        })

    # Chart data (top 10 risky classes)
    top = class_stats.head(10)
    chart_data = {
        "labels": [f"{row['subject']} ({row['section']})" for _, row in top.iterrows()],
        "risk": [round(float(x), 1) for x in top["risk"].tolist()],
        "present_rate": [round(float(x), 1) for x in top["present_rate"].tolist()],
        "dept_rate": [round(float(x), 1) for x in top["dept_present_rate"].tolist()],
    }

    day_summary = {
        "audit_date": audit_date,
        "total_marks": total_marks,
        "present_marks": present_marks,
        "absent_marks": absent_marks,
        "overall_present_rate": round(overall_present_rate, 1),
        "classes_count": int(len(class_stats)),
        "mean_class_rate": round(mean_rate, 1),
        "std_class_rate": round(std_rate, 2),
        "day_risk": round(day_risk, 1),
        "day_severity": day_sev,
        "overlaps_count": len(overlaps),
    }

    return {
        "class_table": class_table,
        "faculty_table": faculty_table,
        "overlaps": overlaps[:200],  # cap display
        "day_summary": day_summary,
        "chart_data": chart_data,
        "dept_stats": dept_stats.to_dict(orient="records"),
    }, None


# ---------- Routes ----------
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    audit_date: str = Form(...),
):
    content = await file.read()

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        return templates.TemplateResponse(
            "results.html",
            {
                "request": request,
                "error": f"Could not read CSV. Details: {e}",
                "result": None,
            },
        )

    result, error = single_day_audit(df, audit_date)
    return templates.TemplateResponse(
        "results.html",
        {
            "request": request,
            "error": error,
            "result": result,
        },
    )

