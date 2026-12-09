"""Generate a realistic 4-page HR Benefits & Onboarding PDF in tests/fixtures/docs/hr-benefits-and-onboarding.pdf.

Uses pure Python (no external PDF-writer dependency) so pypdf parses real multi-page
PDF objects with accurate page numbers (1, 2, 3, 4) for [source:page] citation testing.
"""

from pathlib import Path


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_multi_page_pdf(pages: list[list[str]], output_path: Path) -> None:
    """Write a minimal valid PDF 1.4 file with one page object per entry in `pages`."""
    objects: list[bytes] = []

    # Object 1: Catalog
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")

    # Placeholder Object 2: Pages (filled once page object IDs are known)
    objects.append(b"")

    # Object 3: Standard Type1 Helvetica Font
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_obj_ids: list[int] = []
    for lines in pages:
        content_ops = ["BT", "/F1 10 Tf", "45 755 Td", "13 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if idx == 0:
                content_ops.append(f"({escaped}) Tj")
            else:
                content_ops.append(f"T* ({escaped}) Tj")
        content_ops.append("ET")
        stream_bytes = "\n".join(content_ops).encode("latin-1")

        content_id = len(objects) + 1
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream"
        )

        page_id = len(objects) + 1
        page_obj_ids.append(page_id)
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("latin-1")
        )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[1] = f"<< /Type /Pages /Kids [ {kids_str} ] /Count {len(page_obj_ids)} >>".encode(
        "latin-1"
    )

    # Assemble PDF with exact byte offsets for xref table
    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("latin-1"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(buf))


def generate_default_pdf() -> Path:
    pages = [
        [
            "HR Benefits, Onboarding & Workplace Handbook - Page 1",
            "Section 1: Probation Milestones, Working Hours & Employment Classification",
            "",
            "1. 90-Day Probation & Onboarding Milestones:",
            "- All new full-time hires complete a 90-day onboarding probation period.",
            "- Structured check-ins occur at Day 30 (tool & team ramp), Day 60 (independent",
            "  delivery), and Day 90 (manager sign-off for confirmation).",
            "- During probation, full-time hires may use accrued sick leave and request WFH,",
            "  but paid annual leave carryover and 12-week parental leave apply post-probation.",
            "- New hires must complete compliance training, Okta MFA setup, laptop asset",
            "  registration, and health insurance dependent enrollment within 14 days of joining.",
            "",
            "2. Employment Classification (Full-Time, Interns & Contractors):",
            "- Full-time employees qualify for annual leave carryover, paid parental leave,",
            "  medical insurance, annual performance bonus, and the $1,000 learning stipend.",
            "- Interns and contractors are ineligible for paid annual leave carryover, annual",
            "  bonus, or parental leave; however, interns accrue 5 sick days and may request",
            "  up to 2 approved WFH days per week for university classes or academic exams.",
            "",
            "3. Core Working Hours & Flexible Arrival Window:",
            "- Core collaboration hours are 10:00 AM to 4:00 PM local time Monday to Friday.",
            "- Employees may flex daily shift start between 8:30 AM and 10:30 AM local time.",
        ],
        [
            "HR Benefits, Onboarding & Workplace Handbook - Page 2",
            "Section 2: Learning Stipend, WFH Equipment & Health Insurance",
            "",
            "4. Learning & Certification Stipend ($1,000 / Year):",
            "- Full-time employees receive an annual Learning & Certification Stipend of $1,000",
            "  for technical courses, industry conferences, books, or cloud/AI certifications.",
            "- Single learning purchases above $400 require prior Reporting Manager sign-off.",
            "- Unused learning stipend expires on December 31 and does not roll over.",
            "",
            "5. Home Office & WFH Equipment Reimbursement ($500 One-Time):",
            "- New full-time hires receive a one-time Home Office & WFH Equipment Reimbursement",
            "  of up to $500 for an ergonomic chair, external monitor, desk, or headset.",
            "- Valid itemized receipts must be uploaded within 30 days of purchase.",
            "- Employees leaving voluntarily within 6 months repay 100% of equipment claims.",
            "",
            "6. Comprehensive Medical Insurance & Wellness Program:",
            "- Company health insurance covers employee, spouse, and up to 2 dependent children",
            "  from Day 1 with an annual family coverage limit of $15,000 plus dental & vision.",
            "- Preventive annual health checkups are 100% covered with zero deductible.",
            "- Monthly wellness allowance of $50 covers gym memberships, yoga, or therapy apps.",
            "- Employee Assistance Program (EAP) includes 6 free confidential counseling sessions.",
        ],
        [
            "HR Benefits, Onboarding & Workplace Handbook - Page 3",
            "Section 3: Business Travel, Per Diem & Expense Reimbursement Policy",
            "",
            "7. Flights, Hotels & Ground Transport Caps:",
            "- Domestic flights and international trips under 6 hours book Economy class.",
            "- International flights of 8 hours or longer may upgrade to Premium Economy or",
            "  Business class only with advance written VP approval.",
            "- Hotel accommodation is capped at $200 per night in standard cities and $280 per",
            "  night in Tier-1 metro hubs (San Francisco, New York, London, Singapore, Bengaluru).",
            "- Airport rideshare, rail, and mileage at $0.67/mile are reimbursed with receipts.",
            "",
            "8. Meal Per Diem & Client Entertainment Rules:",
            "- Business travel meal per diem is capped at $60/day domestic and $90/day",
            "  international; alcohol is excluded from daily individual meal claims.",
            "- Team offsites and client dinners are budgeted up to $40 per attendee per quarter.",
            "",
            "9. Expense Submission SLA & Finance Approval Thresholds:",
            "- Expense reimbursement claims must be submitted within 30 days of purchase with",
            "  clear itemized tax receipts (credit card summary slips alone are rejected).",
            "- Standard claims under $500 settle within the next monthly payroll cycle; single",
            "  expense reports of $500 or more require secondary Finance Director approval.",
        ],
        [
            "HR Benefits, Onboarding & Workplace Handbook - Page 4",
            "Section 4: Performance Reviews, Referrals & Workplace Ethics",
            "",
            "10. Bi-Annual Performance Reviews & Promotion Eligibility:",
            "- Formal performance calibration runs twice yearly in June (mid-year) and December.",
            "- Employees must have at least 6 months tenure before the cycle cutoff to qualify",
            "  for annual merit salary adjustments (effective April 1) or promotion review.",
            "- Employees on a active Performance Improvement Plan (PIP) are ineligible for bonus.",
            "",
            "11. Employee Referral Bonus Program:",
            "- Full-time employees earn a referral bonus of $1,500 for Engineering, Data, AI,",
            "  and Product roles, or $750 for Finance, Sales Operations, Support, and HR roles.",
            "- Referral bonuses are paid 90 days after the new hire completes probation.",
            "- Hiring managers and HR recruiters are ineligible for referral bonuses on own reqs.",
            "",
            "12. Moonlighting, Confidentiality & Grievance Redressal:",
            "- External paid consulting or advisory work requires prior written HR and Legal",
            "  disclosure; using company laptops or codebases for external work is prohibited.",
            "- All workplace harassment or ethics grievances receive a formal HR acknowledgment",
            "  within 48 hours and are protected under a strict zero-retaliation policy.",
        ],
    ]
    out = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "docs" / "hr-benefits-and-onboarding.pdf"
    build_multi_page_pdf(pages, out)
    return out


if __name__ == "__main__":
    generated = generate_default_pdf()
    print(f"Generated sample PDF at {generated}")

