"""Generate 4 concise 1-page sample policy PDFs into sample_docs/."""
from pathlib import Path

from fpdf import FPDF

OUT_DIR = Path("sample_docs")

DOCS = {
    "attendance_rules.pdf": {
        "title": "Attendance Rules",
        "sections": [
            (
                "Section 1: Minimum Attendance",
                "Every student must maintain a minimum of 75% attendance in each "
                "course across the semester. Attendance is calculated as classes "
                "attended divided by total classes held.",
            ),
            (
                "Section 2: Medical Condonation",
                "Students with attendance between 65%-74% are allowed to continue "
                "if they submit a medical certificate approved by the Dean. "
                "Certificates must be submitted within 7 days of resuming classes.",
            ),
        ],
    },
    "exam_guidelines.pdf": {
        "title": "Examination Guidelines",
        "sections": [
            (
                "Section 1: Hall Ticket Rules",
                "Hall tickets are mandatory for entry to the examination hall. "
                "Students must carry a valid college ID along with the hall ticket. "
                "Hall tickets are issued at least 3 days before the first exam.",
            ),
            (
                "Section 2: Eligibility and Attendance",
                "Strict 75% attendance is required to appear for examinations. "
                "NO medical exceptions or condonation will be granted under any "
                "circumstances. Students below 75% will not be issued a hall ticket.",
            ),
        ],
    },
    "fee_structure.pdf": {
        "title": "Fee Structure",
        "sections": [
            (
                "Section 1: Tuition Deadlines",
                "Tuition fees are payable in two installments. The first installment "
                "is due by July 15 and the second installment by January 15 of each "
                "academic year.",
            ),
            (
                "Section 2: Late Fee",
                "A late fee of INR 500 per week is charged on all overdue tuition "
                "payments, starting from the day after the deadline.",
            ),
        ],
    },
    "library_rules.pdf": {
        "title": "Library Rules",
        "sections": [
            (
                "Section 1: Borrowing Limits",
                "Each student may borrow a maximum of 4 books at a time for a "
                "period of 14 days. Reference books cannot be issued.",
            ),
            (
                "Section 2: Overdue Fines",
                "An overdue fine of INR 5 per day is charged for each book returned "
                "after the due date. Lost books must be replaced or paid for.",
            ),
        ],
    },
}


def build_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 9, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 7, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

    pdf.output(str(path))


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for filename, spec in DOCS.items():
        build_pdf(OUT_DIR / filename, spec["title"], spec["sections"])
        print(f"Created {OUT_DIR / filename}")


if __name__ == "__main__":
    main()