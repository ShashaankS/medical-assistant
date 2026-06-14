import re
import pdfplumber


_SECTION_PATTERNS = [
    re.compile(r"^[A-Z][A-Z\s]{3,}$"),
    re.compile(r"^\d+(\.\d+)*[.\)]\s+\S"),
    re.compile(r"^[A-Z][.\)]\s+\S"),
    re.compile(r"^(I{1,3}|IV|V|VI{0,3}|IX|X)[.\)]\s+\S"),
    re.compile(r"\b(Section|Table|Appendix|Chapter|Part)\b", re.IGNORECASE),
]


def _is_section_header(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    for pattern in _SECTION_PATTERNS:
        if pattern.search(stripped):
            return True
    return False


def parse_pdf(path: str) -> list[dict]:
    pages = []
    current_section = "Introduction"

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            lines = text.splitlines()

            for line in lines:
                if _is_section_header(line):
                    current_section = line.strip()
                    break

            pages.append({
                "page": page_num,
                "section": current_section,
                "text": text,
            })

    return pages
