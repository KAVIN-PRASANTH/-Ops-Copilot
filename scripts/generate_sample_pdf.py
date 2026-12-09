"""Generate a realistic 3-page technical PDF in data/docs/k8s-architecture-guide.pdf.

Uses pure Python (no external PDF-writer dependency) so pypdf parses real multi-page
PDF objects with accurate page numbers (1, 2, 3) for [source:page] citation testing.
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
        content_ops = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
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
            "Kubernetes Platform Architecture Guide - Page 1",
            "Service: vector-worker & payments-api Pod Sizing",
            "",
            "1. Pod OOMKill Prevention and Memory Limits:",
            "- Production vector-worker pods must specify requests.memory=1Gi and limits.memory=2Gi.",
            "- Set PYTHONMALLOC=malloc and worker concurrency to 2 processes per pod.",
            "- If a pod exceeds 85% RSS memory during PDF chunking, pause queue consumption",
            "  and emit a P2 alert so on-call can inspect oversized multi-hundred-page files.",
            "- Always verify pod restarts via kubectl describe pod before raising limits.",
        ],
        [
            "Kubernetes Platform Architecture Guide - Page 2",
            "Service: Horizontal Pod Autoscaler (HPA) & Connection Budgets",
            "",
            "2. Autoscaling and PostgreSQL Connection Caps:",
            "- payments-api HPA targets 65% CPU utilization with minReplicas=4 and maxReplicas=24.",
            "- Each payments-api pod is allocated max_pool_size=8 in psycopg/pgpool.",
            "- Never scale payments-api beyond 24 replicas without increasing PostgreSQL",
            "  max_connections above 300, otherwise pgpool saturation causes checkout p99 spikes.",
            "- Canary traffic starts at 10% weight for 10 minutes before promotion.",
        ],
        [
            "Kubernetes Platform Architecture Guide - Page 3",
            "Service: Redis Semantic Cache & Graceful Degradation",
            "",
            "3. Redis Caching and Circuit Breaking:",
            "- Redis stores exact query keys and 1536-dim embedding vectors with a 3600s TTL.",
            "- Semantic cache hits require cosine similarity >= 0.95 and non-mutating intent.",
            "- Write/mutating SQL tool queries MUST bypass Redis semantic cache completely.",
            "- If Redis fails health checks or times out (>50ms), the API circuit breaker",
            "  falls back transparently to live LangGraph + pgvector execution without failing requests.",
        ],
    ]
    out = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "docs" / "k8s-architecture-guide.pdf"
    build_multi_page_pdf(pages, out)
    return out


if __name__ == "__main__":
    generated = generate_default_pdf()
    print(f"Generated sample PDF at {generated}")

