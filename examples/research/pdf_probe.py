"""Free local PDF rendering/table candidates, plus opt-in existing SJTU vision API.

Exploration only: does not ingest descriptions or release them as RAG evidence.
Install the project's [pdf] extra. Coordinates use PDF points from top-left.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

from corecoder.rag.pdf import render_region, validate_bbox


def inspect_region(pdf, page_number, bbox=None, columns=None):
    import pdfplumber

    with pdfplumber.open(pdf) as document:
        if not 1 <= page_number <= len(document.pages):
            raise ValueError("Page number is outside PDF")
        page = document.pages[page_number - 1]
        box = validate_bbox(bbox, page.width, page.height)
        region = page.crop(box)
        settings = {"vertical_strategy": "text", "horizontal_strategy": "text", "intersection_tolerance": 5}
        if columns:
            if len(columns) < 2 or list(columns) != sorted(set(columns)) or not all(box[0] <= c <= box[2] for c in columns):
                raise ValueError("Explicit columns must be sorted, unique and within bbox")
            settings.update(vertical_strategy="explicit", explicit_vertical_lines=list(columns), intersection_x_tolerance=12)
        return {
            "native_text": region.extract_text(),
            "embedded_images": len(region.images),
            "vector_paths": len(region.curves) + len(region.lines) + len(region.rects),
            "unverified_table_candidates": region.extract_tables(settings),
            "table_settings": settings,
            "requires_review": True,
        }


def parse_vision_json(answer):
    text = answer.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("Unclosed JSON fence")
        text = "\n".join(lines[1:-1])
    return json.loads(text)


def ask_vision(image_path, config, model, question, timeout=60):
    from openai import OpenAI

    payload = Path(image_path).read_bytes()
    if len(payload) > 4 * 1024 * 1024 or not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Vision probe requires a PNG smaller than 4 MiB")
    url = "data:image/png;base64," + base64.b64encode(payload).decode()
    started = time.monotonic()
    record = {
        "model": model,
        "prompt": question,
        "input_image": str(image_path),
        "human_reviewed": False,
        "price": "existing_SJTU_service_user_reports_no_charge",
        "description_is_verified_evidence": False,
    }
    try:
        with OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=timeout, max_retries=0) as client:
            response = client.chat.completions.create(
                model=model,
                max_tokens=1200,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
                        ],
                    }
                ],
            )
        record.update(
            status="returned",
            answer=response.choices[0].message.content,
            usage=response.usage.model_dump() if response.usage else None,
        )
        try:
            record["parsed"] = parse_vision_json(record["answer"])
        except (ValueError, TypeError):
            record["parse_error"] = True
    except Exception as exc:  # noqa: BLE001 - keep credentials/provider bodies out of reports
        record.update(status="failed", error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None))
    record["elapsed_seconds"] = time.monotonic() - started
    return record


def main():
    from corecoder.rag.config import ResearchConfig, configuration
    from corecoder.rag.evaluation import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--page", type=int, required=True)
    parser.add_argument("--bbox", type=float, nargs=4)
    parser.add_argument("--columns", type=float, nargs="+")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="Only when specified, send the rendered crop to the existing configured API")
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument(
        "--question",
        default="Transcribe visible labels, table headers/cells, and directed arrows as JSON. "
        "Separate observed pixels from inferred semantics; do not invent unreadable content.",
    )
    args = parser.parse_args()
    started = time.monotonic()
    result = render_region(args.pdf, args.page, args.bbox, args.image)
    result["local"] = inspect_region(args.pdf, args.page, args.bbox, args.columns)
    if args.model:
        config = ResearchConfig.from_values(configuration(args.shell_config), args.model)
        result["vision"] = ask_vision(args.image, config, args.model, args.question)
    result["elapsed_seconds"] = time.monotonic() - started
    result["integrated_into_rag"] = False
    write_json(args.output, result)
    print(
        json.dumps(
            {
                "report": str(args.output),
                "image": str(args.image),
                "page": args.page,
                "vision_status": result.get("vision", {}).get("status", "not_called"),
            }
        )
    )


if __name__ == "__main__":
    main()
