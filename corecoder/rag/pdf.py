"""Bounded source-PDF rendering shared by ingestion, vision tools and probes."""

from __future__ import annotations

import hashlib
import math
import uuid
from pathlib import Path


def validate_bbox(bbox, width, height):
    values = tuple(float(v) for v in bbox) if bbox is not None else (0.0, 0.0, float(width), float(height))
    if (
        len(values) != 4
        or not all(math.isfinite(v) for v in values)
        or not 0 <= values[0] < values[2] <= width
        or not 0 <= values[1] < values[3] <= height
    ):
        raise ValueError("bbox must be x0,y0,x1,y1 inside the page, measured from top-left")
    return values


def render_region(pdf, page_number, bbox, image_path):
    import pypdfium2 as pdfium

    pdf = Path(pdf)
    if pdf.stat().st_size > 20 * 1024 * 1024:
        raise ValueError("Exploration PDF limit is 20 MiB")
    with pdfium.PdfDocument(pdf) as document:
        if not 1 <= page_number <= len(document):
            raise ValueError("Page number is outside PDF")
        page = document[page_number - 1]
        try:
            width, height = page.get_size()
            box = validate_bbox(bbox, width, height)
            crop = (box[0], height - box[3], width - box[2], box[1])
            scale = min(3.0, math.sqrt(2_000_000 / ((box[2] - box[0]) * (box[3] - box[1]))))
            bitmap = page.render(scale=scale, crop=crop)
            try:
                image = bitmap.to_pil()
                try:
                    image_path = Path(image_path)
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = image_path.with_name(image_path.name + "." + uuid.uuid4().hex + ".tmp")
                    try:
                        image.save(temporary, format="PNG")
                        temporary.replace(image_path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    pixels = list(image.size)
                finally:
                    image.close()
            finally:
                bitmap.close()
        finally:
            page.close()
    checksum = hashlib.sha256(pdf.read_bytes()).hexdigest()
    element = f"{checksum[:16]}:p{page_number}:" + ",".join(f"{v:g}" for v in box)
    return {
        "element_id": element,
        "pdf_sha256": checksum,
        "page": page_number,
        "bbox": list(box),
        "coordinate_system": "PDF points; top-left origin",
        "image": str(image_path),
        "pixels": pixels,
        "scale": scale,
    }
