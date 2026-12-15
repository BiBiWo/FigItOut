"""Process local user papers and compare region/full-page vision reads.

Regions are an explicit, reviewable sample manifest, not automatic layout detection.
Raw texts, words, rendered images and model outputs stay in the local output folder.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import time
from pathlib import Path

from corecoder.rag.config import ResearchConfig, configuration
from corecoder.rag.evaluation import fingerprint, write_json
from examples.research.pdf_probe import ask_vision, parse_vision_json, render_region


def source_path(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix.lower() != ".pdf" or not path.is_file():
        raise ValueError("Sample source must be an existing PDF inside the input directory")
    return path


def table_flags(rows: list[list[str | None]]) -> list[str]:
    if not rows:
        return ["empty"]
    flags = []
    if len(rows) < 2:
        flags.append("less_than_two_rows")
    if max(map(len, rows)) < 2:
        flags.append("single_column")
    if len({len(row) for row in rows}) > 1:
        flags.append("uneven_rows")
    return flags


def inspect_papers(root: Path, output: Path) -> dict:
    import hashlib

    import pdfplumber

    inventory = []
    for path in sorted(root.glob("*.pdf")):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        directory = output / "native" / sha[:12]
        directory.mkdir(parents=True, exist_ok=True)
        record = {"file": str(path), "sha256": sha, "bytes": path.stat().st_size, "pages": []}
        with pdfplumber.open(path) as document:
            record["metadata_title"] = (document.metadata or {}).get("Title", "")
            for number, page in enumerate(document.pages, 1):
                text = page.extract_text() or ""
                (directory / f"page_{number}.txt").write_text(text, encoding="utf-8")
                words = [{k: word[k] for k in ("text", "x0", "top", "x1", "bottom")} for word in page.extract_words()]
                write_json(directory / f"page_{number}.words.json", words)
                record["pages"].append(
                    {
                        "page": number,
                        "width": page.width,
                        "height": page.height,
                        "text_chars": len(text),
                        "images": len(page.images),
                        "vectors": len(page.lines) + len(page.curves) + len(page.rects),
                    }
                )
                page.close()
        inventory.append(record)
    result = {
        "papers": inventory,
        "total_papers": len(inventory),
        "total_pages": sum(len(p["pages"]) for p in inventory),
        "source_modified": False,
    }
    write_json(output / "native_inventory.json", result)
    return result


def local_tables(pdf: Path, page_number: int, bbox: list[float] | None) -> dict:
    import pdfplumber

    results = {}
    with pdfplumber.open(pdf) as document:
        page = document.pages[page_number - 1]
        area = page.crop(bbox) if bbox else page
        for name, settings in [("lines", {}), ("text", {"vertical_strategy": "text", "horizontal_strategy": "text"})]:
            candidates = area.find_tables(settings)
            rows = []
            for number, candidate in enumerate(candidates):
                cells = candidate.extract()
                rows.append(
                    {
                        "bbox": list(candidate.bbox),
                        "rows": cells,
                        "flags": table_flags(cells),
                        "requires_review": True,
                        "candidate": number,
                    }
                )
            results[name] = rows
        results["native_region_text"] = area.extract_text() or ""
    return results


def write_browser(output: Path, rows: list[dict]) -> None:
    blocks = [
        "<!doctype html><meta charset='utf-8'><title>论文图表处理对照</title>",
        "<style>body{font:16px sans-serif;max-width:1100px;margin:32px auto}img{max-width:100%;max-height:650px}pre{white-space:pre-wrap;background:#f4f4f4;padding:16px}section{border-bottom:1px solid #ccc;padding:20px}</style>",
        "<h1>论文图表处理对照</h1><p>原文页号与人工选定区域。模型输出未经全量核验，不直接作为论文事实。</p>",
    ]
    for row in rows:
        title = html.escape(f"{row['id']} — {row['file']}，第{row['page']}页")
        relative = Path(row["render"]["image"]).relative_to(output).as_posix()
        answer = row.get("vision", {}).get("answer", "未调用视觉接口")
        review = html.escape(json.dumps(row.get("review", "未核验"), ensure_ascii=False, indent=2))
        tables = " ".join(
            f"<a href='{html.escape(path.relative_to(output).as_posix(), quote=True)}'>{html.escape(path.name)}</a>"
            for path in Path(row["render"]["image"]).parent.glob(f"{row['id']}.*.csv")
        )
        blocks.append(
            f"<section><h2>{title}</h2><p>bbox: {html.escape(str(row['render']['bbox']))}</p>"
            f"<img alt='{title}' src='{html.escape(relative, quote=True)}'><p>{tables}</p>"
            f"<h3>助手核对记录</h3><pre>{review}</pre><h3>未经修改的模型回答</h3>"
            f"<pre>{html.escape(answer)}</pre></section>"
        )
    (output / "index.html").write_text("\n".join(blocks), encoding="utf-8")


def process_cases(
    root: Path, output: Path, cases: list[dict], config=None, model="qwen", max_calls=16, retry_failed=False, pause_seconds=1
) -> dict:
    if max_calls < 0 or pause_seconds < 0:
        raise ValueError("Request and pause limits must be nonnegative")
    (output / "assets").mkdir(parents=True, exist_ok=True)
    (output / "vision").mkdir(exist_ok=True)
    rows, calls, cache_hits = [], 0, 0
    for case in cases:
        identifier = case["id"]
        if not identifier or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in identifier):
            raise ValueError("Sample ID must be filename-safe")
        pdf = source_path(root, case["file"])
        row = dict(case)
        row["render"] = render_region(pdf, case["page"], case.get("bbox"), output / "assets" / f"{identifier}.png")
        if case["kind"] == "table":
            row["local"] = local_tables(pdf, case["page"], case.get("bbox"))
            for strategy, candidates in row["local"].items():
                if not isinstance(candidates, list):
                    continue
                for candidate in candidates:
                    with (output / "assets" / f"{identifier}.{strategy}.{candidate['candidate']}.csv").open(
                        "w", encoding="utf-8", newline=""
                    ) as stream:
                        csv.writer(stream).writerows(candidate["rows"])
        # shortcut: cache assumes one provider per output folder; use another folder when switching endpoints.
        key = fingerprint(
            {
                "source_sha256": row["render"]["pdf_sha256"],
                "case": case,
                "model": model,
                "max_tokens": 1200,
                "adapter": "pdf-probe-v1",
            }
        )
        cached_path = output / "vision" / f"{identifier}.json"
        cached = json.loads(cached_path.read_text()) if cached_path.exists() else None
        if cached and cached.get("cache_key") == key and (cached["status"] == "returned" or not retry_failed):
            row["vision"] = cached
            cache_hits += 1
        elif config is not None and calls < max_calls:
            if calls:
                time.sleep(pause_seconds)
            calls += 1
            observation = ask_vision(row["render"]["image"], config, model, case["question"], timeout=60)
            observation["cache_key"] = key
            if observation["status"] == "returned":
                try:
                    observation["parsed"] = parse_vision_json(observation["answer"])
                except (ValueError, TypeError):
                    observation["parse_error"] = True
            write_json(cached_path, observation)
            row["vision"] = observation
        rows.append(row)
        write_json(
            output / "results.json",
            {
                "rows": rows,
                "new_requests": calls,
                "cache_hits": cache_hits,
                "complete": len(rows) == len(cases),
                "integrated_into_rag": False,
            },
        )
        write_browser(output, rows)
        print(
            json.dumps(
                {"sample": identifier, "new_requests": calls, "vision_status": row.get("vision", {}).get("status", "not_called")}
            ),
            flush=True,
        )
    return {
        "rows": rows,
        "new_requests": calls,
        "cache_hits": cache_hits,
        "complete": len(rows) == len(cases),
        "integrated_into_rag": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("article_pdfs"))
    parser.add_argument("--output", type=Path, default=Path(".evidencedesk/article_processing"))
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--shell-config", type=Path)
    parser.add_argument("--model", default="qwen")
    parser.add_argument("--max-calls", type=int, default=16)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--skip-inventory", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.skip_inventory:
        inspect_papers(args.input, args.output)
    config = ResearchConfig.from_values(configuration(args.shell_config), args.model) if args.vision else None
    process_cases(
        args.input, args.output, json.loads(args.cases.read_text()), config, args.model, args.max_calls, args.retry_failed
    )


if __name__ == "__main__":
    main()
