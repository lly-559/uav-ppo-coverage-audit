"""Embed the companion ZIP under its existing first-page LaTeX link.

Usage: python embed_code.py input.pdf uav-coursework-code.zip output.pdf
Add --verify-only to validate an existing output against both inputs.
Requires PyMuPDF. The other PDF links and the printed pages are preserved.
"""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import pymupdf


def code_link(document, archive_name):
    links = [
        link for link in document[0].get_links()
        if link.get("file") == archive_name or link.get("uri") == archive_name
    ]
    if len(links) != 1:
        raise ValueError(f"Expected one first-page link to {archive_name}, found {len(links)}")
    return links[0]


def embed(document, archive_name, data):
    anchor = code_link(document, archive_name)
    description = f"Save {archive_name} to obtain the paper's code and per-scene data."
    filename = pymupdf.get_pdf_str(archive_name)
    tooltip = pymupdf.get_pdf_str(description)
    stream_xref = document.embfile_add(archive_name, data, desc=description)
    document.xref_set_key(stream_xref, "Subtype", "/application#2Fzip")

    # Use the visible LaTeX anchor text as the annotation's appearance. An
    # empty form prevents a viewer's default paperclip icon covering the words.
    appearance = document.get_new_xref()
    document.update_object(appearance, "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources <<>> >>")
    document.update_stream(appearance, b"q Q")
    rect = document.xref_get_key(anchor["xref"], "Rect")[1]
    document.update_object(
        anchor["xref"],
        f"""<< /Type /Annot /Subtype /FileAttachment /Rect {rect}
                /P {document.page_xref(0)} 0 R /Name /Paperclip
                /Contents {tooltip} /NM (coursework-companion-code)
                /FS << /Type /Filespec /F {filename} /UF {filename} /Desc {tooltip}
                       /EF << /F {stream_xref} 0 R /UF {stream_xref} 0 R >> >>
                /AP << /N {appearance} 0 R >> >>""",
    )


def verify(source, result, archive_name, data):
    anchor = code_link(source, archive_name)
    if source.page_count != result.page_count:
        raise ValueError("Page count changed")
    if result.embfile_get(archive_name) != data:
        raise ValueError("The document attachment differs from the supplied ZIP")
    for name in source.embfile_names():
        if source.embfile_get(name) != result.embfile_get(name):
            raise ValueError(f"Existing attachment changed: {name}")

    first_page = result[0]
    attachments = [
        annotation for annotation in first_page.annots(types=[pymupdf.PDF_ANNOT_FILE_ATTACHMENT])
        if annotation.file_info["filename"] == archive_name
    ]
    if len(attachments) != 1 or attachments[0].get_file() != data:
        raise ValueError("The first-page attachment could not be extracted")
    if (attachments[0].rect - anchor["from"]).norm() > 0.05:
        raise ValueError("The attachment does not cover the original code anchor")

    unchanged_links = 0
    for index, (before, after) in enumerate(zip(source, result)):
        links = [link for link in before.get_links() if link["xref"] != anchor["xref"]]
        if links != after.get_links():
            raise ValueError(f"Other navigation links changed on page {index + 1}")
        unchanged_links += len(links)
        if before.get_text() != after.get_text():
            raise ValueError(f"Extracted text differs on page {index + 1}")
        if before.get_pixmap().samples != after.get_pixmap().samples:
            raise ValueError(f"Rendered page differs on page {index + 1}")
    return {
        "pages_verified": result.page_count,
        "other_links_preserved": unchanged_links,
        "attachment": archive_name,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "extraction_verified": ["document attachment list", "first-page file attachment"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pdf", type=Path)
    parser.add_argument("code_zip", type=Path)
    parser.add_argument("output_pdf", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.output_pdf.resolve() in (args.source_pdf.resolve(), args.code_zip.resolve()):
        parser.error("Output must differ from both input files")
    with zipfile.ZipFile(args.code_zip) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"ZIP checksum failure: {bad_member}")
    archive_name = args.code_zip.name
    data = args.code_zip.read_bytes()
    with pymupdf.open(args.source_pdf) as source:
        if args.verify_only:
            with pymupdf.open(args.output_pdf) as result:
                report = verify(source, result, archive_name, data)
        else:
            with tempfile.TemporaryDirectory(dir=args.output_pdf.parent) as work:
                candidate = Path(work, "embedded.pdf")
                with pymupdf.open(args.source_pdf) as editable:
                    embed(editable, archive_name, data)
                    editable.save(candidate)
                with pymupdf.open(candidate) as result:
                    report = verify(source, result, archive_name, data)
                os.replace(candidate, args.output_pdf)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
