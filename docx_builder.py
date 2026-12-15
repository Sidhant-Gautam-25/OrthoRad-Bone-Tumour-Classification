"""
docx_builder.py
Pure-Python Office Open XML (.docx) generator supporting headings, paragraphs,
tables, and embedded PNG figures (zero external python-docx dependency).
"""
import struct
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape


def _png_size(png_path: Path):
    data = png_path.read_bytes()
    w, h = struct.unpack(">II", data[16:24])
    return w, h


class SimpleDocx:
    def __init__(self, title: str = "Document"):
        self.title = title
        self.blocks = []
        self.images = []  # (rId, filename, path, w_emu, h_emu)

    def add_title(self, text: str):
        self.blocks.append(("title", text))

    def add_subtitle(self, text: str):
        self.blocks.append(("subtitle", text))

    def add_heading(self, text: str, level: int = 1):
        self.blocks.append((f"h{level}", text))

    def add_paragraph(self, text: str, bold_prefix: str = ""):
        self.blocks.append(("p", (bold_prefix, text)))

    def add_equation(self, text: str):
        self.blocks.append(("eq", text))

    def add_table(self, headers: list, rows: list):
        self.blocks.append(("table", (headers, rows)))

    def add_image(self, img_path: Path, caption: str = "", width_in: float = 6.2):
        r_id = f"rIdImg{len(self.images) + 10}"
        w_px, h_px = _png_size(img_path)
        w_emu = int(width_in * 914400)
        h_emu = int(w_emu * (h_px / max(w_px, 1)))
        fname = f"image{len(self.images) + 1}.png"
        self.images.append((r_id, fname, img_path, w_emu, h_emu))
        self.blocks.append(("img", (r_id, fname, w_emu, h_emu, caption)))

    def _p_xml(self, inner_xml: str, style: str = "", align: str = "", space_after: int = 100) -> str:
        ppr = [f'<w:spacing w:after="{space_after}"/>']
        if style:
            ppr.append(f'<w:pStyle w:val="{style}"/>')
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{inner_xml}</w:p>"

    def _r_xml(self, text: str, bold: bool = False, italic: bool = False, size_pt: float = 10.5, color: str = "111111") -> str:
        sz = int(size_pt * 2)
        rpr = [f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/><w:color w:val="{color}"/>']
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'

    def save(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body_parts = []
        img_counter = 1
        for kind, payload in self.blocks:
            if kind == "title":
                body_parts.append(self._p_xml(self._r_xml(payload, bold=True, size_pt=16, color="0F172A"), align="center", space_after=80))
            elif kind == "subtitle":
                body_parts.append(self._p_xml(self._r_xml(payload, italic=True, size_pt=10, color="334155"), align="center", space_after=140))
            elif kind == "h1":
                body_parts.append(self._p_xml(self._r_xml(payload, bold=True, size_pt=12.5, color="1E3A8A"), space_after=80))
            elif kind == "h2":
                body_parts.append(self._p_xml(self._r_xml(payload, bold=True, size_pt=11, color="1E293B"), space_after=60))
            elif kind == "h3":
                body_parts.append(self._p_xml(self._r_xml(payload, bold=True, italic=True, size_pt=10.5, color="334155"), space_after=40))
            elif kind == "p":
                bp, txt = payload
                runs = (self._r_xml(bp, bold=True, size_pt=10) if bp else "") + self._r_xml(txt, size_pt=10)
                body_parts.append(self._p_xml(runs, align="both", space_after=90))
            elif kind == "eq":
                body_parts.append(self._p_xml(self._r_xml(payload, italic=True, size_pt=10), align="center", space_after=90))
            elif kind == "table":
                headers, rows = payload
                t_rows = []
                # Header row
                hdr_cells = []
                for h in headers:
                    hdr_cells.append(
                        f'<w:tc><w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="1E3A8A"/></w:tcPr>'
                        f'{self._p_xml(self._r_xml(str(h), bold=True, size_pt=9, color="FFFFFF"), space_after=20)}</w:tc>'
                    )
                t_rows.append(f"<w:tr>{''.join(hdr_cells)}</w:tr>")
                for r in rows:
                    cells = []
                    for val in r:
                        cells.append(
                            f'<w:tc>{self._p_xml(self._r_xml(str(val), size_pt=8.8), space_after=20)}</w:tc>'
                        )
                    t_rows.append(f"<w:tr>{''.join(cells)}</w:tr>")
                tbl_xml = (
                    '<w:tbl><w:tblPr>'
                    '<w:tblW w:w="9360" w:type="dxa"/>'
                    '<w:tblBorders>'
                    '<w:top w:val="single" w:sz="6" w:color="334155"/>'
                    '<w:bottom w:val="single" w:sz="6" w:color="334155"/>'
                    '<w:insideH w:val="single" w:sz="4" w:color="CBD5E1"/>'
                    '</w:tblBorders></w:tblPr>'
                    f'{"".join(t_rows)}</w:tbl>'
                )
                body_parts.append(tbl_xml)
                body_parts.append(self._p_xml(self._r_xml("", size_pt=4), space_after=40))
            elif kind == "img":
                r_id, fname, w_emu, h_emu, cap = payload
                drawing = (
                    f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
                    f'<wp:extent cx="{w_emu}" cy="{h_emu}"/>'
                    f'<wp:docPr id="{img_counter}" name="{fname}"/>'
                    f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                    f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                    f'<pic:nvPicPr><pic:cNvPr id="{img_counter}" name="{fname}"/><pic:cNvPicPr/></pic:nvPicPr>'
                    f'<pic:blipFill><a:blip r:embed="{r_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                    f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{w_emu}" cy="{h_emu}"/></a:xfrm>'
                    f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
                    f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
                )
                img_counter += 1
                body_parts.append(self._p_xml(drawing, align="center", space_after=40))
                if cap:
                    body_parts.append(self._p_xml(self._r_xml(cap, italic=True, size_pt=8.8, color="334155"), align="center", space_after=110))

        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            f'<w:body>{"".join(body_parts)}'
            '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080"/></w:sectPr>'
            '</w:body></w:document>'
        )

        rels_items = [
            f'<Relationship Id="{r_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{fname}"/>'
            for r_id, fname, _, _, _ in self.images
        ]
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels_items)}</Relationships>'
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>'
        )
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>'
        )

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", root_rels)
            z.writestr("word/document.xml", doc_xml)
            z.writestr("word/_rels/document.xml.rels", doc_rels)
            for _, fname, p, _, _ in self.images:
                z.write(p, f"word/media/{fname}")
        return out_path
