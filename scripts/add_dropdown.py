"""Add an emotion dropdown to a labelling sheet (and make the text column readable).

  python scripts/add_dropdown.py                                   # CS1QA sheet (default)
  python scripts/add_dropdown.py results/synthetic_validation/sheet_author.xlsx
Close the file in Excel before running.
"""
import sys

import _path  # noqa: F401
from _path import ROOT
from openpyxl import load_workbook
from openpyxl.styles import Alignment
from openpyxl.worksheet.datavalidation import DataValidation

from harp_edu.labels import EMOTIONS

path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "results/annotation/cs1qa_sample_sheet.xlsx")
wb = load_workbook(path)
ws = wb.active
headers = [c.value for c in ws[1]]
text_col = headers.index("text") + 1
label_col = headers.index("label") + 1
text_letter = ws.cell(1, text_col).column_letter
label_letter = ws.cell(1, label_col).column_letter
dv = DataValidation(type="list", formula1='"' + ",".join(EMOTIONS) + '"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"{label_letter}2:{label_letter}{ws.max_row}")
ws.column_dimensions[text_letter].width = 90
ws.column_dimensions[label_letter].width = 14
for row in ws.iter_rows(min_row=2, min_col=text_col, max_col=text_col):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "A2"
wb.save(path)
print(f"Dropdown added to column {label_letter} ({ws.max_row - 1} rows) in {path}")