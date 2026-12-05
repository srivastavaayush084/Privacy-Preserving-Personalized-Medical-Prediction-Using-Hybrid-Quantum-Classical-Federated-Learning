import fitz  # PyMuPDF
import os

pdf_path = "IEEE_Research_Paper_FINAL.pdf"
doc = fitz.open(pdf_path)
page_count = len(doc)
print(f"Total page count: {page_count}")

output_dir = "rendered_pages"
os.makedirs(output_dir, exist_ok=True)

# Render each page to 300 DPI image
for page_num in range(page_count):
    page = doc[page_num]
    # 300 DPI corresponds to zoom matrix of ~4.166 (300/72)
    zoom = 300 / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    out_file = os.path.join(output_dir, f"page_{page_num + 1}.png")
    pix.save(out_file)
    print(f"Saved {out_file} (dimensions: {pix.width}x{pix.height})")

doc.close()
