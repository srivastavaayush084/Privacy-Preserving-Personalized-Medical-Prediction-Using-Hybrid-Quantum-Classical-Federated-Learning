import fitz
import os

pdf_path = "IEEE_Research_Paper_FINAL.pdf"
doc = fitz.open(pdf_path)
print(f"Total PDF pages: {len(doc)}")

output_dir = "rendered_pages"
os.makedirs(output_dir, exist_ok=True)

# Remove any obsolete pages
for f in os.listdir(output_dir):
    if f.endswith('.png') and f not in [f"page_{i}.png" for i in range(1, len(doc) + 1)]:
        os.remove(os.path.join(output_dir, f))
        print("Removed obsolete render:", f)

for i in range(len(doc)):
    page = doc[i]
    zoom = 300 / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    out_path = os.path.join(output_dir, f"page_{i+1}.png")
    pix.save(out_path)
    print(f"Rendered page {i+1} ({pix.width}x{pix.height}) to {out_path}")

doc.close()
