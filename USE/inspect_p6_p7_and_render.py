import fitz
import os

doc = fitz.open('IEEE_Research_Paper_FINAL.pdf')
print(f"Total page count: {len(doc)}")

print("\n--- Bottom of Page 6 text ---")
lines6 = doc[5].get_text().strip().splitlines()
for l in lines6[-12:]:
    print("  P6:", l)

print("\n--- Top of Page 7 text ---")
lines7 = doc[6].get_text().strip().splitlines()
for l in lines7[:12]:
    print("  P7:", l)

# Render pages to rendered_pages/
os.makedirs('rendered_pages', exist_ok=True)
for page_num in range(len(doc)):
    page = doc[page_num]
    zoom = 300 / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat)
    out_file = os.path.join('rendered_pages', f"page_{page_num + 1}.png")
    pix.save(out_file)
    print(f"Saved {out_file}")

doc.close()
