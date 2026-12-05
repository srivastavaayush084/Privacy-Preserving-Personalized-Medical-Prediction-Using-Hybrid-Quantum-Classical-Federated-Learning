import fitz

doc = fitz.open('IEEE_Research_Paper_FINAL.pdf')
for i, page in enumerate(doc):
    text = page.get_text()
    first_line = text.strip().split('\n')[0] if text.strip() else 'EMPTY'
    last_line = text.strip().split('\n')[-1] if text.strip() else 'EMPTY'
    print(f"Page {i+1}: length={len(text)} chars, lines={len(text.splitlines())} | First: {first_line[:40]}... | Last: {last_line[:40]}...")
