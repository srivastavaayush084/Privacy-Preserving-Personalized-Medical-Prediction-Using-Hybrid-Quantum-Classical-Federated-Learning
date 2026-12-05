import fitz

doc = fitz.open('IEEE_Research_Paper_FINAL.pdf')

for page_idx, page in enumerate(doc):
    print(f"\n==================== PAGE {page_idx + 1} ====================")
    rect = page.rect
    print(f"Page dimensions: width={rect.width}, height={rect.height}")
    
    # Text blocks
    blocks = page.get_text("blocks")
    print(f"Total blocks: {len(blocks)}")
    
    # Check for text outside normal margins
    # Standard margins: left >= 36pt (0.5in), right <= 576pt (8.0in), top >= 36pt, bottom <= 756pt
    overflow_blocks = []
    for b in blocks:
        x0, y0, x1, y1, text, block_no, block_type = b
        if x0 < 25 or x1 > 585 or y0 < 25 or y1 > 765:
            overflow_blocks.append((block_no, x0, y0, x1, y1, text[:30]))
    
    if overflow_blocks:
        print(f"WARNING: Potential margin overflow blocks on Page {page_idx+1}: {len(overflow_blocks)}")
        for ob in overflow_blocks:
            print("  ", ob)
    else:
        print(f"All {len(blocks)} blocks strictly within page bounds.")

    # Images on page
    images = page.get_images()
    print(f"Images on page: {len(images)}")
    for img in images:
        xref = img[0]
        base_img = doc.extract_image(xref)
        print(f"  Image xref={xref}, format={base_img['ext']}, size={base_img['width']}x{base_img['height']}")

doc.close()
