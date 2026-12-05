with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    tex = f.read()

# Replace figure heights
# 1-column figures: from 1.06in to 0.98in
tex = tex.replace('height=1.06in', 'height=0.98in')

# Also Fig 1: from 1.28in to 1.22in
tex = tex.replace('height=1.28in', 'height=1.22in')

# Ensure the calibration paragraph has no awkward break
# Let's check text of calibration paragraph
with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(tex)

print("Updated figure heights to 0.98in and Fig 1 to 1.22in.")
