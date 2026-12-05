with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

idx = text.find('In the unconstrained non-private regime')
print(repr(text[idx:idx+800]))
