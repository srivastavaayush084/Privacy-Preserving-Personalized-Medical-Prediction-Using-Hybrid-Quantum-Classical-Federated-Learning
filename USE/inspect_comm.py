with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    text = f.read()

idx = text.find('The hybrid QNN contains 957 trainable parameters')
print(repr(text[idx:idx+800]))
