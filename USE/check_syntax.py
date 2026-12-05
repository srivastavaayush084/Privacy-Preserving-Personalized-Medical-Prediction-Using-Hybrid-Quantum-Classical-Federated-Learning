lines = open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8').readlines()

print("Lines 90-95:")
for i in range(89, 96):
    print(f"L{i+1}: {repr(lines[i])}")

# Check lines with odd number of $ signs (unbalanced math)
print("\nUnbalanced lines:")
for i, l in enumerate(lines, 1):
    # Count unescaped $ signs
    # Replace \$ with empty
    clean_l = l.replace(r'\$', '')
    if clean_l.count('$') % 2 != 0:
        print(f"Line {i} has {clean_l.count('$')} $ signs: {repr(l)}")
