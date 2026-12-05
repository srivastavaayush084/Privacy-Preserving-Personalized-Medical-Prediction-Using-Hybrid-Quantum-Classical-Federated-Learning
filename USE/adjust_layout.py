import re
import subprocess

with open('IEEE_Research_Paper_FINAL.tex', 'r', encoding='utf-8') as f:
    tex = f.read()

# Adjust figure heights slightly
# Fig 1: from 1.38in to 1.30in
tex = tex.replace('width=0.80\\textwidth,height=1.38in', 'width=0.78\\textwidth,height=1.28in')

# 1-column figures from 1.16in to 1.08in
tex = tex.replace('width=0.70\\columnwidth,height=1.16in', 'width=0.68\\columnwidth,height=1.06in')

# Also in the preamble, let's slightly tighten table arraystretch if needed, or check bibliography
# In thebibliography:
old_bib = r"""\renewenvironment{thebibliography}[1]{%
  \begin{oldthebibliography}{#1}%
    \footnotesize
    \setlength{\itemsep}{0pt plus 0.1pt}%
    \setlength{\parskip}{0pt}%
    \setlength{\parsep}{0pt}%
}{%
  \end{oldthebibliography}%
}"""

new_bib = r"""\renewenvironment{thebibliography}[1]{%
  \begin{oldthebibliography}{#1}%
    \footnotesize
    \setlength{\itemsep}{0pt plus 0.05pt}%
    \setlength{\parskip}{0pt}%
    \setlength{\parsep}{0pt}%
}{%
  \end{oldthebibliography}%
}"""
tex = tex.replace(old_bib, new_bib)

with open('IEEE_Research_Paper_FINAL.tex', 'w', encoding='utf-8') as f:
    f.write(tex)

print("Updated figure heights in IEEE_Research_Paper_FINAL.tex.")
