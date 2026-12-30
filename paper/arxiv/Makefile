# Build the preprint:  make        (needs pdflatex + bibtex, e.g. TeX Live; on CARC: module load texlive)
#                      make arxiv  (the source tarball arXiv expects: tex, bbl, figures)
main.pdf: main.tex refs.bib figures/headline.png
	pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
arxiv: main.pdf
	tar czf arxiv_source.tar.gz main.tex main.bbl refs.bib figures/
clean:
	rm -f *.aux *.bbl *.blg *.log *.out main.pdf arxiv_source.tar.gz
