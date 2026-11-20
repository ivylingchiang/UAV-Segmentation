# Build report.pdf with XeLaTeX + BibTeX
MAIN   := main
LATEX  := xelatex -interaction=nonstopmode -halt-on-error -file-line-error

.PHONY: all clean todo

all: report.pdf

report.pdf: $(MAIN).tex preamble.tex references.bib $(wildcard sections/*.tex) $(wildcard figures/*)
	$(LATEX) $(MAIN) > /dev/null
	bibtex $(MAIN) > /dev/null
	$(LATEX) $(MAIN) > /dev/null
	$(LATEX) $(MAIN) | grep -E "Warning|Error" || true
	cp $(MAIN).pdf report.pdf

# List remaining \todo markers
todo:
	@grep -n '\\todo{' $(MAIN).tex sections/*.tex || echo "No TODO left."

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc $(MAIN).pdf
