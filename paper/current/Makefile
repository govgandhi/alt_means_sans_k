LATEXMK ?= latexmk
LATEXFLAGS := -pdf -interaction=nonstopmode -halt-on-error -file-line-error
SOURCES := preamble.tex authors.tex references.bib

.PHONY: all supp watch monitor supp-monitor check clean

all: main.pdf

main.pdf: main.tex $(SOURCES)
	$(LATEXMK) $(LATEXFLAGS) main.tex

supp.pdf: supp.tex $(SOURCES)
	$(LATEXMK) $(LATEXFLAGS) supp.tex

supp: supp.pdf

watch: monitor

monitor:
	$(LATEXMK) $(LATEXFLAGS) -pvc main.tex

supp-monitor:
	$(LATEXMK) $(LATEXFLAGS) -pvc supp.tex

# compile into build-check/, leaving the files of a running monitor alone
check:
	$(LATEXMK) $(LATEXFLAGS) -outdir=build-check main.tex
	$(LATEXMK) $(LATEXFLAGS) -outdir=build-check supp.tex

clean:
	$(LATEXMK) -c main.tex supp.tex
	rm -rf build-check
