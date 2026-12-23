.PHONY: submission arxiv clean
submission:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
arxiv:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -jobname=arxiv -pdflatex='pdflatex %O "\\def\\arxivversion{1}\\input{%S}"' main.tex
clean:
	latexmk -C
