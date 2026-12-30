# arXiv preprint source

`main.tex` mirrors the results in the repository README; every number comes from the same
campaign reports. Build with `make` (pdflatex + bibtex), and run `make arxiv` for the upload tarball.

Before submitting:
- Check the Continuum author list in `refs.bib`; it is abbreviated.
- If E7/E8 (`slurm/campaign_followup.sh`) have finished, add their results and update the
  limitations section.
- Get the PI's approval for the data-availability wording.
- Category: cs.DC (distributed computing); cross-list cs.LG.
