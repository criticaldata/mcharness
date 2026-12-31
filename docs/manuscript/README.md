# McHarness Manuscript (`docs/manuscript/`)

This directory contains the LaTeX source, `citation.doi.org`-verified BibTeX bibliography, build script, and compiled PDF for the `McHarness` manuscript:

> **McHarness: A Zero-Dependency Isolation, Interception, and Provenance Harness for Reproducible Large Language Model and Agent Evaluation**
>
> Renato Umeton\*, Sebastián Andrés Cajas Ordóñez, Kaan Alp Kara, Agastya Munnangi, Aldo Marzullo, Alessandro Marzullo, Felipe Ocampo Osorio, Maximin Lange, and Leo Anthony Celi\*.
>
> \*Correspondence and repository stewardship: `renato.umeton@stjude.org`, `lceli@mit.edu` (`https://github.com/criticaldata/mcharness`).

## Building the PDF

Requires a standard TeX Live distribution (`pdflatex` and `bibtex`):

```bash
cd docs/manuscript
./build.sh    # or: make
```

To remove intermediate build files while keeping `main.pdf`:

```bash
make clean
```

## Reference Verification Policy

Every entry in `references.bib` (30/30 entries) is extracted directly from `citation.doi.org` (per repository rule 2 in `../../AGENTS.md`):

```bash
curl -s "https://citation.doi.org/format?doi=<DOI>&style=bibtex"
curl -s "https://citation.doi.org/format?doi=<DOI>&style=apa&lang=en-US"
```

Open-source software repositories without an assigned DOI (such as `Inspect AI`, `ControlArena`, `Verifiers`, `prime-rl`, `Harbor`, and `lm-evaluation-harness`) are linked directly in the text and comparison table via `\href{https://github.com/...}{...}`.

## Valency Hub Submission (`valency-cli`)

This folder includes `.hubignore` and `.gitignore` configured for [`valency-cli`](https://github.com/valency-oss/valency-cli) (`v0.4.0+`):

```bash
valency init docs/manuscript --questions --tex main.tex --json
valency submit docs/manuscript --dry-run --pdf main.pdf --stale-pdf allow --json
valency submit docs/manuscript --pdf main.pdf --stale-pdf allow --json --wait 90s
```

Co-authors marked with a double-dagger footnote in Table 3 (CRediT-AI Attribution, in Acknowledgments) should confirm their individual off-repository AI-mediation disclosures (`None` or `Assistance in <purpose> [<Model Name> <Version>, effort: <Level>]`) prior to final public DOI minting on Valency Hub.
