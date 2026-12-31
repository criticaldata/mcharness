# McHarness Manuscript (`docs/manuscript/`)

This directory contains the LaTeX source, `citation.doi.org`-verified BibTeX bibliography, build script, and compiled PDF for the `McHarness` manuscript:

> **McHarness: A Zero-Dependency Isolation, Interception, and Provenance Harness for Reproducible Large Language Model and Agent Evaluation**
>
> Renato Umeton, Sebastián Andrés Cajas Ordóñez, Kaan Alp Kara, Agastya Munnangi, Aldo Marzullo, Alessandro Marzullo, Felipe Ocampo Osorio, Maximin Lange, and Leo Anthony Celi.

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

Every entry in `references.bib` is extracted directly from `citation.doi.org` (per repository rule 2 in `../../AGENTS.md`):

```bash
curl -s "https://citation.doi.org/format?doi=<DOI>&style=bibtex"
curl -s "https://citation.doi.org/format?doi=<DOI>&style=apa&lang=en-US"
```

Open-source software repositories without an assigned DOI (such as `Inspect AI`, `ControlArena`, `Verifiers`, `prime-rl`, `Harbor`, and `lm-evaluation-harness`) are linked directly in the text and comparison table via `\href{https://github.com/...}{...}`.

## Valency Hub Submission (`valency-cli`)

This folder includes `.hubignore` and `.gitignore` configured for [`valency-cli`](https://github.com/valency-oss/valency-cli) (`v0.4.0+`):

```bash
valency init docs/manuscript --questions --pdf main.pdf --json
valency submit docs/manuscript --dry-run --pdf main.pdf --json
valency submit docs/manuscript --pdf main.pdf --json --wait 90s
```

Co-authors with `To Be Filled (<Name>)` entries in Table 4 (CRediT-AI Attribution) should confirm their individual AI-mediation disclosures (`None` or `Assistance in <purpose> [<Model Name> <Version>, effort: <Level>]`), preferred institutional affiliation listings, and contact emails prior to final public DOI minting on Valency Hub.
