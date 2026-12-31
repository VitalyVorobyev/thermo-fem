---
name: literature
description: Find, verify and cite scientific sources for thermo-fem, and write or update theory in the mdBook. Use before choosing between numerical methods, when a book chapter needs a source, when adding to book/src/references.bib, or when asked what the literature says.
---

# Literature

1. **Phrase the decision**: "which X, given Y constraint?". Check whether the book already answers it.
2. **Search.** For more than two or three sources use the `literature-scout` agent, one per independent question, in
   parallel. Prefer original papers and well-known textbooks over tutorials.
3. **Read** at least the abstract; for a method you will implement, read the algorithm section. Note preconditions:
   element type, dimension, smoothness, SPD.
4. **Cite.** Add the entry to `book/src/references.bib` with a DOI, or `eprint` for arXiv. Books and web pages without
   one need a `note` stating how they were checked. Cite in text with `{{#cite key}}`, which
   renders as "(Author Year)" with parentheses; write inline math as `$...$`. No `$` in titles. Run `just bib`, then `just book`.
5. **Write** in the relevant chapter: the problem, the options with trade-offs, what the library does and why, and
   limits. Separate what a source shows from our own reasoning. No planning references; describe a method as
   available only if `capabilities.md` lists it.
6. If the answer changes the design, update `docs/ARCHITECTURE.md` with the conclusion and the reason.
