# thermo-fem

Pure-Rust finite element library for heat conduction and one-way coupled linear thermo-elasticity,
built for precision mechanical and optical assemblies. Correctness comes before breadth.

To continue development, use the `implement-milestone` skill.

## Read what the task needs

- `docs/ROADMAP.md`: milestones, gates, what is next
- `docs/ARCHITECTURE.md`: crates, modules, data contract, design rules and their reasons
- `docs/CONVENTIONS.md`: units, signs, node ordering, tensor notation. Read before touching physics or I/O
- `docs/VERIFICATION.md`: error norms, tolerances, test tiers, reference data
- `book/src/`: user documentation with theory and citations

## Commands

`just verify` is required before every commit (`check`, `test`, `book`). Others: `just test-full` (slow tests),
`just parity` (CalculiX), `just bib` (after editing references), `just tools` (install pinned tools).

Keep feedback fast: run independent checks in parallel, keep `just test` under a minute, and mark slower
tests `#[ignore = "slow: ..."]` so `just test-full` still runs them.

## Rules

- **Never loosen a tolerance, gate or reference to make a test pass.** Find the cause. If a gate itself is wrong,
  change it only with a source or derivation, and say so in the PR.
- **Expected values come from outside the implementation**: exact solutions, published benchmarks, CalculiX.
- **Never cite from memory.** Every reference passes `just bib`.
- **Pure Rust, permissive licences.** `cargo deny` enforces it. Justify every new dependency in the PR.
- **No planning references in shipped material.** Code, comments, CLI output, README and book describe behaviour,
  never milestones or backlog items (`just wording`).
- **The book states only what works.** A new capability updates `book/src/capabilities.md` in the same PR.
- **Dev docs describe the present.** Edit in place; no history or superseded decisions; history belongs in `CHANGELOG.md`. Keep a rejected option
  only when knowing why prevents repeating the mistake.
- No `unsafe`, no `unwrap` in library code, no panics on user input: return typed errors.
- Comments explain reasons, units and equations (cite the book chapter), not what the code does.

## Git

Work on a branch, open a PR, and squash-merge it yourself once CI is green and review findings are resolved.
Never push to `main` directly or force-push shared branches. A change that users notice adds to "Unreleased" in `CHANGELOG.md`.
Release only significant batches, by tag (`docs/ARCHITECTURE.md`, "Releases"); never run `cargo publish`.
