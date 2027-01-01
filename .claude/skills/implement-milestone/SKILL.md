---
name: implement-milestone
description: Main development loop for thermo-fem. Picks up the next unfinished milestone from docs/ROADMAP.md, or the one given as argument, and carries it through design, tests, implementation, review, book update, PR and merge. Use when asked to continue development, implement the next milestone, or work autonomously on the library.
---

# Implement a milestone

Work through the milestone in slices. A slice is one reviewable PR (roughly up to 800 changed lines, without
reference data) that leaves `main` working. Continue with the next slice, then the next milestone, until a stop
condition applies.

## 1. Orient

1. `git switch main && git pull`, check `git status` and `gh pr list`. Finish an open PR of yours first.
2. Read `docs/ROADMAP.md`. Take the first milestone with unchecked items, or the one requested.
3. Read `docs/ARCHITECTURE.md`, `docs/CONVENTIONS.md`, `docs/VERIFICATION.md` and the related book chapter.
4. Track the slices in the task list.

## 2. Design

- Use the `algo-design` skill for a new module or algorithm. Settle public types, errors and the test list.
- If the book chapter does not settle a method choice, use the `literature` skill before coding.
- If the design contradicts `docs/ARCHITECTURE.md`, update that file in the same PR.

## 3. Tests first

- Ask the `benchmark-engineer` agent for the gate's test cases and expected values. Give it the physical problem and
  the public API, not the implementation.
- Follow `verify-physics` for manufactured solutions, NAFEMS cases and CalculiX parity.
- Confirm that new tests fail for the expected reason before implementing.

## 4. Implement

- Write the simplest correct version. Optimize only with a measurement (`hotpath-rust`, `criterion-bench`).
- When a numerical test fails, suspect in this order: node ordering, sign or factor, quadrature degree, boundary
  term, reference data. Shrink to one element and compare with a hand calculation.

## 5. Review

Run `just verify` and `just test-full`, and `just parity` when cases changed. Then, in parallel:
- the `numerics-reviewer` agent on the diff, for any change to physics, elements, assembly or solvers;
- the `code-review` skill.

Resolve every Critical and Major finding. Re-review after substantial fixes.

## 6. Document

- Book: update the chapter to match what was built, and `capabilities.md`. No planning references.
- `CHANGELOG.md`: add what users notice to "Unreleased".
- Dev docs: change only what is now different. Check off roadmap items and record measured gate values there.

## 7. Ship

1. Commit, push the branch, `gh pr create`. The body states what changed, gate results with numbers, and open concerns.
2. `gh pr checks --watch` in the background. Fix failures at the cause. If GitHub never assigned a runner (check with
   `gh run view`), that is not a test result: use `gh run rerun <id> --failed`. Never merge with a check red or pending.
3. `gh pr merge --squash --delete-branch` once CI is green and findings are resolved.
4. A milestone is finished only when every gate item is checked with a measured value.

## Stop and ask

- A gate cannot be met after two genuinely different attempts. Report the evidence; do not adjust the gate.
- A choice changes the public data contract, scope or licence in a way the docs do not cover.
- A step needs credentials, spending money, or publishing in a way that `docs/ARCHITECTURE.md` ("Releases") does not describe.

Otherwise decide, write the reason in the PR, and continue.
