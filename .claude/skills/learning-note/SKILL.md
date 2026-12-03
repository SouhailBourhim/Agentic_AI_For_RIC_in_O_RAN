---
name: learning-note
description: Write or update the learning note docs/learn/MXX-<name>.md that closes a checkpoint, in the seven-part format of CLAUDE.md. Use when a checkpoint's code and tests are done, or when asked to write, check or fix a learning note.
---

# Writing a learning note

A checkpoint is not done until its note exists (CLAUDE.md). The note is for Souhail to explain
the checkpoint without notes, to someone who knows Python, LTE/5G basics and classic ML, but not
the library used. Use the project's terms; no lay analogies.

## Steps

1. **Collect the facts.** Read the checkpoint's plan and its line in `docs/DECISIONS.md`, and the
   diff of the checkpoint (`git diff <start>..HEAD --stat`, then the files). Run
   `graphify query "<checkpoint topic>"` before reading code. For results, ask the
   `eval-analyst` agent instead of reading the data files yourself.
2. **Write the seven parts, in this order** (the headings of earlier notes, e.g.
   `docs/learn/M13b-load-aware-bound.md`, are the model):
   1. What we built (3 to 5 sentences).
   2. Why it exists: which box of figure 2 of the proposal it is.
   3. How it works: a numbered walk through the main code path with `file:line` references.
   4. A small Mermaid diagram if there is a flow or a loop.
   5. How to run and check it: exact commands, expected output, and at least one figure
      (embedded from `docs/learn/img/`) with the command that makes it and how to read it.
   6. Choices and simplifications, each with the alternative rejected and why, and what a real
      system would do differently.
   7. Five questions, each with a short correct answer.
3. **Numbers.** Every number comes from a file in `docs/learn/data/` or a command shown in the
   note. A failed rule is reported as failed (see M13b). Never type a number from memory.
4. **Check the references.** Open every `file:line` you cite and confirm the line is the one
   you describe; line numbers move when code changes.
5. **Index.** Add one line for the note under "All notes" in `docs/learn/README.md`, in its
   section, and a row in `docs/CLAIMS.md` if the note supports a new claim.
6. **Test.** `uv run pytest -q tests/test_docs.py` must pass (links resolve, every note is
   listed once).
7. **Stop and summarise** what the note says, and name anything you could not verify.
