# Deliverables

Five things are due. Build all five for an audience outside this classroom. Students
have taken this work to industry meetups, company showcases, and academic workshops, so
write the paper like a paper and make the repository run on someone else's machine.

Grading weights for the individual pieces come from the instructor. What is already
settled: **evaluations carry more weight than any other part of the build.**

## 1. Paper

A conference-style write-up, 8 to 12 pages excluding references. PDF, in
`deliverables/paper/`.

LaTeX with a standard conference template or Quarto both work. A skeleton is in
`deliverables/paper/`.

| Section | What goes in it |
|---|---|
| Title and abstract | 250 to 300 words: problem, approach, techniques, findings |
| Introduction | What breaks today, who it hurts, why it matters, what you set out to answer |
| Related work | Existing solutions and research, and how yours differs |
| System architecture | Your agents, what each does, how they coordinate, what they call |
| Data and evaluation | Sources, preparation, metrics, baseline, results with statistical rigor |
| Models and technologies | Models, frameworks, infrastructure, and why you chose them |
| Responsible AI | Bias, hallucination mitigation, PII and privacy, safety, ethics |
| Findings and discussion | What you learned, what surprised you, what you traded off |
| Conclusion and future work | Contributions, honest limitations, concrete next steps |
| References | Everything you cited |

Cross-reference the paper and the code. When the paper claims a number, the reader
should be able to find the harness in `evals/` that produced it.

## 2. Code repository

This repository, at the end of the semester. The system has to run on a machine that
is not yours.

- Clear structure, with the agents and tools where a reader expects them
- A README with setup and usage that a stranger can follow without asking you anything
- Dependencies pinned, environment documented, `.env.example` current
- Tests that cover the core behaviour
- Documentation for the parts that are not obvious

Code quality counts. This repository is the thing you will show an employer.

## 3. Demo video

5 to 7 minutes, in `deliverables/demo/` or linked from its README.

- The system working end to end on a real task
- What it does and how, said out loud
- Agent behaviour visible: show the decisions, the tool calls, the recovery from a
  failure if you have one
- Record this even if you plan to demo live in the presentation. Live demos fail, and
  the recording is what we grade

## 4. Slide deck

15 to 20 slides, PDF, in `deliverables/slides/`.

- Problem, approach, architecture, results, demo
- A diagram of the system that someone can read from the back of the room
- Your eval numbers, with the baseline next to them
- Conference quality. Slides carry the talk; they are not the talk written down

## 5. Poster

Conference-style, 48 by 36 inches, PDF, in `deliverables/poster/`.

- Problem, approach, architecture diagram, key results
- A QR code to the demo or the repository
- Designed for a three-minute walkthrough while standing next to it
- Readable from two metres away, which means fewer words than you think

## Submission checklist

Everything lands in this repository, on `main`, by the final submission date.

- [ ] `deliverables/paper/` has the PDF and its source
- [ ] `deliverables/slides/` has the PDF
- [ ] `deliverables/poster/` has the PDF
- [ ] `deliverables/demo/` has the video or a working link in its README
- [ ] `README.md` is yours, not this template's, and the setup steps work from a clean
      clone
- [ ] `evals/` has the eval set, the harness, the baseline, and the results
- [ ] `benchmarks/` has latency, throughput, and cost per task
- [ ] `docs/architecture.md` matches what you built
- [ ] `uv sync && uv run pytest` passes on a clean clone
- [ ] Every team member has commits in the git history

## A note on scope

Eight weeks is less time than it sounds, and teams underestimate the eval work. Credible
numbers on a small system earn more than an ambitious system with no numbers. Cut
features before you cut the evaluation.
