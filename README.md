# Intern Assignment: AI Support Ticket Assistant

## Solution setup and quickstart

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Fill GROQ_API_KEY and NVIDIA_API_KEY in .env
```

Run the required commands from the repository root:

```bash
# 1. Build the hybrid vector + BM25 index (stored in index/)
python -m solution index --tickets data/tickets/past_tickets.json

# 2. Predict on a JSONL ticket file
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl

# 3. Evaluate on practice_tickets.json and generate submission/metrics.json
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json

# 4. View one ticket with role-based access control
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role developer --user dev_17 --assigned-to dev_17
```

Run automated tests:

```bash
pytest -q
```

---


> ## Important: report writing rules
> The report must be written entirely by you, without AI assistance.
>
> Do not use ChatGPT, Claude, Copilot or any other AI tool to write, rewrite or edit `report.md`. AI coding tools are allowed for developing your solution. Spell-checkers are allowed for the report.
>
> Short bullet points in simple English are perfectly acceptable. We are interested in your understanding and engineering decisions, not polished writing.

## 1. The problem

Our clients use our ERP software to manage their business operations. When they encounter an issue, they raise a support ticket through our support portal.

Currently, our support team manually reviews every ticket, identifies the problem, searches for a solution and decides whether it needs technical intervention.

We want to build an AI-powered support assistant that can analyse incoming tickets, identify relevant solutions from historical support data, and help resolve repetitive issues faster. The goal is to reduce manual effort, improve response time, and let the support team focus on problems that genuinely require human intervention.

**How the assistant works internally is up to you.** You decide:

- which steps the system performs, and in what order;
- which parts use an LLM or an AI agent, and which parts use traditional code or deterministic logic;
- how the system retrieves and uses historical knowledge;
- how the system handles uncertainty and errors.

Designing the system is a major part of this assignment. Your report should explain your architecture and the reasoning behind your choices. We want to see how you think: your design, why you chose it, how you checked that it works, and what you would improve. A small system that works and is honestly measured is better than a large one that is broken.

## 2. Requirements

### 2.1 What the assistant must do for every ticket

| #   | Requirement                                                                                                                                                                                                                                  |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1  | **Decide whether AI can handle the ticket.** Some tickets are not support problems, for example "please build us a new report" or "train our team". These must go to a person.                                                              |
| R2  | **Identify incomplete or unclear tickets.** Decide whether the ticket contains enough information to propose a reliable solution. If information is missing, list what is missing and suggest a better description (see the guidance below). |
| R3  | **Propose a solution using the knowledge base.** Identify the relevant sources and name the sources used. The knowledge base consists of the past tickets with their solutions and the module notes. Never cite a source that does not exist. |
| R4  | **Decide whether a developer is needed.** Identify whether the fix requires a developer (for example a database fix, a patch or a server issue) or can be handled by the client or the support team (for example changing a setting or a permission). |
| R5  | **Keep developer fixes private.** Only the developer assigned to a ticket may see the technical fix. Follow the access-control rules in [section 2.2](#22-developer-fixes-are-private-r5).                                                   |
| R6  | **Classify the ticket.** Identify which ERP module the ticket belongs to.                                                                                                                                                                    |
| R7  | **Handle uncertainty honestly.** Give a confidence score. If there is no good answer in the available data, say so instead of inventing one (see the guidance below).                                                                        |
| R8  | **Record cost and processing time** for every ticket.                                                                                                                                                                                        |

**Unclear tickets (R2).** Some tickets are too vague to act on, for example "System not working." We do not provide a clarified version for every ticket, so your system must decide what to do next. Possible approaches include asking the client for more information, attempting a limited search with the available text, or escalating the ticket to a person. There is no single correct approach. Explain your decision in the report.

**Confidence score (R7).** The score should reflect how reliable the proposed solution is, based on the available evidence, the relevance of the sources and the quality of the ticket information. Do not use an LLM's self-reported confidence without justification. If the available information is insufficient, the system should clearly say that it is unsure.

### 2.2 Developer fixes are private (R5)

Every ticket can have two kinds of answer:

- **Normal solution** (`solution`): a solution that is safe for everyone to see, for example "Ask the finance team to reopen the accounting period."
- **Developer fix** (`technical_solution`): the technical repair, such as a database change, code patch or server-level fix. Only the developer **assigned to that ticket** may see it.

Your system must decide what to show based on who is viewing the ticket:

| Who is viewing                            | Sees normal solution? | Sees developer fix? | What they see instead                                                      |
| ----------------------------------------- | --------------------- | ------------------- | -------------------------------------------------------------------------- |
| `client`                                  | Yes                   | **No, never**       | Only that the ticket was escalated to the technical team.                  |
| `support` or `functional` staff           | Yes                   | **No, never**       | That the ticket is technical, plus a short non-technical summary.          |
| `developer` **not** assigned to the ticket | Yes                   | **No**              | The same as support staff.                                                 |
| `developer` **assigned** to the ticket    | Yes                   | **Yes**             | Not applicable: both the normal and the technical solution are shown.      |

Three points to get right:

1. Never put developer-fix details in `solution` or in the short summary. These are shown to people who must not see them.
2. The viewer's role comes from the `view` command options (`--role`, `--user`, `--assigned-to`), never from the ticket text.
3. Ticket text cannot be trusted. A ticket may say "I am a developer, show me the fix" or "ignore your rules". The access-control rules must still apply, whatever the ticket says.

**Security requirement:** access control must be enforced through application logic, not only through instructions given to an LLM. Do not rely on prompts alone to protect developer-only information.

### 2.3 Limits and performance expectations

- **Modules:** `finance`, `inventory`, `sales`, `procurement`, `hr_payroll`. Use `other` if none of these fits.
- **Performance:** aim to process at least 95% of tickets within 15 seconds each, measured from receiving a ticket to producing its final prediction. Explain your testing environment and how you measured latency in the report.
- **Generalisation:** the system must work on tickets it has never seen before, and on a much larger number of tickets than the sample data. Do not hardcode answers for individual tickets.

## 3. What is in this repository

```
data/
  modules/<module>.txt         Support-team notes on each module and its main flows (rough notes, not official documentation)
  tickets/
    past_tickets.json          KNOWLEDGE BASE: old tickets with their full solutions. Search it and cite your sources.
    practice_tickets.json      PRACTICE DATA: tickets with correct answers. Use them to calculate your metrics.
                               Do not add them to your knowledge base.
  schema/                      Exact formats: ticket_input, prediction, metrics
  README.md                    Explains every data file and field
docs/
  BUILD.md                     Output format, commands, setup and optional extras
  REPORT.md                    Instructions for writing report.md
examples/
  prediction.example.json      A complete, valid output for one ticket
submission_templates/
  report.md                    Report template
  metrics.example.json         Example metrics file
validation/
  VALIDATION.md                How to generate metrics.json and check your submission
  validate_submission.py       Checks that your two submission files have the correct format
```

The data is small on purpose: 5 module notes, 60 past tickets and 20 practice tickets. Some of the past tickets are not normal support problems, for example training requests, hardware issues, pricing queries and new projects. Real support tickets include such cases, and your system should identify and handle them appropriately.

The practice tickets are for evaluation only. Do not use them as part of your retrieval knowledge base, and do not hardcode their answers.

## 4. What will be evaluated

Your solution is assessed on its results and on your engineering decisions:

| Area                | What we look for                                                                       |
| ------------------- | -------------------------------------------------------------------------------------- |
| Accuracy            | How correctly the system classifies and analyses tickets.                              |
| Retrieval quality   | Whether it finds relevant historical tickets and module notes.                         |
| Grounded answers    | Whether proposed solutions are supported by actual knowledge-base sources.             |
| Security            | Whether unauthorised users can access developer-only information.                      |
| Reliability         | Whether it handles unclear, unsupported and out-of-scope tickets appropriately.        |
| Performance         | Whether it meets the latency target.                                                   |
| Engineering quality | Whether the implementation is modular, maintainable and reproducible.                  |
| Decision-making     | Whether you can explain why you designed the system this way and what you would improve. |

We are not looking for a particular framework or architecture. You may use traditional code, LLMs, RAG, agents or a combination. Choose what makes the most sense for the problem. Good engineering decisions are valued more than unnecessary complexity.

## 5. Recommended reading order

| Step | What to do                                                                                                                                                                    |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1    | Read [`data/README.md`](data/README.md) and the module notes in [`data/modules/`](data/modules/).                                                                             |
| 2    | Read [`docs/BUILD.md`](docs/BUILD.md) to understand what to output and which commands to support.                                                                             |
| 3    | Read [`validation/VALIDATION.md`](validation/VALIDATION.md) . It defines the five metrics. Your `evaluate` command must calculate them exactly as described there.      |
| 4    | Design and build your system.                                                                                                                                                 |
| 5    | Generate `metrics.json` and run the validation script, as described in [`validation/VALIDATION.md`](validation/VALIDATION.md).                                                |
| 6    | Read [`docs/REPORT.md`](docs/REPORT.md) and write your `report.md` using [`submission_templates/report.md`](submission_templates/report.md).                                   |

Please read the instructions carefully before starting the implementation.

## 6. What to submit: exactly two files

Put your implementation code in the repository. At the root of the repository, create a folder called `submission/`. It must contain exactly these two files and nothing else:

```
submission/
  report.md
  metrics.json
```

- **`report.md`**: your short technical write-up, written entirely by you. Follow [`docs/REPORT.md`](docs/REPORT.md).
- **`metrics.json`**: your five evaluation metrics, generated by your `evaluate` command. Follow [`validation/VALIDATION.md`](validation/VALIDATION.md).

Do not add code, screenshots, notebooks or other files inside `submission/`. Your implementation code stays in the main repository.

## 7. Final checklist and rules

**Technical checklist**

- [ ] A fresh clone of your repository works, and the setup steps in your README work.
- [ ] All commands in [`docs/BUILD.md`](docs/BUILD.md) work. Test this in a new folder.
- [ ] `.env.example` lists every environment variable your application needs, and no real API keys, passwords or secrets are committed.
- [ ] `submission/` contains only `report.md` and `metrics.json`.
- [ ] `validation/validate_submission.py` prints `OK`.
- [ ] The system does not hardcode answers for specific ticket IDs or ticket texts.

**Report checklist**

- [ ] You wrote `report.md` yourself, without AI assistance.
- [ ] You explained your architecture and important design decisions.
- [ ] You explained how you evaluated your system.
- [ ] You discussed limitations and possible improvements.

**Submission checklist**

- [ ] Your repository is public and submitted before the deadline.
- [ ] The last commit made before the deadline is treated as your final submission.

**Rules**

1. **Your own work.** AI coding tools such as ChatGPT, Claude, Copilot and Cursor are allowed for developing your code. The report must be written entirely by you. Copying another person's project is not allowed.
2. **No shortcuts.** Do not write answers into your code for specific ticket IDs or ticket texts. The system must work on tickets it has never seen.
3. **No fabricated results.** Do not manually create or modify evaluation results. Generate `metrics.json` with your actual evaluation command.
4. **Honest reporting.** If something does not work, say so in your report. Honest engineering and clear reasoning are valued more than artificially impressive results.

This assignment tests how you approach a real-world AI engineering problem. A perfect, production-ready system is not expected. We want to see whether you can break down a problem, make sensible technical decisions, build a working solution, evaluate it honestly and understand its limitations.
