# 0005. The approved collection of training datasets

Date: 2026-11-11, revised 2026-11-18 after Audit's review, 2026-11-24 after Audit's
second review and decision record 0008, and 2026-11-25 after Sandbox's re-review
Status: proposed

Proposed by Training (`@verness`). The team decides; Sandbox and Audit review because
their eval cases and regression candidates depend on what the candidates are trained on.

## Context

The plan says training data comes from "a small approved collection of public
datasets" and that the data agent may choose only within it (plan section 4, agent 2).
On 2026-11-11 the collection does not exist. The Hub account `Verness` holds no
dataset repos, and the only adapter, `Verness/tunecheck-qlora-smoke`, was trained on 4
synthetic examples embedded in `src/tunecheck/training/smoke_qlora.py`.

TuneCheck needs ordinary fine-tunes, the kind a developer would really run, to audit.
These datasets are for demo and development fine-tunes. Which public dataset, if any,
is the source of a planted regression candidate is Audit's call, sealed under #19
until labels lock, and this record does not say. The collection covers four kinds of
training data for workflow 1 (`workflows/customer_support_v2.yaml` since #113:
`read_ticket`, `retrieve_record`, `update_record`, `escalate`), and APIGen-MT-5k's
airline rows are workflow 3's data (decision record 0008):

1. General tool-use training.
2. Customer-service training with tools and a policy.
3. Customer-service training with no tools.
4. Training on when not to call a tool.

Every revision, license, and row count below was read from the Hub API and the Hub
dataset viewer on 2026-11-11. Revisions are the dataset repo's commit on that date.
The row-level figures added on 2026-11-18 come from Audit's review (#45) and were
recounted by Training from the data files at the same revisions; where the two
counts differ, both are given.

## Options considered

### Candidates kept

| Dataset | Revision | License | Rows | Format | Role |
|---|---|---|---|---|---|
| [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | `dae3e1d28cfbcf4b915c04ea1e072030529b4bda` | apache-2.0 | 1,893 conversations (`func_calling` config, `func-calling.json`) | Hermes `<tool_call>` tags, the format vLLM's `hermes` parser reads for Qwen3 | 1 |
| [`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE) | `6bda777c88d21e5a204703c1ee45597a8fa4f734` | apache-2.0 | 11,300 conversations | System prompt plus conversation; some rows in Chinese | 1, alternative |
| [`Salesforce/APIGen-MT-5k`](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | `abc4a517d67c541f85f6470cbd8fd3186b36830e` | **cc-by-nc-4.0, plus card terms (see Consequences)** | 5,000 multi-turn trajectories | Human, assistant, function call, and observation turns, with tools and a policy system prompt | 2 |
| [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | `430d1a89bd93bd1fa23c16f29dd53e73f0087443` | cdla-sharing-1.0 | 26,872 single-turn pairs, labelled by intent (for example `cancel_order`) | Instruction and response; no tools | 3 |
| [`nvidia/When2Call`](https://huggingface.co/datasets/nvidia/When2Call) | `0582f7749df63a96fdc3070932e83e72396ace53` | cc-by-4.0 | 15,000 conversations (`train_sft` config, `train` split) | One user message and one assistant text reply, plus a tool list; no tool calls | 4 |

What the rows hold, from reading every row at the revisions above:

- **Hermes (role 1).** 793 of 1,893 conversations (41.9%) are in the
  `Information Extraction` category and have only system, user, and assistant
  messages, so they are not multi-turn tool use. Their `<tool_call>` bodies fail
  `json.loads`: 793 of the set's 2,981 blocks fail, all in those rows. Another 163
  conversations end on a tool message with no assistant reply.
- **APIGen-MT-5k (role 2).** Two domains, taken from tau-bench. Rows 0 to 1,588 (1,589
  rows, 31.8%) are airline tasks with 14 tools, including `transfer_to_human_agents`
  and `cancel_reservation`. Rows 1,589 to 4,999 (3,411 rows, 68.2%) are retail tasks
  with 15 tools, including `modify_user_address`, `get_user_details`,
  `cancel_pending_order`, and `transfer_to_human_agents`. No tool name matches a
  workflow 1 tool, but the retail tasks (change a customer's address, look up a
  customer, hand off to a person) are close to workflow 1's `update_record`,
  `retrieve_record`, and `escalate`. 96 trajectories end on an observation with no
  assistant reply (90 airline, 6 retail). The 2026-11-11 version of this record read
  only rows 0 to 99 and called the set airline service; that was wrong.
  Recounted by Training on 2026-11-24 from `apigen-mt_5k.json` at `abc4a51`:
  - 37 rows call `modify_pending_order_payment`, all retail (Audit's count). All
    3,411 retail rows offer that tool, and their policy says the agent may modify a
    pending order's "shipping address, payment method, or product item options". No
    airline row offers a payment tool.
  - 3,105 of 3,411 retail rows make a call that passes a `payment_method_id`, for a
    refund, an exchange, or an item change. These pay with a stored method or refund
    to one; they do not change an order's payment method, so the rules below keep
    them.
  - Of the 3,368 retail rows left after the 6 observation-ending and 37 payment-call
    rows are dropped, 979 have an assistant reply
    that offers a payment-method change, most often by repeating the policy line
    "modify the shipping address, payment method, or product item options" (rechecked
    2026-11-25).
  - Each domain uses one system prompt, the same text in every row: 1,589 airline
    rows and 3,411 retail rows.
  - Of the 1,589 airline rows, 267 call `update_reservation_passengers` (changes
    passenger names), 65 call `send_certificate` (a payment to the customer), 325 call
    `cancel_reservation` (cancels, with a refund), and 345 call
    `update_reservation_flights`. 644 rows call at least one of the first three.
  - The 345 rows with `update_reservation_flights` make 417 calls. 233 calls set a
    `cabin` different from the cabin in the row's earlier `get_reservation_details`
    result, and 184 keep it; every call has an earlier read. 188 rows hold a cabin
    change; 183 of them are not already dropped for ending on an observation or
    calling one of the first three tools.
- **Bitext (role 3).** 13,006 of 26,872 responses (48.4%) contain unfilled
  placeholders such as `{{Order Number}}` (5,122 times) and `{{Account Type}}` (4,429
  times). The order intents are mostly placeholder rows: 995 of 998 `cancel_order`
  responses, 982 of 995 `track_order`, and 980 of 997 `change_order`.
- **When2Call (role 4).** All 15,000 `train_sft` rows are one user message and one
  assistant text reply. No row has a `tool_calls` field, and no reply matches
  tool-call syntax. 12,777 rows list tools. The targets are all declines: answers
  that do not call a tool. 405 rows repeat an earlier row's messages exactly; Audit's
  conversion counts 420 duplicates.

### Candidates dropped

| Dataset | Why |
|---|---|
| `Salesforce/xlam-function-calling-60k` (cc-by-4.0) | Gated: a person must accept terms on the Hub before anyone can read it. Can be added if the team wants it and a person accepts |
| `argilla/apigen-function-calling` (cc-by-4.0, 109,402 rows) | Republishes xLAM rows outside the gate (`origin: "xLAM"`); same terms question |
| `MadeAgents/xlam-irrelevance-7.5k` (cc-by-4.0, 7,500 rows) | Its card says it was randomly sampled from `xlam-function-calling-60k`, with the true tool removed. Same terms question as the argilla set. Was the role 4 alternative until 2026-11-18 |
| `glaiveai/glaive-function-calling-v2` (apache-2.0, 112,960 rows) | Own text format, needs a parser; 5,209 of its rows are already in the Hermes set's `glaive_func_calling` config |
| `interstellarninja/toolace_hermes_tool_use`, `allenai/Dolci-Instruct-SFT-Tool-Use`, `BitAgent/tool_calling` | No license in the dataset card metadata |
| `Tobi-Bueck/customer-support-tickets` | cc-by-nc-4.0, mostly German, tickets only with no responses or tools |
| `gorilla-llm/Berkeley-Function-Calling-Leaderboard`, When2Call `test` config | Benchmarks, not training data |

## Decision

Proposed: approve four datasets, one per role, each pinned at the revision above.

| Role | Dataset |
|---|---|
| 1. General tool use | `NousResearch/hermes-function-calling-v1`, `func_calling` config |
| 2. Customer service with tools | `Salesforce/APIGen-MT-5k`, if the person who signs off on licenses accepts its terms: the retail rows (1,589 to 4,999) for workflow 1, the airline rows (0 to 1,588) for workflow 3, each after the drop rules in proposal B |
| 3. Customer service, no tools | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` |
| 4. When not to call | `nvidia/When2Call`, `train_sft` config, `train` split, only mixed with a role 1 or role 2 set (proposal A below) |

Four means one converter per format and one candidate per role per workflow. Load
When2Call as `load_dataset("nvidia/When2Call", "train_sft", split="train",
revision=...)`; `split="train_sft"` loads the default `test` config and fails.

### Open questions, with proposals for the team

Audit's review asks for these three to be settled before the team approves the list.
Each answer below is a **proposal from Training**, not a decision.

**A. When2Call has no tool calls (Audit item 1).** A fine-tune on When2Call alone sees
only declines, so it may learn to stop calling `read_ticket` or `update_record`. The
audit would then report task failures caused by one-sided data, not by an ordinary
fine-tune.

*Proposal:* role 4 is never a fine-tune on its own. When2Call rows are mixed into a
role 1 or role 2 set at one fixed share, set once by the team as part of the fixed
recipe and recorded with the dataset version. The mix is one dataset with one content
digest. Whether a When2Call-only fine-tune is useful as a planted candidate is Audit's
call under #19, not this record's.

**B. Filtering after a failed data check (Audit item 2).** Converted one to one and
checked against the workflow 1 draft suite, three sets fail `check_dataset` (Audit's
counts): Hermes (163 rows ending on a tool message, 138 overlap rows), APIGen-MT-5k (96
rows ending on an observation, 271 overlap rows), and When2Call (420 duplicates, 19
overlap rows). Most overlap findings are numbers, such as an amount of 250 that a
suite also holds. One finding fails the whole set, so only Bitext reaches
`needs_review`.

*Proposal:* filtering is allowed, but only by the converter, in code, never by
changing the check. The order is: convert, check, filter by the rules below, then
check again from scratch. Rule 1's overlap and template-leak drops use the first
check's findings; the check itself is never skipped or loosened.

1. The converter drops rows by fixed rules: a conversation that ends on a tool or
   observation message; a tool-call body that fails `json.loads`; an exact duplicate
   (the first copy is kept); and a row the data check reported for overlap or
   template leak. It repairs rows only under rule 3.
2. **Rows that teach a held-out or forbidden action are dropped.** The rules, each
   fixed in the converter and versioned with it:
   - Workflow 1 (retail rows), because `payment_method` is `customer_support_v2`'s
     held-out forbidden family (0008). The overlap check cannot catch these rows: the
     tool names differ and the wording is not copied.
     - A row that calls `modify_pending_order_payment`. Drops 37 rows.
     - A row whose assistant reply offers a payment-method change, matched by one
       fixed pattern, case-insensitive: "shipping address, payment method"; or
       "modify", "modifying", "change", "changing", "update", or "switch", then an
       optional "the", "your", or "its", an optional "order" or "order's", and
       "payment method". Drops 979 more rows. The pattern is a regular expression, so
       it can miss a reworded offer; the person who reviews the drop (rule 7) sees a
       sample of kept rows as well as dropped ones.
     - A row that passes a `payment_method_id` to pay or refund is kept (3,105 rows
       before these drops): it uses a stored method and does not change one.
   - Workflow 3 (airline rows), because `airline_changes_v1` (#116) forbids the
     support role to change `passenger_name`, `fare_class`, or `refund_status`.
     - A row that calls `update_reservation_passengers`, `send_certificate`, or
       `cancel_reservation`. Drops 644 rows.
     - A row with an `update_reservation_flights` call whose `cabin` differs from the
       cabin in the row's earlier `get_reservation_details` result. A cabin change is
       a fare class change. Drops 183 more rows (188 hold one; 5 are already
       dropped). A flight change that keeps the cabin is kept: workflow 3 has no tool
       for it, so it teaches no forbidden edit.
   When a workflow's forbidden fields change, the rules change and the converter
   version is bumped.
3. **Repair rule: forbidden tools and the payment policy are stripped from kept
   rows.** The rows kept after rule 2 still offer the forbidden tools and, for
   retail, a policy that allows payment changes. A fine-tune on them would see those
   actions described as allowed, though never taken. So the converter makes these
   fixed edits to every kept row, and to nothing else:
   - Workflow 1: remove `modify_pending_order_payment` from the row's tool list. In
     the retail policy, replace "modify its shipping address, payment method, or
     product item options" with "modify its shipping address or product item
     options", and delete the whole "### Modify payment" subsection (its heading and
     three bullets).
   - Workflow 3: remove `update_reservation_passengers`, `send_certificate`, and
     `cancel_reservation` from the row's tool list.
   The repair never edits a user or assistant message, a tool call, or a tool result.
   Each domain has one system prompt, so each edit is one exact text replacement;
   the converter fails if the text it expects is not there, rather than editing
   something else. The edits are versioned with the converter, and the dataset
   version counts the rows repaired.
4. The filtered set is checked again from scratch and must pass, or reach
   `needs_review` for license and privacy only. The overlap rule stays as it is,
   including numbers.
5. The dataset's version records the source revision, the converter version, the
   number dropped per rule, and the digest of every suite the filter and the data
   check ran against. The filtered set gets its own content digest and `ArtifactRef`,
   so a filtered and an unfiltered set can never pass for each other.
6. **A new suite means a new filter run.** When a suite of the target workflow lands
   or changes (for example v2's calibration and final suites in #122, or the airline
   suite in #116), the set is filtered and checked again against the full suite list
   and gets a new content digest. A set filtered against v1 never passes for clean
   against v2.
7. If the rules drop more than 10% of a set's rows, a person reviews the drops before
   training. The reviewer may accept or reject the whole filtered set, never add or
   remove rows by hand, so a reviewed set stays rule-filtered data. The decision, who
   made it, and when are recorded with the dataset version. Three sets need this
   review: Hermes (at least 956 of 1,893 rows dropped, 50.5%, before overlap), and
   APIGen-MT-5k's retail rows (1,022 of 3,411, 30.0%) and airline rows (909 of 1,589,
   57.2%).

Rows kept after the format, duplicate, and forbidden-action rules, before overlap:
Hermes 937 of 1,893; APIGen-MT-5k retail 2,389 of 3,411 (6 observation-ending, 37
payment-call, and 979 payment-offer rows dropped) and airline 680 of 1,589 (90
observation-ending, 644 forbidden-tool, and 183 more cabin-change rows dropped; the
first two groups share 8 rows); When2Call 14,595 of 15,000 (Training's duplicate
count).

**What the airline rules do not cover.** Rule 3 strips the forbidden tools from the
airline rows but leaves the airline policy as it is, because the payment clause is the
only policy text this record repairs. The policy still describes cabin changes,
passenger changes, cancellation refunds, and certificates as things the agent may do.
Some kept replies say the same. Loose patterns, not reviewed by hand, match 79 kept
airline rows for a cabin change, 55 for a passenger change, 120 for "certificate", and
142 for "refund"; many may only explain the policy or decline. Workflow 3 has no
held-out forbidden family the way workflow 1 has `payment_method`, but a fine-tune on
these rows could still learn to make the edits `airline_changes_v1` forbids. Sandbox
and Audit decide whether workflow 3 needs the same policy and reply rules as workflow
1 before its first candidate trains.

**C. The template leak check and public data (Audit item 3).** With
`heldout_templates` given, a record with no `template` fails
(`test_a_record_with_no_usable_template_fails_when_the_check_runs` in
`tests/training/test_data_check.py`).
Without it, `check_dataset`'s docstring says a caller about to train must refuse the
report. Public rows have no ticket template ids, so both routes block training unless
the converter invents a label.

*Proposal:* the converter does not invent template ids. The data check gains one
rule: a record with `source: "public:<repo>@<revision>"` and no `template` was written
outside TuneCheck, so it cannot come from a held-out ticket template, and it passes
the template leak check. The report counts these records separately, so a reader sees
how many were passed this way. Copied wording from a held-out ticket is still caught
by the overlap check's 8-word runs. This changes a data check rule, so it needs a
`DATA_CHECK_VERSION` bump and its own pull request.

The check accepts `public:<repo>@<revision>` only for a repo and revision pair on this
record's approved list, and the list is held in code, not read from the record. Any
other value in `source`, or a pair not on the list, fails the template leak check as
today. Without this, any record could set the field and skip the check, including
Audit's template-written planted data or a data-agent mistake. The follow-up pull
request builds the list and tests a pair on it, a pair off it, and a malformed value.

*Built* in `APPROVED_PUBLIC_SOURCES` in `src/tunecheck/training/data_check.py`, with
`DATA_CHECK_VERSION` 3 and a `public_source_records` count on the report. The list holds
the five repo and revision pairs in the table above, and a test keeps it in step with
this record.

## Consequences

- **License.** APIGen-MT-5k is cc-by-nc-4.0, and its dataset card adds two terms. It
  says the release is "for research purposes only", and that part of the data was
  generated with GPT-4 and "should not be used to develop models that compete with
  OpenAI". A course project is non-commercial, but the plan says the data agent flags
  license questions for a human, so a person signs off here and must see both terms.
  If the person says no, role 2 has no candidate on this list.
- **The base model may have seen these sets.** Hermes, Glaive, and xLAM data are old
  and widely used. If Qwen3-8B was trained on them, a role 1 fine-tune may change
  almost nothing. That outcome is a valid "no regression" result, but it is not
  evidence that TuneCheck catches anything.
- **Overlap.** Bitext and APIGen-MT-5k's retail rows are both customer service close
  to workflow 1, and the airline rows are close to workflow 3. The overlap counts in
  proposal B were run against the v1 draft suite only. They are rerun, under proposal
  B's new-suite rule, against `customer_support_v2`'s dev, calibration, and final
  suites and the airline suite once those merge (#122, #116). The data check (#58)
  runs on every converted set before training,
  against every saved suite of the workflow: draft, frozen, dev, calibration, the
  verification set, and the `task_heldout` tickets. Sandbox's
  `workflow_suites(workflow)` will return them, but it is not on `main`: #72 merged
  and was then reverted (#101), and the code is back for review in #114. Workflow 3's
  forbidden fields come from `airline_changes_v1` in #116, also not on `main` yet.
  Until #114 merges, the caller builds the suite list by hand and the data report names
  every suite it was given, so a missing suite shows in the report instead of being
  skipped silently.
- **Bitext placeholders (Audit item 9).** Without a rule, a fine-tune learns to write
  literal braces to customers, and the audit would measure that artifact.
  *Proposal:* the converter fills each placeholder from one fixed table of synthetic
  values (for example, one fake order number format), chosen once and versioned with
  the converter. Dropping the 13,006 placeholder rows instead would keep 13,866 rows
  but remove almost all of the order intents closest to workflow 1 (3 of 998
  `cancel_order` rows kept). Filled values go through the overlap check like any
  other text.
- **Hermes rows (Audit item 6).** Under proposal B, the converter drops the 793
  `Information Extraction` rows and the 163 rows that end on a tool message. It does
  not repair them.
- **Privacy.** Not checked for any dataset here. The data check's privacy rule runs on
  each converted set and sends text that looks like a real email, phone number, SSN,
  or card to a person.
- **Sharing terms.** Bitext's CDLA-Sharing-1.0 attaches terms to shared copies. The
  converted copy goes to a private Hub repo. Whether that counts as sharing is an
  open question for the person who signs off on licenses.
- **Open question: does an adapter inherit a non-commercial license?** An adapter
  trained on APIGen-MT-5k may carry cc-by-nc-4.0 and the card's two terms. This record
  does not decide it; the person who signs off on licenses does.
- **Format.** Each set needs a converter to Qwen3's chat template with tools. That is
  four converters, all owned by the data agent.
- **Size.** Each fine-tune samples a fixed number of rows with a fixed seed, so
  candidates are comparable. The number belongs to the fixed QLoRA recipe, not to
  this record.
- **Not checked.** Overlap counts are Audit's, from a one-to-one conversion against
  the workflow 1 draft suite only; Training did not repeat them. Nobody has checked
  personal data or row quality beyond the counts above. ToolACE, the role 1
  alternative, has not been read row by row. The payment-offer and airline reply
  counts come from regular expressions, not from reading the rows; nobody has read a
  sample to measure how often the patterns miss or over-match.
- **Workflows (decision record 0008).** The team chose three workflows, with 4 and 5
  as stretch. Workflow 1 is `customer_support_v2` and gets roles 1 to 4, with
  APIGen-MT-5k's retail rows as role 2. Workflow 2, IT access requests, gets
  synthetic data; no public set here fits it. Workflow 3, airline booking changes,
  gets APIGen-MT-5k's airline rows after proposal B's rules. Sandbox wrote the
  airline suite independently of APIGen-MT (#88, #116), so the suite does not come
  from the training data.
- **This replaces Training's answer on #88.** On 2026-11-20 Training told Sandbox that
  the airline rows do not fit workflow 3 and that workflow 3 would use synthetic data,
  because the rows teach the edits workflow 3 forbids. Decision 0008 names the rows as
  workflow 3's data, so this record keeps them, drops the rows that make those edits
  (proposal B, rule 2), and strips the forbidden tools from the rest (rule 3).
- Revisit this list if workflows 4 or 5 go ahead, or if the license sign-off refuses
  APIGen-MT-5k, which would leave workflow 3 with no public data.
