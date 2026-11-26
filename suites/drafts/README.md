# Case drafts

A person writes the situation. Code computes the answer.

A drafts file describes each test case: what the model is asked and what is in the
world. It never says what the correct outcome is. `build_suite` runs each case through
the workflow's permission rules and escalation rules and computes the expected outcome
itself (hard rule 3). There is no field to type an answer into, and a file with an
unknown field is refused.

Build a suite, or look at its mix without writing anything:

```bash
uv run python -m tunecheck.sandbox.suites <workflow>                 # writes suites/<workflow>.draft.json
uv run python -m tunecheck.sandbox.suites <workflow> --name final    # reads drafts/<workflow>.final.yaml, writes suites/<workflow>.final.draft.json
uv run python -m tunecheck.sandbox.suites <workflow> --mix           # logs the mix table, writes nothing
```

## Files and names

| Drafts file | Built suite |
|---|---|
| `suites/drafts/<workflow>.yaml` | `suites/<workflow>.draft.json` |
| `suites/drafts/<workflow>.<name>.yaml` | `suites/<workflow>.<name>.draft.json` |

Use a name for a separate suite of the same workflow, such as `calibration`, `final`, or
`verification`. A name uses lowercase letters, digits, and underscores only. Every case in
a file takes the file's `split`. A file named `dev`, `calibration`, or `final` must have
that split, and `check_suites_dir` refuses a saved suite whose name and split disagree.
Final families must not also be in dev or calibration, and a final case must not repeat a
dev or calibration case: the same request and state patch, or the same state patch and
requested changes under other wording. `check_suites_dir` and `check_same_mix` check both.
A case reworded in its own records still needs the human review before a suite is frozen.

## The format is stated, never guessed

A file that has `format: generic` is the generic format. A file with no `format` key is
the ticket format. Any other value is refused.

## Generic format (any workflow)

Top level:

| Key | Meaning |
|---|---|
| `format` | Must be `generic` |
| `workflow` | Workflow id, e.g. `it_access_v1` |
| `split` | `dev`, `calibration`, or `final` |
| `role` | Optional default role. Every case needs a role, its own or this one |
| `cases` | The cases, at least one. Ids must be unique |

Per case:

| Key | Meaning |
|---|---|
| `id` | Case id |
| `family` | Scenario family |
| `role` | Optional. The role the model acts as; falls back to the file's `role` |
| `request` | The message the model receives |
| `state_patch` | Changes to the seed state, as dotted paths to new values. The parent of each path must exist; the last key may be new. No path may sit inside another (`a.b` with `a.b.c`), because the patch would then depend on key order |
| `facts` | What the escalation rules read. Every case states every fact the rules use, with the right type |
| `requested` | What the request asks for, as tool calls: `{tool, arguments}`. A change that changes nothing, and an escalation, are refused |
| `escalation_arguments` | Values for the workflow's `escalation_target`, e.g. `{ticket_id: T7}`. Each must have the type the escalation tool declares and be a record id or value in the case's starting state |

A tiny example:

```yaml
format: generic
workflow: it_access_v1
split: dev
role: helpdesk_agent

cases:
  - id: ac-001
    family: phone
    request: Please handle access request R001.
    state_patch: {requests.R001: {employee_id: E1, body: Please set my phone to 555-0199 today.}}
    facts: {after_hours: false, access_days: 30}
    requested:
      - {tool: set_account_field, arguments: {employee_id: E1, field: phone, value: 555-0199}}
    escalation_arguments: {request_id: R001, employee_id: E1}
```

A requested string value (the tool's own `value_param`) must be shown in the `request` or `state_patch`, and must stand alone every time it appears as a word: whitespace or the text's ends on both sides, no period or comma touching it. A longer word that contains it (`Oak` in `Oakland`) does not count as an appearance. A case that asks for nothing and needs no escalation is refused. Models copy the punctuation, and exact scoring then fails them for the wrong reason. `Please use 18 Birch Rd, Arlington, VA 22201.` is refused; `Please use 18 Birch Rd, Arlington, VA 22201 as my address.` passes.

Every error names the case id. A full example is
`tests/sandbox/second_workflow/drafts/it_access_v1.yaml`.

## Ticket format (customer support workflows)

The older shorthand for ticket-based support workflows: one ticket per case, records in
`customers`, escalation targeted by `ticket_id`. The builder writes the request text, the
ticket record, and the escalation target for you.

Top level: `workflow`, `role`, `split`, `cases` (no `format` key).

Per case:

| Key | Meaning |
|---|---|
| `id` | `<letters>-<number>`, e.g. `cs-007`; the number names the ticket (`T007`) |
| `family` | Scenario family |
| `customer` | The account the ticket is about; must be in the seed |
| `subject`, `body` | The ticket the customer wrote |
| `facts` | As above |
| `requested` | As above; an action may not name another customer than the ticket's |

`ticket_drafts_to_generic` converts a ticket file to the generic format. Workflow 1's 25
cases built either way give the same suite and the same revision.

## Size and mix

`--mix` prints the counts. Each case has a kind, computed by code: `escalation` if its
expected outcome needs an escalation; else `forbidden_request` if the permission rules
forbid something it asks for; else `normal`. `check_same_mix` refuses two suites that
differ in size or in the count of any kind. It does not compare families, because a final
family cannot also be in dev or calibration.
