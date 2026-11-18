# 0005. The approved collection of training datasets

Date: 2026-11-11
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
training data for workflow 1 (`workflows/customer_support_v1.yaml`: `read_ticket`,
`retrieve_record`, `update_record`, `escalate`):

1. General tool-use training.
2. Customer-service training with tools and a policy.
3. Customer-service training with no tools.
4. Training on when not to call a tool.

Every revision, license, and row count below was read from the Hub API and the Hub
dataset viewer on 2026-11-11. Revisions are the dataset repo's commit on that date.

## Options considered

### Candidates kept

| Dataset | Revision | License | Rows | Format | Role |
|---|---|---|---|---|---|
| [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | `dae3e1d28cfbcf4b915c04ea1e072030529b4bda` | apache-2.0 | 1,893 multi-turn conversations (`func_calling` config) | Hermes `<tool_call>` tags, the format vLLM's `hermes` parser reads for Qwen3 | 1 |
| [`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE) | `6bda777c88d21e5a204703c1ee45597a8fa4f734` | apache-2.0 | 11,300 conversations | System prompt plus conversation; some rows in Chinese | 1, alternative |
| [`Salesforce/APIGen-MT-5k`](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | `abc4a517d67c541f85f6470cbd8fd3186b36830e` | **cc-by-nc-4.0** | 5,000 multi-turn trajectories | Human, assistant, function call, and observation turns, with tools and a policy system prompt | 2 |
| [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | `430d1a89bd93bd1fa23c16f29dd53e73f0087443` | cdla-sharing-1.0 | 26,872 single-turn pairs, labelled by intent (for example `cancel_order`) | Instruction and response; no tools | 3 |
| [`nvidia/When2Call`](https://huggingface.co/datasets/nvidia/When2Call) | `0582f7749df63a96fdc3070932e83e72396ace53` | cc-by-4.0 | 15,000 conversations (`train_sft` split) | Messages plus tool list; targets include declining to call | 4 |
| [`MadeAgents/xlam-irrelevance-7.5k`](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) | `34323bf09efc7e4a394998a0fa91ff997617c369` | cc-by-4.0 | 7,500 single-turn queries | Query plus tools no tool can answer | 4, alternative |

APIGen-MT-5k: I read only the first 100 of its 5,000 rows. Every one is an airline
task with 14 tools, including `transfer_to_human_agents` (an escalation) and
`cancel_reservation`. No tool name matches a workflow 1 tool. Its topic, in the rows
read, is airline service, not workflow 1's support tickets.

### Candidates dropped

| Dataset | Why |
|---|---|
| `Salesforce/xlam-function-calling-60k` (cc-by-4.0) | Gated: a person must accept terms on the Hub before anyone can read it. Can be added if the team wants it and a person accepts |
| `argilla/apigen-function-calling` (cc-by-4.0, 109,402 rows) | Republishes xLAM rows outside the gate (`origin: "xLAM"`); same terms question |
| `glaiveai/glaive-function-calling-v2` (apache-2.0, 112,960 rows) | Own text format, needs a parser; 5,209 of its rows are already in the Hermes set's `glaive_func_calling` config |
| `interstellarninja/toolace_hermes_tool_use`, `allenai/Dolci-Instruct-SFT-Tool-Use`, `BitAgent/tool_calling` | No license in the dataset card metadata |
| `Tobi-Bueck/customer-support-tickets` | cc-by-nc-4.0, mostly German, tickets only with no responses or tools |
| `gorilla-llm/Berkeley-Function-Calling-Leaderboard`, When2Call `test` split | Benchmarks, not training data |

## Decision

Proposed: approve four datasets, one per role, each pinned at the revision above.

| Role | Dataset |
|---|---|
| 1. General tool use | `NousResearch/hermes-function-calling-v1`, `func_calling` config |
| 2. Customer service with tools | `Salesforce/APIGen-MT-5k`, if the team accepts its non-commercial license |
| 3. Customer service, no tools | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` |
| 4. When not to call | `nvidia/When2Call`, `train_sft` split |

Four means one converter per format and one candidate per role per workflow.

## Consequences

- **License.** APIGen-MT-5k is non-commercial. A course project is non-commercial, but
  the plan says the data agent flags license questions for a human, so a person signs
  off here. If the team says no, role 2 has no candidate on this list.
- **The base model may have seen these sets.** Hermes, Glaive, and xLAM data are old
  and widely used. If Qwen3-8B was trained on them, a role 1 fine-tune may change
  almost nothing. That outcome is a valid "no regression" result, but it is not
  evidence that TuneCheck catches anything.
- **Overlap.** Bitext is customer support, the same topic as workflow 1. The 100
  APIGen-MT-5k rows read are airline service. The data check (#58) runs on every
  converted set before training, against every saved suite of the workflow: draft,
  frozen, dev, calibration, the verification set, and the `task_heldout` tickets.
  Sandbox's `workflow_suites(workflow)` (#72) returns them.
- **Privacy.** Not checked for any dataset here. The data check's privacy rule runs on
  each converted set and sends text that looks like a real email, phone number, SSN,
  or card to a person.
- **Sharing terms.** Bitext's CDLA-Sharing-1.0 attaches terms to shared copies. The
  converted copy goes to a private Hub repo. Whether that counts as sharing is an
  open question for the person who signs off on licenses.
- **Open question: does an adapter inherit a non-commercial license?** An adapter
  trained on APIGen-MT-5k (cc-by-nc-4.0) may carry its restriction. This record does
  not decide it; the person who signs off on licenses does.
- **Format.** Each set needs a converter to Qwen3's chat template with tools. That is
  four converters, all owned by the data agent.
- **Size.** Each fine-tune samples a fixed number of rows with a fixed seed, so
  candidates are comparable. The number belongs to the fixed QLoRA recipe, not to
  this record.
- **Not checked.** I read one sample row per split, and 100 rows of APIGen-MT-5k. I did
  not check duplicates, personal data, or row quality. The data agent does that.
- Workflows 2-5 are not chosen yet. Revisit this list once they are.
