# MedLoCoMo: A Long-Context Multi-Session Medical Dialogue Benchmark for Large Language Models

[Read the paper on arXiv](https://arxiv.org/abs/2607.22566)

MedLoCoMo generates long-context, multi-session medical dialogue benchmark samples from MIMIC-IV v3.1 and MIMIC-IV-Note v2.2.

- One patient = one MedLoCoMo sample
- One admission = one session
- Only two speakers: `Doctor` and `Patient`
- Dialogues are grounded in:
  - discharge notes
  - radiology notes
  - diagnoses ICD
  - procedures ICD
  - microbiology

Admissions without discharge notes are skipped. Re-running the same patient replaces that patient's output directory instead of appending to it.

The core benchmark artifacts for each patient are `combined_conversation.json`, the full chronological multi-session dialogue, and `benchmark_qa.json`, the final QA set paired with that dialogue.

## Data access

This repository distributes the generation code. We withdrew the patient-level files from the current GitHub release. Admission packets contain source discharge and radiology text, and prompt records embed those packets. Generated dialogues, summaries, QA, and evidence are also MIMIC-derived.

For local generation, obtain credentialed access to both [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) and [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/). These links provide the source datasets. Any release of the derived MedLoCoMo benchmark will be through credentialed PhysioNet access under the source data use agreement. See [PhysioNet's guidance on MIMIC-derived datasets](https://physionet.org/news/post/mimic-derived-datasets-models/).

## Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Layout

Expected defaults:

```text
data/
  mimic-iv/
    hosp/
  mimic-iv-notes/
```

## Commands

Run generation in an environment authorized for both source datasets. The model receives note text during generation. The examples use a local vLLM endpoint in that environment.

Set `SUBJECT_ID` to a subject from your authorized local data and `MODEL` to the name served by the local endpoint. Generate one patient's dialogues and QA together with:

```bash
python main.py generate-all \
  --subject-id "${SUBJECT_ID:?Set SUBJECT_ID}" \
  --provider vllm --base-url http://127.0.0.1:8000/v1 \
  --model "${MODEL:?Set MODEL}" --output-root MedLoCoMo
```

To run the stages separately:

```bash
python main.py generate-patient --subject-id "${SUBJECT_ID:?Set SUBJECT_ID}" \
  --provider vllm --model "${MODEL:?Set MODEL}" --base-url http://127.0.0.1:8000/v1 --output-root MedLoCoMo
python main.py generate-qa --subject-id "${SUBJECT_ID:?Set SUBJECT_ID}" \
  --provider vllm --model "${MODEL:?Set MODEL}" --base-url http://127.0.0.1:8000/v1 --output-root MedLoCoMo
```

For source data stored elsewhere, pass `--mimiciv-dir` and `--mimiciv-note-dir` to `generate-patient` or `generate-all`.

`generate-qa` requires that every admission folder already contains both `conversation.json` and `summary.json`.

## Locally generated benchmark files

Keep the entire output directory, including temporary files and logs, in your authorized environment.

```text
MedLoCoMo/
  <subject_id>/
    combined_conversation.json  # core chronological multi-session dialogue
    patient_summary.json
    benchmark_qa.json           # core benchmark QA set
    cross_admission_qa.json
    <hadm_id>/
      formed_packet.json
      prompt_record.json
      conversation.json
      summary.json
      qa.json
```

Per-patient generation writes to `MedLoCoMo/_tmp/<subject_id>/` first and only replaces `MedLoCoMo/<subject_id>/` after a successful run.

QA generation writes to `MedLoCoMo/_tmp/qa_<subject_id>/` first and only replaces QA artifacts on success.
