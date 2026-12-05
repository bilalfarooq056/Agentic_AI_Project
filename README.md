# MedAudit — Human-in-the-Loop Healthcare Compliance Audit Agent

**An evidence-grounded, educational audit assistant built using synthetic healthcare data, machine-learning risk signals, policy retrieval, LangGraph, a local LLM, and human review.**

[**Explore the interactive showcase**](https://medaudit-ai-showcase.streamlit.app/) · [**Browse the GitHub repository**](https://github.com/bilalfarooq056/Agentic_AI_Project)

> **Important:** The public Streamlit showcase displays **precomputed results** from synthetic encounters. It does **not** execute a new Llama 3.1/Ollama audit. The full agent is a separate application intended to run locally with the required dependencies and Ollama. MedAudit is a student/portfolio project, not a clinical, reimbursement, or legal compliance determination system.

## What MedAudit does

MedAudit helps a reviewer examine a synthetic healthcare encounter using several distinct evidence sources:

1. **Clinical evidence:** documentation coverage, encounter/diagnosis consistency, and potential clinical mismatches.
2. **Billing evidence:** unusual procedure-cost ratios and high-acuity procedures associated with wellness encounters.
3. **ML supporting signal:** a trained XGBoost classifier estimates the likelihood of a clinical mismatch, using a configured risk-flag threshold. This is **not** a final audit decision.
4. **Policy retrieval:** embeddings retrieve potentially relevant CMS/Medicare policy excerpts. Retrieval relevance alone does **not** establish that a policy applies to an encounter.
5. **Agentic assessment:** LangGraph coordinates evidence gathering, an Ollama-hosted Llama 3.1 assessment, automated consistency validation, and a **human review checkpoint**.
6. **Review outcomes and exports:** a reviewer can approve a validated assessment, request another investigation, or reject/close it. Audit snapshots can be exported as JSON logs and Markdown reports.

**Human approval means that a reviewer accepted the assessment, not that the encounter was certified compliant.** When the evidence or model is insufficient, the system can record an inconclusive outcome and require manual follow-up.

## Live interactive showcase

**Open:** https://medaudit-ai-showcase.streamlit.app/

The hosted showcase is a lightweight, read-only view of previously generated audit results. Visitors can:

- Inspect a saved synthetic audit case and its final human-review outcome.
- Compare clinical documentation coverage and completeness with progress bars.
- Compare the ML risk score against its flagging threshold.
- See the billing ratio relative to the encounter-class median.
- Explore a population histogram and a scatter plot, derived from the processed synthetic billing and saved ML-prediction datasets.
- Read the original saved assessment and download its JSON/Markdown report.

**Included saved example:** *Multiple Risk Signals — Human Rejected*. Its final outcome is **inconclusive; manual follow-up required**. Automated assessment validation passed, but the human reviewer did **not** approve the assessment. Other cases should be added only after their original saved outcomes have been verified and reviewed for publication.

The showcase does not accept real patient information, run Ollama, train a model, or make live compliance decisions. Charts shown in Streamlit are not embedded in the downloadable Markdown report.

## Architecture and workflow

```mermaid
flowchart TD
    A["Synthea synthetic encounters<br/>and CMS-related datasets"] --> B["Cleaning, preprocessing<br/>and audit-case preparation"]
    P["CMS / Medicare policy material"] --> Q["Policy chunks and embeddings"]
    B --> C["Clinical and billing evidence datasets"]
    C --> D["ML features and XGBoost model"]
    C --> E["Clinical and billing evidence tools"]
    D --> F["ML risk tool"]
    Q --> G["Policy retrieval tool"]
    E --> H["LangGraph evidence collection"]
    F --> H
    G --> H
    H --> I["Ollama / Llama 3.1<br/>evidence-grounded assessment"]
    I --> J["Assessment validation"]
    J --> K{"Human reviewer"}
    K -->|Approve validated assessment| L["Accepted assessment"]
    K -->|Request more evidence| H
    K -->|Reject or close| M["Inconclusive / manual follow-up"]
    L --> N["Audit result and JSON / Markdown export"]
    M --> N
    N --> O["Reviewed synthetic snapshots<br/>in public Streamlit showcase"]
```

The public showcase uses **saved outputs**, not the live LangGraph execution path. The full application uses a local SQLite checkpoint to preserve audit state and review interruptions across restarts.

## Repository structure

```text
Agentic_AI_Project/
├── README.md                        # This guide
├── .gitignore
└── medaudit_project/
    ├── app/
    │   ├── main.py                  # Full local Streamlit audit application
    │   ├── agents/                  # LLM assessment agent
    │   ├── graph/                   # LangGraph workflow and validation
    │   ├── tools/                   # Clinical, billing, ML, policy tools
    │   ├── rag/                     # Policy embeddings and retrieval code
    │   ├── human_review/            # Human-in-the-loop decisions
    │   └── reports/                 # Audit snapshot export
    ├── data/processed/
    │   ├── synthea/                 # Synthetic audit, clinical, billing evidence
    │   ├── policies/                # Policy chunks, metadata, embeddings
    │   └── cms_ml_dataset.csv
    ├── models/                      # ML model and supporting artifacts
    ├── notebooks/                   # Data exploration, preparation and ML work
    ├── demo/
    │   ├── streamlit_app.py         # Public precomputed-results showcase
    │   ├── requirements.txt         # Lightweight showcase dependencies
    │   └── demo_cases/             # Reviewed synthetic JSON / Markdown exports
    └── requirements.txt            # Full local AI application dependencies
```

## Quick start: the lightweight showcase (no Ollama required)

Use this path if you want to explore the project without setting up the full agent.

```bash
git clone https://github.com/bilalfarooq056/Agentic_AI_Project.git
cd Agentic_AI_Project

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r medaudit_project/demo/requirements.txt
python -m streamlit run medaudit_project/demo/streamlit_app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`). The histogram and scatter plot read the included processed synthetic datasets; keep their paths intact.

## Run the full MedAudit agent locally

The full application is different from the public showcase. It uses more dependencies, the model artifacts and a **locally accessible Ollama server**.

1. Install a compatible Python version and [Ollama](https://ollama.com/), and ensure your environment has sufficient resources for the model.
2. From a fresh clone, create and activate a virtual environment (see above), then install the full requirements:

   ```bash
   cd medaudit_project
   python -m pip install -r requirements.txt
   python -m pip check
   ```

3. Download the model, and make sure the Ollama service is running:

   ```bash
   ollama pull llama3.1
   ollama list
   ```

   The application's LLM client is configured for `http://localhost:11434`. Start the Ollama service if it is not already running on your operating system.

4. From **inside `medaudit_project/`**, launch the full dashboard:

   ```bash
   python -m streamlit run app/main.py
   ```

5. Enter a **synthetic** encounter ID from `data/processed/synthea/audit/audit_cases.csv`. Review the collected evidence and proposed assessment; use the reviewer controls to approve, request more investigation, or reject/close. Audit snapshots may be exported through the report interface.

**Notes:** The full dependency set was used in a local development environment, but a clean installation on every Python/OS combination has not been certified. The first policy-embedding-model download may require network access. If Hugging Face model files are already cached locally, an offline launch may be possible. Do not load `.pkl` files from untrusted sources: Python pickle deserialization can execute code.

## Reproducibility and basic checks

From the repository root, with the appropriate environment active:

```bash
# Syntax checks for the application and showcase
python -m compileall -q medaudit_project/app medaudit_project/demo

# Verify installed dependencies in the active environment
python -m pip check

# Confirm the public demo's example and report are present
ls medaudit_project/demo/demo_cases/
```

A syntax/import pass alone does **not** prove an end-to-end audit. For the full app, verify locally that a synthetic case loads, the four evidence types appear, the LLM produces an assessment, validation runs, and a human review can be completed. Check the final checkpoint status and exported report rather than assuming an automated validation pass means human approval.

## Technologies

| Area | Implementation |
|---|---|
| User interface | Streamlit |
| Orchestration | LangGraph |
| Local LLM | Ollama / Llama 3.1 |
| ML supporting signal | XGBoost / scikit-learn ecosystem |
| Data and analysis | Python, pandas, NumPy, Jupyter notebooks |
| Policy retrieval | Sentence Transformers embeddings and NumPy similarity search |
| Human review persistence | LangGraph SQLite checkpoints |
| Public visualizations | Altair, pandas and Streamlit |

## Team contributions

This repository preserves both contributors' work through separate commits and pull requests.

| Contributor | Workstream | Evidenced project contributions |
|---|---|---|
| **Hussain Abbas** ([@hussain-abbas11](https://github.com/hussain-abbas11)) | Data engineering and ML | CMS/Synthea exploration and preprocessing notebooks, construction of synthetic audit cases, clinical and billing evidence datasets, ML training and evaluation artifacts, model thresholds and saved predictions. [PR #1](https://github.com/bilalfarooq056/Agentic_AI_Project/pull/1) |
| **Bilal Farooq** ([@bilalfarooq056](https://github.com/bilalfarooq056)) | Agentic AI and application engineering | Evidence tool integration, LangGraph orchestration and validation, Ollama agent, policy retrieval integration, human review, Streamlit dashboard, persistent checkpointing, model-failure handling, audit exports, and the public results showcase. [PR #2](https://github.com/bilalfarooq056/Agentic_AI_Project/pull/2) · [PR #3](https://github.com/bilalfarooq056/Agentic_AI_Project/pull/3) |

Data-to-agent integration, testing and the final presentation were collaborative efforts. These descriptions reflect visible project deliverables, not claims that either member trained or fine-tuned the pretrained Llama 3.1 model.

## Scope, limitations and responsible use

- **Synthetic data only.** Do not enter or publish real patient or protected health information (PHI).
- **Human-supervised decisions.** Validation checks evidence consistency; they do not determine clinical/legal compliance, and human approval does not certify compliance.
- **Risk is not proof.** Elevated billing ratios or model scores are signals to investigate, not verified overbilling or misconduct.
- **Policy retrieval is preliminary.** Similarity-matched policy excerpts may be relevant, but applicability must be checked independently.
- **Data can be incomplete.** The encounter-level extracts may omit context that a real reviewer would need.
- **Model fallbacks and checkpoints matter.** Model failures can lead to inconclusive/manual-review outcomes; stored checkpoints and exported snapshots should not be confused with automatically approved results.
- **Public demo vs. full agent.** The online site is a precomputed teaching/portfolio showcase and should not be described as a live audit service.

## Links

- [Interactive MedAudit showcase](https://medaudit-ai-showcase.streamlit.app/)
- [Source repository and commit history](https://github.com/bilalfarooq056/Agentic_AI_Project)
- [Data/ML contribution — PR #1](https://github.com/bilalfarooq056/Agentic_AI_Project/pull/1)
- [Agent/application contribution — PR #2](https://github.com/bilalfarooq056/Agentic_AI_Project/pull/2)
- [Showcase contribution — PR #3](https://github.com/bilalfarooq056/Agentic_AI_Project/pull/3)
