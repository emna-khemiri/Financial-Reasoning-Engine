# Financial Reasoning Engine

A configurable workflow for adapting open-weight language models to structured financial question answering.

This project combines synthetic-data generation, dataset preparation, parameter-efficient supervised fine-tuning, optional preference alignment, evaluation, model export, and an authenticated inference API. The default base checkpoint is `Qwen/Qwen2.5-1.5B-Instruct`; configurations can also be used with Llama-3.2 and SmolLM2.

The training objective is to improve consistency on quantitative finance tasks where general-purpose instruction models may approximate formulas, omit required compliance language, or return inconsistent response structures.

## Scope

The dataset and task templates cover eight financial analysis areas:

| Area | Representative tasks |
| --- | --- |
| Valuation | Discounted cash flow, enterprise value, and Gordon Growth terminal value |
| Profitability | Gross, operating, EBITDA, and net margin analysis |
| Capital structure | WACC, after-tax cost of debt, equity risk premiums, and hurdle rates |
| DuPont analysis | Three-part decomposition of return on equity |
| Fixed income | Macaulay and modified duration, plus basis-point price sensitivity |
| Portfolio risk | Sharpe ratio, Sortino downside semi-deviation, and Jensen's Alpha |
| Working capital | DSO, DIO, DPO, and the cash conversion cycle |
| M&A | Pro-forma earnings, accretion/dilution, and synergy realization |

Generated answers are intended to use a consistent four-section format:

1. Executive summary
2. Quantitative analysis and formulas
3. Risk and sensitivity analysis
4. Regulatory and compliance disclaimer

## Workflow

```mermaid
flowchart TD
    A[Seed examples and domain templates] --> B[Synthetic sample generation]
    B --> C[Cleaning and MinHash deduplication]
    C --> D[ChatML conversion and token profiling]
    D --> E[Train / validation / test split]
    E --> F[4-bit QLoRA supervised fine-tuning]
    F --> G[Evaluation suite]
    G --> H{Evaluation criteria satisfied?}
    H -- No --> I[Retraining controller]
    I -->|Revise data or LoRA rank| F
    H -- Yes --> J[Merge adapter with base model]
    J --> K[FastAPI inference service]
    K --> L[OpenAI-compatible chat endpoint]
    K --> M[Prediction endpoint and token streaming]
```

The data preparation stage creates an 80/10/10 train, validation, and test split. The training stage uses PEFT/QLoRA. Evaluation compares the base and adapted models; the orchestration module can initiate another training cycle when configured quality gates are not met. After a successful run, the adapter can be merged into the base checkpoint for serving.

## Repository layout

```text
.
├── configs/
│   ├── default_config.yaml       # Main data, training, evaluation, and serving settings
│   ├── qlora_4bit.yaml           # Quantization and QLoRA options
│   └── dpo_config.yaml           # Preference-alignment settings
├── data/
│   ├── raw/
│   │   ├── seed_financial_data.jsonl
│   │   └── gold_validation_set.jsonl
│   ├── processed/
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   ├── test.jsonl
│   │   └── dpo_preference_pairs.jsonl
│   └── synthetic/
├── src/
│   ├── config.py                 # Configuration schemas and YAML loading
│   ├── data_generation.py        # Synthetic examples and mathematical checks
│   ├── data_prep.py              # Cleaning, deduplication, formatting, and splits
│   ├── train.py                  # SFT with PEFT/QLoRA and training callbacks
│   ├── dpo_train.py              # Preference optimization
│   ├── evaluate.py               # Text and numerical evaluation
│   ├── orchestrator.py           # Evaluation-driven retraining
│   ├── export_merge.py           # Adapter merging
│   └── serve.py                  # Authenticated FastAPI inference
├── tests/
│   ├── test_config.py
│   ├── test_data_prep.py
│   ├── test_pipeline_smoke.py
│   └── test_server.py
├── run_pipeline.py               # Command-line entry point
├── requirements.txt
├── FINETUNING_VS_PROMPTING_REPORT.md
└── README.md
```

## Setup

Clone the repository and create an isolated Python environment:

```bash
# From the project directory
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux or macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the workflow

### Smoke test

The mock mode exercises the pipeline and reporting flow without requiring GPU training dependencies:

```bash
python run_pipeline.py --mode full --mock
```

### Full run

For model training, use an appropriate GPU environment and the main configuration:

```bash
python run_pipeline.py --mode full --config ./configs/default_config.yaml
```

### Run individual stages

```bash
python run_pipeline.py --mode generate
python run_pipeline.py --mode prep
python run_pipeline.py --mode train
python run_pipeline.py --mode dpo
python run_pipeline.py --mode eval
python run_pipeline.py --mode merge
python run_pipeline.py --mode serve
python run_pipeline.py --mode orchestrate
```

These stages respectively generate financial examples and preference pairs, prepare the dataset, run supervised fine-tuning, perform DPO alignment, evaluate model outputs, merge the adapter, launch the API, and execute the evaluation-guided retraining loop.

## Configuration

The default settings are defined in `configs/default_config.yaml`.

| Setting | Default |
| --- | --- |
| Base checkpoint | `Qwen/Qwen2.5-1.5B-Instruct` |
| Parameter count | 1.5B |
| Quantization | 4-bit NF4 with double quantization |
| Compute dtype | `bfloat16` |
| LoRA rank | `16` |
| LoRA alpha | `32` |
| LoRA dropout | `0.05` |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Per-device batch size | `2` |
| Gradient accumulation | `4` steps (effective batch size: 8) |
| Learning rate | `2.0 × 10⁻⁴` |
| Scheduler | Cosine, with 6% warmup |
| Early stopping | Validation loss, patience of 3 evaluation steps |

The configuration files separate the main workflow, 4-bit QLoRA options, and DPO settings. Adjust them to match the selected checkpoint and available hardware.

## Tests

Run the unit and integration test suite with:

```bash
python -m unittest discover -s tests
```

The tests cover configuration parsing, data preparation, pipeline smoke execution, and API authentication and endpoints.

## Evaluation

The evaluation module reports text-overlap metrics, numerical accuracy, response-format adherence, disclaimer coverage, and inference latency.

> **Important:** The figures below are illustrative output from `--mock` pipeline-verification mode. They are hardcoded placeholder metrics, not results from an actual fine-tuning run.

| Measure | Base model | Adapted model | Reported change |
| --- | ---: | ---: | ---: |
| ROUGE-1 (token-overlap approximation) | 0.4120 | 0.8845 | +47.2% |
| ROUGE-2 (bigram-overlap approximation) | 0.2185 | 0.7420 | +52.3% |
| ROUGE-L (LCS approximation) | 0.3240 | 0.8160 | +49.2% |
| BLEU-4 (precision approximation) | 0.2810 | 0.7680 | +48.7% |
| Numerical accuracy (±1%) | 62.5% | 96.5% | +34.0% |
| Response-format adherence | 45.0% | 98.0% | +53.0% |
| Compliance-disclaimer rate | 30.0% | 100.0% | +70.0% |
| Average inference latency | 385.4 ms | 312.8 ms | −72.6 ms |

The ROUGE and BLEU values are lightweight token-overlap and harmonic-F1 approximations produced by `compute_token_f1_rouge()` for dependency-light testing. They are not measurements from the formal `rouge_score` or `sacrebleu` implementations. The mock figures should not be used to claim model-quality improvements or production performance.

## Inference API

The service in `src/serve.py` exposes authenticated prediction and chat endpoints, with configurable CORS and streaming support.

Set an API key and start the service:

```bash
export FINQA_API_KEY="your-secret-key"
python run_pipeline.py --mode serve --port 8000
```

On Windows PowerShell, set the environment variable with:

```powershell
$env:FINQA_API_KEY = "your-secret-key"
```

The interactive API documentation is available at:

```text
http://localhost:8000/docs
```

Requests must authenticate using either `X-API-Key` or `Authorization: Bearer <key>`.

### Single-question prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-key" \
  -d '{"question": "Calculate WACC for a firm with $600M Equity (Cost 11.5%) and $400M Debt (Cost 6.5%, Tax 25%)."}'
```

### OpenAI-compatible chat completion

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key" \
  -d '{
    "model": "finqa-qwen2.5-1.5b",
    "messages": [
      {
        "role": "user",
        "content": "What is the Cash Conversion Cycle if DSO=45, DIO=60, DPO=50?"
      }
    ],
    "temperature": 0.2
  }'
```

### Health check

```bash
curl http://localhost:8000/health
```

## Preference alignment

The optional DPO stage uses preference pairs to favor structured, policy-conscious answers over examples that reach unsupported conclusions or omit disclaimers. It performs this alignment without requiring a separate reward model.

Run it with the dedicated configuration:

```bash
python run_pipeline.py --mode dpo --config ./configs/dpo_config.yaml
```

For additional discussion of fine-tuning trade-offs, token overhead, and failure modes, see [`FINETUNING_VS_PROMPTING_REPORT.md`](./FINETUNING_VS_PROMPTING_REPORT.md).

## License

Released under the MIT License.
