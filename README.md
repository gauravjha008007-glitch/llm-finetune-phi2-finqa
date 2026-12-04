# Financial Q&A: Fine-tuning Phi-2 with QLoRA

Fine-tune **Microsoft Phi-2 (2.7B parameters)** to answer questions about company annual reports (SEC 10-K filings) concisely and only from a given passage, using **4-bit QLoRA** on a free Colab T4 GPU. Evaluated with ROUGE-L and an **LLM judge**, and served in a **Streamlit Q&A app** with a grounding check.

## Results

Evaluated on **150 questions from 7 companies held out from training**.

| Metric | Base Phi-2 | Fine-tuned |
|---|---|---|
| **LLM-judge accuracy** (gpt-oss-120b on Groq) | 83.3% | **92.0%** |
| ROUGE-L | 0.605 | **0.656** |
| Average answer length (reference: 22.3 words) | 23.6 words | 21.3 words |

- Fine-tuning **fixed 16 answers and broke 3**, roughly halving the error rate. A McNemar test on those disagreements gives **p ≈ 0.004**.

| Efficiency | Value |
|---|---|
| GPU memory, 16-bit → 4-bit | **5.6 GB → 1.78 GB** |
| Peak GPU memory during training | **5.92 GB** (free T4, 15 GB) |
| Training time | about 35 minutes (1 epoch, 365 steps) |
| Trained adapter size | **91 MB** (vs 5.6 GB for the full model) |

## Approach

1. **Data:** [`virattt/financial-qa-10K`](https://huggingface.co/datasets/virattt/financial-qa-10K), 7,000 question-answer pairs from 2023 10-K filings of 69 companies. Duplicate questions removed.
2. **Leakage-safe split by company:** 7 companies held out for testing and 4 for validation, so the model is always evaluated on companies it never saw.
3. **Prompt:** Phi-2's `Instruct: … Output:` format, asking for a one-sentence answer using only the context.
4. **QLoRA:** base model loaded in 4-bit NF4 with double quantization; LoRA adapters (rank 16, alpha 32) on the attention and MLP layers (`q_proj`, `k_proj`, `v_proj`, `dense`, `fc1`, `fc2`), under 1% of parameters trained.
5. **Loss on answers only:** prompt tokens are masked with `-100`, and an end-of-text token teaches the model to stop.
6. **Evaluation:** greedy decoding for both models; ROUGE-L for wording overlap, plus an LLM judge (gpt-oss-120b on Groq) for correctness, because ROUGE-L can't tell a correct long answer from a wrong one.

## Key findings

- **The base model was already strong** (83%), because the task is mostly extractive: the answer is usually written in the passage.
- **Fine-tuning mainly taught answer style:** short, direct answers that match the references (for example "$2.3 billion" instead of restating the question), and finishing answers cleanly instead of breaking off mid-sentence.
- **Remaining failure modes:** incomplete answers to two-part questions, and occasional garbled words from a small model.
- **Reproducibility:** the newest `transformers` release broke Phi-2 generation, so library versions are pinned.

## Streamlit app

- Answers with the **fine-tuned** model, and optionally with the **base** model side by side (the same loaded model with the adapter switched off).
- Runs a **grounding check** on Groq: is the answer supported by the passage?
- Loads any held-out test question with its reference answer.

## Project structure

```
llm-finetune-phi2-finqa/
├── app.py                       # Streamlit Q&A app
├── adapter/                     # trained LoRA adapter (91 MB) and tokenizer files
├── results/
│   └── test_results.csv         # 150 test questions, both models' answers and judge verdicts
├── notebooks/
│   └── 01_llm_finetune.ipynb    # data, baseline, QLoRA training, evaluation, app launch
└── requirements.txt
```

## Run it

The app needs an **NVIDIA GPU** (4-bit loading uses bitsandbytes). The easiest option is Google Colab with a T4 runtime:

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key          # for the grounding check
streamlit run app.py
```

In Colab, launch it with `--server.enableCORS false --server.enableXsrfProtection false` and open it with `google.colab.output.serve_kernel_port_as_iframe(8501)`, as shown at the end of the notebook. Never commit your API key; the notebook reads it from Colab Secrets.

## Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA/QLoRA) · bitsandbytes · Datasets · Evaluate (ROUGE) · Groq API · Streamlit

## Data

Question-answer pairs from [virattt/financial-qa-10K](https://huggingface.co/datasets/virattt/financial-qa-10K), based on public SEC 10-K filings. The dataset page does not state a licence; this project uses it for non-commercial research and education.
