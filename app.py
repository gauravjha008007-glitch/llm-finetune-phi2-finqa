import os
import time

import pandas as pd
import streamlit as st
import torch
from groq import Groq
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ADAPTER = os.environ.get("ADAPTER_PATH", "adapter")
EXAMPLES = os.environ.get("EXAMPLES_PATH", "results/test_results.csv")

st.set_page_config(page_title="10-K Q&A: fine-tuned Phi-2", layout="wide")


@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained("microsoft/phi-2")
    tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", quantization_config=bnb,
                                                device_map="auto", torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()
    return tok, model


@st.cache_resource
def groq_client():
    return Groq(api_key=os.environ["GROQ_API_KEY"])


@st.cache_data
def load_examples():
    return pd.read_csv(EXAMPLES)


def build_prompt(context, question):
    return ("Instruct: Answer the question using only the context. Answer in one sentence.\n"
            f"Context: {context}\nQuestion: {question}\nOutput:")


def answer(context, question, fine_tuned=True):
    batch = tok(build_prompt(context, question), return_tensors="pt").to(model.device)
    kwargs = dict(max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    with torch.no_grad():
        if fine_tuned:
            out = model.generate(**batch, **kwargs)
        else:
            with model.disable_adapter():
                out = model.generate(**batch, **kwargs)
    text = tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip().split("\n")[0].strip()


def grounding_check(context, question, ans):
    prompt = (f"Context: {context}\nQuestion: {question}\nAnswer: {ans}\n\n"
              "Is the answer fully supported by the context? Start your reply with SUPPORTED or "
              "NOT SUPPORTED, then give one short sentence explaining why.")
    r = groq_client().chat.completions.create(
        model="openai/gpt-oss-120b", messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=400, reasoning_effort="low")
    return (r.choices[0].message.content or "").strip()


tok, model = load_model()
examples = load_examples()

st.title("📄 Annual Report Q&A: fine-tuned Phi-2")
st.caption("Phi-2 (2.7B) fine-tuned with 4-bit QLoRA on SEC 10-K question-answer pairs · "
           "grounding check by gpt-oss-120b on Groq")

c1, c2, c3 = st.columns(3)
c1.metric("Judge accuracy (base → fine-tuned)", "83% → 92%")
c2.metric("ROUGE-L (base → fine-tuned)", "0.605 → 0.656")
c3.metric("GPU memory (16-bit → 4-bit)", "5.6 → 1.8 GB")

st.sidebar.header("Load a test example")
idx = st.sidebar.selectbox(
    "Held-out test question", range(len(examples)),
    format_func=lambda i: f"{examples.loc[i, 'ticker']}: {examples.loc[i, 'question'][:60]}...")
compare = st.sidebar.checkbox("Also answer with base Phi-2", value=True)
check = st.sidebar.checkbox("Grounding check with Groq", value=True)

ex = examples.loc[idx]
context = st.text_area("Context (a passage from an annual report)", value=ex["context"], height=160, key=f"c{idx}")
question = st.text_input("Question", value=ex["question"], key=f"q{idx}")

if st.button("Answer", type="primary"):
    t0 = time.time()
    ft = answer(context, question, fine_tuned=True)
    st.subheader("Fine-tuned Phi-2")
    st.success(ft)
    st.caption(f"Generated in {time.time() - t0:.1f} s")

    if compare:
        st.subheader("Base Phi-2 (no fine-tuning)")
        st.info(answer(context, question, fine_tuned=False))

    if context == ex["context"] and question == ex["question"]:
        st.subheader("Reference answer")
        st.write(ex["answer"])

    if check:
        st.subheader("Grounding check (Groq)")
        verdict = grounding_check(context, question, ft)
        if verdict.upper().startswith("NOT"):
            st.error(verdict)
        else:
            st.success(verdict)