# Thai-English Document Assistant + Tiny GPT

Two separate parts:

1. **Document assistant** (`app.py`, `rag.py`): answers questions from your PDFs, with citations. Uses a pretrained model (Qwen) through Ollama.
2. **Tiny GPT** (`get_data.py`, `train_gpt.py`, `generate.py`): a character-level GPT built and trained from scratch. It continues text; it does not answer questions.

## Setup (Windows, Python 3.11)

    py -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt torch

Install Ollama from ollama.com, then:

    ollama pull qwen2.5:7b

## Run the assistant

    .venv\Scripts\activate
    python -m streamlit run app.py

Open http://localhost:8501. Stop with Ctrl+C.

1. Upload one or more PDFs with selectable text.
2. Type a question in Thai or English and press Enter.
3. Read the answer, then open the source boxes to check it.

Smaller model (before starting): `ollama pull qwen2.5:3b`, then `set LLM_MODEL=qwen2.5:3b`

## Run the tiny GPT

    python get_data.py      (downloads data.txt)
    python train_gpt.py     (trains and saves gpt.pt)
    python generate.py      (type the start of a sentence)

If your training file is named `train_gpt_1.py`, use that name.

## Tiny GPT results

| Item | Value |
|---|---|
| Model | 4 layers, 6 heads, 1,916,451 parameters |
| Data | 30 Thai and English Wikipedia articles, 1.84 MB (CC BY-SA, see SOURCES.txt) |
| Training | 3000 steps, CPU |
| Validation loss | 5.635 to 1.595 |

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognized | Use `python -m streamlit run app.py` |
| LLM call failed, connection error | Open Ollama |
| Model not found | `ollama pull` the model named in the error |
| No text found | The PDF is scanned and needs OCR |
| Slow first answer | Models are loading or downloading |

## Limitations

- Answers can be wrong; check the sources.
- Thai text may extract badly from some PDFs.
- Uploaded files are not saved to disk by the app.
- Not yet included: agent tools, evaluation, personal data masking, cloud deployment.