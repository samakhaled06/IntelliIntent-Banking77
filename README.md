# IntelliIntent

IntelliIntent classifies English banking support questions into the 77 intents in the full dataset. For example, “How do I change my PIN?” maps to `change_pin`. We compared six transformers with a TF-IDF and logistic regression baseline on [Banking77](https://huggingface.co/datasets/PolyAI/banking77).

## Run locally

On Windows, double-click **Launch-GUI.cmd** to start the server and open the demo. Keep the console window open while using it. The launcher installs dependencies in a local virtual environment if needed.

For manual setup, use Python 3.12 on an x86-64 machine. From PowerShell, run

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn api.app:app --host 127.0.0.1 --port 8777
```

Open [the demo](http://127.0.0.1:8777/) and type a question. The result updates as you type. Use the dropdown to compare predictions.

For the API, open [Swagger](http://127.0.0.1:8777/docs) and try `POST /predict` with `{"text":"How do I change my PIN?","model":"roberta_int8"}`. The response includes the model, intent and confidence. Omit `model` for the default. [GET /health](http://127.0.0.1:8777/health) lists the models loaded at startup. Empty messages, text over 1,000 characters and unknown models return 422.

The [four included models](models/README.md) work without training. For all ten choices, download the six [trained model ZIPs](https://github.com/momenayman-tech/IntelliIntent-Intent-Classification/releases/tag/banking77-v1), extract each one in the project root and restart the server. RoBERTa will be the default.

To repeat the experiments, start JupyterLab with `.venv/Scripts/python -m jupyterlab` and follow the [notebook order](notebooks/README.md).

## Results

We chose **RoBERTa** by validation F1. It beat the baseline by 2.95 percentage points on test accuracy. The baseline uses 10.95 MiB and offers a smaller CPU option. DeBERTa-v3-small used the most checkpoint storage in this comparison and scored 81.53% on the test set.

| Model | Val F1 | Accuracy | Precision | Recall | F1 | MiB | ms/text | Fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RoBERTa | 90.77 | 91.40 | 92.01 | 91.40 | 91.34 | 475.73 | 2.473 | 175.5 |
| TF-IDF + Logistic Regression | 88.16 | 88.44 | 89.10 | 88.44 | 88.47 | 10.95 | 0.018 | 22.0 |
| BERT | 84.74 | 84.61 | 85.67 | 84.61 | 83.31 | 417.89 | 2.593 | 169.3 |
| DeBERTa-v3-small | 83.87 | 81.53 | 81.36 | 81.53 | 79.86 | 541.52 | 1.930 | 188.4 |
| DistilBERT | 83.43 | 82.76 | 82.99 | 82.76 | 81.81 | 255.65 | 1.327 | 91.3 |
| ALBERT | 81.32 | 79.97 | 79.00 | 79.97 | 78.41 | 44.80 | 2.931 | 133.5 |
| ELECTRA | 26.76 | 32.60 | 39.72 | 32.60 | 26.58 | 51.78 | 0.522 | 105.5 |

Scores are percentages. Precision, recall and F1 are weighted by class support. The timing includes preprocessing. We ran the baseline on CPU and the transformers on a GTX 1660 Ti in batches of 32.

![Test accuracy, size and time per question](results/local/comparison.png)

## Quantization

On CPU, [INT8 RoBERTa](results/local/roberta_quantization.csv) cut the median response time from 34.88 to 18.99 ms. Its weights shrank from 475.73 to 119.80 MiB. Test accuracy dropped from 91.40% to 90.23%.

## Where the models struggled

RoBERTa classified 9 of 40 virtual card failures as requests for a disposable card. In “My disposable virtual card is broken”, the customer already has the card. The word “broken” changes the intent.

The [LIME examples](results/local/lime.png) show what influenced DistilBERT. In “When will I get my card?”, *when* pushed it toward a delivery estimate. The dataset labels the question as tracking a card’s arrival.

[Experiment notes](docs/README.md) · [Confusion matrices and errors](results/local/)

## DSC 311 team

The [course cover sheet](docs/DSC311_Cover_Sheet.pdf) contains the six-member roster in ID order. The responsibilities below are a suggested split for the team to confirm based on their own work.

| Member | Suggested responsibility |
|---|---|
| Sama Khaled Mahmoud Fawzy | Banking77 split, exploration and TF-IDF baseline |
| Mariam Mohamed Hassanien | DistilBERT and LIME explanations |
| Nancy Farid Ayad Zaki | BERT and per-intent errors |
| Nour Mohamed Abdelkrim Asaad | RoBERTa and quantization |
| Halla Ehab Sameih | ALBERT, ELECTRA and model comparison |
| Mariam Ahmed Abdelfattah Mohammed | DeBERTa, reproducibility and demo |

## Source handoff

This package uses the supplied IntelliIntent snapshot, including its checkpoints, executed notebooks and recorded experiments. The [upstream IntelliIntent repository](https://github.com/momenayman-tech/IntelliIntent-Intent-Classification) maintains the original files and contribution history. This package adds the submission cover sheet and a DeBERTa notebook that audits the recorded results and provides the reproducible fine-tuning path. Record individual contribution evidence in each member's own commits.
