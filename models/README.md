# Saved models

The compact demo includes `roberta_int8` (default), `int8` (DistilBERT), `baseline` and `baseline_int8`. Keep both RoBERTa weight parts together. The API joins them at startup.

Download any of the [six FP32 checkpoints](https://github.com/momenayman-tech/IntelliIntent-Intent-Classification/releases/tag/banking77-v1) and extract the ZIP next to the project README. For example, the RoBERTa weights should be at `models/roberta/model.safetensors`. Restart the API after extraction.

| Notebook | Model ID |
|---|---|
| 01 | distilbert |
| 02 | bert |
| 03 | roberta |
| 04 | albert |
| 05 | electra |
| 06 | deberta |


The full package defaults to RoBERTa. Set `INTENT_MODEL` before startup to choose another installed model. Only load trusted checkpoint files.
