# Running the experiments

Use a fresh kernel for each notebook. The saved outputs are enough to review the results. Rerunning training replaces the local checkpoints.

- 00 explores the data and tunes logistic regression.
- 01–05 train DistilBERT, BERT, RoBERTa, ALBERT and ELECTRA. Each downloads its pretrained weights on the first run. A CUDA GPU is recommended.
- 06 audits the recorded DeBERTa-v3-small run and provides fine-tuning and checkpoint evaluation cells. Set `RUN_TRAINING = True` to reproduce training. To replay inference, extract the linked checkpoint, set `RECHECK_CHECKPOINT = True`, and run the notebook from the top. The same test split and weighted metrics are used for both paths.
- 07 compresses DistilBERT and explains two predictions with LIME.
- 08 compares the CSVs from 00–06 and checks the confusion matrices.
- 09 and 10 compress the baseline and RoBERTa using the weights from 00 and 03.
