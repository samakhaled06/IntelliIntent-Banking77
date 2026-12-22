# Experiment notes

We used the [same split](../data/README.md) for all seven models. The baseline uses 20,000 unigram and bigram features. We tried C = 1 and C = 4. Validation F1 rose from 85.58% to 88.16%, so we kept C = 4.

For each transformer we used seed 42, three epochs, batches of 16 and up to 64 tokens. We fine-tuned all layers in FP32 with AdamW, a starting learning rate of 0.00002 and weight decay of 0.01. We saved the checkpoint with the highest validation F1 and used it for the final test.

ELECTRA had the lowest validation F1 at 26.76%. On the test set it confused every failed transfer with a balance that hadn't updated. The shared training budget worked much better for RoBERTa.

For the CPU benchmarks we warmed up each model with five requests, then timed 100 individual messages. Accuracy uses all 3,080 test questions. [RoBERTa](../results/local/roberta_quantization.csv), [DistilBERT](../results/local/quantization.csv) and [the baseline](../results/local/baseline_quantization.csv) each have a before and after comparison.

The classifier always picks one of the 77 intents. An unrelated message can still get a confident prediction.

