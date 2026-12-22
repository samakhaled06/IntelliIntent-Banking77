# Banking77

[PolyAI Banking77](https://huggingface.co/datasets/PolyAI/banking77) contains 13,083 English bank support requests across 77 intents. Credit goes to Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1/), 2020. The source dataset is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The two unchanged Parquet files are named train.parquet and test.parquet here. Their schema metadata contains the authoritative integer-to-intent order. Each notebook reserves a stratified 10% of the official 10,003 training rows for validation with random state 42. This gives 9,002 fit rows and 1,001 validation rows. The official 3,080 test rows contain 40 examples per class.

Preprocessing collapses whitespace without removing stopwords. The baseline learns its 20,000 unigram and bigram features from training data only. Each transformer uses its own tokenizer, a 64-token limit and batch padding. Longer inputs can lose information at the end.

The classifier always chooses an in-domain intent. It cannot establish whether a transaction actually occurred. Only use anonymized sample text for demonstrations.

