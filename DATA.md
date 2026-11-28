# Training data

## Protocol v2

FineWeb-Edu is web text filtered for educational content. We use the publisher’s shuffled 10BT sample, in shard order, and stop after a complete Parquet row group crosses one billion general training tokens. The database uses ODC-By 1.0. Individual web pages retain their original rights. [Dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [sample files](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/10BT)

SmolTalk supplies published synthetic training examples. The conversation slice includes Everyday Conversations and full Smol-Magpie-Ultra chats. Odd-numbered Magpie shards supply the first request and reply as instruction examples. The file lists for these two uses are disjoint. Both sources list Apache 2.0. The collections differ in difficulty and reply length. Everyday Conversations is the smaller source. [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk), [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)

The fiction slice uses paragraphs from the NLTK Gutenberg collection. Emma, Stories to Tell to Children, The Adventures of Buster Bear and Alice’s Adventures in Wonderland supply training examples. Persuasion is held out by title. NLTK identifies the collection as public domain. [NLTK Gutenberg package](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.xml)

The preparation worker pins source revisions, reads bounded batches on Modal and writes token IDs and assistant masks by split and kind. A hash of the opening turn assigns about one percent to validation outside fiction. Any occurrence of a frozen utterance after case and whitespace normalization excludes the whole example. This detects literal matches within longer documents. Paraphrases may survive. Literal role markers are also excluded.

The byte-level BPE fits a training-only sample of up to roughly three million characters per kind, stopping after a complete example. All eligible training fiction fits inside that limit. The vocabulary target is 8,192 including end, user and assistant markers. Packed counts, excluded examples, source file sizes, hash of the frozen prompts, tokenizer hash and shard hashes are written to `results/data-v2.json` on completion.

The preparation worker read the following source files on Modal. Bytes count whole downloads. Tokens count only retained training examples, including role and end markers. The final row group can cross the requested threshold.

| Kind | Source | Downloaded bytes | Training examples | Training tokens |
| --- | --- | ---: | ---: | ---: |
| General | FineWeb-Edu | 4,305,041,546 | 798,536 | 1,001,002,523 |
| Conversation | Everyday Conversations and Smol-Magpie-Ultra | 233,349,353 | 38,411 | 61,263,595 |
| Questions | Smol-Magpie-Ultra, separate shard | 233,035,425 | 48,394 | 24,432,413 |
| Stories | NLTK Gutenberg | 4,251,829 | 4,189 | 340,896 |

Deviation D1 adds turn-aligned fine-tuning rows built on Modal by `drift.py`: all Everyday Conversations replies (7,413 training rows, 406 held out by a hash of the whole conversation) and 9,695 short first exchanges from Smol-Magpie-Ultra shard 2 (`train-00002-of-00006.parquet`, same revision and licence, not read by any earlier stage), restricted to four request categories with the reply cut to whole sentences within 48 tokens. Counts are in `results/drift.json`.

The Everyday Conversations download was 946,449 bytes. Its Magpie companion was 232,402,904 bytes. [Preparation output](results/data-v2.json)

## Protocol v1

The M2 smoke test still uses DailyDialog (CC BY-NC-SA 4.0), SQuAD 1.1 (CC BY-SA 4.0) and the NLTK books. These bytes and their original tokenizer reproduce the first correctness measurements. DailyDialog and SQuAD are absent from all v2 training. [DailyDialog](https://huggingface.co/datasets/roskoN/dailydialog), [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), [v1 measurements](results/data.json)

WikiText-2 raw test is used only for evaluation. [WikiText](https://huggingface.co/datasets/Salesforce/wikitext)

Deviation D2 adds two dialogue sets, fetched and tokenized on Modal by `dialogue.py`; counts are in `results/dialogue.json`.

- SODA (`allenai/soda`, revision fdc848ab0183208ea7808206c91c724414d0a071, `train.parquet`). CC BY 4.0 per the dataset card. These are social dialogues that AI2 generated with a large model from commonsense narratives and published. Using a published synthetic set is permitted by the brief. Only the first 250,000 usable training dialogues are read. [Dataset card](https://huggingface.co/datasets/allenai/soda)
- DailyDialog (`roskoN/dailydialog`, revision 5214b2a66405abf87fd229e5c1007985501ffe3e, `train.zip`). The card states CC BY-NC-SA 4.0 and says it may not be used commercially. This project is private and noncommercial. A model trained on it should not be used commercially, and the share-alike terms may extend to it. [Dataset card](https://huggingface.co/datasets/roskoN/dailydialog)
