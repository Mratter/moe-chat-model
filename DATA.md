# Training data

All inputs are human-written. DailyDialog supplies everyday chats collected from English-learning sites. We use the upstream training archive, remove duplicate whole dialogues, tidy the spacing before punctuation, and hold out dialogues by a hash of their text. The mirror lists CC BY-NC-SA 4.0. This is a private, noncommercial experiment. [DailyDialog paper](https://aclanthology.org/I17-1099/), [archive and terms](https://huggingface.co/datasets/roskoN/dailydialog)

SQuAD 1.1 supplies Wikipedia passages and crowdwritten questions with extractive answers. Each passage becomes one general-text example and one question paired with its context and first answer. All material from one article stays on one side of the split. The project distributes SQuAD under CC BY-SA 4.0. [Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/)

The NLTK Gutenberg collection supplies fiction. We use Emma, Stories to Tell to Children, The Adventures of Buster Bear, and Alice's Adventures in Wonderland for training. Persuasion is held out in full. The NLTK corpus metadata identifies these texts as public domain. We retain paragraphs of at least 40 characters. [NLTK Gutenberg package](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.xml)

The filenames of the packed shards carry the split and kind for every example. End markers delimit turns and texts. Companion mask files mark assistant content and its end token. The tokenizer fits only training text. An exact case-insensitive turn match to the frozen set excludes the whole example. That check cannot detect paraphrases.

Run `python prepare.py` inside the environment from the repository root. It downloads the small archives into ignored local storage. The committed tokenizer and source hashes reproduce the packed bytes. Archive sizes and per-split example, token and supervised-token counts are in [the preparation output](results/data.json). WikiText-2 raw test is reserved for evaluation. [WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
