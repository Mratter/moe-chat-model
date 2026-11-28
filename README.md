# A small mixture-of-experts chat model

This experiment asks how far a small decoder trained from scratch on a few dollars can go in everyday conversation. The four-expert model has 60,974,080 trainable parameters and uses 23,225,344 per token under the project’s active-parameter convention. The model, router, training loop, sampling code and chat format are in this repository. The BPE tokenizer fitted the project’s training text.

## Which model you are talking to

Two fine-tunes of the same pretrained model are offered. Both are weak: most of their replies are poor.

The default in `chat.py` and on the browser page is **sft4**. It was fine-tuned mostly on SODA and DailyDialog short social dialogues (deviation D2). **sft3** is still available (`chat.py --model sft3`, or the page's model menu). sft3 was fine-tuned on Everyday Conversations and short Magpie replies (D1). It is the model the registered D1/D2 rule kept.

| | sft3 | sft4 (default) |
| --- | ---: | ---: |
| WikiText-2 bits per byte (lower is better) | 1.689 | 2.000 |
| Median reply length on the 150 frozen prompts, tokens | 36.5 | 11 |
| Replies sharing a content word with the user's last turn | 61.3% | 25.3% |
| Replies matching the business/planning word list | 4.7% | 1.3% |
| Held-out Everyday Conversations reply loss, nats | 2.119 | 2.302 |
| D1/D2 rule outcome | kept | failed on word overlap and Everyday loss |
| Blind pairs preferred by Claude Opus 5.5, of 150 | 9 | 51 (90 ties) |
| Blind pairs preferred by Claude Sonnet 5.5, of 150 | 15 | 69 (66 ties) |

For reference, GPT-2 small scores 1.184 bits per byte and SmolLM2-135M 1.072 by the same script. Sources: `results/compare-sft.json`, `results/eval/bpb-*.json`, `results/blind/summary.json`.

Why the default is not the kept model: the D1/D2 rule leaned on a content-word overlap measure. That measure rewards long replies that repeat the user's words, even when they make no sense. sft4's replies are short social turns that often share no word with the message. Deviation D3 (`PROTOCOL.md`, `blind_models.py`) therefore asked two model judges to compare the recorded sft3 and sft4 replies blind on all 150 frozen prompts. Its rule was registered before either judge saw a pair. Both judges preferred sft4: 85% and 82% of the pairs each one decided. The pooled share for sft4 was 0.66 (95% interval 0.617 to 0.702), and agreement between the judges was kappa 0.56. Both conditions of the rule held, so sft4 became the page default. Ties were 90 and 66 of 150. In many pairs neither reply was a reasonable answer.

The default was chosen by model judges, not people. Votes collected with `judge.py` override it. The judging page now pits sft4 against sft3 as well as the three reference models.

## Run it locally

Use the project environment described in DEPENDENCIES.md. `.venv/Scripts/python fetch_final.py sft4` and `fetch_final.py sft3` recover and verify the private inference files as `work/sft4-weights.pt` and `work/sft3-weights.pt`. Start a conversation with `.venv/Scripts/python chat.py` (sft4) or `chat.py --model sft3`. Type `/quit` to finish.

To build the browser chat, fetch the two npm archives listed in DEPENDENCIES.md and run `.venv/Scripts/python export.py`. It writes `work/site/sft4.onnx` and `work/site/sft3.onnx`. Each export is checked against PyTorch at six input lengths (`results/onnx-sft4.json`, `results/onnx-sft3.json`). It also writes `models.json`, which lists the default first. Serve the folder with `.venv/Scripts/python -m http.server 49782 --bind 127.0.0.1 --directory work/site`, open `http://127.0.0.1:49782`, and pick a model from the menu. The static files perform inference in the browser. Each ONNX file takes one int64 token sequence and returns logits for the next token.

To judge conversations, run `.venv/Scripts/python judge.py` and open `http://127.0.0.1:8072`. Each person uses a distinct rater name. They can stop and return under that name. The page records votes locally in `work/judging.sqlite`. Stop the server when you are done. Run `.venv/Scripts/python judge.py --report` to calculate win rates and prompt-cluster confidence intervals from the real votes collected so far.

## Reproduce the experiment

The study began with a much smaller human-written corpus. The owner stopped that run before the paid comparison. Protocol v2 uses a new tokenizer, over a billion general training tokens and more than 85 million conversation and instruction tokens. [Protocol and revisions](PROTOCOL.md), [data and licences](DATA.md)

The A100 won the three-device comparison by measured tokens per dollar. A cancelled L4 allocation yielded no timing. In the mixture-of-experts ablation, both dense controls beat the sparse model at equal training targets. They also ran faster. [Pilot results and sizing](results/sizing.json), [ablation](results/ablation.json)

The first fine-tune drifted into advice, code and stories. `drift.py` traced this to the data mix: 0.42% of supervised targets came from everyday conversation, and 93.6% had no user turn in their window. Deviations D1 to D3 in PROTOCOL.md record the fixes and the choices that followed.

For the environment, recovery commands and current stage, see [dependencies](DEPENDENCIES.md) and [progress](PROGRESS.md). The [tour](docs/TOUR.md) explains the model, data, results and limits, and answers 25 questions about the experiment.

## First twenty frozen conversations (sft4, the default)

Sampling uses seed 1729 plus the one-based prompt number, temperature 0.8, top-k 40 and at most 64 new tokens. The histories are the first twenty lines in the pretraining freeze. The reply after each `Model>` is sft4's, copied verbatim and in order from `results/eval/replies-project-sft4.json`. sft3's replies to the same prompts are in `results/eval/replies-project-sft3.json`. [Sample renderer](samples.py)

<!-- frozen-samples -->

### Prompt 1

```text
User> Hey, how's your evening going?
Model> It's been really busy lately. I'm just doing some good.
```

### Prompt 2

```text
User> I finally learned to ride my bike!
Model> I know, me too! You're really lucky.
```

### Prompt 3

```text
User> What could I put in a sandwich besides cheese?
Model> You could put a cold-worm-fry with a rice.
```

### Prompt 4

```text
User> I can't find my other sock.
Model> What? Why, my other sock?
```

### Prompt 5

```text
User> I've got ten minutes before the bus comes. Keep me company?
Model> Yes, I have. I have to be there.
```

### Prompt 6

```text
User> It's raining and our picnic got cancelled.
Model> I said I'm fine, but I'm not too sure.
```

### Prompt 7

```text
User> Which do you like better, sunrises or sunsets?
Model> I like the color of the sunshine, the colors that are on the ground, and the colors that are on the sky.
```

### Prompt 8

```text
User> I want to draw something easy. Any ideas?
Model> A blank canvas. Let's start with what you're looking for.
```

### Prompt 9

```text
User> My new kitten fell asleep in my shoe.
Model> Oh, sorry for your sleep. It's been really sleepy.
```

### Prompt 10

```text
User> I was late to meet my friend. What should I say?
Model> That's a good idea. Before you meet, stop the conversation and let someone else know you're interested in learning the other person. You can also ask a friend for their name and contact information to available people.
```

### Prompt 11

```text
User> Tea sounds good.
Assistant> What kind do you have?
User> Peppermint and ginger. Pick one.
Model> Thanks. So, are you okay?
```

### Prompt 12

```text
User> I have to bring a snack tomorrow.
Assistant> Who's it for?
User> My book club. Something that won't get the pages sticky?
Model> I don't know.
```

### Prompt 13

```text
User> Want to play a guessing game?
Assistant> Sure, give me a clue.
User> It's round and you bounce it. What am I thinking of?
Model> That's it! I can't believe how many times I think about it.
```

### Prompt 14

```text
User> My sister is coming over.
Assistant> What do you like doing together?
User> We both bake. What could we make with apples?
Model> That sounds really nice.
```

### Prompt 15

```text
User> I finished a puzzle today.
Assistant> How many pieces did it have?
User> Only thirty, but I did it with my little brother.
Model> That's a good day to have.
```

### Prompt 16

```text
User> My plant looks droopy.
Assistant> When did you last water it?
User> This morning. The soil still feels wet.
Model> Have you tried using the leaf?
```

### Prompt 17

```text
User> Call me Jo.
Assistant> Nice to meet you, Jo.
User> What name did I ask you to use?
Model> You seem to be in good hands.
```

### Prompt 18

```text
User> I'm picking between two jackets.
Assistant> What colors are they?
User> Green and gray. Which would go with black boots?
Model> Look, the color is green. And what are the sizes?
```

### Prompt 19

```text
User> I lost the game.
Assistant> Was it close?
User> By one point! Say something to cheer me up?
Model> I'm sorry, I was only thinking about a few more seconds and then I ended up hitting the ball.
```

### Prompt 20

```text
User> I'd like to make soup.
Assistant> What have you got in the kitchen?
User> Carrots and potatoes. What should I do first?
Model> Water. I can choose between steak, cookies, and chicken. How about a small amount of steak?
```
