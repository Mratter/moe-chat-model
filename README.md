# A small mixture-of-experts chat model

This experiment asks how far a small decoder trained from scratch on a few dollars can go in everyday conversation. The four-expert model has 60,974,080 trainable parameters and uses 23,225,344 per token under the project’s active-parameter convention. The model, router, training loop, sampling code and chat format are in this repository. The BPE tokenizer fitted the project’s training text.

## Run it locally

Use the project environment described in DEPENDENCIES.md. The kept model is the third fine-tune (deviation D1 in PROTOCOL.md, choice in `results/final.json`); `.venv/Scripts/python fetch_final.py sft3` recovers and verifies its private file as `work/sft3-weights.pt`. It scores 1.689 bits per byte on WikiText-2 against 1.806 for the first fine-tune, and its replies are shorter and drift into advice less often, but most are still not coherent answers (`results/compare-sft.json`). Start a conversation with `.venv/Scripts/python chat.py`. Type `/quit` to finish.

To build the browser chat, fetch the two npm archives listed in DEPENDENCIES.md and run `.venv/Scripts/python export.py`. Serve it with `.venv/Scripts/python -m http.server 49782 --bind 127.0.0.1 --directory work/site`. Open `http://127.0.0.1:49782`. The static files perform inference in the browser. The generated `work/site/model.onnx` takes one int64 token sequence and returns logits for the next token.

To judge conversations, run `.venv/Scripts/python judge.py` and open `http://127.0.0.1:8072`. Each person uses a distinct rater name. They can stop and return under that name. The page records votes locally in `work/judging.sqlite`. Run `.venv/Scripts/python judge.py --report` to calculate win rates and prompt-cluster confidence intervals from the real votes collected so far.

## Reproduce the experiment

The study began with a much smaller human-written corpus. The owner stopped that run before the paid comparison. Protocol v2 uses a new tokenizer, over a billion general training tokens and more than 85 million conversation and instruction tokens. Individual training targets are allocated without replacement. [Protocol and revisions](PROTOCOL.md), [data and licences](DATA.md)

The A100 won the three-device comparison by measured tokens per dollar. A cancelled L4 allocation yielded no timing. The sparse, dense-active and dense-total comparison arms start from fresh weights and replay identical windows. [Pilot results and sizing](results/sizing.json)

For the environment, recovery commands and current stage, see [dependencies](DEPENDENCIES.md) and [progress](PROGRESS.md). The [tour](docs/TOUR.md) follows a message through the decoder, explains the losses and measurements, and answers 25 questions about the experiment.

## First twenty frozen conversations

Sampling uses seed 1729 plus the one-based prompt number, temperature 0.8, top-k 40 and at most 64 new tokens. The histories are the first twenty lines in the pretraining freeze. The reply after each `Model>` is copied verbatim. [Sample renderer](samples.py)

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
