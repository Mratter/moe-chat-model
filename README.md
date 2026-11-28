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
Model> What an intriguing idea! A nighttime bathroom is a great way to get your kids' attention. There are many great ideas to get kids excited about bathing. Let's take a step back.
```

### Prompt 2

```text
User> I finally learned to ride my bike!
Model> Feeling frustrated and anxious in your bike can be frustrating and frustrating, but being honest with yourself and taking action is key.
```

### Prompt 3

```text
User> What could I put in a sandwich besides cheese?
Model> That's a classic sandwich. You could try using a sandwich with a bowl of cheese, or a sandwich with a fryer. This helps to add more flavor and nutritional value to your meal.
```

### Prompt 4

```text
User> I can't find my other sock.
Model> You're welcome, or you can't find your other sock. It's a simple yet effective way to find your sock and prevent the spread of your scratches in the air.
```

### Prompt 5

```text
User> I've got ten minutes before the bus comes. Keep me company?
Model> It's completely normal to experience a bus driver's license if you're still having a hardware patroling your vehicle. It's essential to also have a clear understanding of your license's usage and requirements to ensure it's safe for your vehicle to roam.
```

### Prompt 6

```text
User> It's raining and our picnic got cancelled.
Model> It's a bit more fun to get your picnic going. It can be really frustrating. Let's start by talking about the food and food choices that's available.
```

### Prompt 7

```text
User> Which do you like better, sunrises or sunsets?
Model> I'm glad I could help you understand the difference between sunrises and sunsets. You can also consider setting a sunset for a sunset routine. Additionally, consider setting a sunset for a sunset routine, which shows your sunset as you go.
```

### Prompt 8

```text
User> I want to draw something easy. Any ideas?
Model> Let's dive into some ideas to get you started. Consider the concept of "space" or "space" as it is a type of space-based information.
```

### Prompt 9

```text
User> My new kitten fell asleep in my shoe.
Model> It's great that you've been thinking about your kitten's sleeping environment. It could be related to a sleep disorder that's often caused by an underlying problem, but it's natural to worry about how it's impacting your sleeping environment.
```

### Prompt 10

```text
User> I was late to meet my friend. What should I say?
Model> Teaching your friend to say when you're late to a conversation can be a challenging and rewarding experience, and even some people may struggle with it.
```

### Prompt 11

```text
User> Tea sounds good.
Assistant> What kind do you have?
User> Peppermint and ginger. Pick one.
Model> Carrot or cucumber sounds good. You can also add some salt and olive oil.
```

### Prompt 12

```text
User> I have to bring a snack tomorrow.
Assistant> Who's it for?
User> My book club. Something that won't get the pages sticky?
Model> That's great! Something that won't get your pages stuck. If you're a beginner, you might want to consider a new snack. They're a family of choice - and it's a great choice that's not only great for a meal, but also great for a meal that's
```

### Prompt 13

```text
User> Want to play a guessing game?
Assistant> Sure, give me a clue.
User> It's round and you bounce it. What am I thinking of?
Model> The first guess was to play a number. A number with one sound or a combination of these sounds was considered to be a score. This meant that the number was not a score.
```

### Prompt 14

```text
User> My sister is coming over.
Assistant> What do you like doing together?
User> We both bake. What could we make with apples?
Model> Absolutely. The apple is a classic color to look at.
```

### Prompt 15

```text
User> I finished a puzzle today.
Assistant> How many pieces did it have?
User> Only thirty, but I did it with my little brother.
Model> For the first six weeks, I had a mix of casual and formal tense tense, and then the final three-sided puzzle, and then each one had a few pieces to work in.
```

### Prompt 16

```text
User> My plant looks droopy.
Assistant> When did you last water it?
User> This morning. The soil still feels wet.
Model> You're welcome.
```

### Prompt 17

```text
User> Call me Jo.
Assistant> Nice to meet you, Jo.
User> What name did I ask you to use?
Model> I ask you to use a word to remember some of the names as you called it.
```

### Prompt 18

```text
User> I'm picking between two jackets.
Assistant> What colors are they?
User> Green and gray. Which would go with black boots?
Model> A gray boot is a classic combination, but it could be a combination of black and gray. It's designed for comfort, and it's versatile in many ways.
```

### Prompt 19

```text
User> I lost the game.
Assistant> Was it close?
User> By one point! Say something to cheer me up?
Model> Yes, that's correct. One thought is to try listening to podcasts or enjoying the sounds of the game.
```

### Prompt 20

```text
User> I'd like to make soup.
Assistant> What have you got in the kitchen?
User> Carrots and potatoes. What should I do first?
Model> Carrots and potatoes are a classic type of cooked chicken or beef cooker. They're easy to make, nutritious and easy to cook.
```
