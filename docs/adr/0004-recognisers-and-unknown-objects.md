# 4. Three recognisers behind one interface, each with its own rule for unknown objects

## Context

Deskscope's central question is how far classical features get on a real desk, and where learned models earn their cost. Answering it needs the classical and learned recognisers scored on exactly the same regions, from the same training photos, by the same tool. Each recogniser also has to say when an object is none of the ones it knows: a desk holds plenty of things nobody taught it, and naming them wrongly is worse than not naming them.

The three recognisers measure different things on different scales. The shape recogniser has a distance in feature space, the embedding a cosine distance, and the CNN a probability. A single global threshold cannot serve all three.

## Decision

- **One interface.** `Recogniser` (`core/include/deskscope/recogniser.h`) takes a frame and a detection and returns the best label, a score, and whether the score passes the recogniser's own threshold. A `ThresholdScale` says what the score means (its unit, which direction is unknown, a sensible step and the range worth sweeping), so the app's `[` and `]` keys and `deskscope-eval --sweep` work for all three without knowing which one they are handling.
- **Segment once, name three ways.** `ObjectPipeline::measure` does everything but naming, and `recognise` names with the active recogniser. `deskscope-eval --compare` measures each frame once and asks all three about the same detection, so every difference in its table comes from the recognisers.
- **The same training data for all three.** The shape and embedding databases are built from the labelled stills, and the CNN trains on upright crops of the same stills. No recogniser sees a test frame while learning.
- **The same crop at training time and at run time.** The networks see each object through `uprightCrop`, levelled on its moment axis, and `deskscope-crops` makes the CNN's training crops with the same function and settings.
- **Each recogniser has its own rule for unknown objects:**
  - **Shape:** novelty, the distance to the nearest category in units of that category's own radius (`ObjectDB::novelty`). The default is 2.5 radii. Categories are tight in shape space, so a novel object lands several radii outside the nearest one even when it is close in absolute terms.
  - **Embedding:** the cosine distance to the nearest stored example. The default, 0.15, comes from the training stills alone, leaving each out in turn: it lies between the furthest any still sat from its own object and the nearest any came to another. The per-category radius was tried here too and did worse; half a dozen views are too few to estimate how far a category spreads in 512 dimensions.
  - **CNN:** the top softmax probability, unknown below 0.5. Below a half, the network finds the other objects together likelier than its best guess.
- **Cut-off regions are never named or learned.** A region touching the frame edge is usually an object with a hand still on it, and learning it would store "watch plus forearm" as "watch".
- **Only the shape and embedding recognisers learn at run time.** They store one example per view. The CNN's knowledge is in its weights, so a new object means cropping its photos and training again.

## Alternatives considered

- **One recogniser chosen up front.** Simpler, but the comparison is the point of Deskscope.
- **One unknown rule for all three, such as a margin between the best and second-best answer.** Scales differ too much for one threshold to mean the same thing, and the margin says little about objects far from every category.
- **Training the CNN with an extra "unknown" class.** It needs examples of the unknown, which by definition are not known in advance, and would only learn the few never-learned objects it was shown.
- **Headline numbers at thresholds tuned on the test frames.** These would look better than the recognisers really are. The headline numbers use the defaults. `deskscope-eval --sweep` also reports a suggested threshold, which is tuned on the test frames themselves, and the results say plainly when a number uses it.

## Consequences

- The comparison is like for like: same regions, same training photos, same crops, one tool.
- The CNN's softmax is confident about objects it has never seen, because it must share all its probability among the objects it knows. At its default threshold it rejects the fewest never-learned frames of the three (see [the results](../results.md)). The embedding's distance to the nearest example has no such constraint and rejects the most.
- A suggested threshold from `--sweep` is tuned on the test frames, so its numbers are optimistic; they are reported beside the defaults, never instead of them.
- Teaching the CNN a new object costs a training run; the other two learn from one press of a key.
