# Results

Every number in the [README](../README.md) comes from one of the commands on this page, run from the repository root on the local data set described below. Each section gives the command, a summary, and the tool's full output.

**Machine and build.** Apple M3 Pro, macOS 26, OpenCV 4.14.0 and ONNX Runtime 1.30.0 from Homebrew, the `macos` preset (RelWithDebInfo). Timings were taken with nothing else running; expect a few percent of variation between runs.

## The data

The data set is not published (`data/` is ignored by git). It was recorded in one session:

| Folder | What |
|---|---|
| `data/objects/train/` | 65 labelled stills of 10 desk objects, 5 to 8 each, 640×480: bell, brush, f1 (a logo ornament), game box, knife, pen, remote, scissor, sunglasses, watch |
| `data/objects/test/<label>/` | Recorded frames of the same 10 objects, 1,358 in all, moved and turned by hand |
| `data/objects/test/unknown_*/` | 282 frames of three objects that were never learned: a toy car, a forearm and a jar |
| `data/crops/` | Upright square crops of both, from `deskscope-crops` |
| `data/ar/` | An iPhone calibration (`iphone.yml`) and its 41 views of a checkerboard; three handheld 1280×720 recordings of targets shown on a laptop screen: `raw_00.mp4` a checkerboard (662 frames), `raw_01.mp4` *The Starry Night* (1,412 frames), `raw_02.mp4` two ArUco markers (985 frames) |

A test frame whose object runs off the frame edge, nearly always because a hand is still on it, is set aside rather than scored: that leaves 937 frames of learned objects and 182 of never-learned ones.

The databases and crops are built from the stills:

```sh
./build/bin/deskscope-db build data/objects/train data/objects/objects.csv
./build/bin/deskscope-db build data/objects/train data/objects/embeddings.csv --recogniser embedding
./build/bin/deskscope-crops data/objects/train data/crops/train
./build/bin/deskscope-crops data/objects/test data/crops/test
```

The CNN is trained on `data/crops/train` only (see [training/README.md](../training/README.md)).


## Recognising objects

```sh
./build/bin/deskscope-eval data/objects/test --compare --db data/objects/objects.csv \
    --train data/objects/train --compare-csv compare.csv
```

Each frame is segmented once, and all three recognisers name the same region. The embedding database is built from the same 65 stills as the shape database; the CNN was trained on crops of them.

| Recogniser | Top-1 | Default threshold | Accuracy | Never-learned rejected | Known wrongly rejected | Suggested threshold | Accuracy | Never-learned rejected | Known wrongly rejected |
|---|---|---|---|---|---|---|---|---|---|
| shape | 95.6% | 2.50 radii | 95.4% | 67.0% | 0.9% | 1.30 radii | 86.0% | 89.0% | 11.5% |
| embedding | 98.5% | 0.15 cosine | 96.7% | 100.0% | 3.3% | 0.21 cosine | 97.5% | 98.4% | 2.0% |
| CNN | 98.1% | 0.50 probability | 97.5% | 56.0% | 1.9% | 0.87 probability | 93.8% | 91.2% | 6.2% |

Top-1 is the classifier alone, before the unknown test. Accuracy counts a learned object named correctly and not rejected. The suggested threshold is where the share of never-learned frames accepted equals the share of learned frames rejected; **it is tuned on these test frames**, so its columns are optimistic, and the README quotes the defaults.

Learned objects named correctly, at each default threshold:

| Object | Frames | shape | embedding | CNN |
|---|---|---|---|---|
| bell | 91 | 98.9% | 98.9% | 98.9% |
| brush | 82 | 90.2% | 95.1% | 95.1% |
| f1 | 96 | 100.0% | 100.0% | 100.0% |
| game box | 97 | 96.9% | 95.9% | 95.9% |
| knife | 78 | 88.5% | 96.2% | 100.0% |
| pen | 68 | 95.6% | 100.0% | 100.0% |
| remote | 87 | 87.4% | 90.8% | 90.8% |
| scissor | 120 | 94.2% | 94.2% | 95.8% |
| sunglasses | 127 | 100.0% | 100.0% | 100.0% |
| watch | 91 | 98.9% | 95.6% | 98.9% |

Never-learned objects rejected, and what each recogniser most often took the rest for:

| Object | Frames | shape | embedding | CNN |
|---|---|---|---|---|
| toy car | 71 | 90.1%; f1 in 4 frames | 100.0% | 8.5%; watch in 64 frames |
| forearm | 54 | 1.9%; scissor in 52 frames | 100.0% | 100.0% |
| jar | 57 | 100.0% | 100.0% | 73.7%; f1 in 15 frames |


<details>
<summary>Full output of the comparison</summary>

```
Test set    data/objects/test: 1640 frames, 10 learned objects and 3 never learned
Segmenting and measuring, shared by all: 17.3 ms a frame

Recognisers

  shape      data/objects/objects.csv: 65 examples of 10 objects; nearest neighbour
  embedding  built from data/objects/train: 65 examples of 10 objects; ResNet18 on CPU
  cnn        models/object_classifier.onnx: 10 objects; on CPU

Frames, and those set aside

  folder              frames  scored  cut off  no object
  bell                   130      91       39          0
  brush                  121      82       39          0
  f1                     167      96       71          0
  game box               139      97       42          0
  knife                  140      78       62          0
  pen                    121      68       53          0
  remote                 106      87       19          0
  scissor                145     120       25          0
  sunglasses             174     127       47          0
  unknown_car             99      71       28          0
  unknown_forearm         94      54       40          0
  unknown_jar             89      57       32          0
  watch                  115      91       24          0
  all                   1640    1119      521          0

Comparison on 937 frames of learned objects and 182 of never-learned ones

                     | at the default threshold                     | at the suggested threshold
  recogniser   top-1 | threshold         accuracy  unknown    known | threshold         accuracy  unknown    known |  ms/frame
  shape        95.6% | 2.50 radii           95.4%    67.0%     0.9% | 1.30 radii           86.0%    89.0%    11.5% |      0.01
  embedding    98.5% | 0.15 cosine          96.7%   100.0%     3.3% | 0.21 cosine          97.5%    98.4%     2.0% |     11.95
  cnn          98.1% | 0.50 probability     97.5%    56.0%     1.9% | 0.87 probability     93.8%    91.2%     6.2% |     16.86

  top-1: the classifier alone, before the unknown test. accuracy: named correctly and not
  rejected. unknown: never-learned frames rejected. known: learned frames wrongly rejected.
  suggested: where the two mistakes balance (--sweep). ms/frame: recognising one object,
  after segmenting.

Learned objects named correctly, at each default threshold

  object                  shape  embedding        cnn
  bell                    98.9%      98.9%      98.9%
  brush                   90.2%      95.1%      95.1%
  f1                     100.0%     100.0%     100.0%
  game box                96.9%      95.9%      95.9%
  knife                   88.5%      96.2%     100.0%
  pen                     95.6%     100.0%     100.0%
  remote                  87.4%      90.8%      90.8%
  scissor                 94.2%      94.2%      95.8%
  sunglasses             100.0%     100.0%     100.0%
  watch                   98.9%      95.6%      98.9%

Never-learned objects rejected, and what they are most often taken for

  folder              shape                   embedding               cnn                   
  unknown_car          90.1%  f1 (4)          100.0%  -                 8.5%  watch (64)    
  unknown_forearm       1.9%  scissor (52)    100.0%  -               100.0%  -             
  unknown_jar         100.0%  -               100.0%  -                73.7%  f1 (15)       

  Written to data/results/compare.csv
```

</details>


Each recogniser on its own, with its confusion matrix and a threshold sweep:

```sh
./build/bin/deskscope-eval data/objects/objects.csv data/objects/test --sweep
./build/bin/deskscope-eval data/objects/test --recogniser embedding --embeddings data/objects/embeddings.csv --sweep
./build/bin/deskscope-eval data/objects/test --recogniser cnn --sweep
```


<details>
<summary>shape</summary>

```
Recogniser  shape: data/objects/objects.csv: 65 examples of 10 objects; nearest neighbour
Test set    data/objects/test: 1640 frames, 10 learned objects and 3 never learned
Rule        unknown beyond 2.50 radii
Time        17.2 ms a frame to segment and measure, 0.00 ms to recognise

Frames, and those set aside

  folder              frames  scored  cut off  no object
  bell                   130      91       39          0
  brush                  121      82       39          0
  f1                     167      96       71          0
  game box               139      97       42          0
  knife                  140      78       62          0
  pen                    121      68       53          0
  remote                 106      87       19          0
  scissor                145     120       25          0
  sunglasses             174     127       47          0
  unknown_car             99      71       28          0
  unknown_forearm         94      54       40          0
  unknown_jar             89      57       32          0
  watch                  115      91       24          0
  all                   1640    1119      521          0

Learned objects at threshold 2.50 radii

  object              scored  correct  rejected  accuracy
  bell                    91       90         0     98.9%
  brush                   82       74         0     90.2%
  f1                      96       96         0    100.0%
  game box                97       94         0     96.9%
  knife                   78       69         0     88.5%
  pen                     68       65         0     95.6%
  remote                  87       76         6     87.4%
  scissor                120      113         2     94.2%
  sunglasses             127      127         0    100.0%
  watch                   91       90         0     98.9%
  all                    937      894         8     95.4%

  The classifier alone, before the unknown test: 95.6% (896 of 937)

Confusion matrix at threshold 2.50 radii (rows: truth, columns: answer)

                      bell   brush      f1 game bo   knife     pen  remote scissor sunglas   watch unknown
  bell                  90       .       .       .       .       .       .       1       .       .       .
  brush                  1      74       .       .       5       .       .       2       .       .       .
  f1                     .       .      96       .       .       .       .       .       .       .       .
  game box               .       .       .      94       .       .       .       3       .       .       .
  knife                  1       7       .       .      69       .       .       .       1       .       .
  pen                    .       .       .       .       3      65       .       .       .       .       .
  remote                 3       .       .       .       1       .      76       1       .       .       6
  scissor                5       .       .       .       .       .       .     113       .       .       2
  sunglasses             .       .       .       .       .       .       .       .     127       .       .
  watch                  1       .       .       .       .       .       .       .       .      90       .

  unknown_car            .       .       4       .       .       .       .       2       1       .      64
  unknown_forearm        1       .       .       .       .       .       .      52       .       .       1
  unknown_jar            .       .       .       .       .       .       .       .       .       .      57

  Written to data/results/confusion_shape.csv

Never-learned objects at threshold 2.50 radii

  folder              scored  rejected  most often taken for
  unknown_car             71     90.1%  f1 (4)
  unknown_forearm         54      1.9%  scissor (52)
  unknown_jar             57    100.0%  -
  all                    182     67.0%

Unknown-object detection at threshold 2.50 radii

  unknown frames rejected           67.0%  (122 of 182)
  known frames wrongly rejected      0.9%  (8 of 937)

Threshold sweep (radii; unknown above the threshold)

  threshold  unknown rejected  known rejected  accuracy
       0.50            100.0%           70.2%     29.0%
       1.00             98.9%           25.6%     72.1%
       1.30             89.0%           11.5%     86.0%  balanced
       1.50             79.1%            8.9%     88.4%
       2.00             68.7%            5.9%     90.8%
       2.50             67.0%            0.9%     95.4%  current
       3.00             31.3%            0.4%     95.6%
       3.50             30.8%            0.0%     95.6%
       4.00              4.4%            0.0%     95.6%
       4.50              1.1%            0.0%     95.6%
       5.00              0.5%            0.0%     95.6%
       5.50              0.0%            0.0%     95.6%
       6.00              0.0%            0.0%     95.6%

  Suggested threshold 1.30: 11.0% of unknown frames are accepted as something known
  and 11.5% of known frames are rejected, the point where the two mistakes balance.

  Sweep written to data/results/sweep_shape.csv
```

</details>

<details>
<summary>embedding</summary>

```
Recogniser  embedding: data/objects/embeddings.csv: 65 examples of 10 objects; ResNet18 on CPU
Test set    data/objects/test: 1640 frames, 10 learned objects and 3 never learned
Rule        unknown beyond 0.15 cosine
Time        17.5 ms a frame to segment and measure, 11.86 ms to recognise

Frames, and those set aside

  folder              frames  scored  cut off  no object
  bell                   130      91       39          0
  brush                  121      82       39          0
  f1                     167      96       71          0
  game box               139      97       42          0
  knife                  140      78       62          0
  pen                    121      68       53          0
  remote                 106      87       19          0
  scissor                145     120       25          0
  sunglasses             174     127       47          0
  unknown_car             99      71       28          0
  unknown_forearm         94      54       40          0
  unknown_jar             89      57       32          0
  watch                  115      91       24          0
  all                   1640    1119      521          0

Learned objects at threshold 0.15 cosine

  object              scored  correct  rejected  accuracy
  bell                    91       90         1     98.9%
  brush                   82       78         4     95.1%
  f1                      96       96         0    100.0%
  game box                97       93         4     95.9%
  knife                   78       75         3     96.2%
  pen                     68       68         0    100.0%
  remote                  87       79         8     90.8%
  scissor                120      113         7     94.2%
  sunglasses             127      127         0    100.0%
  watch                   91       87         4     95.6%
  all                    937      906        31     96.7%

  The classifier alone, before the unknown test: 98.5% (923 of 937)

Confusion matrix at threshold 0.15 cosine (rows: truth, columns: answer)

                      bell   brush      f1 game bo   knife     pen  remote scissor sunglas   watch unknown
  bell                  90       .       .       .       .       .       .       .       .       .       1
  brush                  .      78       .       .       .       .       .       .       .       .       4
  f1                     .       .      96       .       .       .       .       .       .       .       .
  game box               .       .       .      93       .       .       .       .       .       .       4
  knife                  .       .       .       .      75       .       .       .       .       .       3
  pen                    .       .       .       .       .      68       .       .       .       .       .
  remote                 .       .       .       .       .       .      79       .       .       .       8
  scissor                .       .       .       .       .       .       .     113       .       .       7
  sunglasses             .       .       .       .       .       .       .       .     127       .       .
  watch                  .       .       .       .       .       .       .       .       .      87       4

  unknown_car            .       .       .       .       .       .       .       .       .       .      71
  unknown_forearm        .       .       .       .       .       .       .       .       .       .      54
  unknown_jar            .       .       .       .       .       .       .       .       .       .      57

  Written to data/results/confusion_embedding.csv

Never-learned objects at threshold 0.15 cosine

  folder              scored  rejected  most often taken for
  unknown_car             71    100.0%  -
  unknown_forearm         54    100.0%  -
  unknown_jar             57    100.0%  -
  all                    182    100.0%

Unknown-object detection at threshold 0.15 cosine

  unknown frames rejected          100.0%  (182 of 182)
  known frames wrongly rejected      3.3%  (31 of 937)

Threshold sweep (cosine; unknown above the threshold)

  threshold  unknown rejected  known rejected  accuracy
       0.04            100.0%           48.6%     51.4%
       0.08            100.0%           16.3%     83.7%
       0.12            100.0%            5.8%     94.2%
       0.15            100.0%            3.3%     96.7%  current
       0.16            100.0%            3.0%     97.0%
       0.20            100.0%            2.0%     97.5%
       0.21             98.4%            2.0%     97.5%  balanced
       0.24             76.9%            1.8%     97.7%
       0.28             35.2%            1.7%     97.8%
       0.32             34.6%            1.1%     98.4%
       0.36             34.1%            1.0%     98.4%
       0.40              8.2%            1.0%     98.4%
       0.44              3.3%            1.0%     98.4%
       0.48              3.3%            1.0%     98.4%

  Suggested threshold 0.21: 1.6% of unknown frames are accepted as something known
  and 2.0% of known frames are rejected, the point where the two mistakes balance.

  Sweep written to data/results/sweep_embedding.csv
```

</details>

<details>
<summary>CNN</summary>

```
Recogniser  cnn: models/object_classifier.onnx: 10 objects; on CPU
Test set    data/objects/test: 1640 frames, 10 learned objects and 3 never learned
Rule        unknown when the top probability is below 0.50
Time        17.5 ms a frame to segment and measure, 11.79 ms to recognise

Frames, and those set aside

  folder              frames  scored  cut off  no object
  bell                   130      91       39          0
  brush                  121      82       39          0
  f1                     167      96       71          0
  game box               139      97       42          0
  knife                  140      78       62          0
  pen                    121      68       53          0
  remote                 106      87       19          0
  scissor                145     120       25          0
  sunglasses             174     127       47          0
  unknown_car             99      71       28          0
  unknown_forearm         94      54       40          0
  unknown_jar             89      57       32          0
  watch                  115      91       24          0
  all                   1640    1119      521          0

Learned objects at threshold 0.50 probability

  object              scored  correct  rejected  accuracy
  bell                    91       90         1     98.9%
  brush                   82       78         4     95.1%
  f1                      96       96         0    100.0%
  game box                97       93         4     95.9%
  knife                   78       78         0    100.0%
  pen                     68       68         0    100.0%
  remote                  87       79         8     90.8%
  scissor                120      115         0     95.8%
  sunglasses             127      127         0    100.0%
  watch                   91       90         1     98.9%
  all                    937      914        18     97.5%

  The classifier alone, before the unknown test: 98.1% (919 of 937)

Confusion matrix at threshold 0.50 probability (rows: truth, columns: answer)

                      bell   brush      f1 game bo   knife     pen  remote scissor sunglas   watch unknown
  bell                  90       .       .       .       .       .       .       .       .       .       1
  brush                  .      78       .       .       .       .       .       .       .       .       4
  f1                     .       .      96       .       .       .       .       .       .       .       .
  game box               .       .       .      93       .       .       .       .       .       .       4
  knife                  .       .       .       .      78       .       .       .       .       .       .
  pen                    .       .       .       .       .      68       .       .       .       .       .
  remote                 .       .       .       .       .       .      79       .       .       .       8
  scissor                .       .       .       .       5       .       .     115       .       .       .
  sunglasses             .       .       .       .       .       .       .       .     127       .       .
  watch                  .       .       .       .       .       .       .       .       .      90       1

  unknown_car            1       .       .       .       .       .       .       .       .      64       6
  unknown_forearm        .       .       .       .       .       .       .       .       .       .      54
  unknown_jar            .       .      15       .       .       .       .       .       .       .      42

  Written to data/results/confusion_cnn.csv

Never-learned objects at threshold 0.50 probability

  folder              scored  rejected  most often taken for
  unknown_car             71      8.5%  watch (64)
  unknown_forearm         54    100.0%  -
  unknown_jar             57     73.7%  f1 (15)
  all                    182     56.0%

Unknown-object detection at threshold 0.50 probability

  unknown frames rejected           56.0%  (102 of 182)
  known frames wrongly rejected      1.9%  (18 of 937)

Threshold sweep (probability; unknown below the threshold)

  threshold  unknown rejected  known rejected  accuracy
       0.10              0.0%            0.0%     98.1%
       0.20              6.6%            0.0%     98.1%
       0.30             25.8%            1.6%     97.8%
       0.40             37.4%            1.9%     97.5%
       0.50             56.0%            1.9%     97.5%  current
       0.60             64.8%            2.0%     97.5%
       0.70             68.7%            2.1%     97.5%
       0.80             71.4%            3.3%     96.7%
       0.87             91.2%            6.2%     93.8%  balanced
       0.90             97.8%           14.1%     85.9%

  Suggested threshold 0.87: 8.8% of unknown frames are accepted as something known
  and 6.2% of known frames are rejected, the point where the two mistakes balance.

  Sweep written to data/results/sweep_cnn.csv
```

</details>


## Find similar

```sh
./build/bin/deskscope-search --evaluate data/crops/test data/crops/train
```

Every query is a test crop of a learned object, 20 per object spread evenly through its recording (200 in all), ranked against the 65 training crops. The never-learned objects are left out, since nothing in the gallery is a right answer for them. `--per-label 0` scores all 937 crops.

| Feature | What it compares | P@1 | P@5 | ms a query |
|---|---|---|---|---|
| `embedding` | ResNet18's 512 values, cosine distance | 97.5% | 96.8% | 10.21 |
| `rg` | rg chromaticity histogram | 90.5% | 87.2% | 0.18 |
| `colour-spread` | coverage and spatial spread of 8 hues | 81.5% | 73.5% | 0.07 |
| `signature` | hue and saturation of the colourful pixels only | 79.0% | 76.4% | 0.07 |
| `laws` | Laws texture energy | 79.0% | 68.4% | 1.04 |
| `texture` | RGB histogram plus gradient-magnitude histogram | 79.0% | 66.9% | 0.47 |
| `top-bottom` | RGB histograms of the top and bottom halves | 78.0% | 58.7% | 0.21 |
| `texture-log` | as `texture`, log-spaced magnitude bins | 77.5% | 64.4% | 0.47 |
| `rgb` | RGB histogram | 77.0% | 64.8% | 0.18 |
| `gabor` | Gabor filter bank, pooled over a 3×3 grid | 75.5% | 59.5% | 6.55 |
| `glcm` | grey-level co-occurrence statistics | 62.0% | 42.3% | 0.58 |
| `centre-patch` | the 7×7 pixels at the centre | 56.5% | 39.9% | 0.01 |
| chance | a ranking in random order | 10.0% | 10.0% | |

P@1 is the share of queries whose nearest match is the same object; P@5 the share of right answers among the five nearest. Time is describing the query and ranking the gallery, on the CPU.

The picture in the README is one query ranked two ways:

```sh
./build/bin/deskscope-search data/crops/test/watch/frame_0088.png data/crops/train --feature embedding --out embedding.png
./build/bin/deskscope-search data/crops/test/watch/frame_0088.png data/crops/train --feature rgb --out rgb.png
```


<details>
<summary>Full output of the evaluation</summary>

```
Queries     data/crops/test: 200 crops of 10 objects, up to 20 per object, evenly spaced through its crops
            left out, not in the gallery: unknown_car, unknown_forearm, unknown_jar
Gallery     data/crops/train: 65 crops of 10 objects

  feature            P@1       P@5   ms/query
  embedding        97.5%     96.8%      10.21
  rg               90.5%     87.2%       0.18
  colour-spread     81.5%     73.5%       0.07
  signature        79.0%     76.4%       0.07
  laws             79.0%     68.4%       1.04
  texture          79.0%     66.9%       0.47
  top-bottom       78.0%     58.7%       0.21
  texture-log      77.5%     64.4%       0.47
  rgb              77.0%     64.8%       0.18
  gabor            75.5%     59.5%       6.55
  glcm             62.0%     42.3%       0.58
  centre-patch     56.5%     39.9%       0.01
  chance           10.0%     10.0%

  P@1: the nearest match is the query's object. P@5: the share of the five nearest that are.
  ms/query: describing the query and ranking the gallery. chance: a ranking in random order.

  Written to data/results/search.csv
```

</details>


## Latency

```sh
./build/bin/deskscope-bench --coreml --csv bench.csv --flicker-csv flicker.csv
```

Median and 90th percentile, after 5 warm-up frames per section. The object stages run on 200 test frames spread evenly through the test set (143 of them with a whole object to recognise); the geometry stages on 100 consecutive frames of each AR recording, so the painting is tracked as in a replay; depth and occlusion on the first 40 of those in the painting recording.

| Stage | On | Frames | Median ms | p90 ms | Input |
|---|---|---|---|---|---|
| threshold (blur, saturation, ISODATA) | CPU | 200 | 1.40 | 1.44 | 640×480 object frames |
| morphology (close, open) | CPU | 200 | 14.45 | 14.72 | 640×480 object frames |
| connected regions | CPU | 200 | 0.70 | 1.53 | 640×480 object frames |
| shape features, every region | CPU | 200 | 0.25 | 0.81 | 640×480 object frames |
| segment and measure, all of the above | CPU | 200 | 17.05 | 18.29 | 640×480 object frames |
| shape: classify one object | CPU | 143 | 0.01 | 0.01 | 640×480 object frames |
| upright crop of one object | CPU | 143 | 1.39 | 2.29 | 640×480 object frames |
| embedding: classify one object | CPU | 143 | 11.77 | 12.72 | 640×480 object frames |
| CNN: classify one object | CPU | 143 | 16.80 | 17.55 | 640×480 object frames |
| embedding: classify one object | Core ML | 143 | 6.96 | 8.73 | 640×480 object frames |
| CNN: classify one object | Core ML | 143 | 5.92 | 7.93 | 640×480 object frames |
| checkerboard pose (corners, solvePnP) | CPU | 100 | 11.27 | 11.55 | `raw_00.mp4`, 1280×720 |
| painting pose (SIFT match, then tracking) | CPU | 100 | 2.17 | 3.19 | `raw_01.mp4`, 1280×720 |
| painting pose (SIFT match every frame) | CPU | 100 | 39.02 | 41.91 | `raw_01.mp4`, 1280×720 |
| depth network | CPU | 40 | 145.16 | 149.47 | `raw_01.mp4`, 518×294 input |
| depth network | Core ML | 40 | 37.28 | 38.04 | `raw_01.mp4`, 518×294 input |
| depth stabiliser | CPU | 40 | 0.37 | 0.58 | `raw_01.mp4`, 1280×720 |
| AR scene, drawn with its depth | CPU | 40 | 3.29 | 3.37 | `raw_01.mp4`, 1280×720 |
| occlusion (plane fit, mask, composite) | CPU | 40 | 6.47 | 6.62 | `raw_01.mp4`, 1280×720 |
| marker poses (ArUco, solvePnP) | CPU | 100 | 3.25 | 3.33 | `raw_02.mp4`, 1280×720 |

The recognisers' times include cutting the object's crop. Morphology is most of segmentation: closing twice and opening once with hand-written 3×3 max and min filters. Without `--coreml`, the Core ML rows are left out; without ONNX Runtime, every network row says why it was skipped.

## The depth stabiliser

The same run of `deskscope-bench` measures how much the depth map changes from one frame to the next, normalised frame by frame, with only the stabiliser's smoothed bounds, and through the whole stabiliser. It first looks for a still stretch, 20 frames in a row where the picture itself changes by under one grey level a frame. The recordings are handheld and have none, so it measures the stillest 20 frames instead, and for comparison a typical and the busiest 20 frames of the same recording. Depth runs on the CPU here.

| Stretch of `raw_02.mp4` | Picture change a frame | Per frame: change | drift | Bounds only: change | drift | Stabilised: change | drift | Stabilised ÷ per frame |
|---|---|---|---|---|---|---|---|---|
| stillest, frames 94–113 | 1.13 | 2.468 | 1.577 | 1.973 | 0.761 | 0.741 | 0.405 | 30% |
| typical, frames 445–464 | 9.20 | 5.175 | 3.777 | 5.175 | 2.196 | 3.059 | 1.206 | 59% |
| busiest, frames 658–677 | 21.68 | 12.673 | 7.920 | 12.252 | 5.547 | 10.542 | 4.918 | 83% |

All in grey levels of the 8-bit depth map. *Change* is the mean absolute change a pixel, everything included; *drift* the part that moves the whole map at once. On the stillest stretch nearly all change is flicker: the whole stabiliser removes 70% of it, the smoothed bounds alone 20%. On moving stretches most of the change is real and the last column is how much is kept: the stabiliser lags real motion, keeping 59% of the change on a typical stretch and 83% on the busiest.


<details>
<summary>Full output of the benchmark</summary>

```
Object stages: data/objects/test
  shape database: 65 examples of 10 objects
  200 frames timed, 143 of them with a whole object to recognise

Loading depth
  depth network on CPU, 518x294 input, loaded in 0.3 s
  depth network on Core ML, 518x294 input, loaded in 6.2 s

Geometry and depth stages
  raw_00.mp4: board found in 97 of 100 frames timed
  raw_01.mp4: painting found in 100 of 100 frames timed, 91 of them by tracking
  raw_02.mp4: markers found in 100 of 100 frames timed

Latency in milliseconds, after 5 warm-up frames per section (recognition: per object)

  stage                                      on       frames   median      p90  input
  threshold (blur, saturation, ISODATA)      CPU         200     1.40     1.44  640x480 object frames
  morphology (close, open)                   CPU         200    14.45    14.72  640x480 object frames
  connected regions                          CPU         200     0.70     1.53  640x480 object frames
  shape features, every region               CPU         200     0.25     0.81  640x480 object frames
  segment and measure, all of the above      CPU         200    17.05    18.29  640x480 object frames
  shape: classify one object                 CPU         143     0.01     0.01  640x480 object frames
  upright crop of one object                 CPU         143     1.39     2.29  640x480 object frames
  embedding: classify one object             CPU         143    11.77    12.72  640x480 object frames
  CNN: classify one object                   CPU         143    16.80    17.55  640x480 object frames
  embedding: classify one object             Core ML     143     6.96     8.73  640x480 object frames
  CNN: classify one object                   Core ML     143     5.92     7.93  640x480 object frames
  checkerboard pose (corners, solvePnP)      CPU         100    11.27    11.55  raw_00.mp4
  painting pose (SIFT match, then tracking)  CPU         100     2.17     3.19  raw_01.mp4
  painting pose (SIFT match every frame)     CPU         100    39.02    41.91  raw_01.mp4
  depth network                              CPU          40   145.16   149.47  raw_01.mp4, 518x294 input
  depth network                              Core ML      40    37.28    38.04  raw_01.mp4, 518x294 input
  depth stabiliser                           CPU          40     0.37     0.58  raw_01.mp4
  AR scene, drawn with its depth             CPU          40     3.29     3.37  raw_01.mp4
  occlusion (plane fit, mask, composite)     CPU          40     6.47     6.62  raw_01.mp4
  marker poses (ArUco, solvePnP)             CPU         100     3.25     3.33  raw_02.mp4

  Written to data/results/bench.csv

The depth stabiliser
  raw_00.mp4: 662 frames, the picture changes by 5.4 grey levels a frame (median)
  raw_01.mp4: 1412 frames, the picture changes by 10.5 grey levels a frame (median)
  raw_02.mp4: 985 frames, the picture changes by 8.4 grey levels a frame (median)
  No still stretch: no 20 frames in a row change by under 1.0 grey levels a frame,
  because the recordings are handheld. Measured instead on the stillest 20 frames,
  raw_02.mp4 94-113, where the picture still changes by 1.13 a frame.

Depth change from frame to frame, in grey levels of the 8-bit depth map (depth on CPU)

  stretch   recording   frames   picture | per frame       | bounds only     | stabilised      | stabilised
                                  change |  change   drift |  change   drift |  change   drift | / per frame
  stillest  raw_02.mp4  94-113      1.13 |   2.468   1.577 |   1.973   0.761 |   0.741   0.405 |         30%
  typical   raw_02.mp4  445-464     9.20 |   5.175   3.777 |   5.175   2.196 |   3.059   1.206 |         59%
  busiest   raw_02.mp4  658-677    21.68 |  12.673   7.920 |  12.252   5.547 |  10.542   4.918 |         83%

  picture change: mean absolute change of the grey picture a frame. change: mean absolute
  change of the depth map a frame, everything included. drift: the part that moves the whole
  map at once. per frame: each map normalised on its own range. bounds only: the stabiliser's
  smoothed bounds without its per-pixel smoothing. On a still stretch all change is flicker,
  and the last column is how much of it is left; on a moving one most of the change is real,
  and the last column is how much of it is kept.

  Written to data/results/flicker.csv
```

</details>


## Calibration

```sh
./build/bin/deskscope-calibrate data/ar/views_iphone recalibrated.yml
```

The board was found in 38 of the 41 views; the RMS reprojection error over every corner of every view is **0.2176 px**, the same as the stored `iphone.yml`.


<details>
<summary>Full output</summary>

```
Reading data/ar/views_iphone: 41 images, looking for a 9x6 board
Board found in 38 of 41 images
  not found in: shot_03.png shot_04.png shot_05.png

Calibrated on 38 views of 1280x720
  focal length    1457.37 px (square pixels)
  principal point (642.72, 358.77)
  distortion      k1 -0.12224 k2 1.31374 p1 -0.00074 p2 -0.00028 k3 -4.23095
  field of view   47.4 x 27.8 degrees
  reprojection error 0.2176 px (RMS over every corner of every view)
  worst views: video_0408.png 0.326 px, video_0288.png 0.265 px, video_0459.png 0.259 px

Wrote data/results/iphone_recalibrated.yml
```

</details>


## AR targets

```sh
./build/bin/deskscope-ar data/ar/raw_00.mp4 --calib data/ar/iphone.yml --target checkerboard --out checkerboard.mp4
./build/bin/deskscope-ar data/ar/raw_01.mp4 --calib data/ar/iphone.yml --target painting \
    --reference data/ar/targets/starry_night.jpg --out painting.mp4
./build/bin/deskscope-ar data/ar/raw_02.mp4 --calib data/ar/iphone.yml --target markers --out markers.mp4
```

| Target | Found in | Mean reprojection error | Worst |
|---|---|---|---|
| checkerboard | 624 of 662 frames (94.3%) | 0.218 px | 1.585 px |
| painting | 1,412 of 1,412 frames (100%): 129 by matching, 1,283 by tracking | 0.283 px | 2.047 px |
| ArUco markers | 981 of 985 frames (99.6%) | 0.637 px | 4.042 px |

The error is the RMS distance between the target's points as found and as projected through the pose: the inner corners, the painting's matched or tracked points, a marker's four corners.


<details>
<summary>checkerboard</summary>

```
Calibration data/ar/iphone.yml: 1280x720, focal length 1457.4 px, error 0.218 px
Reading data/ar/raw_00.mp4: 662 frames of 1280x720 at 18.12 fps
Target: 9x6 checkerboard

checkerboard found in 624 of 662 frames (94.3%)
Reprojection error of the target's points: mean 0.218 px, worst 1.585 px
Finding the target took 8.5 ms per frame on average
Wrote data/results/renders/ar_checkerboard.mp4 (H.264, 960x540, 18.12 fps)
```

</details>

<details>
<summary>painting</summary>

```
Calibration data/ar/iphone.yml: 1280x720, focal length 1457.4 px, error 0.218 px
Reading data/ar/raw_01.mp4: 1412 frames of 1280x720 at 26.28 fps
Target: painting data/ar/targets/starry_night.jpg, 3001 SIFT features in the reference

painting found in 1412 of 1412 frames (100.0%)
Reprojection error of the target's points: mean 0.283 px, worst 2.047 px
  129 frames by feature matching, 1283 by tracking
  a matched frame had 296 ratio-test matches on average, 287 of them on the painting's plane
Finding the target took 6.4 ms per frame on average
Wrote data/results/renders/ar_painting.mp4 (H.264, 960x540, 26.28 fps)
```

</details>

<details>
<summary>markers</summary>

```
Calibration data/ar/iphone.yml: 1280x720, focal length 1457.4 px, error 0.218 px
Reading data/ar/raw_02.mp4: 985 frames of 1280x720 at 30.21 fps
Target: ArUco markers 0 to 3 (4x4 dictionary, objdetect), each with its own piece

markers found in 981 of 985 frames (99.6%)
Reprojection error of the target's points: mean 0.637 px, worst 4.042 px
  frames showing each marker: 0: 967, 1: 960, 2: 0, 3: 0
Finding the target took 3.6 ms per frame on average
Wrote data/results/renders/ar_markers.mp4 (H.264, 960x540, 30.21 fps)
```

</details>


## Occlusion

```sh
./build/bin/deskscope-ar data/ar/raw_01.mp4 --calib data/ar/iphone.yml --target painting \
    --reference data/ar/targets/starry_night.jpg --out occlusion_painting.mp4 \
    --from 0 --to 52 --show-depth --coreml
./build/bin/deskscope-ar data/ar/raw_02.mp4 --calib data/ar/iphone.yml --target markers \
    --out occlusion_markers.mp4 --from 296 --to 345 --show-depth --coreml
```

A hand passes in front of the screen in both clips. The tool reports part of the scene hidden only in painting frames 7–11 and marker frames 322–325, the frames where the hand is in front of the scene, and nowhere else. Replaying painting frames 740–870, where nothing passes in front, hides nothing:

```sh
./build/bin/deskscope-ar data/ar/raw_01.mp4 --calib data/ar/iphone.yml --target painting \
    --reference data/ar/targets/starry_night.jpg --out depth_view.mp4 \
    --from 740 --to 870 --show-depth --coreml
```


<details>
<summary>painting, frames 0–52</summary>

```
Calibration data/ar/iphone.yml: 1280x720, focal length 1457.4 px, error 0.218 px
Reading data/ar/raw_01.mp4: 1412 frames of 1280x720 at 26.28 fps
  replaying frames 0 to 52
Target: painting data/ar/targets/starry_night.jpg, 3001 SIFT features in the reference
Depth on Core ML: the first run converts the network (about half a minute), kept in ~/Library/Caches/deskscope/coreml
Depth: models/depth_anything_v2_small_fp16.onnx, 518x294 input, on Core ML, loaded in 6.7 s

painting found in 53 of 53 frames (100.0%)
Reprojection error of the target's points: mean 0.437 px, worst 1.556 px
  5 frames by feature matching, 48 by tracking
  a matched frame had 292 ratio-test matches on average, 283 of them on the painting's plane
Finding the target took 6.3 ms per frame on average
Depth took 40.0 ms per frame on Core ML; stabilising, fitting the plane, masking and compositing 7.1 ms
  the target's plane fitted 98% of its pixels on average; its scale was measured in 23 of 53 frames
  part of the scene was hidden in 5 frames: 7-11
Wrote data/results/renders/occlusion_painting.mp4 (H.264, 1920x540, 26.28 fps)
```

</details>

<details>
<summary>markers, frames 296–345</summary>

```
Calibration data/ar/iphone.yml: 1280x720, focal length 1457.4 px, error 0.218 px
Reading data/ar/raw_02.mp4: 985 frames of 1280x720 at 30.21 fps
  replaying frames 296 to 345
Target: ArUco markers 0 to 3 (4x4 dictionary, objdetect), each with its own piece
Depth on Core ML: the first run converts the network (about half a minute), kept in ~/Library/Caches/deskscope/coreml
Depth: models/depth_anything_v2_small_fp16.onnx, 518x294 input, on Core ML, loaded in 5.8 s

markers found in 50 of 50 frames (100.0%)
Reprojection error of the target's points: mean 0.747 px, worst 1.356 px
  frames showing each marker: 0: 50, 1: 50, 2: 0, 3: 0
Finding the target took 3.3 ms per frame on average
Depth took 40.5 ms per frame on Core ML; stabilising, fitting the plane, masking and compositing 6.9 ms
  the target's plane fitted 96% of its pixels on average; its scale was measured in 50 of 50 frames
  part of the scene was hidden in 4 frames: 322-325
Wrote data/results/renders/occlusion_markers.mp4 (H.264, 1920x540, 30.21 fps)
```

</details>

<details>
<summary>painting, frames 740–870</summary>

```
Calibration data/ar/iphone.yml: 1280x720, focal length 1457.4 px, error 0.218 px
Reading data/ar/raw_01.mp4: 1412 frames of 1280x720 at 26.28 fps
  replaying frames 740 to 870
Target: painting data/ar/targets/starry_night.jpg, 3001 SIFT features in the reference
Depth on Core ML: the first run converts the network (about half a minute), kept in ~/Library/Caches/deskscope/coreml
Depth: models/depth_anything_v2_small_fp16.onnx, 518x294 input, on Core ML, loaded in 6.1 s

painting found in 131 of 131 frames (100.0%)
Reprojection error of the target's points: mean 0.182 px, worst 0.859 px
  12 frames by feature matching, 119 by tracking
  a matched frame had 298 ratio-test matches on average, 289 of them on the painting's plane
Finding the target took 6.3 ms per frame on average
Depth took 37.8 ms per frame on Core ML; stabilising, fitting the plane, masking and compositing 6.5 ms
  the target's plane fitted 100% of its pixels on average; its scale was measured in 131 of 131 frames
  part of the scene was hidden in 0 frames
Wrote data/results/renders/depth_view.mp4 (H.264, 2560x720, 26.28 fps)
```

</details>


## Tests

```sh
ctest --preset macos
```

238 tests pass. With ONNX Runtime and the models present, 3 of them skip: they check the build without ONNX Runtime. In a build without it (`-DDESKSCOPE_WITH_ONNX=OFF`), 14 skip: the ones that run a network.
