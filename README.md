# 🖱️ Ad Click Prediction: QM 571 Final Project

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20DNN-FF6F00?logo=tensorflow&logoColor=white)
![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Metric](https://img.shields.io/badge/Metric-ROC--AUC-blueviolet)
![License](https://img.shields.io/badge/License-MIT-green)

> **In one sentence:** we taught a computer to guess *how likely* someone is to click an online ad, using data about the person, the ad, the website and the device.

This was our team's final project for **QM 571 Data Mining** at **Purdue University** (Fall 2026). It was run as a private Kaggle competition.

---

## 📚 Table of Contents

1. [The problem, explained like you're 5](#-1-the-problem-explained-like-youre-5)
2. [How we are graded: ROC-AUC](#-2-how-we-are-graded-roc-auc)
3. [The data](#-3-the-data)
4. [The big picture: how the code flows](#-4-the-big-picture-how-the-code-flows)
5. [Step by step](#-5-step-by-step)
   - [Part I: Load and explore](#part-i-load-and-explore-the-data)
   - [Part II: Clean the data](#part-ii-clean-the-data-preprocessing)
   - [Part III: Split the data](#part-iii-split-the-data-train-vs-validation)
   - [Models 1–5: Train the models](#models-15-training-the-models)
   - [Part IV: Compare models](#part-iv-compare-the-models)
   - [Part V: Make the Kaggle submission](#part-v-make-the-kaggle-submission)
   - [Part VI: Improve the model](#part-vi-improve-the-model)
6. [Results](#-6-results)
7. [How to run it yourself](#-7-how-to-run-it-yourself)
8. [Repository structure](#-8-repository-structure)
9. [Glossary: every fancy word explained](#-9-glossary-every-fancy-word-explained)
10. [Rules, data and license](#-10-rules-data-and-license)

---

## 🧸 1. The problem, explained like you're 5

Imagine you own a lemonade stand 🍋 and you can hang **one poster** in town. Some people walk past and **ignore** it. A few people **stop and look**.

If you could **guess who is likely to stop**, you'd put your poster where those people walk.

Websites have the same problem with ads:

```
  👤 A person opens a website
        │
        ▼
  🖼️ An ad is shown to them       ← this is called an "impression"
        │
        ├──► 🙈 They ignore it     → clicked = 0   (this happens almost always)
        │
        └──► 👆 They click it      → clicked = 1   (this is rare!)
```

Our job: **for each ad shown, predict a number between 0 and 1** that says how likely a click is.

| Our prediction | Meaning |
|---|---|
| `0.01` | "Almost surely no click" |
| `0.30` | "Some chance of a click" |
| `0.90` | "Very likely a click!" |

This is called **binary classification**: there are only two possible answers (click or no click), and we predict the **probability** of the "click" answer.

---

## 🏆 2. How we are graded: ROC-AUC

### Why not just "accuracy"?

Clicks are **very rare**. Only about **2 out of every 100** ads get clicked.

A "lazy" model that always says **"nobody will ever click"** would be right **98% of the time**. 98% accuracy sounds amazing, but that model is useless because it never finds a single click. 🙃

```
 100 ads shown:   🙈🙈🙈🙈🙈🙈🙈🙈🙈🙈 ... (98 ignored) ... 👆👆 (2 clicked)

 Lazy model says "no click" for all 100 →  98% accuracy, 0 clicks found ❌
```

So the competition uses a smarter score called **ROC-AUC** (or just **AUC**).

### AUC explained with a game 🎲

1. Pick **one ad that WAS clicked** 👆 and **one ad that was NOT clicked** 🙈.
2. Ask the model: "Which one is more likely to be clicked?"
3. If the model gives the clicked ad a **higher number**, the model wins that round. ✅

**AUC = the share of rounds the model wins**, over all possible pairs.

| AUC | What it means |
|---|---|
| **1.0** | Perfect: always ranks clicks above non-clicks 🏆 |
| **0.8** | Wins 8 out of 10 rounds: good 👍 |
| **0.5** | Coin flip: no better than guessing 🪙 |
| **below 0.5** | Worse than guessing (something is broken) 🚨 |

> 💡 AUC only cares about **order** (who gets a bigger number), not the exact numbers. That's why we submit **probabilities**, not 0/1 answers.

---

## 📦 3. The data

The competition gives us 3 files. We don't upload them to this repo, because they're covered by the competition rules. Download them from the Kaggle competition page.

| File | Rows | What's inside |
|---|---|---|
| `QM571_Train.csv` | 60,000 | 34 clues (predictors) **+ the answer** (`clicked`) → we **learn** from this |
| `QM571_Test_X.csv` | 20,000 | 34 clues + an `impression_id`, **no answer** → we **predict** these |
| `QM571_sample_submission.csv` | 20,000 | Example of what to upload to Kaggle |

### The 34 clues (predictors), grouped

```mermaid
mindmap
  root((One ad impression))
    👤 User
      user_spending_score
      user_age_band
      historical_engagement_score
      is_returning_visitor
      is_logged_in
      has_prior_ad_interaction
      user_distinct_advertisers_4w
    🖼️ Ad and Campaign
      ad_format_code
      ad_placement_code
      ad_content_similarity_score
      bid_adjustment_score
      campaign_daily_budget
      creative_style_score
    🌐 Publisher and Traffic
      previous_publisher_tenure_days
      current_publisher_tenure_days
      publisher_impression_count_8w
      traffic_channel
      traffic_activity_score_6h / 24h / 4w
      geo_impression_count_4w
      is_organic_visitor
      is_cross_region_impression
    💻 Device and Session
      device_platform
      device_distinct_users_8w
      cookie_age_days
      session_elapsed_minutes
      is_persistent_session
      days_since_previous_visit
```

### Tricky things in the data (and why they matter)

| Problem | Example | Why it's a problem |
|---|---|---|
| **Missing values** | Some cells are blank | Most models crash on blanks |
| **`-1` means "unknown"** | `cookie_age_days = -1` | The model would think "-1 days" is a real (tiny) number |
| **Text categories** | `device_platform = "linux"` | Models only understand numbers |
| **Different scales** | budget = 1000, score = 0.3 | Big numbers can "shout louder" than small ones |
| **Rare clicks** | ~2% clicked | Accuracy is misleading → use AUC |

---

## 🗺️ 4. The big picture: how the code flows

Here's the whole notebook on one page. Each box is a section of the notebook.

```mermaid
flowchart TD
    A["📤 Part I<br/>Upload Train + Test CSVs"] --> B["🔍 Explore<br/>click rate, missing values, -1 codes"]
    B --> C["🧹 Part II: Preprocessing<br/>fix -1, fill blanks, one-hot encode"]
    C --> D["✂️ Part III: Split<br/>70% train / 30% validation"]
    D --> E["⚖️ Standardize<br/>put numbers on the same scale"]

    E --> M1["1️⃣ Logistic Regression"]
    D --> M2["2️⃣ Decision Tree"]
    D --> M3["3️⃣ Random Forest"]
    D --> M4["4️⃣ Gradient Boosting"]
    E --> M5["5️⃣ Deep Neural Network"]

    M1 --> F["📊 Part IV: Compare<br/>validation AUC + ROC curves"]
    M2 --> F
    M3 --> F
    M4 --> F
    M5 --> F

    F --> G["📥 Part V: Predict test data<br/>download submission CSVs"]
    F --> H["🚀 Part VI: Improve<br/>tune + average + retrain on 100%"]
    H --> I["📥 Improved submission CSV"]
    G --> K["🏁 Upload to Kaggle"]
    I --> K
```

> 🌳 Tree models (Decision Tree, Random Forest, Gradient Boosting) get the **unscaled** data, because trees don't care about scale. Logistic Regression and the DNN get the **scaled** data, because they do.

---

## 🔬 5. Step by step

### Part I: Load and explore the data

**What happens:**
1. Colab shows an **upload button**. You pick `QM571_Train.csv`.
2. A second upload button appears. You pick `QM571_Test_X.csv`.
3. The code **checks you picked the right file**. The training file must have a `clicked` column, and the test file must not.
4. We look at the data: how many clicks, how many blanks, how many `-1`s.

```mermaid
flowchart LR
    U1["💻 Your computer<br/>QM571_Train.csv"] -- "upload button 1" --> T["🐼 pandas table: train<br/>60,000 rows"]
    U2["💻 Your computer<br/>QM571_Test_X.csv"] -- "upload button 2" --> S["🐼 pandas table: test<br/>20,000 rows"]
    T --> CHK{"Has 'clicked'<br/>column?"}
    CHK -- yes --> OK["✅ Continue"]
    CHK -- no --> ERR["❌ Error: wrong file,<br/>please re-upload"]
```

**Main tools:** `files.upload()` (Colab upload button) and `pd.read_csv()` (turns a CSV into a table).

---

### Part II: Clean the data (preprocessing)

Think of this as **washing and chopping vegetables before cooking**. 🥕🔪 Models can only "eat" clean numbers.

```mermaid
flowchart LR
    R["🥔 Raw data<br/>blanks, -1s, text"] --> S1["Step 1<br/>-1 → blank<br/>+ 'was missing' flag"]
    S1 --> S2["Step 2<br/>fill blanks with<br/>the median"]
    S2 --> S3["Step 3<br/>text → 0/1 columns<br/>(one-hot encoding)"]
    S3 --> C["🥗 Clean data<br/>all numbers, no blanks"]
```

#### Step 1: Turn `-1` into "missing" and remember it

In 5 columns, `-1` means "we don't know". We replace it with a blank **and** add a new yes/no column that remembers it was unknown, because *not knowing* can itself be a useful clue.

| cookie_age_days (before) | → | cookie_age_days (after) | cookie_age_days_missing (new!) |
|---|---|---|---|
| 28 | | 28 | 0 |
| **-1** | | *(blank)* | **1** |
| 400 | | 400 | 0 |

#### Step 2: Fill in blanks with the median

The **median** is the "middle" value when you line all the numbers up from smallest to biggest. We fill each blank with it. We also add another yes/no flag column (`_isna`) for columns that had blanks.

```
Values:  2   5   [blank]   7   100
Sorted:  2   5   7   100     → median of known values = (5+7)/2 = 6
Filled:  2   5   6   7   100
```

> Why the median and not the average? One giant value (like 100) drags the average up a lot but barely moves the median.

We use the median from the **training** data only, so no information from the test data "leaks" in.

#### Step 3: One-hot encoding (text → numbers)

Models can't read words like `"linux"`. We also can't just say linux = 1, windows = 2, mac = 3, because then the model would think mac is "bigger" than linux, which makes no sense.

**One-hot encoding** gives each category its own 0/1 column instead:

| device_platform | → | platform_linux | platform_windows | platform_macintosh |
|---|---|---|---|---|
| linux | | 1 | 0 | 0 |
| windows | | 0 | 1 | 0 |
| macintosh | | 0 | 0 | 1 |

We do this for all 5 category columns: `ad_format_code`, `audience_segment_code`, `ad_placement_code`, `traffic_channel` and `device_platform`.

> 🧠 Train and test are cleaned **together**, so they end up with exactly the same columns in the same order.

---

### Part III: Split the data (train vs. validation)

We have 60,000 rows with answers. If we let the model study **all** of them and then test it on the **same** rows, it could just memorize the answers. That's like giving a student the exam questions to study. 📝

So we **hide 30%** of the rows and use them as a **practice exam**:

```mermaid
pie showData
    title 60,000 training rows
    "Train (model studies these): 42,000" : 42000
    "Validation (practice exam): 18,000" : 18000
```

- `stratify=y` makes sure **both parts have the same click rate** (about 2%), so the practice exam is fair.
- `random_state=42` makes the split **the same every time** you run the code, so results are reproducible.

#### Standardizing (putting numbers on the same scale)

`campaign_daily_budget` can be 1000 while `user_spending_score` is 0.3. For Logistic Regression and the DNN, the big numbers would "shout louder". **StandardScaler** rescales every column so its average is 0 and a typical distance from the average is 1:

```
new value = (old value − column average) ÷ column standard deviation
```

| | budget (before) | budget (after) |
|---|---|---|
| row 1 | 500 | -1.0 |
| row 2 | 1000 | 0.0 |
| row 3 | 1500 | +1.0 |

⚠️ The scaler **learns** the average and spread from the **training part only**, then applies them to the validation and test data.

---

### Models 1–5: Training the models

**"Training"** means: the model looks at the clues and answers of the 42,000 training rows, and adjusts itself so its guesses match the answers as closely as possible. Then we check it on the 18,000 hidden validation rows.

```mermaid
flowchart LR
    X["🔢 Clues (X_train)"] --> M["🤖 Model"]
    M --> P["🎯 Guesses<br/>(probabilities)"]
    Y["✅ True answers (y_train)"] --> L{"How wrong<br/>were we?"}
    P --> L
    L -- "adjust the model" --> M
```

We train **5 different kinds of models**, like asking 5 different experts, and see who does best.

---

#### 1️⃣ Logistic Regression: the simple baseline

**Idea:** give every clue a **weight** (how important it is and in which direction), add everything up, and squash the total into a number between 0 and 1.

```
score = w1 × similarity + w2 × prior_interaction + w3 × engagement + ... + b

probability = sigmoid(score)      ← squashes any number into 0 … 1
```

```
 sigmoid:   very negative score → ~0      score = 0 → 0.5      very positive score → ~1

 1.0 ┤                    ___________
     │                  /
 0.5 ┤ - - - - - - - - /
     │               /
 0.0 ┤_____________/
      ─────────────┼─────────────────► score
                   0
```

- ✅ Fast, simple and easy to explain
- ❌ Can only learn "straight-line" relationships
- 🎯 **Role:** the **baseline**. Every fancier model has to beat it.

---

#### 2️⃣ Decision Tree: a game of 20 questions

**Idea:** ask yes/no questions about the clues, one after another, until you reach a leaf that gives a probability.

*(The questions below are only an illustration; the real tree picks its own questions from the data.)*

```mermaid
flowchart TD
    Q1{"Clicked an ad<br/>before?"} -- yes --> Q2{"Ad similarity<br/>> 0.6?"}
    Q1 -- no --> Q3{"Returning<br/>visitor?"}
    Q2 -- yes --> L1["🍃 12% click chance"]
    Q2 -- no --> L2["🍃 4% click chance"]
    Q3 -- yes --> L3["🍃 2% click chance"]
    Q3 -- no --> L4["🍃 0.5% click chance"]
```

- **`max_depth`** = the maximum number of questions in a row.
  - Too **few** questions → too simple (underfitting)
  - Too **many** questions → memorizes the training data (overfitting)
- The notebook **tries depths 3, 4, 5, 6, 8 and 10** and keeps the one with the best validation AUC.
- `min_samples_leaf=50` means every leaf must contain at least 50 rows, so the tree doesn't make a rule out of 1 or 2 weird examples.

---

#### 3️⃣ Random Forest: ask 500 trees and average them

**Idea:** one tree can be wrong, but **500 slightly different trees voting together** are much more reliable. It's like asking a crowd instead of one person. 🌳🌳🌳

```mermaid
flowchart TD
    D["📊 Training data"] --> B1["🎲 Random sample 1"]
    D --> B2["🎲 Random sample 2"]
    D --> B3["🎲 ..."]
    D --> B4["🎲 Random sample 500"]
    B1 --> T1["🌳 Tree 1<br/>says 3%"]
    B2 --> T2["🌳 Tree 2<br/>says 5%"]
    B3 --> T3["🌳 ..."]
    B4 --> T4["🌳 Tree 500<br/>says 4%"]
    T1 --> AVG["➗ Average<br/>= final probability"]
    T2 --> AVG
    T3 --> AVG
    T4 --> AVG
```

Each tree is different because:
1. It learns from a **random sample** of the rows (bootstrap).
2. At each question it may only choose from a **random subset of clues** (`max_features='sqrt'`).

- ✅ Much more stable than one tree, and hard to overfit
- 🎁 Bonus: it tells us which clues were **most important** (the feature importance chart in Part IV)

---

#### 4️⃣ Gradient Boosting: trees that fix each other's mistakes

**Idea:** build small trees **one after another**. Each new tree focuses on the mistakes the previous trees still make. It's like a student who reviews only the questions they got wrong on the last practice test. 📈

```mermaid
flowchart LR
    T1["🌱 Tree 1<br/>rough guess"] --> E1["❌ Leftover<br/>mistakes"]
    E1 --> T2["🌱 Tree 2<br/>fixes some"]
    T2 --> E2["❌ Smaller<br/>mistakes"]
    E2 --> T3["🌱 Tree 3<br/>fixes more"]
    T3 --> E3["..."]
    E3 --> T300["🌱 Tree 300"]
    T300 --> F["🎯 Final = sum of all trees"]
```

| Setting | Our value | Meaning |
|---|---|---|
| `n_estimators` | 300 | How many trees to add |
| `learning_rate` | 0.05 | How big a "step" each tree takes. Small steps are slower but more careful. |
| `max_depth` | 3 | Each tree is small (at most 3 questions deep) |
| `subsample` | 0.8 | Each tree learns from a random 80% of the rows |

- ✅ Usually the **strongest** model for table data like ours, and it was our best model
- ❌ Slower to train, and can overfit if it has too many trees

---

#### 5️⃣ Deep Neural Network (DNN): layers of tiny calculators 🧠

**Idea:** lots of small "neurons" arranged in layers. Each neuron takes numbers in, multiplies them by weights, adds them up and passes the result on. By stacking layers, the network can learn complicated patterns.

```mermaid
flowchart LR
    subgraph IN["Input layer"]
        I1(("clue 1"))
        I2(("clue 2"))
        I3(("..."))
        I4(("clue N"))
    end
    subgraph H1["Hidden layer 1<br/>64 neurons, relu"]
        A1(("●"))
        A2(("●"))
        A3(("..."))
    end
    subgraph H2["Hidden layer 2<br/>64 neurons, relu"]
        B1(("●"))
        B2(("●"))
        B3(("..."))
    end
    subgraph OUT["Output<br/>1 neuron, sigmoid"]
        O(("P(click)"))
    end
    I1 --> A1 & A2 & A3
    I2 --> A1 & A2 & A3
    I4 --> A1 & A2 & A3
    A1 --> B1 & B2 & B3
    A2 --> B1 & B2 & B3
    A3 --> B1 & B2 & B3
    B1 --> O
    B2 --> O
    B3 --> O
```

| Piece | What it does |
|---|---|
| `Dense(64, activation='relu')` | 64 neurons. **ReLU** keeps positive numbers and turns negatives into 0, which lets the network learn curves instead of only straight lines. |
| `Dense(1, activation='sigmoid')` | One final neuron that squashes the output into a **probability between 0 and 1** |
| `loss='binary_crossentropy'` | The "how wrong am I?" score for yes/no problems. Being confident and wrong gets punished a lot. |
| `optimizer='adam'` | The method that adjusts the weights a little after every batch |

##### How the DNN training loop works: epochs and batches

```mermaid
flowchart TD
    S["Start: random weights 🎲"] --> E["📖 Epoch = 1 full pass<br/>through all 42,000 training rows"]
    E --> BA["Take the next batch<br/>of 200 rows"]
    BA --> FW["➡️ Forward pass:<br/>make guesses"]
    FW --> LO["📉 Measure loss<br/>(how wrong)"]
    LO --> BW["⬅️ Backward pass:<br/>nudge the weights to be less wrong"]
    BW --> MORE{"More batches<br/>left?"}
    MORE -- yes --> BA
    MORE -- no --> VAL["🧪 Check loss on<br/>validation data"]
    VAL --> EP{"Done 30<br/>epochs?"}
    EP -- no --> E
    EP -- yes --> DONE["✅ Trained DNN"]
```

- **Batch** = a small group of rows (200) looked at together before the weights are adjusted once.
- **Epoch** = one full pass through all the training rows (42,000 ÷ 200 = **210 weight updates per epoch**).
- We train for **30 epochs** and plot the **training loss** and **validation loss** after each one.

How to read the loss plot:

```
 loss
  │ \
  │  \  training loss keeps going down 📉
  │   \______
  │    \     ‾‾‾‾‾‾‾‾‾‾‾‾‾
  │     \___      _____/‾‾‾  ← validation loss starts going UP
  │         ‾‾‾‾‾‾              = OVERFITTING (memorizing, not learning) ⚠️
  └──────────────────────────► epochs
           ↑
       best stopping point
```

In our results, the DNN was our **weakest** model. For a table of mixed clues like this, tree models usually win. That was one of our lessons.

---

### Part IV: Compare the models

For every model we compute the **validation AUC**, the score on the 18,000 hidden rows it has never seen.

We make three pictures:
1. **A results table**, sorted from best to worst AUC
2. **ROC curves.** The more a curve hugs the **top-left corner**, the better. The diagonal dashed line is random guessing (AUC = 0.5).
3. **Feature importance**, from the Random Forest: which clues helped the most

```
 True Positive Rate (clicks we catch)
 1.0 ┤      ____-----‾‾‾‾‾‾‾   ← good model (big area under the curve)
     │   _-‾         ...‾
     │  /        ..‾      ← random guess (diagonal, AUC 0.5)
     │ /     ..‾
     │/  ..‾
 0.0 ┼‾‾─────────────────────►
     0.0                   1.0
        False Positive Rate (non-clicks we wrongly flag)
```

**AUC = the area under that curve**, which is where the name comes from: **A**rea **U**nder the **C**urve.

---

### Part V: Make the Kaggle submission

```mermaid
flowchart LR
    T["🧪 Test data<br/>20,000 rows, no answers"] --> SC["⚖️ Same cleaning<br/>+ same scaler"]
    SC --> MOD["🤖 Trained models"]
    MOD --> PR["🎯 Probability of click<br/>for each row"]
    PR --> CSV["📄 submission CSV<br/>impression_id, clicked"]
    CSV --> DL["📥 files.download()"]
    DL --> KG["🏁 Upload to Kaggle"]
```

The submission file looks like this:

```csv
impression_id,clicked
1,0.0132
2,0.2875
3,0.0041
...
```

The notebook creates files for the **best 2 models**, because Kaggle lets each team pick 2 submissions for the final (private) leaderboard.

---

### Part VI: Improve the model

Three simple tricks to squeeze out more AUC:

```mermaid
flowchart TD
    A["🔧 1. Tune Gradient Boosting<br/>try tree depths 2, 3, 4, 5<br/>find the best number of trees"] --> D
    B["🔧 2. Tune Random Forest<br/>try min_samples_leaf<br/>5, 10, 20, 50, 100"] --> D
    D["🤝 3. Average the best models<br/>GB + RF, and GB + RF + LR"] --> E{"Pick the option with<br/>the best validation AUC"}
    E --> F["🔁 Retrain it on 100%<br/>of the training data"]
    F --> G["📥 Improved submission"]
```

1. **Tuning** = trying a few settings and keeping the one with the best validation score. For Gradient Boosting, one trick (`staged_predict_proba`) lets us see the AUC after 1, 2, 3 … 800 trees from a **single** training run, so we find the best number of trees without re-training again and again.
2. **Averaging** = different models make different mistakes, so the average of their probabilities often ranks better than any one of them. Like asking two doctors instead of one. 👩‍⚕️👨‍⚕️
3. **Retraining on 100%** = up to this point the models studied only 70% of the rows (the other 30% was the practice exam). Once we've chosen the best settings, we let the final model study **all 60,000 rows** before predicting the test set.

---

## 📈 6. Results

**Validation AUC** (on the 30% practice exam) from our first run:

| Rank | Model | Validation AUC | |
|:--:|---|:--:|---|
| 🥇 | **Gradient Boosting** | **0.804** | `████████████████████` |
| 🥈 | Random Forest | 0.790 | `███████████████████▌` |
| 🥉 | Logistic Regression | 0.785 | `███████████████████▍` |
| 4 | Decision Tree | 0.716 | `█████████████████▊  ` |
| 5 | DNN | 0.677 | `████████████████▊   ` |
| – | *Random guessing* | *0.500* | `████████████▍       ` |

> 📝 Part VI results (tuned models, averages) and our Kaggle leaderboard scores: *add yours here after running.*

### 💡 What we learned

- **Accuracy is a trap with rare events.** A model that never predicts a click is 98% "accurate". AUC tells the truth.
- **Cleaning matters.** Treating `-1` as "unknown" (not as a number) and one-hot encoding the categories are what make the models work.
- **Tree ensembles win on table data.** Gradient Boosting and Random Forest beat both the single tree and the neural network.
- **Deeper is not always better.** The DNN is powerful, but it needs more tuning and data to beat the trees here. Watching the validation loss shows when it starts to overfit.
- **Always test on data the model hasn't seen.** The 70/30 split kept us honest.

---

## ▶️ 7. How to run it yourself

**You need:** a Google account and the competition CSV files. No installation is required.

1. **Download the data** from the Kaggle competition page → **Data** tab → **Download All** → unzip it.
   ⚠️ Don't open and re-save the CSVs in Numbers or Excel. Keep them as `.csv`.
2. **Open the notebook in Google Colab:** go to [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → pick `QM571_Click_Prediction.ipynb`.
3. Click **Runtime → Run all**.
4. **Upload button 1** → choose `QM571_Train.csv`.
5. **Upload button 2** → choose `QM571_Test_X.csv`.
6. Wait. ☕ The full run takes roughly 15–30 minutes (Gradient Boosting and Part VI are the slow parts).
7. The submission CSVs **download automatically**. If your browser asks, allow multiple downloads.
8. On Kaggle, click **Submit Prediction** → upload the CSV → add a short description → **Submit**.

**Libraries used** (all pre-installed in Colab): `pandas`, `numpy`, `matplotlib`, `scikit-learn` and `tensorflow`.

**Reproducibility:** every random step uses `random_state=42` or `tf.random.set_seed(42)`, so re-running gives the same results.

---

## 🗂️ 8. Repository structure

```
📁 qm571-ad-click-prediction/
├── 📓 QM571_Click_Prediction.ipynb   ← the whole project (run this in Colab)
├── 📄 README.md                      ← you are here
├── 📄 LICENSE                        ← MIT license (our code only)
└── 📄 .gitignore                     ← keeps the Kaggle CSVs out of the repo
```

Suggested `.gitignore` entry, so the data never gets committed by accident:

```gitignore
*.csv
*.numbers
```

---

## 📖 9. Glossary: every fancy word explained

| Word | Simple meaning |
|---|---|
| **Impression** | One time an ad was shown to someone |
| **Predictor / feature / clue** | A column of information used to make the guess |
| **Target** | The thing we want to predict (`clicked`) |
| **Binary classification** | Predicting one of two answers (yes/no, 1/0) |
| **Probability** | A number from 0 to 1 saying how likely something is |
| **Imbalanced data** | One answer is much rarer than the other (clicks ≈ 2%) |
| **Missing value (NaN)** | A blank cell, where information is unknown |
| **Median** | The middle value when numbers are sorted |
| **One-hot encoding** | Turning a category into separate 0/1 columns |
| **Standardizing (scaling)** | Rescaling numbers so every column has average 0 and spread 1 |
| **Training set** | Rows the model learns from |
| **Validation set** | Hidden rows used as a practice exam to compare models |
| **Test set** | Rows with no answers, which we predict for Kaggle |
| **Overfitting** | Memorizing the training data instead of learning general patterns |
| **Underfitting** | A model that's too simple to learn the pattern |
| **Hyperparameter** | A setting **we** choose before training (like `max_depth`) |
| **Tuning** | Trying several hyperparameter values and keeping the best |
| **Ensemble / averaging** | Combining several models' predictions |
| **Neuron** | A tiny calculator: multiply inputs by weights, add, apply an activation |
| **Activation (ReLU, sigmoid)** | A function that bends the neuron's output (ReLU: negatives → 0; sigmoid: squash into 0–1) |
| **Loss** | A score for how wrong the model is. Training tries to make it small. |
| **Batch** | A small group of rows processed before one weight update |
| **Epoch** | One full pass through all the training rows |
| **ROC curve** | A plot of clicks caught vs. false alarms, at every threshold |
| **AUC** | The area under the ROC curve: the chance a random click is ranked above a random non-click |
| **Public / Private leaderboard** | Kaggle scores on two hidden parts of the test set. **Private** decides the final ranking. |

---

## ⚖️ 10. Rules, data and license

- **Data:** the competition data is **not included** in this repository. It's provided under the competition rules and must be downloaded from the Kaggle competition page by participants.
- **Code sharing:** this repo was kept **private** until the competition ended, as the competition rules require.
- **License:** the code in this repository is released under the **MIT License**. It covers our code only, not the competition data or course materials.

---

<p align="center">
Purdue University · MSBAIM · QM 571 Data Mining · Fall 2026
</p>
