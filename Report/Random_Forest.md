# Random Forest for Network Intrusion Detection Using UNSW-NB15

**Individual Model Report — Person 4**

## 1. Introduction

This work investigates the effectiveness of the Random Forest algorithm in detecting malicious network traffic using the UNSW-NB15 dataset.

The task is formulated as binary classification, where network traffic is classified as either Normal (0) or Attack (1).

The main objective is to evaluate the model's detection performance, investigate false-positive behavior, identify important network traffic features, and examine its ability to detect different attack categories, particularly rare attacks.

## 2. Dataset Description and Exploration

The experiments use the official UNSW-NB15 training and testing datasets.

| Dataset | Records | Features |
|---|---:|---:|
| Training | 175,341 | 45 |
| Testing | 82,332 | 45 |

The target variable is `label`, where:
- 0 represents Normal traffic.
- 1 represents Attack traffic.

The `attack_cat` column is excluded from model inputs and retained separately for post-hoc attack-category analysis. The `id` column is also excluded because it is a sequential record identifier rather than a predictive network feature.

The training dataset contains:
- 56,000 Normal records (31.94%).
- 119,341 Attack records (68.06%).

The dataset contains nine attack categories in addition to Normal traffic. Their distributions are highly uneven, with categories such as Worms, Shellcode, Backdoor, and Analysis having relatively few samples.

![Training set records per category](figures/category_distribution.png)

*Figure 1. Number of training records per category. Worms has only 130 records, compared with 40,000 for Generic.*

## 3. Data Preprocessing

The preprocessing pipeline follows the shared project requirements.

### 3.1 Feature Selection

The following columns were excluded from the model inputs:
- `id`
- `attack_cat`
- `label`

The remaining 42 features were used for classification:
- 39 numerical features.
- 3 categorical features: `proto`, `service`, and `state`.

### 3.2 Data Inspection

The training dataset was checked for missing values, duplicate records, and infinite numerical values. No missing values, duplicates, or infinite numerical values were found.

### 3.3 Categorical Encoding

Categorical features were transformed using `OneHotEncoder` with `handle_unknown="ignore"`.

This allows the model to handle categories that appear in validation or testing data but were not encountered during training.

The encoder was fitted using training data only.

### 3.4 Numerical Features

Numerical features were passed through without scaling because Random Forest does not require feature scaling.

### 3.5 Training and Validation Split

The official training dataset was divided into:
- 80% training data: 140,272 records.
- 20% validation data: 35,069 records.

A stratified split with `random_state=42` was used to preserve the binary class distribution.

The official test dataset remained untouched during preprocessing decisions, hyperparameter experiments, and model selection.

## 4. Random Forest Methodology

### 4.1 How Random Forest Works

Random Forest is an ensemble learning algorithm: it trains many decision trees and combines their predictions into one final prediction.

A single decision tree learns a sequence of yes/no questions about the features (for example, "is `sttl` greater than 61?") that separate Normal from Attack traffic. A single tree tends to overfit, meaning it memorizes the training data and performs worse on new data. Random Forest reduces this problem by adding randomness, so that each tree learns slightly different patterns:

1. **Bootstrap sampling:** each tree is trained on a random sample of the training records, drawn with replacement.
2. **Random feature subsets:** at every split, a tree may only choose from a random subset of the features. After one-hot encoding there are 192 input features, and with `max_features="sqrt"` each split considers 13 randomly chosen features.
3. **Combining the trees:** every tree gives a probability that a record is an attack. The forest averages these probabilities across all trees.
4. **Decision threshold:** a record is classified as Attack when its averaged attack probability is above 0.5 (the default threshold). Section 5.5 examines whether a different threshold works better.

Because the trees make different mistakes, averaging them gives more stable and accurate predictions than any single tree.

```mermaid
flowchart LR
    D["Training data"] --> S1["Random sample 1"]
    D --> S2["Random sample 2"]
    D --> S3["..."]
    D --> S4["Random sample 200"]
    S1 --> T1["Tree 1"]
    S2 --> T2["Tree 2"]
    S3 --> T3["..."]
    S4 --> T4["Tree 200"]
    T1 --> P["Average attack probability<br/>across all trees"]
    T2 --> P
    T3 --> P
    T4 --> P
    P --> Q{"Probability<br/>above 0.5?"}
    Q -->|Yes| A["Attack (1)"]
    Q -->|No| N["Normal (0)"]
```

*Figure 2. How the Random Forest makes a prediction. Each tree is trained on its own random sample and considers 13 random features at each split.*

### 4.2 Main Hyperparameters

| Hyperparameter | Meaning |
|---|---|
| `n_estimators` | Number of trees in the forest. More trees give more stable results but take longer to train. |
| `max_depth` | Maximum depth of each tree. `None` lets trees grow until their leaves are pure. |
| `min_samples_leaf` | Minimum number of records in a leaf. Larger values produce simpler trees. |
| `max_features` | Number of features considered at each split (`sqrt`, `log2`, or all features). |
| `class_weight` | Optional extra weight for the less frequent class. |
| `random_state` | Fixed random seed so the results can be reproduced. |

### 4.3 Reasons for Choosing Random Forest

The algorithm was selected because it can model nonlinear relationships and complex feature interactions, does not require feature scaling, is robust to noisy features, and provides built-in feature importance scores.

### 4.4 Implementation

A Scikit-learn `Pipeline` was used to combine the preprocessing step (one-hot encoding) and the Random Forest classifier into one object. This ensures that exactly the same preprocessing is applied during training, validation, and testing. The fitted pipeline is saved as a single file to support reproducibility.

```mermaid
flowchart LR
    X["42 input features"] --> C["3 categorical features<br/>proto, service, state"]
    X --> M["39 numerical features"]
    C --> O["One-hot encoding"]
    M --> PT["Passed through<br/>unchanged"]
    O --> F["192 encoded features"]
    PT --> F
    F --> RF["Random Forest<br/>classifier"]
    RF --> Y["Normal / Attack"]
```

*Figure 3. The preprocessing and classification pipeline.*

### 4.5 Experimental Workflow

```mermaid
flowchart TD
    A["Official training set<br/>175,341 records"] --> B["Stratified 80/20 split"]
    B --> C["Training split<br/>140,272 records"]
    B --> D["Validation split<br/>35,069 records"]
    C --> E["Baseline, hyperparameter<br/>and weighting experiments"]
    D --> E
    E --> F["Selected configuration"]
    F --> G["Threshold tuning<br/>on the validation split"]
    G --> H["Final model trained on the<br/>full official training set"]
    H --> I["Evaluation on the official test set<br/>82,332 records"]
    I --> J["RQ1: performance<br/>RQ2: feature relevance<br/>RQ3: attack categories"]
```

*Figure 4. Experimental workflow. The official test set is used only once, for the final evaluation.*

## 5. Baseline Model and Hyperparameter Experiments

### 5.1 Baseline Configuration

The initial Random Forest model used:
- `n_estimators=100`
- `random_state=42`
- `n_jobs=-1`

The baseline achieved a validation F1-score of 97.06%.

### 5.2 Hyperparameter Experiments

Several experiments were conducted to investigate the effect of different Random Forest configurations.

**Number of estimators**

| Trees | Validation F1 | Training time |
|---:|---:|---:|
| 100 | 97.061% | 88.45 s |
| 200 | 97.085% | 185.02 s |
| 300 | 97.065% | 270.51 s |

Using 200 estimators produced the highest F1-score among these configurations.

**Maximum depth**

| Maximum depth | Validation F1 |
|---|---:|
| None | 97.085% |
| 10 | 95.729% |
| 20 | 96.955% |
| 30 | 97.074% |

The unrestricted depth configuration achieved the highest F1-score.

**Minimum samples per leaf**

| Minimum samples per leaf | Validation F1 |
|---:|---:|
| 1 | 97.085% |
| 2 | 97.069% |
| 4 | 96.895% |
| 8 | 96.709% |

Increasing the minimum leaf size generally improved attack recall and reduced training time, but resulted in lower F1-scores.

**Maximum features**

| Maximum features | Validation F1 | Training time |
|---|---:|---:|
| sqrt | 97.085% | 183.64 s |
| log2 | 97.062% | 167.33 s |
| None | 97.171% | 867.88 s |

Using all features produced a slightly higher F1-score, but required considerably more training time. The square-root configuration was selected as a more computationally efficient alternative.

### 5.3 Class Weighting Experiments

Two additional approaches were investigated.

**Balanced class weighting**

The `class_weight="balanced"` configuration was compared with the baseline.

The validation F1-score decreased slightly from 97.06% to 97.01%. The false-positive rate increased from approximately 7.67% to 7.82%.

This indicates that balanced weighting did not meaningfully improve overall performance.

**Category-based sample weighting**

Sample weights were calculated using the inverse frequency of attack categories in the training data. Normal records retained a weight of 1.

This experiment aimed to give relatively greater importance to less frequent attack categories.

However, the resulting validation F1-score decreased to approximately 96.98%, while the false-positive rate increased to approximately 7.97%.

Although Analysis recall improved, other categories such as Fuzzers and Shellcode experienced slight reductions.

Neither weighting approach provided a meaningful overall improvement over the baseline.

### 5.4 Selected Configuration

The selected configuration was:

| Parameter | Value |
|---|---|
| `n_estimators` | 200 |
| `max_depth` | None |
| `min_samples_leaf` | 1 |
| `max_features` | sqrt |
| `class_weight` | None |
| `random_state` | 42 |
| `n_jobs` | -1 |

The configuration was selected based on validation performance and computational efficiency.

### 5.5 Decision Threshold Tuning

**Why the threshold matters.** As described in Section 4.1, the model outputs an attack probability for every record, and a record is labelled Attack when this probability is above 0.5. The threshold does not change the trained model; it only changes how its probabilities are turned into labels:
- A **lower** threshold labels more records as attacks: fewer attacks are missed, but more normal traffic is flagged (more false alarms).
- A **higher** threshold labels fewer records as attacks: fewer false alarms, but more attacks are missed.

Hyperparameter tuning (Sections 5.2–5.4) decides how the model is built. Threshold tuning decides how its output is used. The two are separate steps.

**Method.**
1. The selected configuration (Section 5.4) was trained on the 80% training split.
2. Attack probabilities were calculated for the 20% validation split.
3. Thresholds from 0.05 to 0.95, in steps of 0.05, were applied, and precision, recall, F1-score, false-positive rate, missed attacks, and false alarms were recorded for each.
4. The threshold with the highest validation F1-score was selected.

The official test set was not used to choose the threshold. Choosing it on the test set would make the reported test results look better than they really are.

**Validation results (selected thresholds).**

| Threshold | Precision | Recall | F1-score | FPR | Missed attacks | False alarms |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 91.89% | 99.93% | 95.75% | 18.79% | 16 | 2,104 |
| 0.30 | 93.79% | 99.46% | 96.54% | 14.04% | 129 | 1,573 |
| 0.40 | 95.03% | 98.81% | 96.88% | 11.02% | 283 | 1,234 |
| 0.45 | 95.77% | 98.37% | 97.05% | 9.26% | 390 | 1,037 |
| **0.50** | **96.42%** | **97.76%** | **97.09%** | **7.73%** | **535** | **866** |
| 0.55 | 96.99% | 97.04% | 97.02% | 6.41% | 706 | 718 |
| 0.60 | 97.42% | 96.20% | 96.80% | 5.43% | 908 | 608 |
| 0.70 | 98.31% | 94.37% | 96.30% | 3.46% | 1,344 | 388 |
| 0.90 | 99.57% | 87.03% | 92.88% | 0.80% | 3,097 | 90 |

![Threshold tuning on the validation set](figures/threshold_tuning.png)

*Figure 5. Left: precision, recall, and F1-score for each threshold. Right: missed attacks and false alarms for each threshold. The dashed line marks the default threshold of 0.5.*

**Result.** The highest validation F1-score (97.09%) was reached at the default threshold of 0.5, so the default threshold was kept. F1 changes very little between 0.40 and 0.55, which shows that moving the threshold mainly trades one type of error for the other rather than improving the model overall. For example, lowering the threshold to 0.30 would reduce missed attacks from 535 to 129, but almost double the false alarms from 866 to 1,573.

Because the selected threshold equals the default, the official test results in Section 6 and the per-category results in Section 8 are the same with and without threshold tuning. This was confirmed by applying the selected threshold to the test set (Section 8.4).

The full results are saved in `threshold_tuning_validation.csv`, and the precision, recall, and F1 curves are shown in `threshold_tuning_validation.png`.

## 6. RQ1 — Model Performance

**Research question:** How effectively does the Random Forest model distinguish normal network traffic from attacks while balancing detection performance and false alarms?

The final model was trained using the complete official training dataset and evaluated on the untouched official test dataset.

### 6.1 Official Test Results

| Metric | Result |
|---|---:|
| Accuracy | 87.09% |
| Precision | 81.71% |
| Attack Recall | 98.63% |
| F1-score | 89.38% |
| ROC-AUC | 97.90% |
| PR-AUC | 98.26% |
| False Positive Rate | 27.05% |

![ROC curve on the official test set](../results/final_test_roc_curve.png)

*Figure 6. ROC curve on the official test set (ROC-AUC = 97.90%).*

![Precision-recall curve on the official test set](../results/final_test_pr_curve.png)

*Figure 7. Precision-recall curve on the official test set (PR-AUC = 98.26%).*

### 6.2 Confusion Matrix

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| Actual Normal | 26,991 | 10,009 |
| Actual Attack | 619 | 44,713 |

The model correctly detected 44,713 attack records and missed 619 attacks.

However, it incorrectly classified 10,009 normal records as attacks.

![Confusion matrix on the official test set](../results/final_test_confusion_matrix.png)

*Figure 8. Confusion matrix on the official test set.*

### 6.3 Interpretation

The model achieved a high attack recall of 98.63%, demonstrating its ability to identify most malicious traffic.

However, its precision was lower at 81.71%, and its false-positive rate reached 27.05%.

This means that although the model misses relatively few attacks, it generates a considerable number of false alarms.

The results reveal a trade-off between attack detection and false-positive behavior. In an intrusion detection environment, excessive false alarms can increase the workload of security analysts.

The validation F1-score was approximately 97.09%, compared with 89.38% on the official test dataset. This performance difference indicates a generalization gap that should be considered when interpreting the model's effectiveness.

The gap is mainly caused by false alarms: the false-positive rate is 7.73% on the validation set but 27.05% on the test set. This suggests that the normal traffic in the official test set looks different from the normal traffic in the training data. Threshold tuning on the validation set (Section 5.5) did not change this, because the best validation threshold was already the default 0.5. Raising the threshold would reduce false alarms on the test set, but choosing a threshold by looking at test results would not be a fair evaluation.

## 7. RQ2 — Feature Relevance

**Research question:** Which network traffic features contribute most to Random Forest detection?

Two feature importance methods were used.

### 7.1 Built-in Feature Importance

Random Forest provides feature importance scores based on the contribution of features to the decision trees.

The top ten features were:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | ct_state_ttl | 0.099671 |
| 2 | dload | 0.083479 |
| 3 | sttl | 0.081303 |
| 4 | sload | 0.040736 |
| 5 | dttl | 0.037779 |
| 6 | ct_srv_dst | 0.036677 |
| 7 | dmean | 0.035928 |
| 8 | sbytes | 0.035852 |
| 9 | ackdat | 0.033430 |
| 10 | rate | 0.030038 |

![Built-in feature importance, top 10](figures/feature_importance_top10.png)

*Figure 9. Top 10 features by built-in Random Forest importance.*

The results indicate that traffic load, time-to-live values, and connection-related features contribute substantially to the model's predictions.

### 7.2 Permutation Importance

Permutation importance was calculated using the validation dataset, with attack-class F1-score as the scoring metric and five repetitions.

The top ten features were:

| Rank | Feature | Mean Importance |
|---:|---|---:|
| 1 | ct_srv_dst | 0.004278 |
| 2 | service | 0.004004 |
| 3 | ct_dst_src_ltm | 0.003143 |
| 4 | ct_srv_src | 0.002815 |
| 5 | sbytes | 0.002745 |
| 6 | dmean | 0.002364 |
| 7 | smean | 0.002050 |
| 8 | synack | 0.001688 |
| 9 | dttl | 0.001387 |
| 10 | ct_dst_ltm | 0.001379 |

![Permutation importance, top 10](figures/permutation_importance_top10.png)

*Figure 10. Top 10 features by permutation importance. Error bars show the standard deviation over the five repetitions.*

The permutation importance results emphasize connection-count features and service information.

### 7.3 Interpretation

The two methods identify several important features, although their rankings differ.

Features such as `ct_srv_dst`, `sbytes`, `dmean`, and `dttl` appear among the important features across the two analyses.

This suggests that traffic characteristics and connection behavior provide useful information for distinguishing normal and malicious network traffic.

## 8. RQ3 — Rare Attack Detection

**Research question:** How effectively does the binary Random Forest model detect individual attack categories, particularly categories with fewer training samples?

The model predicts only Normal or Attack. The original `attack_cat` labels are used after prediction to calculate recall separately for each attack category.

### 8.1 Official Test Per-Category Recall

| Attack Category | Total Attacks | Detected | Missed | Recall |
|---|---:|---:|---:|---:|
| Fuzzers | 6,062 | 5,491 | 571 | 90.58% |
| Shellcode | 378 | 376 | 2 | 99.47% |
| Exploits | 11,132 | 11,090 | 42 | 99.62% |
| DoS | 4,089 | 4,086 | 3 | 99.93% |
| Reconnaissance | 3,496 | 3,495 | 1 | 99.97% |
| Analysis | 677 | 677 | 0 | 100% |
| Backdoor | 583 | 583 | 0 | 100% |
| Generic | 18,871 | 18,871 | 0 | 100% |
| Worms | 44 | 44 | 0 | 100% |

![Recall per attack category on the official test set](figures/per_category_recall.png)

*Figure 11. Recall per attack category on the official test set. Note that the axis starts at 88% to make the differences visible.*

### 8.2 Interpretation

The results show that the model achieved high recall across most attack categories.

Fuzzers were the most difficult category to detect, with 571 missed records and a recall of 90.58%.

Exploits had 42 missed records, while Shellcode, DoS, and Reconnaissance had very few missed records.

Analysis, Backdoor, Generic, and Worms achieved 100% recall on the official test dataset.

However, the Worms category contains only 44 test records. Its perfect recall should therefore be interpreted cautiously because of its small sample size.

### 8.3 Effect of Class Weighting

Balanced class weighting did not produce meaningful improvements in rare-category detection.

This is expected because binary `class_weight="balanced"` balances Normal and Attack classes rather than the individual attack categories.

Category-based sample weighting slightly improved Analysis recall but did not consistently improve the other categories.

The baseline configuration was therefore retained.

### 8.4 Effect of Threshold Tuning

Lowering the decision threshold is another way to catch more attacks, including harder categories such as Fuzzers, without retraining the model.

The threshold selected on the validation set was 0.5 (Section 5.5). When this threshold was applied to the official test set, the per-category recall was identical to the default results in Section 8.1. Fuzzers recall remained at 90.58%.

The validation results show that a lower threshold could reduce missed attacks, but at the cost of many more false alarms. Since the model already has a high false-positive rate on the test set (27.05%), a lower threshold would make this problem worse. The default threshold therefore provides the best overall balance according to the F1-score.

## 9. Final Model and Reproducibility

The final Random Forest pipeline includes both the fitted preprocessing transformer and the trained classifier.

The final model was trained on the complete official training set (175,341 records), which took approximately 328 seconds.

### 9.1 Code

| File | Purpose |
|---|---|
| `notebooks/01_dataset_exploration.ipynb` | Dataset exploration and data quality checks. |
| `notebooks/02_random_forest_training.ipynb` | Baseline, hyperparameter experiments, weighting experiments, feature importance, threshold tuning, and final evaluation. |
| `src/preprocessing.py` | Shared functions that separate features, target, and attack categories, and build the one-hot encoding step. |
| `src/train.py` | Trains the final model on the full training set and saves it. |
| `src/evaluate.py` | Evaluates the saved model on the official test set and saves the results. |
| `Report/make_figures.py` | Creates the report figures in `Report/figures/` from the saved results. |

The scripts save their results with the same file names and column names as the notebook, so the outputs are consistent whichever is run.

### 9.2 Saved Artifacts

**Models** (`saved_model/`):
- `random_forest_baseline.joblib`: baseline pipeline (100 trees).
- `random_forest_final.joblib`: final pipeline (preprocessing and classifier).

**Results** (`results/`):
- `final_model_configuration.json`: final hyperparameters and settings.
- `final_test_metrics.csv`, `final_confusion_matrix.csv`, `final_classification_report.csv`: official test results.
- `final_test_predictions.csv`: prediction and attack probability for every test record.
- `final_test_per_category_recall.csv`: per-category recall on the test set.
- `final_test_confusion_matrix.png`, `final_test_roc_curve.png`, `final_test_pr_curve.png`: test plots.
- `random_forest_feature_importance.csv`, `random_forest_permutation_importance.csv`: feature importance results.
- `n_estimators_comparison.csv`, `random_forest_experiments.csv`: hyperparameter experiment results.
- `class_weighting_category_comparison.csv`, `category_weighting_comparison.csv`, `category_weighted_metrics.csv`: weighting experiment results.
- `threshold_tuning_validation.csv`, `threshold_tuning_validation.png`: threshold tuning on the validation set.
- `final_test_threshold_comparison.csv`, `final_test_threshold_category_comparison.csv`: default vs tuned threshold on the test set.

A fixed random seed (`random_state=42`) was used for the data split and all models.

## 10. Conclusion

The Random Forest model detected attacks very effectively on the official test set, with 98.63% attack recall and a ROC-AUC of 97.90%. Its main weakness is false alarms: 27.05% of normal test traffic was flagged as an attack, much higher than the 7.73% seen on the validation set.

Hyperparameter experiments showed that the model is stable across settings. The selected configuration (200 trees, unlimited depth, `sqrt` features) gave the best balance between F1-score and training time. Class weighting, category-based weighting, and threshold tuning did not improve on this configuration; threshold tuning confirmed that the default threshold of 0.5 gives the highest validation F1-score.

Traffic load, time-to-live, and connection-count features were the most important for detection. Fuzzers were the hardest attack category to detect, with a recall of 90.58%, while the other categories reached recall above 99%.

Future work could investigate the difference between the training and test data distributions, which is the main cause of the high test false-positive rate.