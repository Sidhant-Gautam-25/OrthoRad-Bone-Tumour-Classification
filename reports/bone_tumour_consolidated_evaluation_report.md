# Bone Tumour Classification Project

## Consolidated Experimental Evaluation Report

**Report date:** 14 December 2026\
**Project:** Bone tumour classification from X-ray images\
**Task:** Three-class classification (benign, malignant, normal)

------------------------------------------------------------------------

## 1. Executive summary

This project evaluates classical machine-learning models using
image-derived features from a dataset of 3,746 X-ray images. Four
classifiers were evaluated: Logistic Regression (LR), Random Forest
(RF), XGBoost, and Support Vector Machine (SVM).

The best ordinary three-class test accuracy was obtained by XGBoost
(66.9%), with a macro-F1 of 57.6%. Random Forest was close (65.2%
accuracy; 56.7% macro-F1). However, malignant-class recall remained
limited across models: 21.7%--55.1% in the reported default three-class
evaluation, depending on the model.

A separate validation-selected malignant-probability threshold
experiment was conducted. On the held-out test set, Random Forest at
threshold 0.30 achieved the highest malignant recall (50.7%) and F1
(41.7%) among the tested threshold configurations. It detected 35 of 69
malignant cases and missed 34. This improvement in sensitivity comes
with false positives: 64 non-malignant cases were flagged as malignant.

Centre-wise and leave-one-centre-out evaluations show substantial
variation across centres. These results indicate limited and
inconsistent cross-centre generalisation. The system is an experimental
research model and is not suitable for clinical diagnosis or clinical
decision-making.

## 2. Dataset

The dataset contains **3,746 images** with the following derived class
distribution:

  Class            Images   Percentage
  ----------- ----------- ------------
  Normal            1,879        50.2%
  Benign            1,525        40.7%
  Malignant           342         9.1%
  **Total**     **3,746**     **100%**

The original metadata did not contain a single `label` column. Labels
were derived from the benign and malignant indicator columns. Rows with
both indicators equal to zero were treated as normal.

Dataset checks performed during the project found no duplicate image
IDs, missing image files, invalid label combinations, or unreadable
images. All 3,746 image IDs matched the project manifest.

### 2.1 Centre distribution

  Centre           Benign   Malignant      Normal       Total
  ----------- ----------- ----------- ----------- -----------
  1                 1,110         235       1,593       2,938
  2                   214          76         259         549
  3                   201          31          27         259
  **Total**     **1,525**     **342**   **1,879**   **3,746**

Centre 3 has a markedly different class composition, with a high
proportion of benign cases and relatively few normal cases. This is a
potential source of distribution shift between centres.

**Patient-level split limitation:** No patient, subject, or study
identifier was available in the inspected metadata. Therefore,
patient-level separation between data splits could not be verified.
Image-level separation should not be described as confirmed
patient-level independence.

## 3. Image processing and feature extraction

The pipeline used 224 × 224 image inputs, grayscale processing,
normalization, and CLAHE contrast enhancement (clip limit 2; tile grid 8
× 8).

The extracted feature families included: - Histogram of Oriented
Gradients (HOG) - Gray-Level Co-occurrence Matrix (GLCM) - Local Binary
Patterns (LBP) - Intensity statistics - FFT frequency-band features -
Gabor features

The cached feature matrix contained **26,357 features per image**.
Feature selection retained 50 features. The modelling pipeline applied
standard scaling, feature selection, SMOTETomek resampling, and a
classifier.

The original split contained: - Training: 2,621 images - Validation: 375
images - Test: 750 images

The split was stratified by class. The test set was kept separate from
validation-based threshold selection.

## 4. Models and ordinary three-class test results

The following table reports the standard three-class evaluation using
each model's predicted class (the maximum-probability class). These
results must be kept separate from the binary malignant-threshold
experiment in Section 5.

  -------------------------------------------------------------------------------
  Model                Test     Macro-F1     Balanced    Malignant        ROC-AUC
                   accuracy                  accuracy       recall
  ------------ ------------ ------------ ------------ ------------ --------------
  Logistic            51.6%        47.1%        52.6%        55.1%          0.727
  Regression

  Random              65.2%        56.7%        55.7%        31.9%          0.783
  Forest

  XGBoost             66.9%        57.6%        56.3%        29.0%   Not recorded
                                                                               in
                                                                     consolidated
                                                                          summary

  SVM                 62.7%        52.2%        51.4%        21.7%   Not recorded
                                                                               in
                                                                     consolidated
                                                                          summary
  -------------------------------------------------------------------------------

XGBoost achieved the highest accuracy and macro-F1 in this evaluation.
Random Forest achieved the highest ROC-AUC among the reported values.
Logistic Regression had the highest malignant recall under the ordinary
three-class prediction rule, but its overall accuracy and macro-F1 were
lower.

Accuracy alone is not sufficient for this imbalanced task. Macro-F1 and
class-specific malignant recall are important complementary measures.

## 5. Malignant probability threshold evaluation

A separate experiment changed the decision rule to prioritize malignant
detection. For each model, a threshold was selected using the validation
set. If the predicted malignant probability met or exceeded the
threshold, the case was classified as malignant; otherwise, the higher
of the benign and normal probabilities determined the class.

The selected thresholds were: - Logistic Regression: 0.55 - Random
Forest: 0.30 - XGBoost: 0.30 - SVM: 0.10

The thresholds were selected on validation data and then held fixed for
the test evaluation.

### 5.1 Held-out test results

  ---------------------------------------------------------------------------------------------------
  Model          Threshold   Precision   Recall      F1   Specificity      TP      FP      FN      TN
  ------------ ----------- ----------- -------- ------- ------------- ------- ------- ------- -------
  Logistic            0.55       23.8%    27.5%   25.5%         91.0%      19      61      50     620
  Regression

  Random              0.30       35.4%    50.7%   41.7%         90.6%      35      64      34     617
  Forest

  XGBoost             0.30       37.5%    39.1%   38.3%         93.4%      27      45      42     636

  SVM                 0.10       28.6%    31.9%   30.1%         91.9%      22      55      47     626
  ---------------------------------------------------------------------------------------------------

There were 69 malignant and 681 non-malignant cases in the test set.
Random Forest detected 35 of the 69 malignant cases at its selected
threshold and missed 34. It flagged 99 cases as malignant, of which 35
were truly malignant.

### 5.2 95% bootstrap confidence intervals

  --------------------------------------------------------------------------
  Model          Precision      Recall         F1             Specificity
  -------------- -------------- -------------- -------------- --------------
  Logistic       14.9%--33.3%   17.4%--38.4%   16.3%--34.6%   88.9%--93.0%
  Regression

  Random Forest  26.3%--45.1%   38.8%--62.7%   32.4%--50.3%   88.3%--92.8%

  XGBoost        26.9%--49.1%   28.1%--51.4%   28.3%--47.9%   91.5%--95.3%

  SVM            18.6%--39.4%   21.1%--44.0%   20.3%--39.7%   89.8%--94.0%
  --------------------------------------------------------------------------

Random Forest had the highest point estimates for malignant recall and
F1 among these selected threshold configurations. XGBoost had the
highest precision and specificity. The confidence intervals overlap, so
these results do not establish a definitive statistically significant
winner.

Threshold selection is a research evaluation choice, not a clinically
validated operating point. A different threshold changes the trade-off
between missed malignant cases and false-positive referrals.

## 6. Random Forest centre-wise evaluation

The original test set was also evaluated separately by centre.

  --------------------------------------------------------------------------
  Centre    Test samples     Accuracy     Macro-F1     Balanced    Malignant
                                                       accuracy       recall
  --------- ------------ ------------ ------------ ------------ ------------
  1                  571        69.9%        61.1%        59.3%        34.7%

  2                  126        50.8%        43.1%        42.6%        20.0%

  3                   53        49.1%        34.2%        46.7%        40.0%
  --------------------------------------------------------------------------

Performance was strongest on Centre 1 and weaker on Centres 2 and 3.
Centre 3 contained only five malignant test cases and two normal test
cases; its class-specific estimates are therefore highly unstable.
Centre 1 also contributed most of the test samples, so the overall test
metrics are weighted heavily toward that centre.

## 7. Leave-One-Centre-Out evaluation

A further experiment trained on two centres and evaluated on the third
centre, using the cached feature arrays and the Random Forest pipeline.

  ---------------------------------------------------------------------------------------------------
  Held-out   Training       Train   Validation      Test   Accuracy   Macro-F1   Balanced   Malignant
  centre     centres      samples      samples   samples                         accuracy      recall
  ---------- ---------- --------- ------------ --------- ---------- ---------- ---------- -----------
  3          1 + 2          2,443          347        53      54.7%      39.8%      48.8%       40.0%

  2          1 + 3          2,258          315       126      50.0%      41.0%      41.2%       20.0%

  1          2 + 3            541           88       571      61.1%      47.0%      46.9%       12.2%
  ---------------------------------------------------------------------------------------------------

The model's performance varied depending on the held-out centre. In
particular, malignant recall fell to 12.2% when Centre 1 was held out.
The fold holding out Centre 1 also had substantially fewer training
samples because Centres 2 and 3 are much smaller than Centre 1.

These findings suggest that performance may be sensitive to
centre-specific differences and training-set composition. They do not
identify the exact cause of the variation.

## 8. Implementation and diagnostic notes

-   Feature extraction is computationally expensive in the current
    training entry point. The cached-model workflow was used for XGBoost
    and SVM to avoid repeating feature extraction.
-   Logistic Regression emitted NumPy/SciPy matrix multiplication
    runtime warnings during fitting or probability evaluation. The
    resulting probabilities and predictions were finite in the
    diagnostics performed, but the warning's underlying cause was not
    conclusively resolved. This should be investigated before relying on
    the LR result.
-   Several scikit-learn deprecation/future warnings were observed. They
    did not stop the runs, but dependency compatibility should be
    reviewed.
-   Patient-level split independence could not be established because
    patient identifiers were unavailable.

## 9. Limitations

1.  **Class imbalance:** Malignant cases account for approximately 9.1%
    of the dataset.
2.  **Limited malignant sensitivity:** Even the strongest tested
    threshold configuration missed 34 of 69 malignant test cases.
3.  **Centre distribution shift:** Class composition differs
    substantially across centres, and centre-wise performance is
    inconsistent.
4.  **Patient-level independence unknown:** No patient/study identifier
    was available to verify patient-level separation across splits.
5.  **Small subgroup counts:** Some centre-specific malignant and normal
    supports are very small, making their metrics unstable.
6.  **Feature-based approach:** The current pipeline uses handcrafted
    image features rather than an end-to-end image model.
7.  **No external validation:** The results are based on the available
    dataset and its centres; independent external validation has not
    been demonstrated.
8.  **Not a clinical system:** No clinical workflow validation,
    prospective study, calibration assessment for clinical use, or
    regulatory evaluation has been performed.

## 10. Conclusion

Among the ordinary three-class evaluations, XGBoost achieved the
strongest overall accuracy and macro-F1, while Random Forest was close
and had the highest reported ROC-AUC. Under the separate
validation-selected malignant threshold experiment, Random Forest
achieved the highest test malignant recall and F1 point estimates, but
still missed nearly half of malignant test cases.

Centre-wise and leave-one-centre-out experiments revealed inconsistent
generalisation, particularly when training data came only from the
smaller centres. These results support further research into robust
validation, centre-aware modelling, improved malignant sensitivity, and
the acquisition of patient-level identifiers.

**Overall conclusion:** The project demonstrates a functioning
experimental machine-learning pipeline and provides useful comparative
results, but current performance and validation limitations are
insufficient for clinical diagnostic use. The model must not be used to
diagnose, rule out, or guide treatment of bone tumours.

------------------------------------------------------------------------

## Appendix: Key result files

The following project outputs support this report:

-   `outputs/cached_model_training/summary.json`
-   `outputs/cached_model_training/malignant_thresholds_validation.json`
-   `outputs/cached_model_training/selected_threshold_test_results.json`
-   `outputs/centre_wise_evaluation/centre_wise_metrics.json`
-   `outputs/centre_wise_evaluation/centre_wise_summary.csv`
-   `outputs/leave_one_centre_out/summary.csv`
-   `outputs/leave_one_centre_out/all_results.json`
-   `outputs/tables/model_comparison.csv`

The report summarizes the results recorded during the project run. Any
future rerun, code change, data change, or revised threshold selection
should be documented as a new experiment rather than silently replacing
these results.
