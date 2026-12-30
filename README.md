# MNIST Digit Classification with PyTorch

This project studies how CNN architecture, training settings, and class balancing affect handwritten digit classification on MNIST. The [notebook](./Task_3_MNIST.ipynb) includes the implementation, experiment results, and plots.

## Experimental design

The official MNIST training set was split by class into 42,000 training, 9,000 validation (val1), and 9,000 validation (val2) images. The models learned from the training split. Val1 guided early stopping and the initial architecture and training comparisons. Val2 was used to compare the resulting checkpoints and check sensitivity to training seeds. The official 10,000-image test set was used for the final evaluation.

- **Modeling.** I compared CNN depth, kernel size, and downsampling. Enlarging the last convolution's kernel from 3×3 to 5×5 raised val2 macro-F1 from 0.9879 to 0.9915 in the initial comparison. Across three additional paired seeds, the mixed-kernel model won twice, with an average gain of 0.060 percentage points. I selected the simpler `deep_3x3`, which has 29,066 parameters compared with 61,834 for the mixed-kernel model.
- **Optimization.** I used Adam and selected checkpoints by val1 macro-F1 with early stopping. Fixed and cosine learning-rate schedules achieved 0.9888 and 0.9887 val1 macro-F1, respectively. I kept the fixed learning rate of 0.001.
- **Handling class imbalance.** The training split contained 3,795 to 4,719 images per digit. On the full val1 split, standard training, inverse-frequency weighted loss, and equal-count undersampling achieved macro-F1 scores of 0.9888, 0.9869, and 0.9887, respectively. I kept the original training distribution and used macro-F1 and per-digit recall to assess class-level performance.

## Official test results

| Model | Training seed | Best epoch | Accuracy | Macro-F1 | Cross-entropy | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `deep_3x3` | 42 | 12 | 99.15% | 0.9914 | 0.0285 | 85 / 10,000 |

Digit 9 had the lowest recall (98.02%). Misclassifying a 9 as a 4 was the most frequent confusion, occurring nine times.

## Run the notebook

1. Open the notebook in Google Colab and select a GPU runtime.
2. Run the setup cell and authorize the Google Drive mount. The notebook downloads MNIST through `torchvision` and writes outputs to `MyDrive/FIT Data Scientist/Task 3 Results/staged_kernel_study`. Change `OUTPUT_DIR` in the setup cell to use another location.
3. Run the cells in order. The notebook records the initial val2 choice, the paired seed comparison, the final model selection, and the official test evaluation.

## Result files

| Figures | Results |
|---|---|
| [Class distribution](plots/class_distribution.png) and [learning curves](plots/learning_curves.png) | [Val1 model comparison](metrics/final_val1_ranking.csv) |
| [Initial val2 confusion matrix comparison](plots/val2_initial_vs_deep_3x3_cm.png) | [Val2 model comparison](metrics/val2_model_comparison.csv), [paired seed differences](metrics/seed_study_paired_differences.csv), and [final selection record](metrics/final_selection_after_seed_study.csv) |
| [Official test confusion matrix](plots/test_confusion_matrix.png) and [precision–recall curves](plots/test_pr_curves.png) | [Overall test metrics](metrics/test_metrics.csv) and [per-digit test metrics](metrics/test_per_digit.csv) |

The packaged figures were extracted from the executed notebook. The packaged CSVs use the precision displayed in the notebook, typically four or five decimal places. Running the notebook exports the underlying tables at full precision.

![Confusion matrix for deep_3x3 on the official MNIST test set](plots/test_confusion_matrix.png)
