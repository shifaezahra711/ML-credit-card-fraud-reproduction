| Model | Metric | Paper result | Our result | Difference (ours - paper) | Absolute difference | Notes / setting |
|---|---|---|---|---|---|---|
| NB | Accuracy | 0.976 | 0.974 | -0.002 | 0.002 | close (abs. difference <= 0.02) |
| NB | Recall | 0.867 | 0.878 | 0.011 | 0.011 | close (abs. difference <= 0.02) |
| NB | F1 | 0.112 | 0.103 | -0.009 | 0.009 | close (abs. difference <= 0.02) |
| NB | AUC-ROC | 0.965 | 0.964 | -0.001 | 0.001 | close (abs. difference <= 0.02) |
| NB | AUPRC | 0.087 | 0.086 | -0.001 | 0.001 | close (abs. difference <= 0.02) |
| LR | Accuracy | 0.974 | 0.974 | 0.000 | 0.000 | close (abs. difference <= 0.02) |
| LR | Recall | 0.918 | 0.918 | 0.000 | 0.000 | close (abs. difference <= 0.02) |
| LR | F1 | 0.110 | 0.109 | -0.001 | 0.001 | close (abs. difference <= 0.02) |
| LR | AUC-ROC | 0.971 | 0.970 | -0.001 | 0.001 | close (abs. difference <= 0.02) |
| LR | AUPRC | 0.724 | 0.725 | 0.001 | 0.001 | close (abs. difference <= 0.02) |
| KNN | Accuracy | 0.998 | 0.998 | 0.000 | 0.000 | close (abs. difference <= 0.02) |
| KNN | Recall | 0.867 | 0.878 | 0.011 | 0.011 | close (abs. difference <= 0.02) |
| KNN | F1 | 0.618 | 0.608 | -0.010 | 0.010 | close (abs. difference <= 0.02) |
| KNN | AUC-ROC | 0.948 | 0.954 | 0.006 | 0.006 | close (abs. difference <= 0.02) |
| KNN | AUPRC | 0.585 | 0.633 | 0.048 | 0.048 | moderate difference (0.02 to 0.10) |
| DT | Accuracy | 0.997 | 0.997 | 0.000 | 0.000 | close (abs. difference <= 0.02) |
| DT | Recall | 0.795 | 0.776 | -0.019 | 0.019 | close (abs. difference <= 0.02) |
| DT | F1 | 0.536 | 0.474 | -0.062 | 0.062 | moderate difference (0.02 to 0.10) |
| DT | AUC-ROC | 0.920 | 0.886 | -0.034 | 0.034 | moderate difference (0.02 to 0.10) |
| DT | AUPRC | 0.311 | 0.265 | -0.046 | 0.046 | moderate difference (0.02 to 0.10) |
| RF | Accuracy | 0.999 | 0.999 | 0.000 | 0.000 | close (abs. difference <= 0.02) |
| RF | Recall | 0.836 | 0.837 | 0.001 | 0.001 | close (abs. difference <= 0.02) |
| RF | F1 | 0.872 | 0.841 | -0.031 | 0.031 | moderate difference (0.02 to 0.10) |
| RF | AUC-ROC | 0.978 | 0.973 | -0.005 | 0.005 | close (abs. difference <= 0.02) |
| RF | AUPRC | 0.871 | 0.875 | 0.004 | 0.004 | close (abs. difference <= 0.02) |
| XGBoost | Accuracy | 0.999 | 0.999 | 0.000 | 0.000 | close (abs. difference <= 0.02) |
| XGBoost | Recall | 0.867 | 0.857 | -0.010 | 0.010 | close (abs. difference <= 0.02) |
| XGBoost | F1 | 0.837 | 0.760 | -0.077 | 0.077 | moderate difference (0.02 to 0.10); paper: F1 0.837 but its CI is [0.705, 0.823] |
| XGBoost | AUC-ROC | 0.983 | 0.975 | -0.008 | 0.008 | close (abs. difference <= 0.02) |
| XGBoost | AUPRC | 0.867 | 0.866 | -0.001 | 0.001 | close (abs. difference <= 0.02) |
| AdaBoost | Accuracy | 0.975 | 0.964 | -0.011 | 0.011 | close (abs. difference <= 0.02); paper: accuracy 0.975 but its CI is [0.962, 0.965] |
| AdaBoost | Recall | 0.938 | 0.908 | -0.030 | 0.030 | moderate difference (0.02 to 0.10) |
| AdaBoost | F1 | 0.116 | 0.080 | -0.036 | 0.036 | moderate difference (0.02 to 0.10); paper: F1 0.116 but its CI is [0.068, 0.095] |
| AdaBoost | AUC-ROC | 0.927 | 0.973 | 0.046 | 0.046 | moderate difference (0.02 to 0.10) |
| AdaBoost | AUPRC | 0.808 | 0.798 | -0.010 | 0.010 | close (abs. difference <= 0.02) |