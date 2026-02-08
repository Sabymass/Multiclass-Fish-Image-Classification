# Model Evaluation Report

## Best Model: MobileNet

### Classification Report
|                                  |   precision |   recall |   f1-score |     support |
|:---------------------------------|------------:|---------:|-----------:|------------:|
| animal fish                      |    0.96875  | 0.994652 |   0.98153  |  187        |
| animal fish bass                 |    1        | 0.4      |   0.571429 |   10        |
| fish sea_food black_sea_sprat    |    1        | 0.971429 |   0.985507 |  105        |
| fish sea_food gilt_head_bream    |    0.949495 | 1        |   0.974093 |   94        |
| fish sea_food hourse_mackerel    |    0.989796 | 1        |   0.994872 |   97        |
| fish sea_food red_mullet         |    0.978022 | 0.988889 |   0.983425 |   90        |
| fish sea_food red_sea_bream      |    1        | 0.973451 |   0.986547 |  113        |
| fish sea_food sea_bass           |    0.979798 | 1        |   0.989796 |   97        |
| fish sea_food shrimp             |    1        | 1        |   1        |  100        |
| fish sea_food striped_red_mullet |    0.980198 | 0.980198 |   0.980198 |  101        |
| fish sea_food trout              |    1        | 0.979592 |   0.989691 |   98        |
| accuracy                         |    0.983516 | 0.983516 |   0.983516 |    0.983516 |
| macro avg                        |    0.986005 | 0.935292 |   0.948826 | 1092        |
| weighted avg                     |    0.983957 | 0.983516 |   0.982412 | 1092        |

### Confusion Matrix
![Confusion Matrix](evaluation_results\images\confusion_matrix.png)

### Training History
![Training History](evaluation_results\images\training_history.png)

## Model Comparison
| Model          |   Val Accuracy |
|:---------------|---------------:|
| CustomCNN      |       0.723443 |
| VGG16          |       0.741758 |
| ResNet50       |       0.21337  |
| MobileNet      |       0.983516 |
| InceptionV3    |       0.944139 |
| EfficientNetB0 |       0.171245 |
