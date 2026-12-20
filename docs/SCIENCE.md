# Scientific methods and limitations

The strict six-class fusion series used component-disjoint training, tuning, calibration, matched validation and reserved test roles. Related text/image records were grouped before partition use. It retained one eligible training representative per component and excluded documented exact-input target conflicts. The eligible roles contained 321,558 training, 19,551 tuning, 8,507 calibration, 8,314 matched validation and 38,283 reserved test examples. The test role remained reserved throughout the series.

| Component-safe study | Best observed tuning macro-F1 |
|---|---:|
| Original frozen-feature head | 0.583937 |
| Modality-specific residual head | 0.614689 |
| Adapted Text CNN, epoch 3 | 0.621903 |
| Hard-negative ranking, coefficient 0.10 | 0.550363 |
| Hard-negative ranking, coefficient 0.005 | 0.613946 |

Selection required eight protected tuning floors, covering precision and recall for Satire, Imposter, Manipulated and Misleading. None of 30 checkpoints passed all eight. Manipulated precision and recall never passed together. Imposter recall passed once, and Misleading recall passed zero times. The study ended before candidate calibration, matched validation, paired component bootstrap, selective-reliability evaluation or held-out scoring. The adapted Text CNN was not promoted. Strict component-safe six-class qualification remains unmet.

The legacy six-class fusion default remains available with historical shared-text-encoder fitting-component exposure involving 1,927 validation records and 2,546 test records. Historical metrics are descriptive within their documented cohorts. Older cohorts and metrics retain their original attribution. Source-community concentration, class imbalance and shared errors between Manipulated and False Connection limit interpretation. Claims about the cause of remaining errors require further independent development evidence. Predictions describe dataset categories and carry only the saved validation-based reliability evidence.


## Retained defaults and historical comparisons

The corrected binary image study trained on 329,480 eligible representatives and finished with a quality rejection. The application retained its existing ResNet18. The replacement binary fusion study also failed its protected-class and paired-bootstrap requirements. The existing binary fusion default remains in use.

The historical 300k text encoder and the historical paired benchmark with 6,000 test examples have their own checkpoint and cohort identities. They do not describe the current binary defaults. The legacy six-class exposure counts describe the broader paired splits and must not be interpreted as counts within the smaller validation-evaluation table in [Models](MODELS.md). An exposed validation result cannot establish independent component-safe generalization. The six-class image-only workflow is unavailable.

The [five default-model scores](MODELS.md) describe validation-evaluation cohorts. The table above reports tuning performance for research candidates. Comparing the two tables as if they were measured on a common evaluation set would be misleading.
