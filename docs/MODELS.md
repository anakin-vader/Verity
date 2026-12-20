# Model catalog

| Default workflow | Model ID | Serving architecture |
|---|---|---|
| Binary text | `component_safe_538181_binary_cnn_epoch10` | Word and hash feature Text CNN |
| Six-class text | `20261011T180046Z_phase2a_expanded_mlp_six_adamw` | TF-IDF and MLP |
| Binary image | `full321803_image_binary_resnet18_epoch6` | ResNet18 |
| Binary fusion | `full321803_fusion_binary_epoch5` | Text and image encoders with a binary fusion classifier |
| Six-class fusion | `media_multimodal_six_class_06952d71e83d` | Legacy text and image fusion classifier |

The exact two registries and their saved file bindings remain in the local artifact directory. The Model Lab exposes the other registered models on their original tasks. Six-class image-only inference remains unavailable.

Use the saved model cards, cohort summaries and attributed evaluation views when comparing scores. Historic test results, old paired cohorts and newer validation metrics answer different questions. The shipped six-class fusion model is a historical demo default with documented shared text-encoder fitting-component exposure (1,927 validation records and 2,546 test records). The strongest component-safe experiment achieved **0.621903 tuning macro-F1** and remained a research checkpoint. See [scientific results](SCIENCE.md).

## Saved validation-evaluation results

Each score refers to the default model’s own recorded evaluation cohort. These cohorts differ in task, size and historical exposure. The numbers support provenance and model identification. They do not establish a single matched ranking.

| Workflow | Evaluation records | Macro-F1 |
|---|---:|---:|
| Binary text CNN | 13,612 | 0.810574 |
| Six-class text MLP | 7,556 | 0.556258 |
| Binary image ResNet18 | 8,993 | 0.701892 |
| Binary fusion | 8,993 | 0.825550 |
| Legacy six-class fusion | 3,038 | 0.604342 |
