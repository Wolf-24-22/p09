## table_leadtime

| method | feature_mode | streaming_valid | threshold | target_fpr | achieved_trajectory_fpr | n_correct | n_wrong | n_wrong_detected | detection_recall | mean_fire_fraction | median_fire_fraction | mean_lead_fraction | mean_tokens_before_end | median_tokens_before_end | frac_fired_before_answer_span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| probe_token_causal_mean_frozen_tau | token_causal_mean | True | 0.9492364168066252 | 0.05 | 0.0451 | 244 | 473 | 178 | 0.3763 | 0.4006 | 0.3333 | 0.5994 | 2.5449 | 2.0 | 0.0085 |
| probe_pre_gen | pre_gen | True | 0.8753437567917421 | 0.05 | 0.0492 | 244 | 473 | 155 | 0.3277 | 0.0 | 0.0 | 1.0 | 3.8258 | 3.0 | 0.3277 |
| stream_min_logprob | token_raw | True | 1.1277701854715811 | 0.05 | 0.0492 | 244 | 473 | 144 | 0.3044 | 0.35 | 0.3333 | 0.65 | 2.8333 | 3.0 | 0.0106 |
| stream_max_entropy | token_raw | True | 2.460805416108178 | 0.05 | 0.0492 | 244 | 473 | 141 | 0.2981 | 0.3458 | 0.3333 | 0.6542 | 2.8582 | 3.0 | 0.0148 |
