## table_leadtime

| method | feature_mode | streaming_valid | threshold | target_fpr | achieved_trajectory_fpr | n_correct | n_wrong | n_wrong_detected | detection_recall | mean_fire_fraction | median_fire_fraction | mean_lead_fraction | mean_tokens_before_end | median_tokens_before_end | frac_fired_before_answer_span |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| probe_token_causal_mean | token_causal_mean | True | 0.9492364168066252 | 0.05 | 0.0488 | 246 | 471 | 181 | 0.3843 | 0.3903 | 0.3333 | 0.6097 | 2.4033 | 2.0 | 0.0085 |
| probe_pre_gen | pre_gen | True | 0.8966992387779531 | 0.05 | 0.0488 | 246 | 471 | 107 | 0.2272 | 0.0 | 0.0 | 1.0 | 3.5327 | 3.0 | 0.2272 |
| stream_min_logprob | token_raw | True | 1.13375723362069 | 0.05 | 0.0488 | 246 | 471 | 127 | 0.2696 | 0.3475 | 0.3333 | 0.6525 | 2.7717 | 3.0 | 0.0064 |
| stream_max_entropy | token_raw | True | 2.2643470764170157 | 0.05 | 0.0488 | 246 | 471 | 156 | 0.3312 | 0.3503 | 0.3333 | 0.6497 | 2.75 | 3.0 | 0.0085 |
