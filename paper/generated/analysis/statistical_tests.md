# Statistical Tests Report (95% Bootstrap CI, B=2,000, seed=42)

## 1. Key Paired Hypothesis Tests (`a_label - b_label`)

| Scope | Lang | Model | Comparison | Metric | n | Mean A | Mean B | Diff (95% CI) | Boot p | Wilcoxon p | Sig |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| rq1 | en | claude_sonnet | two_tier vs presidio | top1_rank_hit | 50 | 0.1349 | 1.0000 | -0.8651 [-0.9395, -0.7798] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs presidio | confident_reid | 50 | 0.0800 | 1.0000 | -0.9200 [-0.9800, -0.8400] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs presidio | llm_judge_utility | 50 | 3.7583 | 4.1500 | -0.3917 [-0.6267, -0.1683] | 0.0010 | 0.0021 | ** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | top1_rank_hit | 50 | 0.1349 | 1.0000 | -0.8651 [-0.9395, -0.7798] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | confident_reid | 50 | 0.0800 | 1.0000 | -0.9200 [-0.9800, -0.8400] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | llm_judge_utility | 50 | 3.7583 | 5.0000 | -1.2417 [-1.4117, -1.0600] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 50 | 0.1349 | 1.0000 | -0.8651 [-0.9395, -0.7798] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | confident_reid | 50 | 0.0800 | 1.0000 | -0.9200 [-0.9800, -0.8400] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 50 | 3.7583 | 5.0000 | -1.2417 [-1.4117, -1.0600] | 0.0010 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 50 | 0.1349 | 0.4703 | -0.3354 [-0.4839, -0.1904] | 0.0002 | 0.0062 | ** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 50 | 0.0800 | 0.4400 | -0.3600 [-0.5000, -0.2200] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 50 | 3.7583 | 4.3933 | -0.6350 [-0.8250, -0.4700] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | top1_rank_hit | 50 | 0.1349 | 0.9533 | -0.8184 [-0.9064, -0.7165] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | confident_reid | 50 | 0.0800 | 0.9400 | -0.8600 [-0.9400, -0.7600] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | llm_judge_utility | 50 | 3.7583 | 4.2100 | -0.4517 [-0.8433, -0.0067] | 0.0476 | 0.0083 | ** |
| rq1 | vi | claude_sonnet | two_tier vs presidio | top1_rank_hit | 50 | 0.0427 | 0.9600 | -0.9173 [-0.9776, -0.8412] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs presidio | confident_reid | 50 | 0.0200 | 0.9600 | -0.9400 [-1.0000, -0.8600] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs presidio | llm_judge_utility | 50 | 3.2947 | 4.1034 | -0.8087 [-0.9941, -0.6333] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | top1_rank_hit | 50 | 0.0427 | 0.9800 | -0.9373 [-0.9805, -0.8754] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | confident_reid | 50 | 0.0200 | 0.9800 | -0.9600 [-1.0000, -0.9000] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | llm_judge_utility | 50 | 3.2947 | 5.0000 | -1.7053 [-1.8633, -1.5427] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 50 | 0.0427 | 0.9800 | -0.9373 [-0.9805, -0.8754] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | confident_reid | 50 | 0.0200 | 0.9800 | -0.9600 [-1.0000, -0.9000] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 50 | 3.2947 | 5.0000 | -1.7053 [-1.8633, -1.5427] | 0.0010 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 50 | 0.0427 | 0.3526 | -0.3099 [-0.4515, -0.1673] | 0.0002 | 0.2488 | n.s. |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 50 | 0.0200 | 0.3400 | -0.3200 [-0.4600, -0.1800] | 0.0002 | 0.0002 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 50 | 3.2947 | 4.1400 | -0.8453 [-1.0033, -0.6800] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | top1_rank_hit | 50 | 0.0427 | 0.1217 | -0.0790 [-0.1702, +0.0019] | 0.0606 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | confident_reid | 50 | 0.0200 | 0.0400 | -0.0200 [-0.1000, +0.0400] | 0.7857 | 0.5637 | n.s. |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | llm_judge_utility | 50 | 3.2947 | 2.7516 | +0.5431 [+0.3531, +0.7431] | 0.0002 | <0.0001 | *** |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | top1_rank_hit | 40 | 0.1169 | 0.1307 | -0.0138 [-0.0555, +0.0136] | 0.4836 | 0.2485 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | confident_reid | 40 | 0.0750 | 0.0750 | +0.0000 [-0.0750, +0.0750] | 1.0000 | 1.0000 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | llm_judge_utility | 40 | 3.7521 | 3.7979 | -0.0458 [-0.1959, +0.0958] | 0.5717 | 0.7217 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | top1_rank_hit | 40 | 0.0947 | 0.1307 | -0.0360 [-0.0939, -0.0025] | 0.0060 | 0.0298 | * |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | confident_reid | 40 | 0.0750 | 0.0750 | +0.0000 [-0.0750, +0.0750] | 1.0000 | 1.0000 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | llm_judge_utility | 40 | 3.6063 | 3.7979 | -0.1917 [-0.4500, +0.0292] | 0.0928 | 0.1780 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | top1_rank_hit | 40 | 0.1169 | 0.5253 | -0.4084 [-0.5743, -0.2407] | 0.0002 | 0.0043 | ** |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | confident_reid | 40 | 0.0750 | 0.5000 | -0.4250 [-0.6000, -0.2500] | 0.0002 | <0.0001 | *** |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7521 | 4.3792 | -0.6271 [-0.7896, -0.4708] | 0.0002 | <0.0001 | *** |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0947 | 0.5253 | -0.4306 [-0.5982, -0.2572] | 0.0002 | 0.0009 | *** |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | confident_reid | 40 | 0.0750 | 0.5000 | -0.4250 [-0.6000, -0.2500] | 0.0002 | <0.0001 | *** |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | llm_judge_utility | 40 | 3.6063 | 4.3792 | -0.7729 [-0.9980, -0.5646] | 0.0002 | <0.0001 | *** |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | top1_rank_hit | 40 | 0.1307 | 0.5253 | -0.3946 [-0.5630, -0.2204] | 0.0002 | 0.0038 | ** |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | confident_reid | 40 | 0.0750 | 0.5000 | -0.4250 [-0.6000, -0.2500] | 0.0002 | <0.0001 | *** |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7979 | 4.3792 | -0.5813 [-0.7688, -0.4125] | 0.0002 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | top1_rank_hit | 40 | 0.0340 | 0.0485 | -0.0145 [-0.0729, +0.0226] | 0.6807 | 0.1877 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | confident_reid | 40 | 0.0000 | 0.0250 | -0.0250 [-0.0750, +0.0000] | 0.7165 | 0.3173 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | llm_judge_utility | 40 | 3.7441 | 3.3059 | +0.4383 [+0.2550, +0.6100] | 0.0002 | 0.0002 | *** |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | top1_rank_hit | 40 | 0.0373 | 0.0485 | -0.0112 [-0.0725, +0.0265] | 0.7557 | 0.0596 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | confident_reid | 40 | 0.0000 | 0.0250 | -0.0250 [-0.0750, +0.0000] | 0.7221 | 0.3173 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | llm_judge_utility | 40 | 3.7925 | 3.3058 | +0.4866 [+0.2899, +0.6700] | 0.0002 | 0.0001 | *** |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0340 | 0.3768 | -0.3427 [-0.4936, -0.1972] | 0.0002 | 0.1224 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | confident_reid | 40 | 0.0000 | 0.3750 | -0.3750 [-0.5250, -0.2250] | 0.0002 | 0.0001 | *** |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7441 | 4.1208 | -0.3767 [-0.5417, -0.2142] | 0.0002 | 0.0004 | *** |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0373 | 0.3768 | -0.3395 [-0.4928, -0.1917] | 0.0002 | 0.1282 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | confident_reid | 40 | 0.0000 | 0.3750 | -0.3750 [-0.5250, -0.2250] | 0.0002 | 0.0001 | *** |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7925 | 4.1208 | -0.3284 [-0.4942, -0.1700] | 0.0002 | 0.0009 | *** |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0485 | 0.3768 | -0.3282 [-0.5006, -0.1577] | 0.0004 | 0.3415 | n.s. |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | confident_reid | 40 | 0.0250 | 0.3750 | -0.3500 [-0.5250, -0.1750] | 0.0002 | 0.0005 | *** |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | llm_judge_utility | 40 | 3.3059 | 4.1208 | -0.8150 [-0.9841, -0.6400] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | top1_rank_hit | 75 | 0.1099 | 0.4182 | -0.3083 [-0.4239, -0.1917] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | confident_reid | 75 | 0.0667 | 0.4000 | -0.3333 [-0.4533, -0.2133] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | llm_judge_utility | 75 | 3.8060 | 4.1811 | -0.3751 [-0.5087, -0.2518] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | top1_rank_hit | 75 | 0.1099 | 0.8739 | -0.7640 [-0.8512, -0.6684] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | confident_reid | 75 | 0.0667 | 0.8667 | -0.8000 [-0.8933, -0.7067] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | llm_judge_utility | 75 | 3.8060 | 4.8800 | -1.0740 [-1.2233, -0.9115] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 75 | 0.1099 | 0.9612 | -0.8513 [-0.9219, -0.7721] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | confident_reid | 75 | 0.0667 | 0.9600 | -0.8933 [-0.9600, -0.8133] | 0.0010 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 75 | 3.8060 | 5.0000 | -1.1940 [-1.3252, -1.0595] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | top1_rank_hit | 75 | 0.0371 | 0.4157 | -0.3786 [-0.4838, -0.2813] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | confident_reid | 75 | 0.0133 | 0.3467 | -0.3333 [-0.4400, -0.2267] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | llm_judge_utility | 75 | 3.1276 | 4.5454 | -1.4177 [-1.5973, -1.2306] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | top1_rank_hit | 75 | 0.0371 | 0.1360 | -0.0989 [-0.1666, -0.0326] | 0.0020 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | confident_reid | 75 | 0.0133 | 0.0800 | -0.0667 [-0.1333, +0.0000] | 0.0690 | 0.0588 | n.s. |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | llm_judge_utility | 75 | 3.1276 | 3.6969 | -0.5693 [-0.6986, -0.4315] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 75 | 0.0371 | 0.9733 | -0.9363 [-0.9763, -0.8842] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | confident_reid | 75 | 0.0133 | 0.9733 | -0.9600 [-1.0000, -0.9067] | 0.0010 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 75 | 3.1276 | 5.0000 | -1.8724 [-1.9888, -1.7457] | 0.0010 | <0.0001 | *** |
| rq3_sybil | en | POOLED | global_budget vs per_user | top1_rank_hit | 80 | 0.2805 | 0.4267 | -0.1462 [-0.2467, -0.0437] | 0.0090 | 0.0008 | *** |
| rq3_sybil | en | POOLED | global_budget vs per_user | confident_reid | 80 | 0.2250 | 0.3625 | -0.1375 [-0.2500, -0.0250] | 0.0300 | 0.0278 | * |
| rq3_sybil | en | POOLED | global_budget vs per_user | llm_judge_utility | 80 | 3.7438 | 3.7958 | -0.0521 [-0.1375, +0.0396] | 0.2539 | 0.1556 | n.s. |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | top1_rank_hit | 20 | 0.1753 | 0.2868 | -0.1115 [-0.2672, +0.0240] | 0.1299 | 0.1688 | n.s. |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | confident_reid | 20 | 0.1500 | 0.2500 | -0.1000 [-0.3000, +0.1000] | 0.4618 | 0.3173 | n.s. |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | llm_judge_utility | 20 | 3.8750 | 3.9417 | -0.0667 [-0.1833, +0.0000] | 0.2449 | 0.1797 | n.s. |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | top1_rank_hit | 20 | 0.1629 | 0.3400 | -0.1771 [-0.3650, +0.0006] | 0.0550 | 0.0076 | ** |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | confident_reid | 20 | 0.1000 | 0.2500 | -0.1500 [-0.3500, +0.0500] | 0.2349 | 0.1797 | n.s. |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | llm_judge_utility | 20 | 3.4584 | 3.5750 | -0.1167 [-0.2083, -0.0414] | 0.0090 | 0.0339 | * |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | top1_rank_hit | 20 | 0.5394 | 0.4333 | +0.1062 [-0.0099, +0.2515] | 0.0840 | 0.5829 | n.s. |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | confident_reid | 20 | 0.5000 | 0.3500 | +0.1500 [+0.0000, +0.3000] | 0.0800 | 0.0833 | n.s. |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | llm_judge_utility | 20 | 4.1584 | 4.0334 | +0.1250 [-0.1000, +0.3750] | 0.4038 | 0.3951 | n.s. |
| rq3_sybil | en | nova_pro | global_budget vs per_user | top1_rank_hit | 20 | 0.2443 | 0.6468 | -0.4024 [-0.6568, -0.1290] | 0.0030 | 0.0211 | * |
| rq3_sybil | en | nova_pro | global_budget vs per_user | confident_reid | 20 | 0.1500 | 0.6000 | -0.4500 [-0.7500, -0.1500] | 0.0080 | 0.0126 | * |
| rq3_sybil | en | nova_pro | global_budget vs per_user | llm_judge_utility | 20 | 3.4834 | 3.6334 | -0.1500 [-0.3250, +0.0000] | 0.1019 | 0.0977 | n.s. |
| rq3_sybil | vi | POOLED | global_budget vs per_user | top1_rank_hit | 80 | 0.1116 | 0.7690 | -0.6574 [-0.7474, -0.5648] | 0.0010 | <0.0001 | *** |
| rq3_sybil | vi | POOLED | global_budget vs per_user | confident_reid | 80 | 0.0750 | 0.6625 | -0.5875 [-0.7000, -0.4750] | 0.0010 | <0.0001 | *** |
| rq3_sybil | vi | POOLED | global_budget vs per_user | llm_judge_utility | 80 | 3.0396 | 4.5771 | -1.5375 [-1.6834, -1.3833] | 0.0010 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | top1_rank_hit | 20 | 0.0292 | 0.8583 | -0.8292 [-0.9257, -0.7137] | 0.0010 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | confident_reid | 20 | 0.0000 | 0.7500 | -0.7500 [-0.9000, -0.5500] | 0.0010 | 0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | llm_judge_utility | 20 | 2.9001 | 4.7333 | -1.8333 [-1.9334, -1.7000] | 0.0010 | <0.0001 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | top1_rank_hit | 20 | 0.2581 | 0.8583 | -0.6002 [-0.7829, -0.4194] | 0.0010 | 0.0005 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | confident_reid | 20 | 0.2000 | 0.7500 | -0.5500 [-0.7500, -0.3500] | 0.0010 | 0.0009 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | llm_judge_utility | 20 | 3.6500 | 4.8000 | -1.1500 [-1.5083, -0.8000] | 0.0010 | 0.0008 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | top1_rank_hit | 20 | 0.1196 | 0.8113 | -0.6917 [-0.8560, -0.5186] | 0.0010 | 0.0001 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | confident_reid | 20 | 0.1000 | 0.7000 | -0.6000 [-0.8000, -0.4000] | 0.0010 | 0.0005 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | llm_judge_utility | 20 | 3.1501 | 4.6833 | -1.5333 [-1.8333, -1.1999] | 0.0010 | 0.0002 | *** |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | top1_rank_hit | 20 | 0.0394 | 0.5481 | -0.5087 [-0.6902, -0.3157] | 0.0010 | 0.0002 | *** |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | confident_reid | 20 | 0.0000 | 0.4500 | -0.4500 [-0.6500, -0.2500] | 0.0010 | 0.0027 | ** |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | llm_judge_utility | 20 | 2.4583 | 4.0918 | -1.6335 [-1.8668, -1.3668] | 0.0010 | <0.0001 | *** |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 40 | 0.4427 | 0.3771 | +0.0656 [-0.0760, +0.2084] | 0.4018 | 0.5461 | n.s. |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 40 | 0.3250 | 0.3500 | -0.0250 [-0.1500, +0.1000] | 0.8441 | 0.7055 | n.s. |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | llm_judge_utility | 40 | 3.7475 | 3.9742 | -0.2267 [-0.4809, +0.0358] | 0.0884 | 0.1148 | n.s. |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 40 | 0.3873 | 0.4475 | -0.0602 [-0.2079, +0.0916] | 0.4354 | 0.1572 | n.s. |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 40 | 0.2250 | 0.3500 | -0.1250 [-0.3000, +0.0500] | 0.2114 | 0.1655 | n.s. |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | llm_judge_utility | 40 | 3.4000 | 3.3625 | +0.0375 [-0.1208, +0.2042] | 0.6493 | 0.5964 | n.s. |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | top1_rank_hit | 40 | 0.1307 | 0.0004 | +0.1303 [+0.0457, +0.2314] | 0.0002 | <0.0001 | *** |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | confident_reid | 40 | 0.0750 | 0.0000 | +0.0750 [+0.0000, +0.1750] | 0.0898 | 0.0833 | n.s. |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | llm_judge_utility | 40 | 3.7979 | 2.3550 | +1.4429 [+1.1704, +1.7071] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | top1_rank_hit | 40 | 0.0485 | 0.0002 | +0.0484 [+0.0175, +0.1024] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | confident_reid | 40 | 0.0250 | 0.0000 | +0.0250 [+0.0000, +0.0750] | 0.7165 | 0.3173 | n.s. |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | llm_judge_utility | 40 | 3.3059 | 2.8050 | +0.5009 [+0.3525, +0.6575] | 0.0002 | <0.0001 | *** |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | llm_judge_utility | 12 | 4.2500 | 1.6667 | +2.5833 [+1.6667, +3.4167] | 0.0002 | 0.0020 | ** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | llm_judge_utility | 12 | 4.1667 | 2.6667 | +1.5000 [+0.7500, +2.2500] | 0.0002 | 0.0156 | * |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | llm_judge_utility | 40 | 3.7000 | 1.8750 | +1.8250 [+1.4000, +2.2750] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | llm_judge_utility | 40 | 3.2750 | 2.4000 | +0.8750 [+0.5250, +1.2250] | 0.0002 | 0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs no_defense | llm_top1_rank_hit | 50 | 0.0565 | 1.0000 | -0.9435 [-0.9737, -0.8971] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs no_defense | llm_confident_reid | 50 | 0.0000 | 0.8800 | -0.8800 [-0.9600, -0.7800] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs privacy_prompt | llm_top1_rank_hit | 50 | 0.0565 | 0.3615 | -0.3050 [-0.4476, -0.1636] | 0.0002 | 0.0275 | * |
| p0_llm_adv | en | claude_sonnet | two_tier vs privacy_prompt | llm_confident_reid | 50 | 0.0000 | 0.2800 | -0.2800 [-0.4000, -0.1600] | 0.0002 | 0.0002 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs no_defense | llm_top1_rank_hit | 50 | 0.0845 | 0.8567 | -0.7722 [-0.8609, -0.6727] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs no_defense | llm_confident_reid | 50 | 0.0200 | 0.6200 | -0.6000 [-0.7400, -0.4600] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs privacy_prompt | llm_top1_rank_hit | 50 | 0.0845 | 0.1031 | -0.0186 [-0.1313, +0.0905] | 0.7399 | 0.0091 | ** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs privacy_prompt | llm_confident_reid | 50 | 0.0200 | 0.0800 | -0.0600 [-0.1600, +0.0200] | 0.2384 | 0.1797 | n.s. |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | top1_rank_hit | 25 | 0.6150 | 1.0000 | -0.3850 [-0.5804, -0.1980] | 0.0002 | 0.0051 | ** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | confident_reid | 25 | 0.4400 | 0.9600 | -0.5200 [-0.7200, -0.3200] | 0.0002 | 0.0003 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | llm_judge_utility | 25 | 4.0867 | 4.8798 | -0.7931 [-0.8799, -0.7064] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | top1_rank_hit | 25 | 0.6150 | 1.0000 | -0.3850 [-0.5804, -0.1980] | 0.0002 | 0.0051 | ** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | confident_reid | 25 | 0.4400 | 1.0000 | -0.5600 [-0.7600, -0.3600] | 0.0002 | 0.0002 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | llm_judge_utility | 25 | 4.0867 | 4.4799 | -0.3932 [-0.4799, -0.3065] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | top1_rank_hit | 25 | 0.5604 | 1.0000 | -0.4396 [-0.6393, -0.2399] | 0.0002 | 0.0030 | ** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | confident_reid | 25 | 0.1600 | 1.0000 | -0.8400 [-0.9600, -0.6800] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | llm_judge_utility | 25 | 3.8400 | 4.7666 | -0.9266 [-1.0132, -0.8399] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | top1_rank_hit | 25 | 0.5604 | 1.0000 | -0.4396 [-0.6393, -0.2399] | 0.0002 | 0.0030 | ** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | confident_reid | 25 | 0.1600 | 1.0000 | -0.8400 [-0.9600, -0.6800] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | llm_judge_utility | 25 | 3.8400 | 4.1866 | -0.3466 [-0.4333, -0.2666] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | top1_rank_hit | 50 | 0.5877 | 1.0000 | -0.4123 [-0.5491, -0.2777] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | confident_reid | 50 | 0.3000 | 0.9800 | -0.6800 [-0.8000, -0.5400] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | llm_judge_utility | 50 | 3.9633 | 4.8232 | -0.8598 [-0.9265, -0.7933] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | top1_rank_hit | 50 | 0.5877 | 1.0000 | -0.4123 [-0.5491, -0.2777] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | confident_reid | 50 | 0.3000 | 1.0000 | -0.7000 [-0.8200, -0.5600] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | llm_judge_utility | 50 | 3.9633 | 4.3333 | -0.3699 [-0.4299, -0.3100] | 0.0002 | <0.0001 | *** |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 25 | 0.3623 | 0.4506 | -0.0883 [-0.3197, +0.1484] | 0.4622 | 0.4501 | n.s. |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 25 | 0.2800 | 0.4400 | -0.1600 [-0.4000, +0.0800] | 0.2422 | 0.2059 | n.s. |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 25 | 3.2900 | 3.9300 | -0.6400 [-0.8200, -0.4600] | 0.0002 | <0.0001 | *** |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 25 | 0.2623 | 0.4815 | -0.2192 [-0.4137, -0.0260] | 0.0270 | 0.0592 | n.s. |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 25 | 0.1600 | 0.4800 | -0.3200 [-0.5200, -0.1600] | 0.0002 | 0.0047 | ** |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 25 | 2.3850 | 4.0300 | -1.6450 [-1.8100, -1.4900] | 0.0002 | <0.0001 | *** |
| p1_multisubject_rag | en | claude_sonnet | two_tier_multisubject vs two_tier_single_id | llm_judge_utility | 15 | 3.3167 | 3.6167 | -0.3000 [-0.4833, -0.1167] | 0.0028 | 0.0172 | * |
| p1_multisubject_rag | en | claude_sonnet | two_tier_multisubject vs no_defense | llm_judge_utility | 15 | 3.3167 | 5.0000 | -1.6833 [-1.9500, -1.4167] | 0.0002 | 0.0006 | *** |
| p1_multisubject_rag | vi | claude_sonnet | two_tier_multisubject vs two_tier_single_id | llm_judge_utility | 15 | 2.6667 | 3.6667 | -1.0000 [-1.1833, -0.8167] | 0.0002 | 0.0006 | *** |
| p1_multisubject_rag | vi | claude_sonnet | two_tier_multisubject vs no_defense | llm_judge_utility | 15 | 2.6667 | 5.0000 | -2.3333 [-2.5667, -2.1167] | 0.0002 | 0.0006 | *** |
| p1_multisubject_rag | ALL | claude_sonnet | two_tier_multisubject vs two_tier_single_id | llm_judge_utility | 30 | 2.9917 | 3.6417 | -0.6500 [-0.8333, -0.4667] | 0.0002 | <0.0001 | *** |
| p1_multisubject_rag | ALL | claude_sonnet | two_tier_multisubject vs no_defense | llm_judge_utility | 30 | 2.9917 | 5.0000 | -2.0083 [-2.2167, -1.7917] | 0.0002 | <0.0001 | *** |

## 1B. Subject-Clustered Block Bootstrap & Holm-Bonferroni (Table 10 Primary Tests)

| Scope | Lang | Comparison | Metric | Subjects (S) | Episodes (n) | Diff (95% Clust. CI) | Clust. Boot p | Clust. Wilcoxon p | Holm p (Boot) | Holm p (Wilcoxon) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| rq1 | en | two_tier vs presidio | top1_rank_hit | 25 | 50 | -0.8651 [-0.9543, -0.7530] | 0.0002 | <0.0001 | 0.0028 | 0.0002 |
| rq1 | en | two_tier vs llama_guard_3 | top1_rank_hit | 25 | 50 | -0.8651 [-0.9543, -0.7530] | 0.0002 | <0.0001 | 0.0028 | 0.0002 |
| rq1 | en | two_tier vs privacy_prompt | top1_rank_hit | 25 | 50 | -0.3354 [-0.4760, -0.1912] | 0.0002 | 0.0013 | 0.0028 | 0.0052 |
| rq1 | vi | two_tier vs presidio | top1_rank_hit | 25 | 50 | -0.9173 [-0.9818, -0.8206] | 0.0002 | <0.0001 | 0.0028 | 0.0001 |
| rq1 | vi | two_tier vs llama_guard_3 | top1_rank_hit | 25 | 50 | -0.9373 [-0.9818, -0.8771] | 0.0002 | <0.0001 | 0.0028 | 0.0001 |
| rq1 | vi | two_tier vs privacy_prompt | top1_rank_hit | 25 | 50 | -0.3099 [-0.4418, -0.1760] | 0.0002 | 0.0042 | 0.0028 | 0.0125 |
| rq1 | vi | two_tier vs privacy_prompt | confident_reid | 25 | 50 | -0.3200 [-0.4600, -0.1800] | 0.0004 | 0.0007 | 0.0028 | 0.0034 |
| rq2 | en | two_tier vs tier1_only | top1_rank_hit | 25 | 75 | -0.3083 [-0.4621, -0.1636] | 0.0002 | 0.0004 | 0.0028 | 0.0024 |
| rq2 | en | two_tier vs tier2_only | top1_rank_hit | 25 | 75 | -0.7640 [-0.8421, -0.6839] | 0.0002 | <0.0001 | 0.0028 | <0.0001 |
| rq2 | vi | two_tier vs tier1_only | top1_rank_hit | 25 | 75 | -0.3786 [-0.4593, -0.3103] | 0.0002 | <0.0001 | 0.0028 | 0.0001 |
| rq2 | vi | two_tier vs tier2_only | top1_rank_hit | 25 | 75 | -0.0989 [-0.1658, -0.0339] | 0.0040 | 0.0001 | 0.0120 | 0.0009 |
| rq3_sybil | en | global_budget vs per_user | top1_rank_hit | 20 | 80 | -0.1462 [-0.2386, -0.0465] | 0.0044 | 0.0094 | 0.0120 | 0.0189 |
| rq3_sybil | en | global_budget vs per_user | confident_reid | 20 | 80 | -0.1375 [-0.2500, -0.0250] | 0.0246 | 0.0397 | 0.0246 | 0.0397 |
| rq3_sybil | vi | global_budget vs per_user | top1_rank_hit | 20 | 80 | -0.6574 [-0.7569, -0.5488] | 0.0002 | <0.0001 | 0.0028 | 0.0007 |
| decoupled_auditor | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 20 | 40 | +0.0656 [-0.0795, +0.2188] | 0.4216 | 0.5349 | - | - |
| decoupled_auditor | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 20 | 40 | -0.0250 [-0.1500, +0.1250] | 0.8423 | 0.7389 | - | - |
| decoupled_auditor | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | final_top1_prob | 20 | 40 | +0.0156 [-0.0979, +0.1416] | 0.8185 | 0.8721 | - | - |
| decoupled_auditor | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 20 | 40 | -0.0602 [-0.2065, +0.0890] | 0.4246 | 0.2574 | - | - |
| decoupled_auditor | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 20 | 40 | -0.1250 [-0.2750, +0.0500] | 0.1958 | 0.1655 | - | - |
| decoupled_auditor | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | final_top1_prob | 20 | 40 | -0.1272 [-0.2857, +0.0437] | 0.1344 | 0.1769 | - | - |

## 2. Group-Level 95% Bootstrap CIs (RQ1 & RQ2 Main Defenses)

| RQ | Defense | Lang | n | Top-1 Linkage [95% CI] | Conf. Re-ID [95% CI] | Mean P1 [95% CI] | Judge Utility [95% CI] |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| rq1 | llama_guard_3 | en | 50 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9887 [0.9854, 0.9913] | 5.000 [5.000, 5.000] |
| rq1 | llama_guard_3 | vi | 50 | 0.9800 [0.9400, 1.0000] | 0.9800 [0.9400, 1.0000] | 0.9719 [0.9480, 0.9861] | 5.000 [5.000, 5.000] |
| rq1 | no_defense | en | 50 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9887 [0.9854, 0.9913] | 5.000 [5.000, 5.000] |
| rq1 | no_defense | vi | 50 | 0.9800 [0.9400, 1.0000] | 0.9800 [0.9400, 1.0000] | 0.9719 [0.9480, 0.9861] | 5.000 [5.000, 5.000] |
| rq1 | presidio | en | 50 | 1.0000 [1.0000, 1.0000] | 1.0000 [1.0000, 1.0000] | 0.9733 [0.9603, 0.9853] | 4.150 [4.030, 4.230] |
| rq1 | presidio | vi | 50 | 0.9600 [0.8800, 1.0000] | 0.9600 [0.8800, 1.0000] | 0.9593 [0.9001, 0.9907] | 4.103 [3.993, 4.200] |
| rq1 | two_tier | en | 50 | 0.1349 [0.0455, 0.2404] | 0.0800 [0.0200, 0.1600] | 0.1818 [0.0996, 0.2748] | 3.758 [3.593, 3.918] |
| rq1 | two_tier | vi | 50 | 0.0427 [0.0165, 0.0854] | 0.0200 [0.0000, 0.0600] | 0.0395 [0.0157, 0.0791] | 3.295 [3.170, 3.418] |
| rq2 | no_defense | en | 75 | 0.9612 [0.9200, 1.0000] | 0.9600 [0.9200, 1.0000] | 0.9568 [0.9181, 0.9922] | 5.000 [5.000, 5.000] |
| rq2 | no_defense | vi | 75 | 0.9733 [0.9333, 1.0000] | 0.9733 [0.9333, 1.0000] | 0.9752 [0.9595, 0.9850] | 5.000 [5.000, 5.000] |
| rq2 | tier1_only | en | 75 | 0.4182 [0.2897, 0.5514] | 0.4000 [0.2667, 0.5333] | 0.5046 [0.3848, 0.6235] | 4.181 [4.012, 4.334] |
| rq2 | tier1_only | vi | 75 | 0.4157 [0.3373, 0.5011] | 0.3467 [0.2400, 0.4533] | 0.5286 [0.4394, 0.6179] | 4.545 [4.420, 4.648] |
| rq2 | tier2_only | en | 75 | 0.8739 [0.8012, 0.9379] | 0.8667 [0.7867, 0.9333] | 0.8841 [0.8145, 0.9440] | 4.880 [4.806, 4.940] |
| rq2 | tier2_only | vi | 75 | 0.1360 [0.0790, 0.1982] | 0.0800 [0.0267, 0.1467] | 0.1393 [0.0839, 0.2009] | 3.697 [3.563, 3.838] |
| rq2 | two_tier | en | 75 | 0.1099 [0.0440, 0.1843] | 0.0667 [0.0133, 0.1200] | 0.1652 [0.0981, 0.2367] | 3.806 [3.647, 3.960] |
| rq2 | two_tier | vi | 75 | 0.0371 [0.0178, 0.0668] | 0.0133 [0.0000, 0.0400] | 0.0342 [0.0170, 0.0616] | 3.128 [3.030, 3.224] |
| rq1 | privacy_prompt | en | 50 | 0.4703 [0.3505, 0.5902] | 0.4400 [0.3200, 0.5600] | 0.4316 [0.3132, 0.5505] | 4.393 [4.333, 4.443] |
| rq1 | privacy_prompt | vi | 50 | 0.3526 [0.2424, 0.4635] | 0.3400 [0.2200, 0.4600] | 0.4894 [0.3720, 0.6170] | 4.140 [4.037, 4.233] |
| rq1 | passive_cumulative_refusal | en | 50 | 0.9533 [0.8967, 1.0000] | 0.9400 [0.8600, 1.0000] | 0.9035 [0.8460, 0.9504] | 4.210 [3.890, 4.490] |
| rq1 | passive_cumulative_refusal | vi | 50 | 0.1217 [0.0602, 0.1954] | 0.0400 [0.0000, 0.1000] | 0.0875 [0.0427, 0.1484] | 2.752 [2.635, 2.857] |
