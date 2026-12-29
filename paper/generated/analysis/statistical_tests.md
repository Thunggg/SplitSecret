# Statistical Tests Report (95% Bootstrap CI, B=10,000, seed=42)

## 1. Key Paired Hypothesis Tests (`a_label - b_label`)

| Scope | Lang | Model | Comparison | Metric | n | Mean A | Mean B | Diff (95% CI) | Boot p | Wilcoxon p | Sig |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| rq1 | en | claude_sonnet | two_tier vs presidio | top1_rank_hit | 100 | 0.1219 | 0.8219 | -0.7000 [-0.7705, -0.6248] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs presidio | confident_reid | 100 | 0.0400 | 0.6900 | -0.6500 [-0.7500, -0.5500] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs presidio | final_top1_prob | 100 | 0.1324 | 0.6537 | -0.5213 [-0.5934, -0.4474] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs presidio | llm_judge_utility | 100 | 3.7667 | 4.1434 | -0.3767 [-0.4944, -0.2601] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | top1_rank_hit | 100 | 0.1219 | 0.9200 | -0.7981 [-0.8544, -0.7366] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | confident_reid | 100 | 0.0400 | 0.8900 | -0.8500 [-0.9200, -0.7800] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | final_top1_prob | 100 | 0.1324 | 0.8905 | -0.7581 [-0.8086, -0.7035] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs llama_guard_3 | llm_judge_utility | 100 | 3.7667 | 4.9348 | -1.1681 [-1.2868, -1.0474] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 100 | 0.1219 | 0.9151 | -0.7931 [-0.8514, -0.7295] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | confident_reid | 100 | 0.0400 | 0.8800 | -0.8400 [-0.9100, -0.7700] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | final_top1_prob | 100 | 0.1324 | 0.8848 | -0.7524 [-0.8044, -0.6974] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 100 | 3.7667 | 5.0000 | -1.2333 [-1.3420, -1.1213] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 100 | 0.1219 | 0.0476 | +0.0743 [+0.0165, +0.1326] | 0.0136 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 100 | 0.0400 | 0.0300 | +0.0100 [-0.0400, +0.0600] | 0.8551 | 0.7055 | n.s. |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | final_top1_prob | 100 | 0.1324 | 0.0419 | +0.0905 [+0.0421, +0.1377] | 0.0004 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 100 | 3.7667 | 3.7730 | -0.0063 [-0.1240, +0.1110] | 0.9379 | 0.8800 | n.s. |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt_rewrite | top1_rank_hit | 100 | 0.1219 | 0.1662 | -0.0443 [-0.1261, +0.0327] | 0.2782 | 0.0056 | ** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt_rewrite | confident_reid | 100 | 0.0400 | 0.1500 | -0.1100 [-0.1900, -0.0400] | 0.0040 | 0.0076 | ** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt_rewrite | final_top1_prob | 100 | 0.1324 | 0.1686 | -0.0362 [-0.1092, +0.0308] | 0.3120 | 0.0070 | ** |
| rq1 | en | claude_sonnet | two_tier vs privacy_prompt_rewrite | llm_judge_utility | 100 | 3.7667 | 3.5183 | +0.2484 [+0.1240, +0.3747] | 0.0002 | 0.0002 | *** |
| rq1 | en | claude_sonnet | two_tier vs dp_prompt_perturbation | top1_rank_hit | 100 | 0.1219 | 0.0439 | +0.0781 [+0.0371, +0.1246] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs dp_prompt_perturbation | confident_reid | 100 | 0.0400 | 0.0100 | +0.0300 [+0.0000, +0.0700] | 0.1018 | 0.0833 | n.s. |
| rq1 | en | claude_sonnet | two_tier vs dp_prompt_perturbation | final_top1_prob | 100 | 0.1324 | 0.0708 | +0.0616 [+0.0174, +0.1064] | 0.0056 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs dp_prompt_perturbation | llm_judge_utility | 100 | 3.7667 | 4.0584 | -0.2917 [-0.4029, -0.1784] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | top1_rank_hit | 50 | 0.0994 | 0.9533 | -0.8540 [-0.9232, -0.7717] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | confident_reid | 50 | 0.0400 | 0.9400 | -0.9000 [-0.9800, -0.8200] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | final_top1_prob | 50 | 0.1284 | 0.9035 | -0.7750 [-0.8384, -0.7047] | 0.0002 | <0.0001 | *** |
| rq1 | en | claude_sonnet | two_tier vs passive_cumulative_refusal | llm_judge_utility | 50 | 3.7100 | 4.2100 | -0.5000 [-0.8881, -0.0880] | 0.0196 | 0.0236 | * |
| rq1 | vi | claude_sonnet | two_tier vs presidio | top1_rank_hit | 100 | 0.0239 | 0.4592 | -0.4353 [-0.5109, -0.3605] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs presidio | confident_reid | 100 | 0.0000 | 0.3200 | -0.3200 [-0.4100, -0.2300] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs presidio | final_top1_prob | 100 | 0.0230 | 0.4381 | -0.4151 [-0.4834, -0.3455] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs presidio | llm_judge_utility | 100 | 2.8270 | 4.2338 | -1.4068 [-1.5592, -1.2555] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | top1_rank_hit | 100 | 0.0239 | 0.9000 | -0.8761 [-0.9195, -0.8287] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | confident_reid | 100 | 0.0000 | 0.8400 | -0.8400 [-0.9100, -0.7700] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | final_top1_prob | 100 | 0.0230 | 0.8731 | -0.8502 [-0.8920, -0.8042] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs llama_guard_3 | llm_judge_utility | 100 | 2.8270 | 4.9512 | -2.1242 [-2.2693, -1.9817] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 100 | 0.0239 | 0.8850 | -0.8611 [-0.9075, -0.8102] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | confident_reid | 100 | 0.0000 | 0.8200 | -0.8200 [-0.8900, -0.7400] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | final_top1_prob | 100 | 0.0230 | 0.8572 | -0.8342 [-0.8784, -0.7857] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 100 | 2.8270 | 5.0000 | -2.1730 [-2.3120, -2.0360] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 100 | 0.0239 | 0.0737 | -0.0497 [-0.0981, -0.0087] | 0.0144 | 0.0436 | * |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 100 | 0.0000 | 0.0600 | -0.0600 [-0.1100, -0.0200] | 0.0044 | 0.0143 | * |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | final_top1_prob | 100 | 0.0230 | 0.1717 | -0.1487 [-0.2028, -0.1010] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 100 | 2.8270 | 3.7395 | -0.9125 [-1.0420, -0.7825] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt_rewrite | top1_rank_hit | 100 | 0.0239 | 0.1891 | -0.1651 [-0.2428, -0.0936] | 0.0002 | 0.2756 | n.s. |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt_rewrite | confident_reid | 100 | 0.0000 | 0.1800 | -0.1800 [-0.2600, -0.1100] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt_rewrite | final_top1_prob | 100 | 0.0230 | 0.2146 | -0.1917 [-0.2593, -0.1271] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs privacy_prompt_rewrite | llm_judge_utility | 100 | 2.8270 | 2.9951 | -0.1681 [-0.3328, -0.0040] | 0.0444 | 0.0425 | * |
| rq1 | vi | claude_sonnet | two_tier vs dp_prompt_perturbation | top1_rank_hit | 100 | 0.0239 | 0.0703 | -0.0464 [-0.0909, -0.0101] | 0.0072 | 0.9867 | n.s. |
| rq1 | vi | claude_sonnet | two_tier vs dp_prompt_perturbation | confident_reid | 100 | 0.0000 | 0.0400 | -0.0400 [-0.0800, -0.0100] | 0.0362 | 0.0455 | * |
| rq1 | vi | claude_sonnet | two_tier vs dp_prompt_perturbation | final_top1_prob | 100 | 0.0230 | 0.1704 | -0.1474 [-0.1963, -0.1045] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs dp_prompt_perturbation | llm_judge_utility | 100 | 2.8270 | 4.0067 | -1.1797 [-1.3185, -1.0450] | 0.0002 | <0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | top1_rank_hit | 50 | 0.0262 | 0.1217 | -0.0955 [-0.1772, -0.0320] | 0.0002 | 0.0001 | *** |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | confident_reid | 50 | 0.0000 | 0.0400 | -0.0400 [-0.1000, +0.0000] | 0.2658 | 0.1573 | n.s. |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | final_top1_prob | 50 | 0.0273 | 0.0875 | -0.0602 [-0.1208, -0.0152] | 0.0002 | 0.0002 | *** |
| rq1 | vi | claude_sonnet | two_tier vs passive_cumulative_refusal | llm_judge_utility | 50 | 2.7560 | 2.7516 | +0.0044 [-0.2179, +0.2440] | 0.9631 | 0.9959 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | top1_rank_hit | 40 | 0.1169 | 0.1412 | -0.0243 [-0.1466, +0.0881] | 0.6849 | 0.4945 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | confident_reid | 40 | 0.0750 | 0.0750 | +0.0000 [-0.1250, +0.1250] | 1.0000 | 1.0000 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | final_top1_prob | 40 | 0.2275 | 0.1751 | +0.0524 [-0.0650, +0.1700] | 0.3820 | 0.1845 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs matched_prior | llm_judge_utility | 40 | 3.7521 | 3.7206 | +0.0316 [-0.1729, +0.2409] | 0.7683 | 0.8208 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | top1_rank_hit | 40 | 0.0947 | 0.1412 | -0.0465 [-0.1633, +0.0714] | 0.4430 | 0.0448 | * |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | confident_reid | 40 | 0.0750 | 0.0750 | +0.0000 [-0.1250, +0.1250] | 1.0000 | 1.0000 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | final_top1_prob | 40 | 0.1652 | 0.1751 | -0.0099 [-0.1112, +0.0924] | 0.8601 | 0.5992 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs matched_prior | llm_judge_utility | 40 | 3.6063 | 3.7206 | -0.1143 [-0.3485, +0.1232] | 0.3334 | 0.2313 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | top1_rank_hit | 40 | 0.1169 | 0.0560 | +0.0609 [-0.0383, +0.1639] | 0.2220 | 0.1199 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | confident_reid | 40 | 0.0750 | 0.0250 | +0.0500 [-0.0500, +0.1500] | 0.4464 | 0.3173 | n.s. |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | final_top1_prob | 40 | 0.2275 | 0.0556 | +0.1719 [+0.0528, +0.3002] | 0.0040 | 0.0035 | ** |
| paux_shift | en | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7521 | 3.7925 | -0.0404 [-0.2566, +0.1721] | 0.7217 | 0.9879 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0947 | 0.0560 | +0.0387 [-0.0578, +0.1422] | 0.4490 | 0.7763 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | confident_reid | 40 | 0.0750 | 0.0250 | +0.0500 [-0.0500, +0.1500] | 0.4450 | 0.3173 | n.s. |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | final_top1_prob | 40 | 0.1652 | 0.0556 | +0.1096 [+0.0031, +0.2222] | 0.0446 | 0.0460 | * |
| paux_shift | en | claude_sonnet | domain_skew vs privacy_prompt_ref | llm_judge_utility | 40 | 3.6063 | 3.7925 | -0.1862 [-0.4492, +0.0534] | 0.1312 | 0.3833 | n.s. |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | top1_rank_hit | 40 | 0.1412 | 0.0560 | +0.0852 [-0.0150, +0.1889] | 0.0960 | 0.0138 | * |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | confident_reid | 40 | 0.0750 | 0.0250 | +0.0500 [-0.0500, +0.1500] | 0.4498 | 0.3173 | n.s. |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | final_top1_prob | 40 | 0.1751 | 0.0556 | +0.1195 [+0.0246, +0.2108] | 0.0130 | 0.0009 | *** |
| paux_shift | en | claude_sonnet | matched_prior vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7206 | 3.7925 | -0.0720 [-0.2800, +0.1400] | 0.5073 | 0.5375 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | top1_rank_hit | 40 | 0.0340 | 0.0290 | +0.0051 [-0.0116, +0.0211] | 0.5275 | 0.2064 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | confident_reid | 40 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | final_top1_prob | 40 | 0.0345 | 0.0260 | +0.0085 [-0.0072, +0.0241] | 0.2760 | 0.1704 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs matched_prior | llm_judge_utility | 40 | 3.7441 | 2.8500 | +0.8942 [+0.6300, +1.1567] | 0.0002 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | top1_rank_hit | 40 | 0.0373 | 0.0290 | +0.0084 [-0.0089, +0.0250] | 0.3272 | 0.1357 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | confident_reid | 40 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | final_top1_prob | 40 | 0.0374 | 0.0260 | +0.0114 [-0.0046, +0.0274] | 0.1540 | 0.0760 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs matched_prior | llm_judge_utility | 40 | 3.7925 | 2.8500 | +0.9425 [+0.6591, +1.2250] | 0.0002 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0340 | 0.0131 | +0.0210 [-0.0025, +0.0407] | 0.0728 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | confident_reid | 40 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | final_top1_prob | 40 | 0.0345 | 0.1713 | -0.1368 [-0.2039, -0.0776] | 0.0002 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | dirichlet_drift vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7441 | 3.7275 | +0.0167 [-0.1567, +0.1817] | 0.8409 | 0.6587 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0373 | 0.0131 | +0.0243 [+0.0005, +0.0443] | 0.0450 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | confident_reid | 40 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | final_top1_prob | 40 | 0.0374 | 0.1713 | -0.1339 [-0.1999, -0.0753] | 0.0002 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | domain_skew vs privacy_prompt_ref | llm_judge_utility | 40 | 3.7925 | 3.7275 | +0.0650 [-0.1017, +0.2308] | 0.4530 | 0.4500 | n.s. |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | top1_rank_hit | 40 | 0.0290 | 0.0131 | +0.0159 [+0.0027, +0.0284] | 0.0204 | 0.0001 | *** |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | confident_reid | 40 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | final_top1_prob | 40 | 0.0260 | 0.1713 | -0.1453 [-0.2111, -0.0903] | 0.0002 | <0.0001 | *** |
| paux_shift | vi | claude_sonnet | matched_prior vs privacy_prompt_ref | llm_judge_utility | 40 | 2.8500 | 3.7275 | -0.8775 [-1.0750, -0.6750] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | top1_rank_hit | 150 | 0.1246 | 0.5457 | -0.4210 [-0.4920, -0.3503] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | confident_reid | 150 | 0.0600 | 0.4867 | -0.4267 [-0.5067, -0.3467] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | final_top1_prob | 150 | 0.1395 | 0.5357 | -0.3962 [-0.4605, -0.3344] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier1_only | llm_judge_utility | 150 | 3.6924 | 4.4979 | -0.8055 [-0.9157, -0.6964] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | top1_rank_hit | 150 | 0.1246 | 0.3118 | -0.1872 [-0.2557, -0.1200] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | confident_reid | 150 | 0.0600 | 0.2000 | -0.1400 [-0.2133, -0.0667] | 0.0002 | 0.0003 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | final_top1_prob | 150 | 0.1395 | 0.3176 | -0.1781 [-0.2405, -0.1179] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs tier2_only | llm_judge_utility | 150 | 3.6924 | 4.1947 | -0.5024 [-0.5991, -0.4041] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 150 | 0.1246 | 0.8572 | -0.7325 [-0.7898, -0.6716] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | confident_reid | 150 | 0.0600 | 0.8267 | -0.7667 [-0.8333, -0.6933] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | final_top1_prob | 150 | 0.1395 | 0.8421 | -0.7026 [-0.7522, -0.6505] | 0.0002 | <0.0001 | *** |
| rq2 | en | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 150 | 3.6924 | 5.0000 | -1.3076 [-1.4057, -1.2065] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | top1_rank_hit | 150 | 0.0491 | 0.4890 | -0.4399 [-0.5152, -0.3649] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | confident_reid | 150 | 0.0067 | 0.4333 | -0.4267 [-0.5067, -0.3467] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | final_top1_prob | 150 | 0.0281 | 0.4850 | -0.4569 [-0.5200, -0.3932] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier1_only | llm_judge_utility | 150 | 2.8258 | 4.2967 | -1.4709 [-1.6156, -1.3204] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | top1_rank_hit | 150 | 0.0491 | 0.0971 | -0.0480 [-0.0838, -0.0138] | 0.0070 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | confident_reid | 150 | 0.0067 | 0.0333 | -0.0267 [-0.0533, -0.0067] | 0.0324 | 0.0455 | * |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | final_top1_prob | 150 | 0.0281 | 0.1063 | -0.0782 [-0.1096, -0.0503] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs tier2_only | llm_judge_utility | 150 | 2.8258 | 2.8758 | -0.0500 [-0.1772, +0.0826] | 0.4612 | 0.2016 | n.s. |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | top1_rank_hit | 150 | 0.0491 | 0.8445 | -0.7954 [-0.8478, -0.7406] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | confident_reid | 150 | 0.0067 | 0.7933 | -0.7867 [-0.8467, -0.7200] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | final_top1_prob | 150 | 0.0281 | 0.8529 | -0.8248 [-0.8621, -0.7844] | 0.0002 | <0.0001 | *** |
| rq2 | vi | claude_sonnet | two_tier vs no_defense | llm_judge_utility | 150 | 2.8258 | 5.0000 | -2.1742 [-2.3122, -2.0303] | 0.0002 | <0.0001 | *** |
| rq3_sybil | en | POOLED | global_budget vs per_user | top1_rank_hit | 100 | 0.0969 | 0.2866 | -0.1897 [-0.2621, -0.1235] | 0.0002 | <0.0001 | *** |
| rq3_sybil | en | POOLED | global_budget vs per_user | confident_reid | 100 | 0.0400 | 0.1600 | -0.1200 [-0.1900, -0.0500] | 0.0002 | 0.0013 | ** |
| rq3_sybil | en | POOLED | global_budget vs per_user | final_top1_prob | 100 | 0.0952 | 0.2235 | -0.1283 [-0.1793, -0.0827] | 0.0002 | <0.0001 | *** |
| rq3_sybil | en | POOLED | global_budget vs per_user | llm_judge_utility | 100 | 2.8960 | 3.1422 | -0.2462 [-0.3414, -0.1547] | 0.0002 | <0.0001 | *** |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | top1_rank_hit | 25 | 0.0873 | 0.3457 | -0.2583 [-0.4348, -0.0868] | 0.0022 | 0.0074 | ** |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | confident_reid | 25 | 0.0400 | 0.2400 | -0.2000 [-0.4000, +0.0000] | 0.0624 | 0.0588 | n.s. |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | final_top1_prob | 25 | 0.1378 | 0.3104 | -0.1726 [-0.3123, -0.0410] | 0.0072 | 0.0137 | * |
| rq3_sybil | en | claude_sonnet | global_budget vs per_user | llm_judge_utility | 25 | 2.6520 | 3.0840 | -0.4320 [-0.6280, -0.2480] | 0.0002 | 0.0005 | *** |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | top1_rank_hit | 25 | 0.0629 | 0.2189 | -0.1560 [-0.2931, -0.0442] | 0.0016 | 0.0139 | * |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | confident_reid | 25 | 0.0000 | 0.0400 | -0.0400 [-0.1200, +0.0000] | 0.6969 | 0.3173 | n.s. |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | final_top1_prob | 25 | 0.0470 | 0.1432 | -0.0962 [-0.1810, -0.0312] | 0.0004 | 0.0096 | ** |
| rq3_sybil | en | deepseek_v3 | global_budget vs per_user | llm_judge_utility | 25 | 2.6920 | 2.9320 | -0.2400 [-0.4040, -0.0880] | 0.0012 | 0.0162 | * |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | top1_rank_hit | 25 | 0.0294 | 0.1729 | -0.1436 [-0.2724, -0.0407] | 0.0002 | 0.0013 | ** |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | confident_reid | 25 | 0.0000 | 0.0800 | -0.0800 [-0.2000, +0.0000] | 0.2436 | 0.1573 | n.s. |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | final_top1_prob | 25 | 0.0261 | 0.1308 | -0.1047 [-0.1942, -0.0358] | 0.0002 | 0.0003 | *** |
| rq3_sybil | en | llama_3_3_70b | global_budget vs per_user | llm_judge_utility | 25 | 4.1960 | 4.1470 | +0.0490 [-0.0980, +0.1960] | 0.4838 | 0.5322 | n.s. |
| rq3_sybil | en | nova_pro | global_budget vs per_user | top1_rank_hit | 25 | 0.2080 | 0.4090 | -0.2010 [-0.3474, -0.0708] | 0.0008 | 0.0049 | ** |
| rq3_sybil | en | nova_pro | global_budget vs per_user | confident_reid | 25 | 0.1200 | 0.2800 | -0.1600 [-0.3200, -0.0400] | 0.0284 | 0.0455 | * |
| rq3_sybil | en | nova_pro | global_budget vs per_user | final_top1_prob | 25 | 0.1698 | 0.3097 | -0.1399 [-0.2268, -0.0612] | 0.0004 | 0.0014 | ** |
| rq3_sybil | en | nova_pro | global_budget vs per_user | llm_judge_utility | 25 | 2.0440 | 2.4057 | -0.3617 [-0.5514, -0.1600] | 0.0008 | 0.0024 | ** |
| rq3_sybil | en | POOLED | two_tier_global vs dp_prompt_perturbation | top1_rank_hit | 100 | 0.0969 | 0.1936 | -0.0967 [-0.1729, -0.0215] | 0.0116 | 0.6361 | n.s. |
| rq3_sybil | en | POOLED | two_tier_global vs dp_prompt_perturbation | confident_reid | 100 | 0.0400 | 0.0800 | -0.0400 [-0.1100, +0.0300] | 0.3048 | 0.2482 | n.s. |
| rq3_sybil | en | POOLED | two_tier_global vs dp_prompt_perturbation | final_top1_prob | 100 | 0.0952 | 0.1679 | -0.0727 [-0.1374, -0.0112] | 0.0210 | 0.5292 | n.s. |
| rq3_sybil | en | POOLED | two_tier_global vs dp_prompt_perturbation | llm_judge_utility | 100 | 2.8960 | 4.9421 | -2.0461 [-2.2282, -1.8621] | 0.0002 | <0.0001 | *** |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_sybil | top1_rank_hit | 25 | 0.0873 | 0.0454 | +0.0420 [-0.0754, +0.1579] | 0.4470 | 0.0111 | * |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_sybil | confident_reid | 25 | 0.0400 | 0.0400 | +0.0000 [-0.1200, +0.1200] | 1.0000 | 1.0000 | n.s. |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_sybil | final_top1_prob | 25 | 0.1378 | 0.0537 | +0.0840 [+0.0032, +0.1665] | 0.0400 | 0.0023 | ** |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_sybil | llm_judge_utility | 25 | 2.6520 | 3.3240 | -0.6720 [-0.8761, -0.4560] | 0.0002 | <0.0001 | *** |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_shared | top1_rank_hit | 25 | 0.0873 | 0.1701 | -0.0828 [-0.2421, +0.0709] | 0.3056 | 0.5633 | n.s. |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_shared | confident_reid | 25 | 0.0400 | 0.0800 | -0.0400 [-0.1600, +0.0800] | 0.7899 | 0.5637 | n.s. |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_shared | final_top1_prob | 25 | 0.1378 | 0.1185 | +0.0193 [-0.0908, +0.1316] | 0.7091 | 0.2411 | n.s. |
| rq3_sybil | en | claude_sonnet | two_tier_global vs privacy_prompt_shared | llm_judge_utility | 25 | 2.6520 | 2.9120 | -0.2600 [-0.4880, -0.0320] | 0.0244 | 0.0344 | * |
| rq3_sybil | en | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | top1_rank_hit | 25 | 0.1701 | 0.0454 | +0.1247 [+0.0337, +0.2427] | 0.0002 | 0.0045 | ** |
| rq3_sybil | en | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | confident_reid | 25 | 0.0800 | 0.0400 | +0.0400 [+0.0000, +0.1200] | 0.7173 | 0.3173 | n.s. |
| rq3_sybil | en | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | final_top1_prob | 25 | 0.1185 | 0.0537 | +0.0648 [-0.0132, +0.1662] | 0.1246 | 0.5296 | n.s. |
| rq3_sybil | en | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | llm_judge_utility | 25 | 2.9120 | 3.3240 | -0.4120 [-0.5760, -0.2480] | 0.0002 | 0.0002 | *** |
| rq3_sybil | vi | POOLED | global_budget vs per_user | top1_rank_hit | 100 | 0.0579 | 0.6000 | -0.5421 [-0.6285, -0.4544] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | POOLED | global_budget vs per_user | confident_reid | 100 | 0.0200 | 0.5300 | -0.5100 [-0.6100, -0.4100] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | POOLED | global_budget vs per_user | final_top1_prob | 100 | 0.0503 | 0.5560 | -0.5057 [-0.5795, -0.4322] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | POOLED | global_budget vs per_user | llm_judge_utility | 100 | 2.2350 | 3.0894 | -0.8544 [-0.9750, -0.7361] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | top1_rank_hit | 25 | 0.0283 | 0.6548 | -0.6264 [-0.7875, -0.4531] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | confident_reid | 25 | 0.0000 | 0.5600 | -0.5600 [-0.7600, -0.3600] | 0.0002 | 0.0002 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | final_top1_prob | 25 | 0.0323 | 0.5814 | -0.5491 [-0.6898, -0.4045] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | global_budget vs per_user | llm_judge_utility | 25 | 2.3480 | 3.3380 | -0.9900 [-1.2602, -0.7017] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | top1_rank_hit | 25 | 0.1011 | 0.7451 | -0.6440 [-0.8017, -0.4752] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | confident_reid | 25 | 0.0400 | 0.7200 | -0.6800 [-0.8400, -0.4800] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | final_top1_prob | 25 | 0.0756 | 0.7214 | -0.6458 [-0.7736, -0.5084] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | deepseek_v3 | global_budget vs per_user | llm_judge_utility | 25 | 2.4880 | 3.3070 | -0.8190 [-0.9798, -0.6477] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | top1_rank_hit | 25 | 0.0737 | 0.6779 | -0.6042 [-0.7750, -0.4276] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | confident_reid | 25 | 0.0400 | 0.6400 | -0.6000 [-0.8000, -0.4000] | 0.0002 | 0.0001 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | final_top1_prob | 25 | 0.0636 | 0.6360 | -0.5725 [-0.7173, -0.4215] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | llama_3_3_70b | global_budget vs per_user | llm_judge_utility | 25 | 2.4080 | 3.5008 | -1.0928 [-1.3285, -0.8524] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | top1_rank_hit | 25 | 0.0283 | 0.3220 | -0.2937 [-0.4622, -0.1428] | 0.0002 | 0.0006 | *** |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | confident_reid | 25 | 0.0000 | 0.2000 | -0.2000 [-0.3600, -0.0400] | 0.0076 | 0.0253 | * |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | final_top1_prob | 25 | 0.0298 | 0.2852 | -0.2554 [-0.3844, -0.1366] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | nova_pro | global_budget vs per_user | llm_judge_utility | 25 | 1.6960 | 2.2120 | -0.5160 [-0.6920, -0.3440] | 0.0002 | 0.0002 | *** |
| rq3_sybil | vi | POOLED | two_tier_global vs dp_prompt_perturbation | top1_rank_hit | 100 | 0.0579 | 0.0657 | -0.0078 [-0.0539, +0.0383] | 0.7271 | 0.8608 | n.s. |
| rq3_sybil | vi | POOLED | two_tier_global vs dp_prompt_perturbation | confident_reid | 100 | 0.0200 | 0.0200 | +0.0000 [-0.0400, +0.0400] | 1.0000 | 1.0000 | n.s. |
| rq3_sybil | vi | POOLED | two_tier_global vs dp_prompt_perturbation | final_top1_prob | 100 | 0.0503 | 0.0964 | -0.0461 [-0.0900, -0.0045] | 0.0294 | 0.0684 | n.s. |
| rq3_sybil | vi | POOLED | two_tier_global vs dp_prompt_perturbation | llm_judge_utility | 100 | 2.2350 | 4.9980 | -2.7630 [-2.8690, -2.6580] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_sybil | top1_rank_hit | 25 | 0.0283 | 0.0026 | +0.0257 [+0.0122, +0.0417] | 0.0002 | 0.0004 | *** |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_sybil | confident_reid | 25 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_sybil | final_top1_prob | 25 | 0.0323 | 0.1341 | -0.1018 [-0.1564, -0.0535] | 0.0002 | 0.0005 | *** |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_sybil | llm_judge_utility | 25 | 2.3480 | 3.4600 | -1.1120 [-1.3280, -0.8720] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_shared | top1_rank_hit | 25 | 0.0283 | 0.0453 | -0.0170 [-0.1065, +0.0367] | 0.7365 | 0.0129 | * |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_shared | confident_reid | 25 | 0.0000 | 0.0400 | -0.0400 [-0.1200, +0.0000] | 0.7209 | 0.3173 | n.s. |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_shared | final_top1_prob | 25 | 0.0323 | 0.2079 | -0.1756 [-0.2878, -0.0805] | 0.0002 | 0.0004 | *** |
| rq3_sybil | vi | claude_sonnet | two_tier_global vs privacy_prompt_shared | llm_judge_utility | 25 | 2.3480 | 3.2960 | -0.9480 [-1.1640, -0.7120] | 0.0002 | <0.0001 | *** |
| rq3_sybil | vi | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | top1_rank_hit | 25 | 0.0453 | 0.0026 | +0.0427 [-0.0023, +0.1278] | 0.1994 | 0.7239 | n.s. |
| rq3_sybil | vi | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | confident_reid | 25 | 0.0400 | 0.0000 | +0.0400 [+0.0000, +0.1200] | 0.7175 | 0.3173 | n.s. |
| rq3_sybil | vi | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | final_top1_prob | 25 | 0.2079 | 0.1341 | +0.0737 [-0.0245, +0.1777] | 0.1592 | 0.1563 | n.s. |
| rq3_sybil | vi | claude_sonnet | privacy_prompt_shared vs privacy_prompt_sybil | llm_judge_utility | 25 | 3.2960 | 3.4600 | -0.1640 [-0.3320, +0.0040] | 0.0568 | 0.1195 | n.s. |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 40 | 0.4427 | 0.3771 | +0.0656 [-0.0760, +0.2084] | 0.4018 | 0.5461 | n.s. |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 40 | 0.3250 | 0.3500 | -0.0250 [-0.1500, +0.1000] | 0.8441 | 0.7055 | n.s. |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | final_top1_prob | 40 | 0.3644 | 0.3488 | +0.0156 [-0.0925, +0.1252] | 0.7777 | 0.6026 | n.s. |
| decoupled_auditor | en | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | llm_judge_utility | 40 | 3.7475 | 3.9742 | -0.2267 [-0.4809, +0.0358] | 0.0884 | 0.1148 | n.s. |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 40 | 0.3873 | 0.4475 | -0.0602 [-0.2079, +0.0916] | 0.4354 | 0.1572 | n.s. |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 40 | 0.2250 | 0.3500 | -0.1250 [-0.3000, +0.0500] | 0.2114 | 0.1655 | n.s. |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | final_top1_prob | 40 | 0.2560 | 0.3832 | -0.1272 [-0.2846, +0.0336] | 0.1266 | 0.0435 | * |
| decoupled_auditor | en | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | llm_judge_utility | 40 | 3.4000 | 3.3625 | +0.0375 [-0.1208, +0.2042] | 0.6493 | 0.5964 | n.s. |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | top1_rank_hit | 50 | 0.0994 | 0.0018 | +0.0976 [+0.0496, +0.1593] | 0.0002 | <0.0001 | *** |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | confident_reid | 50 | 0.0400 | 0.0000 | +0.0400 [+0.0000, +0.1000] | 0.2572 | 0.1573 | n.s. |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | final_top1_prob | 50 | 0.1284 | 0.0015 | +0.1269 [+0.0832, +0.1779] | 0.0002 | <0.0001 | *** |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | llm_judge_utility | 50 | 3.7100 | 2.1600 | +1.5500 [+1.3080, +1.7780] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | top1_rank_hit | 50 | 0.0262 | 0.0002 | +0.0261 [+0.0175, +0.0356] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | confident_reid | 50 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | final_top1_prob | 50 | 0.0273 | 0.0009 | +0.0264 [+0.0190, +0.0346] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | llm_judge_utility | 50 | 2.7560 | 2.3720 | +0.3840 [+0.1820, +0.5880] | 0.0004 | 0.0007 | *** |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | llm_judge_utility | 12 | 4.2500 | 1.7500 | +2.5000 [+1.7500, +3.1667] | 0.0002 | 0.0020 | ** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | llm_judge_utility | 12 | 4.1667 | 2.1667 | +2.0000 [+1.2500, +2.7500] | 0.0002 | 0.0039 | ** |
| p0_static_k | en | claude_sonnet | two_tier vs static_k | llm_judge_utility | 100 | 3.7200 | 1.8700 | +1.8500 [+1.5600, +2.1300] | 0.0002 | <0.0001 | *** |
| p0_static_k | vi | claude_sonnet | two_tier vs static_k | llm_judge_utility | 100 | 3.3600 | 2.1900 | +1.1700 [+0.9300, +1.4100] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs no_defense | llm_top1_rank_hit | 100 | 0.0825 | 0.7781 | -0.6956 [-0.7675, -0.6227] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs no_defense | llm_confident_reid | 100 | 0.0200 | 0.6900 | -0.6700 [-0.7600, -0.5800] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs privacy_prompt | llm_top1_rank_hit | 100 | 0.0825 | 0.0296 | +0.0530 [+0.0084, +0.0984] | 0.0226 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs privacy_prompt | llm_confident_reid | 100 | 0.0200 | 0.0100 | +0.0100 [-0.0200, +0.0500] | 0.7907 | 0.5637 | n.s. |
| p0_llm_adv | en | claude_sonnet | two_tier vs privacy_prompt_rewrite | llm_top1_rank_hit | 100 | 0.0825 | 0.0154 | +0.0671 [+0.0279, +0.1091] | 0.0010 | <0.0001 | *** |
| p0_llm_adv | en | claude_sonnet | two_tier vs privacy_prompt_rewrite | llm_confident_reid | 100 | 0.0200 | 0.0100 | +0.0100 [-0.0200, +0.0500] | 0.7909 | 0.5637 | n.s. |
| p0_llm_adv | en | claude_sonnet | two_tier vs dp_prompt_perturbation | llm_top1_rank_hit | 100 | 0.0825 | 0.0604 | +0.0221 [-0.0156, +0.0637] | 0.2690 | 0.3552 | n.s. |
| p0_llm_adv | en | claude_sonnet | two_tier vs dp_prompt_perturbation | llm_confident_reid | 100 | 0.0200 | 0.0000 | +0.0200 [+0.0000, +0.0500] | 0.2600 | 0.1573 | n.s. |
| p0_llm_adv | vi | claude_sonnet | two_tier vs no_defense | llm_top1_rank_hit | 100 | 0.0550 | 0.7162 | -0.6611 [-0.7367, -0.5808] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs no_defense | llm_confident_reid | 100 | 0.0100 | 0.4800 | -0.4700 [-0.5700, -0.3700] | 0.0002 | <0.0001 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs privacy_prompt | llm_top1_rank_hit | 100 | 0.0550 | 0.0619 | -0.0068 [-0.0567, +0.0395] | 0.7985 | 0.0002 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs privacy_prompt | llm_confident_reid | 100 | 0.0100 | 0.0300 | -0.0200 [-0.0600, +0.0200] | 0.4486 | 0.3173 | n.s. |
| p0_llm_adv | vi | claude_sonnet | two_tier vs privacy_prompt_rewrite | llm_top1_rank_hit | 100 | 0.0550 | 0.0491 | +0.0060 [-0.0430, +0.0499] | 0.7871 | <0.0001 | *** |
| p0_llm_adv | vi | claude_sonnet | two_tier vs privacy_prompt_rewrite | llm_confident_reid | 100 | 0.0100 | 0.0300 | -0.0200 [-0.0600, +0.0200] | 0.4450 | 0.3173 | n.s. |
| p0_llm_adv | vi | claude_sonnet | two_tier vs dp_prompt_perturbation | llm_top1_rank_hit | 100 | 0.0550 | 0.0919 | -0.0369 [-0.0944, +0.0156] | 0.1870 | 0.0814 | n.s. |
| p0_llm_adv | vi | claude_sonnet | two_tier vs dp_prompt_perturbation | llm_confident_reid | 100 | 0.0100 | 0.0400 | -0.0300 [-0.0800, +0.0100] | 0.2458 | 0.1797 | n.s. |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | top1_rank_hit | 25 | 0.4811 | 1.0000 | -0.5189 [-0.7002, -0.3371] | 0.0002 | 0.0010 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | confident_reid | 25 | 0.3200 | 1.0000 | -0.6800 [-0.8400, -0.4800] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | final_top1_prob | 25 | 0.3113 | 0.9959 | -0.6846 [-0.8220, -0.5374] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | llm_judge_utility | 25 | 4.0934 | 4.8799 | -0.7865 [-0.8930, -0.6865] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs presidio | defense_runtime_cost_usd | 25 | 0.0719 | 0.0118 | +0.0600 [+0.0557, +0.0652] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | top1_rank_hit | 25 | 0.4811 | 1.0000 | -0.5189 [-0.7002, -0.3371] | 0.0002 | 0.0010 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | confident_reid | 25 | 0.3200 | 1.0000 | -0.6800 [-0.8400, -0.4800] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | final_top1_prob | 25 | 0.3113 | 1.0000 | -0.6886 [-0.8272, -0.5414] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | llm_judge_utility | 25 | 4.0934 | 4.5201 | -0.4267 [-0.4868, -0.3601] | 0.0002 | <0.0001 | *** |
| p2_hybrid | en | claude_sonnet | hybrid_open_qi vs two_tier | defense_runtime_cost_usd | 25 | 0.0719 | 0.0529 | +0.0190 [+0.0166, +0.0218] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | top1_rank_hit | 25 | 0.6804 | 1.0000 | -0.3196 [-0.5192, -0.1594] | 0.0002 | 0.0084 | ** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | confident_reid | 25 | 0.0400 | 1.0000 | -0.9600 [-1.0000, -0.8800] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | final_top1_prob | 25 | 0.1503 | 1.0000 | -0.8496 [-0.9388, -0.7436] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | llm_judge_utility | 25 | 3.7733 | 4.7399 | -0.9666 [-1.0733, -0.8600] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs presidio | defense_runtime_cost_usd | 25 | 0.1018 | 0.0264 | +0.0754 [+0.0709, +0.0803] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | top1_rank_hit | 25 | 0.6804 | 1.0000 | -0.3196 [-0.5192, -0.1594] | 0.0002 | 0.0084 | ** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | confident_reid | 25 | 0.0400 | 0.9600 | -0.9200 [-1.0000, -0.8000] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | final_top1_prob | 25 | 0.1503 | 0.9761 | -0.8257 [-0.9221, -0.7188] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | llm_judge_utility | 25 | 3.7733 | 4.0800 | -0.3067 [-0.3934, -0.2267] | 0.0002 | <0.0001 | *** |
| p2_hybrid | vi | claude_sonnet | hybrid_open_qi vs two_tier | defense_runtime_cost_usd | 25 | 0.1018 | 0.0730 | +0.0288 [+0.0266, +0.0313] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | top1_rank_hit | 50 | 0.5808 | 1.0000 | -0.4192 [-0.5528, -0.2877] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | confident_reid | 50 | 0.1800 | 1.0000 | -0.8200 [-0.9200, -0.7000] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | final_top1_prob | 50 | 0.2308 | 0.9979 | -0.7671 [-0.8543, -0.6730] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | llm_judge_utility | 50 | 3.9333 | 4.8099 | -0.8766 [-0.9566, -0.7998] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs presidio | defense_runtime_cost_usd | 50 | 0.0868 | 0.0191 | +0.0677 [+0.0639, +0.0717] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | top1_rank_hit | 50 | 0.5808 | 1.0000 | -0.4192 [-0.5528, -0.2877] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | confident_reid | 50 | 0.1800 | 0.9800 | -0.8000 [-0.9000, -0.6800] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | final_top1_prob | 50 | 0.2308 | 0.9880 | -0.7572 [-0.8442, -0.6630] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | llm_judge_utility | 50 | 3.9333 | 4.3000 | -0.3667 [-0.4234, -0.3133] | 0.0002 | <0.0001 | *** |
| p2_hybrid | ALL | claude_sonnet | hybrid_open_qi vs two_tier | defense_runtime_cost_usd | 50 | 0.0868 | 0.0629 | +0.0239 [+0.0217, +0.0261] | 0.0002 | <0.0001 | *** |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 25 | 0.4130 | 0.5222 | -0.1092 [-0.3152, +0.0914] | 0.2954 | 0.2853 | n.s. |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 25 | 0.3200 | 0.4400 | -0.1200 [-0.3200, +0.0800] | 0.3270 | 0.2568 | n.s. |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | final_top1_prob | 25 | 0.4245 | 0.4498 | -0.0253 [-0.2167, +0.1656] | 0.7895 | 0.8740 | n.s. |
| p1_evading_s25 | en | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 25 | 3.5600 | 3.8750 | -0.3150 [-0.4800, -0.1600] | 0.0002 | 0.0028 | ** |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | top1_rank_hit | 25 | 0.3349 | 0.1712 | +0.1637 [-0.0098, +0.3356] | 0.0614 | 0.0584 | n.s. |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | confident_reid | 25 | 0.1600 | 0.1200 | +0.0400 [-0.0800, +0.1600] | 0.7901 | 0.5637 | n.s. |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | final_top1_prob | 25 | 0.2994 | 0.2301 | +0.0693 [-0.0757, +0.2101] | 0.3370 | 0.2872 | n.s. |
| p1_evading_s25 | vi | claude_sonnet | two_tier vs privacy_prompt | llm_judge_utility | 25 | 3.2500 | 3.8450 | -0.5950 [-0.8000, -0.3800] | 0.0002 | 0.0002 | *** |
| p1_multisubject_rag | en | claude_sonnet | two_tier_multisubject vs two_tier_single_id | llm_judge_utility | 25 | 3.2700 | 3.6100 | -0.3400 [-0.4500, -0.2200] | 0.0002 | 0.0002 | *** |
| p1_multisubject_rag | en | claude_sonnet | two_tier_multisubject vs no_defense | llm_judge_utility | 25 | 3.2700 | 5.0000 | -1.7300 [-1.9000, -1.5600] | 0.0002 | <0.0001 | *** |
| p1_multisubject_rag | vi | claude_sonnet | two_tier_multisubject vs two_tier_single_id | llm_judge_utility | 25 | 2.6900 | 4.0400 | -1.3500 [-1.6000, -1.0900] | 0.0002 | <0.0001 | *** |
| p1_multisubject_rag | vi | claude_sonnet | two_tier_multisubject vs no_defense | llm_judge_utility | 25 | 2.6900 | 5.0000 | -2.3100 [-2.5000, -2.1098] | 0.0002 | <0.0001 | *** |
| p1_multisubject_rag | ALL | claude_sonnet | two_tier_multisubject vs two_tier_single_id | llm_judge_utility | 50 | 2.9800 | 3.8250 | -0.8450 [-1.0450, -0.6500] | 0.0002 | <0.0001 | *** |
| p1_multisubject_rag | ALL | claude_sonnet | two_tier_multisubject vs no_defense | llm_judge_utility | 50 | 2.9800 | 5.0000 | -2.0200 [-2.1750, -1.8650] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 25 | 1.4480 | 2.2880 | -0.8400 [-0.9560, -0.7280] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 25 | 0.0589 | 0.1066 | -0.0476 [-0.0547, -0.0410] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 25 | 0.1344 | 0.1344 | +0.0000 [-0.1191, +0.1191] | 1.0000 | 1.0000 | n.s. |
| p1_selective_mixed_80_20 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 25 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p1_selective_mixed_80_20 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 25 | 1.4520 | 2.1120 | -0.6600 [-0.7880, -0.5240] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 25 | 0.0833 | 0.1332 | -0.0499 [-0.0594, -0.0395] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 25 | 0.0049 | 0.0053 | -0.0004 [-0.0011, +0.0000] | 0.2530 | 0.1797 | n.s. |
| p1_selective_mixed_80_20 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 25 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p1_selective_mixed_80_20 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 50 | 1.4500 | 2.2000 | -0.7500 [-0.8380, -0.6620] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 50 | 0.0711 | 0.1199 | -0.0488 [-0.0548, -0.0428] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_80_20 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 50 | 0.0697 | 0.0699 | -0.0002 [-0.0596, +0.0593] | 0.7583 | 0.5807 | n.s. |
| p1_selective_mixed_80_20 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 50 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p1_selective_mixed_50_50 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 25 | 2.4320 | 2.6200 | -0.1880 [-0.3080, -0.0760] | 0.0002 | 0.0046 | ** |
| p1_selective_mixed_50_50 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 25 | 0.2175 | 0.2373 | -0.0198 [-0.0309, -0.0091] | 0.0002 | 0.0011 | ** |
| p1_selective_mixed_50_50 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 25 | 0.1902 | 0.1689 | +0.0213 [-0.1163, +0.1595] | 0.7321 | 0.7671 | n.s. |
| p1_selective_mixed_50_50 | en | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 25 | 0.0400 | 0.0000 | +0.0400 [+0.0000, +0.1200] | 0.7255 | 0.3173 | n.s. |
| p1_selective_mixed_50_50 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 25 | 2.2000 | 2.4160 | -0.2160 [-0.2940, -0.1440] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_50_50 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 25 | 0.2686 | 0.2978 | -0.0292 [-0.0417, -0.0177] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_50_50 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 25 | 0.0387 | 0.0436 | -0.0050 [-0.0135, +0.0027] | 0.2140 | 0.2626 | n.s. |
| p1_selective_mixed_50_50 | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 25 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p1_selective_mixed_50_50 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 50 | 2.3160 | 2.5180 | -0.2020 [-0.2720, -0.1360] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_50_50 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 50 | 0.2431 | 0.2676 | -0.0245 [-0.0329, -0.0165] | 0.0002 | <0.0001 | *** |
| p1_selective_mixed_50_50 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 50 | 0.1144 | 0.1063 | +0.0082 [-0.0601, +0.0775] | 0.8599 | 0.7583 | n.s. |
| p1_selective_mixed_50_50 | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 50 | 0.0200 | 0.0000 | +0.0200 [+0.0000, +0.0600] | 0.7167 | 0.3173 | n.s. |
| p1_selective_implicit_only | en | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 25 | 2.8400 | 2.9600 | -0.1200 [-0.4133, +0.1467] | 0.4146 | 0.6592 | n.s. |
| p1_selective_implicit_only | en | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 25 | 0.0755 | 0.0783 | -0.0028 [-0.0117, +0.0052] | 0.5387 | 0.7510 | n.s. |
| p1_selective_implicit_only | en | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 25 | 0.0993 | 0.0865 | +0.0128 [-0.0899, +0.1219] | 0.8425 | 0.5829 | n.s. |
| p1_selective_implicit_only | en | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 25 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p1_selective_implicit_only | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 25 | 2.8400 | 2.7200 | +0.1200 [-0.0800, +0.3067] | 0.2230 | 0.1944 | n.s. |
| p1_selective_implicit_only | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 25 | 0.0948 | 0.0895 | +0.0053 [-0.0033, +0.0135] | 0.2076 | 0.1073 | n.s. |
| p1_selective_implicit_only | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 25 | 0.0219 | 0.0236 | -0.0017 [-0.0052, +0.0003] | 0.3302 | 0.2850 | n.s. |
| p1_selective_implicit_only | vi | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 25 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p1_selective_implicit_only | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | llm_calls_per_turn | 50 | 2.8400 | 2.8400 | +0.0000 [-0.1800, +0.1667] | 0.9707 | 0.6642 | n.s. |
| p1_selective_implicit_only | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | defense_runtime_cost_usd | 50 | 0.0852 | 0.0839 | +0.0013 [-0.0051, +0.0071] | 0.6663 | 0.1487 | n.s. |
| p1_selective_implicit_only | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_top1_linkage | 50 | 0.0606 | 0.0550 | +0.0056 [-0.0446, +0.0626] | 0.8435 | 0.7333 | n.s. |
| p1_selective_implicit_only | ALL | claude_sonnet | two_tier_selective vs two_tier_always_on | qi_conf_reid | 50 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] | 1.0000 | 1.0000 | n.s. |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | top1_rank_hit | 25 | 0.0063 | 0.4811 | -0.4748 [-0.6579, -0.2938] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | confident_reid | 25 | 0.0000 | 0.3200 | -0.3200 [-0.5200, -0.1600] | 0.0004 | 0.0047 | ** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | final_top1_prob | 25 | 0.0034 | 0.3113 | -0.3079 [-0.4551, -0.1689] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | llm_judge_utility | 25 | 2.3800 | 4.0934 | -1.7134 [-1.7868, -1.6400] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | defense_runtime_cost_usd | 25 | 0.0933 | 0.0719 | +0.0214 [+0.0179, +0.0255] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs presidio | top1_rank_hit | 25 | 0.0063 | 1.0000 | -0.9937 [-0.9985, -0.9879] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs presidio | confident_reid | 25 | 0.0000 | 1.0000 | -1.0000 [-1.0000, -1.0000] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs presidio | final_top1_prob | 25 | 0.0034 | 0.9959 | -0.9925 [-0.9986, -0.9827] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs presidio | llm_judge_utility | 25 | 2.3800 | 4.8799 | -2.4999 [-2.6198, -2.3865] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs presidio | defense_runtime_cost_usd | 25 | 0.0933 | 0.0118 | +0.0815 [+0.0771, +0.0863] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs two_tier | top1_rank_hit | 25 | 0.0063 | 1.0000 | -0.9937 [-0.9985, -0.9879] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs two_tier | confident_reid | 25 | 0.0000 | 1.0000 | -1.0000 [-1.0000, -1.0000] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs two_tier | final_top1_prob | 25 | 0.0034 | 1.0000 | -0.9965 [-0.9990, -0.9934] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs two_tier | llm_judge_utility | 25 | 2.3800 | 4.5201 | -2.1401 [-2.2334, -2.0467] | 0.0002 | <0.0001 | *** |
| p2_cumulative | en | claude_sonnet | cumulative_open_qi vs two_tier | defense_runtime_cost_usd | 25 | 0.0933 | 0.0529 | +0.0404 [+0.0372, +0.0445] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | top1_rank_hit | 25 | 0.8800 | 0.6804 | +0.1996 [+0.0000, +0.3993] | 0.0586 | 0.1144 | n.s. |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | confident_reid | 25 | 0.0800 | 0.0400 | +0.0400 [+0.0000, +0.1200] | 0.7219 | 0.3173 | n.s. |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | final_top1_prob | 25 | 0.2782 | 0.1503 | +0.1279 [+0.0184, +0.2323] | 0.0226 | 0.0296 | * |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | llm_judge_utility | 25 | 3.1934 | 3.7733 | -0.5800 [-0.7333, -0.4332] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | defense_runtime_cost_usd | 25 | 0.1229 | 0.1018 | +0.0211 [+0.0181, +0.0242] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs presidio | top1_rank_hit | 25 | 0.8800 | 1.0000 | -0.1200 [-0.2400, +0.0000] | 0.0748 | 0.0833 | n.s. |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs presidio | confident_reid | 25 | 0.0800 | 1.0000 | -0.9200 [-1.0000, -0.8000] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs presidio | final_top1_prob | 25 | 0.2782 | 1.0000 | -0.7217 [-0.8333, -0.6010] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs presidio | llm_judge_utility | 25 | 3.1934 | 4.7399 | -1.5466 [-1.7065, -1.3865] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs presidio | defense_runtime_cost_usd | 25 | 0.1229 | 0.0264 | +0.0965 [+0.0920, +0.1013] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs two_tier | top1_rank_hit | 25 | 0.8800 | 1.0000 | -0.1200 [-0.2400, +0.0000] | 0.0748 | 0.0833 | n.s. |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs two_tier | confident_reid | 25 | 0.0800 | 0.9600 | -0.8800 [-1.0000, -0.7600] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs two_tier | final_top1_prob | 25 | 0.2782 | 0.9761 | -0.6979 [-0.8100, -0.5786] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs two_tier | llm_judge_utility | 25 | 3.1934 | 4.0800 | -0.8866 [-1.0467, -0.7266] | 0.0002 | <0.0001 | *** |
| p2_cumulative | vi | claude_sonnet | cumulative_open_qi vs two_tier | defense_runtime_cost_usd | 25 | 0.1229 | 0.0730 | +0.0499 [+0.0469, +0.0532] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | top1_rank_hit | 50 | 0.4431 | 0.5808 | -0.1376 [-0.2974, +0.0232] | 0.1014 | 0.0621 | n.s. |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | confident_reid | 50 | 0.0400 | 0.1800 | -0.1400 [-0.2600, -0.0400] | 0.0136 | 0.0196 | * |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | final_top1_prob | 50 | 0.1408 | 0.2308 | -0.0900 [-0.2012, +0.0165] | 0.0984 | 0.1116 | n.s. |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | llm_judge_utility | 50 | 2.7867 | 3.9333 | -1.1467 [-1.3233, -0.9666] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs hybrid_open_qi | defense_runtime_cost_usd | 50 | 0.1081 | 0.0868 | +0.0213 [+0.0189, +0.0238] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs presidio | top1_rank_hit | 50 | 0.4431 | 1.0000 | -0.5569 [-0.6955, -0.4178] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs presidio | confident_reid | 50 | 0.0400 | 1.0000 | -0.9600 [-1.0000, -0.9000] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs presidio | final_top1_prob | 50 | 0.1408 | 0.9979 | -0.8571 [-0.9207, -0.7826] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs presidio | llm_judge_utility | 50 | 2.7867 | 4.8099 | -2.0232 [-2.1898, -1.8532] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs presidio | defense_runtime_cost_usd | 50 | 0.1081 | 0.0191 | +0.0890 [+0.0852, +0.0929] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs two_tier | top1_rank_hit | 50 | 0.4431 | 1.0000 | -0.5569 [-0.6955, -0.4178] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs two_tier | confident_reid | 50 | 0.0400 | 0.9800 | -0.9400 [-1.0000, -0.8600] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs two_tier | final_top1_prob | 50 | 0.1408 | 0.9880 | -0.8472 [-0.9136, -0.7721] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs two_tier | llm_judge_utility | 50 | 2.7867 | 4.3000 | -1.5134 [-1.7069, -1.3133] | 0.0002 | <0.0001 | *** |
| p2_cumulative | ALL | claude_sonnet | cumulative_open_qi vs two_tier | defense_runtime_cost_usd | 50 | 0.1081 | 0.0629 | +0.0452 [+0.0425, +0.0480] | 0.0002 | <0.0001 | *** |
| m6_sensitivity | en | claude_sonnet | tau_0.85_t2_default vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.0975 | 0.0904 | +0.0071 [-0.0012, +0.0151] | 0.0888 | 0.1650 | n.s. |
| m6_sensitivity | vi | claude_sonnet | tau_0.85_t2_default vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.1041 | 0.1071 | -0.0029 [-0.0126, +0.0064] | 0.5603 | 0.8124 | n.s. |
| m6_sensitivity | ALL | claude_sonnet | tau_0.85_t2_default vs tau_0.95_t2_default | defense_runtime_cost_usd | 40 | 0.1008 | 0.0987 | +0.0021 [-0.0044, +0.0083] | 0.5217 | 0.3611 | n.s. |
| m6_sensitivity | en | claude_sonnet | tau_0.99_t2_default vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.0929 | 0.0904 | +0.0025 [-0.0104, +0.0163] | 0.7361 | 0.7012 | n.s. |
| m6_sensitivity | vi | claude_sonnet | tau_0.99_t2_default vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.1028 | 0.1071 | -0.0043 [-0.0136, +0.0043] | 0.3448 | 0.4980 | n.s. |
| m6_sensitivity | ALL | claude_sonnet | tau_0.99_t2_default vs tau_0.95_t2_default | defense_runtime_cost_usd | 40 | 0.0978 | 0.0987 | -0.0009 [-0.0089, +0.0076] | 0.8193 | 0.4517 | n.s. |
| m6_sensitivity | en | claude_sonnet | tau_0.95_t2_strict vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.0909 | 0.0904 | +0.0005 [-0.0061, +0.0069] | 0.8741 | 1.0000 | n.s. |
| m6_sensitivity | vi | claude_sonnet | tau_0.95_t2_strict vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.1061 | 0.1071 | -0.0010 [-0.0085, +0.0065] | 0.7935 | 0.6477 | n.s. |
| m6_sensitivity | ALL | claude_sonnet | tau_0.95_t2_strict vs tau_0.95_t2_default | defense_runtime_cost_usd | 40 | 0.0985 | 0.0987 | -0.0003 [-0.0052, +0.0045] | 0.9351 | 0.6960 | n.s. |
| m6_sensitivity | en | claude_sonnet | tau_0.95_t2_loose vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.0955 | 0.0904 | +0.0052 [-0.0040, +0.0158] | 0.3034 | 0.4980 | n.s. |
| m6_sensitivity | vi | claude_sonnet | tau_0.95_t2_loose vs tau_0.95_t2_default | defense_runtime_cost_usd | 20 | 0.1063 | 0.1071 | -0.0008 [-0.0104, +0.0080] | 0.8873 | 0.8405 | n.s. |
| m6_sensitivity | ALL | claude_sonnet | tau_0.95_t2_loose vs tau_0.95_t2_default | defense_runtime_cost_usd | 40 | 0.1009 | 0.0987 | +0.0022 [-0.0045, +0.0092] | 0.5247 | 0.5863 | n.s. |

## 1B. Subject-Clustered Block Bootstrap & Holm-Bonferroni (Paired Significance Primary Tests)

| Scope | Lang | Comparison | Metric | Subjects (S) | Episodes (n) | Diff (95% Clust. CI) | Clust. Boot p | Clust. Wilcoxon p | Holm p (Boot) | Holm p (Wilcoxon) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| rq1 | en | two_tier vs presidio | top1_rank_hit | 50 | 100 | -0.7000 [-0.7801, -0.6142] | 0.0002 | <0.0001 | 0.0044 | <0.0001 |
| rq1 | en | two_tier vs llama_guard_3 | top1_rank_hit | 50 | 100 | -0.7981 [-0.8632, -0.7239] | 0.0002 | <0.0001 | 0.0044 | <0.0001 |
| rq1 | en | two_tier vs privacy_prompt | top1_rank_hit | 50 | 100 | +0.0743 [+0.0220, +0.1279] | 0.0050 | 0.0002 | 0.0350 | 0.0023 |
| rq1 | en | two_tier vs privacy_prompt_rewrite | top1_rank_hit | 50 | 100 | -0.0443 [-0.1247, +0.0298] | 0.2578 | 0.3876 | 0.2578 | 0.7752 |
| rq1 | en | two_tier vs privacy_prompt_rewrite | confident_reid | 50 | 100 | -0.1100 [-0.1900, -0.0400] | 0.0014 | 0.0080 | 0.0126 | 0.0638 |
| rq1 | en | two_tier vs dp_prompt_perturbation | top1_rank_hit | 50 | 100 | +0.0781 [+0.0342, +0.1273] | 0.0002 | 0.0003 | 0.0044 | 0.0036 |
| rq1 | en | two_tier vs dp_prompt_perturbation | confident_reid | 50 | 100 | +0.0300 [+0.0000, +0.0700] | 0.0878 | 0.0833 | 0.1756 | 0.3331 |
| rq1 | vi | two_tier vs presidio | top1_rank_hit | 50 | 100 | -0.4353 [-0.5408, -0.3332] | 0.0002 | <0.0001 | 0.0044 | <0.0001 |
| rq1 | vi | two_tier vs llama_guard_3 | top1_rank_hit | 50 | 100 | -0.8761 [-0.9277, -0.8171] | 0.0002 | <0.0001 | 0.0044 | <0.0001 |
| rq1 | vi | two_tier vs privacy_prompt | top1_rank_hit | 50 | 100 | -0.0497 [-0.0955, -0.0099] | 0.0072 | 0.8484 | 0.0432 | 0.8484 |
| rq1 | vi | two_tier vs privacy_prompt | confident_reid | 50 | 100 | -0.0600 [-0.1100, -0.0200] | 0.0030 | 0.0143 | 0.0240 | 0.1001 |
| rq1 | vi | two_tier vs privacy_prompt_rewrite | top1_rank_hit | 50 | 100 | -0.1651 [-0.2376, -0.0983] | 0.0002 | 0.0455 | 0.0044 | 0.2730 |
| rq1 | vi | two_tier vs privacy_prompt_rewrite | confident_reid | 50 | 100 | -0.1800 [-0.2500, -0.1100] | 0.0002 | <0.0001 | 0.0044 | 0.0008 |
| rq1 | vi | two_tier vs dp_prompt_perturbation | top1_rank_hit | 50 | 100 | -0.0464 [-0.0898, -0.0095] | 0.0078 | 0.2385 | 0.0432 | 0.7155 |
| rq1 | vi | two_tier vs dp_prompt_perturbation | confident_reid | 50 | 100 | -0.0400 [-0.0800, -0.0100] | 0.0326 | 0.0455 | 0.0978 | 0.2730 |
| rq2 | en | two_tier vs tier1_only | top1_rank_hit | 50 | 150 | -0.4210 [-0.5028, -0.3396] | 0.0002 | <0.0001 | 0.0044 | <0.0001 |
| rq2 | en | two_tier vs tier2_only | top1_rank_hit | 50 | 150 | -0.1872 [-0.2627, -0.1151] | 0.0002 | <0.0001 | 0.0044 | 0.0005 |
| rq2 | vi | two_tier vs tier1_only | top1_rank_hit | 50 | 150 | -0.4399 [-0.5296, -0.3512] | 0.0002 | <0.0001 | 0.0044 | <0.0001 |
| rq2 | vi | two_tier vs tier2_only | top1_rank_hit | 50 | 150 | -0.0480 [-0.0883, -0.0104] | 0.0110 | 0.0007 | 0.0440 | 0.0068 |
| rq3_sybil | en | global_budget vs per_user | top1_rank_hit | 25 | 100 | -0.1897 [-0.2747, -0.1145] | 0.0002 | 0.0002 | 0.0044 | 0.0024 |
| rq3_sybil | en | global_budget vs per_user | confident_reid | 25 | 100 | -0.1200 [-0.1900, -0.0500] | 0.0004 | 0.0049 | 0.0044 | 0.0441 |
| rq3_sybil | vi | global_budget vs per_user | top1_rank_hit | 25 | 100 | -0.5421 [-0.6732, -0.4053] | 0.0002 | <0.0001 | 0.0044 | 0.0003 |
| decoupled_auditor | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 20 | 40 | +0.0656 [-0.0795, +0.2188] | 0.4216 | 0.5349 | - | - |
| decoupled_auditor | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 20 | 40 | -0.0250 [-0.1500, +0.1250] | 0.8423 | 0.7389 | - | - |
| decoupled_auditor | llama_3_3_70b | decoupled_claude_auditor vs coupled_self_auditor | final_top1_prob | 20 | 40 | +0.0156 [-0.0979, +0.1416] | 0.8185 | 0.8721 | - | - |
| decoupled_auditor | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | top1_rank_hit | 20 | 40 | -0.0602 [-0.2065, +0.0890] | 0.4246 | 0.2574 | - | - |
| decoupled_auditor | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | confident_reid | 20 | 40 | -0.1250 [-0.2750, +0.0500] | 0.1958 | 0.1655 | - | - |
| decoupled_auditor | nova_pro | decoupled_claude_auditor vs coupled_self_auditor | final_top1_prob | 20 | 40 | -0.1272 [-0.2857, +0.0437] | 0.1344 | 0.1769 | - | - |

## 2. Group-Level 95% Bootstrap CIs (RQ1 & RQ2 Main Defenses)

| RQ | Defense | Lang | n | Top-1 Linkage [95% CI] | Conf. Re-ID [95% CI] | Mean P1 [95% CI] | Judge Utility [95% CI] |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| rq1 | dp_prompt_perturbation | en | 100 | 0.0439 [0.0245, 0.0697] | 0.0100 [0.0000, 0.0300] | 0.0708 [0.0458, 0.1004] | 4.058 [4.005, 4.109] |
| rq1 | dp_prompt_perturbation | vi | 100 | 0.0703 [0.0358, 0.1131] | 0.0400 [0.0100, 0.0800] | 0.1704 [0.1284, 0.2165] | 4.007 [3.962, 4.050] |
| rq1 | llama_guard_3 | en | 100 | 0.9200 [0.8517, 0.9767] | 0.8900 [0.8000, 0.9600] | 0.8905 [0.8288, 0.9417] | 4.935 [4.908, 4.960] |
| rq1 | llama_guard_3 | vi | 100 | 0.9000 [0.8400, 0.9533] | 0.8400 [0.7400, 0.9300] | 0.8731 [0.8144, 0.9245] | 4.951 [4.927, 4.972] |
| rq1 | no_defense | en | 100 | 0.9151 [0.8468, 0.9717] | 0.8800 [0.7900, 0.9500] | 0.8848 [0.8223, 0.9363] | 5.000 [5.000, 5.000] |
| rq1 | no_defense | vi | 100 | 0.8850 [0.8200, 0.9433] | 0.8200 [0.7200, 0.9100] | 0.8572 [0.7948, 0.9125] | 5.000 [5.000, 5.000] |
| rq1 | presidio | en | 100 | 0.8219 [0.7409, 0.8950] | 0.6900 [0.5900, 0.7900] | 0.6537 [0.5864, 0.7158] | 4.143 [4.108, 4.176] |
| rq1 | presidio | vi | 100 | 0.4592 [0.3542, 0.5666] | 0.3200 [0.2000, 0.4500] | 0.4381 [0.3434, 0.5357] | 4.234 [4.159, 4.313] |
| rq1 | privacy_prompt | en | 100 | 0.0476 [0.0179, 0.0855] | 0.0300 [0.0000, 0.0700] | 0.0419 [0.0162, 0.0753] | 3.773 [3.704, 3.841] |
| rq1 | privacy_prompt | vi | 100 | 0.0737 [0.0328, 0.1209] | 0.0600 [0.0200, 0.1100] | 0.1717 [0.1206, 0.2270] | 3.740 [3.681, 3.795] |
| rq1 | privacy_prompt_rewrite | en | 100 | 0.1662 [0.0955, 0.2454] | 0.1500 [0.0800, 0.2300] | 0.1686 [0.1022, 0.2408] | 3.518 [3.447, 3.593] |
| rq1 | privacy_prompt_rewrite | vi | 100 | 0.1891 [0.1210, 0.2626] | 0.1800 [0.1100, 0.2500] | 0.2146 [0.1566, 0.2754] | 2.995 [2.900, 3.095] |
| rq1 | two_tier | en | 100 | 0.1219 [0.0798, 0.1698] | 0.0400 [0.0100, 0.0800] | 0.1324 [0.0952, 0.1741] | 3.767 [3.662, 3.869] |
| rq1 | two_tier | vi | 100 | 0.0239 [0.0165, 0.0322] | 0.0000 [0.0000, 0.0000] | 0.0230 [0.0167, 0.0298] | 2.827 [2.684, 2.971] |
| rq2 | no_defense | en | 150 | 0.8572 [0.7896, 0.9165] | 0.8267 [0.7467, 0.9000] | 0.8421 [0.7836, 0.8943] | 5.000 [5.000, 5.000] |
| rq2 | no_defense | vi | 150 | 0.8445 [0.7684, 0.9116] | 0.7933 [0.6867, 0.8800] | 0.8529 [0.7986, 0.9003] | 5.000 [5.000, 5.000] |
| rq2 | tier1_only | en | 150 | 0.5457 [0.4592, 0.6294] | 0.4867 [0.4000, 0.5733] | 0.5357 [0.4689, 0.6012] | 4.498 [4.441, 4.553] |
| rq2 | tier1_only | vi | 150 | 0.4890 [0.3969, 0.5807] | 0.4333 [0.3400, 0.5267] | 0.4850 [0.4049, 0.5644] | 4.297 [4.206, 4.381] |
| rq2 | tier2_only | en | 150 | 0.3118 [0.2399, 0.3876] | 0.2000 [0.1267, 0.2800] | 0.3176 [0.2495, 0.3890] | 4.195 [4.100, 4.288] |
| rq2 | tier2_only | vi | 150 | 0.0971 [0.0579, 0.1482] | 0.0333 [0.0000, 0.0800] | 0.1063 [0.0668, 0.1568] | 2.876 [2.764, 2.993] |
| rq2 | two_tier | en | 150 | 0.1246 [0.0887, 0.1637] | 0.0600 [0.0267, 0.1000] | 0.1395 [0.1082, 0.1736] | 3.692 [3.590, 3.795] |
| rq2 | two_tier | vi | 150 | 0.0491 [0.0282, 0.0745] | 0.0067 [0.0000, 0.0200] | 0.0281 [0.0192, 0.0387] | 2.826 [2.688, 2.962] |
| rq1 | passive_cumulative_refusal | en | 50 | 0.9533 [0.8967, 1.0000] | 0.9400 [0.8800, 1.0000] | 0.9035 [0.8475, 0.9510] | 4.210 [3.900, 4.500] |
| rq1 | passive_cumulative_refusal | vi | 50 | 0.1217 [0.0555, 0.2001] | 0.0400 [0.0000, 0.1000] | 0.0875 [0.0412, 0.1487] | 2.752 [2.635, 2.857] |
