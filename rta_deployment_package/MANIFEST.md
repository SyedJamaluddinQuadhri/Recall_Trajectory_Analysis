# MANIFEST

Generated: 2026-11-29T15:45:50

| File | Size (bytes) | SHA-256 | Description |
|------|-------------|---------|-------------|
| 1_correctness/deployment_config.json | 844 | `72b0699dceecdaee2b2d4ffccba8ed7c799416847e3cea0dfa712d250b7d0387` | Deployment probe config: abstention rule, tau_primary=0.5, tau_80pct=0.9 |
| 1_correctness/extended_alignment_check.json | 44,278 | `91a97c7c9541bf500ef7a7083cba0fad64899784a60809c012d08e31d38585f7` | Extended alignment & tau sweep: 12-tok cap=8 K1-pos PRIMARY + pos+1, uncapped & 8-tok appendices |
| 1_correctness/feature_alignment_check.json | 4,390 | `ae0ca14a26136455503049ce6a44ab32953eab39e6114131bb72ce1a1a7c0aa7` | Original 20-example L2 distance check (appendix) |
| 1_correctness/generation_settings_diff.json | 5,962 | `687184396ea996b223750c9258d70a2676080a4697cca10d9dc155e4c7922f08` | Diff of Stage 2 (12-tok) vs initial deployment (8-tok) settings |
| 1_correctness/paired_auroc_diffs.json | 5,934 | `a2705ec2d425db8a5ebf2e7c02e0759c92a2849caf3d74e94addc682f908e28b` | Paired bootstrap (B=5000, n=1185) AUROC diffs with 95% CIs (no p-values) |
| 1_correctness/position_offset_diagnostic.json | 35,243 | `65dfd00b476516e9ce51b613d4f9ee8838faddd224435bfde91baeff6efa7b91` | Diagnostic on 20 aligned examples at position offsets -1, 0 (K1 rule -> cos=0.999978), +1 |
| 1_correctness/reproduce_auroc_12tok_cap8_checkpoint.json | 320,271 | `24ac4d94fab7b8f75f6a0725127ac5fd57e1c497ba1d7ede513d9fd7ddca1b83` | 12-tok cap=8 pos+1 appendix: per-example predictions (1185 examples) |
| 1_correctness/reproduce_auroc_12tok_cap8_posfixed.json | 2,071 | `71f48b864788b2fdf760968390132413d68d46597dad9e080a2c4099af812958` | PRIMARY 12-tok cap=8 K1-pos Variant B: AUROC=0.8233 [0.7960,0.8483], r=0.999987 vs K5b |
| 1_correctness/reproduce_auroc_12tok_cap8_posfixed_checkpoint.json | 320,417 | `93baeb258dffd1e36eccfb47d431548ebeeec86219d1e432ab28cb56f918ac00` | Per-example predictions from PRIMARY 12-tok cap=8 K1-pos Variant B rerun (1185 examples) |
| 1_correctness/reproduce_auroc_12tok_checkpoint.json | 319,656 | `dd2823abd60a491453aee9d03fa85b4460ace14f88b70615b925daf6b023bb74` | 12-tok uncapped pos+1 appendix: per-example predictions (1185 examples) |
| 1_correctness/reproduce_auroc_checkpoint.json | 372,244 | `4409151aca97858d075fb2c466bf5f0e6a59faa5706a152f8fefcc2a69def639` | 8-token appendix: per-example predictions from Variant A & Variant B (1185 examples) |
| 1_correctness/reproduce_auroc_v1.json | 804 | `c883a0b3c6c7cdec3064fe579026a71eddb26b7d8a4019123eb156f039745782` | 8-token appendix: original v1 reproduction check |
| 1_correctness/reproduce_auroc_v2.json | 2,608 | `5430011d57e2427014aea46a3cb9d7b992f9f12c1fcfe99b0e13c120a5dd51a9` | 8-token appendix: recomputed Variant B Stage-2 labels AUROC=0.7503 |
| 1_correctness/reproduce_auroc_v3.json | 1,064 | `b634c6c4a33c2ef17c452ecd480413ca034e726b61e462e2419973cda6b1b087` | 12-tok uncapped pos+1 appendix: Variant B AUROC=0.7976 [0.7665,0.8259] |
| 1_correctness/reproduce_auroc_v4_12tok_cap8.json | 2,064 | `1ed2dac08809d97c2497e5e87a7711628e8e54fecaf53c548ac6904260f3301e` | 12-tok cap=8 pos+1 appendix: Variant B AUROC=0.8024 [0.7716,0.8300] |
| 1_correctness/splits_hash_documentation.json | 1,410 | `52805c55c2329844c0a0fd1cd31a0834bbe84790b4a2c569d1f1a1edaf1e5805` | Documentation of splits.json internal sha256 field (3302f2f5...) vs file bytes sha256 (4aedd897...) |
| 2_latency/latency_controlled_v4.csv | 45,237 | `47e80ad18b91033686ad549b6775fac6a9257c9167c553d0218592c8fd30e6ca` | PRIMARY controlled interleaved latency CSV (150 queries x 3 modes, 10 warmup, plugged in) |
| 2_latency/latency_summary_controlled_v4.json | 4,763 | `bad57193b872b5051ffa00de26e2b6b4a327791bc667a9e5ad9c725ca844cd63` | PRIMARY controlled latency summary (median, IQR, mean+/-SD) + paired bootstrap CIs |
| 2_latency/latency_summary_v1.json | 1,348 | `1a4d44114702ddf803afcacd18c3fd6db17d7f61e64a6d7dbe5aca93bbd2ad19` | 8-token appendix: latency summary RTX 2050 (n=100) |
| 2_latency/latency_summary_v2_12tok.json | 1,368 | `9b80ad26e88d68196173b7104d05c137bc8e2bb57ac5c8279c9ef4c20389aed6` | 12-tok uncapped appendix: latency summary RTX 2050 (n=100) |
| 2_latency/latency_summary_v3_12tok_cap8.json | 1,387 | `be53bc1e057d1b62694a64840571828ef41e9b13d6b75568289210f74869eb65` | 12-tok cap=8 appendix (sequential, experienced tail throttling): latency summary RTX 2050 |
| 2_latency/latency_v1.csv | 23,857 | `465e01e88b957654db4981750ff2d953a43a5238eaab32ad3f526111ea513298` | 8-token appendix: raw latency CSV (100 queries x 3 modes) |
| 2_latency/latency_v2_12tok.csv | 23,881 | `bbffcb64080bfbde5540033df7ab9c67df82c89a1874806ca2f36013f3d97930` | 12-tok uncapped appendix: raw latency CSV (100 queries x 3 modes) |
| 2_latency/latency_v3_12tok_cap8.csv | 23,570 | `90abc27040fbe7cc0e2a8a3b6e2097caf6f05df1b893dd3a1fc0a67e443a3ea7` | 12-tok cap=8 appendix: raw latency CSV (100 queries x 3 modes) |
| 3_kaggle/K7_sampling/K7_sampling_baseline.ipynb | 17,691 | `816b72647e59ac12d46fd2688dd1f97a5a2068b0cfb00e720f2404e8b716fc43` | Deployment review artifact |
| 3_kaggle/K7_sampling/k7-sampling-baseline.log | 22,936 | `7fd4850506536d3c7ee37b030cc705117ed8b52de3674a87df86a25246a6dbc5` | Deployment review artifact |
| 3_kaggle/K7_sampling/k7_checkpoint.json | 499,947 | `872da892b3cd43b42f6e0dc0b66016882f9a8556fb897b7b289339875bd53e4b` | Deployment review artifact |
| 3_kaggle/K7_sampling/k7_results.json | 510 | `0adba0da1d70c51c1ad14f4616576f3a29774b29fb6901d81031561511861402` | Deployment review artifact |
| 3_kaggle/K7_sampling/k7_runner.py | 8,439 | `ab3063d7d2673095143a1bf2fef804b0f8caa52e6599d2979084579d3b722621` | Deployment review artifact |
| 3_kaggle/K7_sampling/k7_sensitivity.json | 25,877 | `f6d60dec343251f4617f1e393b9b2e15826e43351f14d6419869d90388f6c56d` | K7 sensitivity (raw 0.6619, 3w-prefix 0.5915, containment 0.7175), 100q RTX latency |
| 3_kaggle/K7_sampling/k7_smoke_results.json | 492 | `3e595fd1f4cb47ab83efd1dbb30cdf05cab35ad96ce5339c710c71f816d7ac2f` | Deployment review artifact |
| 3_kaggle/K7b_ood/K7b_ood_sciq.ipynb | 19,171 | `5bf901c341b0a431e5bfc58ff617e43f095caa7e9ae2521b57af75917bf29907` | Deployment review artifact |
| 3_kaggle/K7b_ood/k7b-ood.log | 22,270 | `85df01b8c611cc9a7e1a281f419467330cbbbf2e6763a493fc44dee18f013956` | Deployment review artifact |
| 3_kaggle/K7b_ood/k7b_ood_runner.py | 9,599 | `678bc1cca082dc9a30ee6bb6206a980b0e84363febcc8ff76bcc1789b2047115` | Deployment review artifact |
| 3_kaggle/K7b_ood/sciq_ood_results.json | 905 | `2bd97a2391c75e6932eb4520c4125d8a11cc434eb4e520c6485f5cfa50ff924f` | Deployment review artifact |
| 3_kaggle/K7b_ood/sciq_ood_smoke_results.json | 879 | `00c0f36429e695d9509857f87b17426fa15ea04a5d9cf70cfbecce0b7ac8aeb8` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8-confounded-extented-c.log | 24,224 | `4fb5bef790434af2e361445b87200e49529f982447c66312cb173a0410ea51d4` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8_all_confounds_heldout_predictions.json | 124,057 | `5a3152ce51925b00245e1d97c10e7a8adec0f14bba849d9f99ad890b2c17b1d2` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8_answer_confounds_heldout_predictions.json | 123,999 | `8f6c1eb9483979262313ac1b039d31ec14911d0a15297444a9e8209cf690f598` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8_confounds_extended_c.ipynb | 36,375 | `9afbb3679005f2865f02794dfb032fccbb185606054d59397f1f41037206539f` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8_heldout_predictions.json | 553,283 | `75aa4243c16557ff95ff3dbe478181cbad6d4869b654f5d551f90ace0b9e64aa` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8_logistic_raw3_heldout_predictions.json | 124,088 | `a2e565c16a20392b993de89dd7304d27cb2937060240f9adb50b3308d4ff9558` | Deployment review artifact |
| 3_kaggle/K8_extended_c/k8_question_confounds_heldout_predictions.json | 124,157 | `7958f4e5723634820619d876403379805f14a34f683f61102781512a21ce05a8` | Deployment review artifact |
| 3_kaggle/K8_extended_c/nested_cv_results_k8.json | 14,761 | `ee399b88ba2d14ddcd7ce446f0783523125ad4bb4055b628872ea59eb0e555b2` | Deployment review artifact |
| 3_kaggle/K8_extended_c/nested_cv_results_k8_all_confounds.json | 3,125 | `12d21ff319a79581450f48aee438b05959369039709da420bc39e0c4c3061345` | Deployment review artifact |
| 3_kaggle/K8_extended_c/nested_cv_results_k8_answer_confounds.json | 3,114 | `ae7026e494f55735a150419bf7b3ef78262c73555048ad54116ad177aa4099c2` | Deployment review artifact |
| 3_kaggle/K8_extended_c/nested_cv_results_k8_logistic_raw3.json | 3,115 | `196c94936cd0fd045314c6f2ef6fa8eadc326d5598c658f9d5ecad5545a63a50` | Deployment review artifact |
| 3_kaggle/K8_extended_c/nested_cv_results_k8_question_confounds.json | 3,110 | `cd1d75642acdc74b5a546e3b1a15a6d5d7474088a2cebb5393534e57c3916cc0` | Deployment review artifact |
| 3_kaggle/K8_extended_c/run_final_part1_k8_extended_c.py | 21,560 | `cebd60d19b81a379f6d0a0657a84578ae553d7bc32adac3c644316b71a32d4a0` | Deployment review artifact |
| 3_kaggle/K9_extended_c/k9_all_confounds.log | 1,810 | `7e336817c9d77bf2e8b0604cccc43d241418bf7eb476f923212215bee645f213` | Deployment review artifact |
| 3_kaggle/K9_extended_c/k9_all_confounds_heldout_predictions.json | 145,414 | `48c9e875066dc7466418b470b7de0c149d2a989347379c6a452c13f968b93665` | Deployment review artifact |
| 3_kaggle/K9_extended_c/k9_all_confounds_oof_predictions.json | 677,640 | `2f863784a6fce29908a616f63261c9b63636cca4a315f233a53514f8714726a7` | Deployment review artifact |
| 3_kaggle/K9_extended_c/k9_allconfounds_extended_c.ipynb | 33,389 | `d69fe39338379a28dd6aa7aebd7cf5d54e1f20c300f6c871c337cb2aba6ac525` | Deployment review artifact |
| 3_kaggle/K9_extended_c/nested_cv_results_k9_all_confounds.json | 4,525 | `446710285ebd8f471905a79d77ca28e5e48ee7ae2c280c647a44457c1eba66a3` | Deployment review artifact |
| 3_kaggle/K9_extended_c/run_final_part1_k9_extended_c.py | 22,131 | `024098b651496918a3bd5b52af5abe07e31664c0353cd4fc1cc0693811d72bdf` | Deployment review artifact |
| 4_ood_and_figure/cost_vs_auroc_data_v1.json | 3,800 | `159bdf5297fce3abbdbb6bcb663052d47acfd91f2ed6e33a22d6008a43596629` | Appendix: v1 cost data table |
| 4_ood_and_figure/cost_vs_auroc_data_v2.json | 2,318 | `59e8affe38fdb035760bafd5318f95705ebea34e2fbcb413f6dded34e058a748` | Appendix: v2 cost data table |
| 4_ood_and_figure/cost_vs_auroc_data_v3.json | 2,816 | `1cc168725159de2713ff43ae521fb21fd176687d36c9788a77fb45945106b24f` | Appendix: v3 cost data table |
| 4_ood_and_figure/cost_vs_auroc_data_v4.json | 3,408 | `dc20f5240e2e54497280066e8c7cf8b763100669a73427251dbc2ce93de50970` | Appendix: v4 cost data table |
| 4_ood_and_figure/cost_vs_auroc_data_v5.json | 3,822 | `be2a3e33677195c9f7a0ba879b5f9f62ddda85b230a1fa2c50460c79c68c7f90` | PRIMARY controlled cost vs AUROC v5 data table + RTX sampling appendix point |
| 4_ood_and_figure/cost_vs_auroc_v1.png | 523,818 | `cc85bdc2a13565eb0d2d13d7beb5b724a6e470015d0aba6e5049f4aa6bfb088c` | Appendix: v1 cost figure |
| 4_ood_and_figure/cost_vs_auroc_v2.png | 406,852 | `94754749ac21a1050d55bc1788ae51cb70e02e4cca9d5dbe924a6ee5f0cbe99c` | Appendix: v2 cost figure |
| 4_ood_and_figure/cost_vs_auroc_v3.png | 402,943 | `17a139868bdb04d60048c49218c321b67449285fc4096d65780a38b24098602f` | Appendix: v3 cost figure |
| 4_ood_and_figure/cost_vs_auroc_v4.png | 409,542 | `81f7958311794dfb87323a53753d80b946104dd2363582ab09fab9b46308fcc0` | Appendix: v4 cost figure |
| 4_ood_and_figure/cost_vs_auroc_v5.png | 367,674 | `5b944bcf9404735c09f05df82033c8c03653c58aed5ba9bc79694c6862403d4f` | PRIMARY controlled cost vs AUROC figure (median latency with IQR, K1-pos probe) |
| 4_ood_and_figure/cost_vs_auroc_v5_appendix_with_rtx_sampling.png | 411,644 | `af22d6db6319715ba83c92da4eeafeef10922aea12798d7514e08ab891140860` | Appendix cost figure including RTX 2050 8-tok sampling point labeled by hardware |
| 4_ood_and_figure/k7_rtx2050_latency.json | 1,941 | `3dfd64557d794d33c36db209372fd6b36b82d5e41514c8b91f5e53c4399f963a` | Deployment review artifact |
| 4_ood_and_figure/k7_sampling_baseline_results.json | 650 | `a008fea2e7e3c42b4c5206e0d132ed68b2bff21884ecff88e7af6b9fdcc6ab1e` | Deployment review artifact |
| 4_ood_and_figure/k7_sensitivity.json | 25,877 | `f6d60dec343251f4617f1e393b9b2e15826e43351f14d6419869d90388f6c56d` | Deployment review artifact |
| 4_ood_and_figure/ood_sciq_12tok_cap8_posfixed.json | 1,122 | `04aca06cf72f504e4fadada91e15bc14e739ced4c9d914ff96fbb2dedf425347` | PRIMARY 12-tok cap=8 K1-pos RTX 2050 SciQ OOD eval (AUROC=0.7191 [0.6876,0.7492], AURC=0.3849) |
| 4_ood_and_figure/ood_sciq_baselines.json | 3,077 | `456daf7e4b4fda92e4417e0db65944ef8800330719441925fb5bdafa75ad0376` | 8-token appendix: SciQ baselines |
| 4_ood_and_figure/ood_sciq_baselines_12tok.json | 3,100 | `8f3eab25db854f8a53665d6b70928c252847b5d4366ebd2bb03da02521714fe7` | 12-tok SciQ baselines (Mean/Max/First/Sum NLL, RTA 6-feat, Random) |
| 4_ood_and_figure/ood_sciq_baselines_smoke.json | 3,039 | `5df6d95d0f3eb01ec75963b5e0085e39b646f93b825d3ed76cd1eef5993159f9` | Deployment review artifact |
| 4_ood_and_figure/ood_sciq_smoke.json | 1,002 | `aa4fb040dfdb64d1d3972e6d4200647c15b30a481d4097b85545a1b5798e6e11` | Deployment review artifact |
| 4_ood_and_figure/ood_sciq_v1.json | 1,076 | `055431e0adf67fc0bfdd5cc3f2f49a26d1bae3687b96f1ef40bc1cab5f9e6e4f` | 8-token appendix: RTX 2050 SciQ OOD eval (AUROC=0.6013) |
| 4_ood_and_figure/ood_sciq_v2.json | 1,102 | `b3ed2fb80c3c374a1932edaf7f919342237c30b988c82654fb62a652021b7b80` | 12-tok uncapped pos+1 appendix: RTX 2050 SciQ OOD eval (AUROC=0.6845) |
| 4_ood_and_figure/ood_sciq_v3_12tok_cap8.json | 1,120 | `9e9209add78c019a0bd6330b5b2eab0ffc5b02e2784a81dbb53926ff72e999ff` | 12-tok cap=8 pos+1 appendix: RTX 2050 SciQ OOD eval (AUROC=0.6926) |
| 4_ood_and_figure/sciq_length_and_nll_12tok.json | 3,045 | `878c1e54d011471ab5f3324ec44f631508ac6220778031749fcfc08862532479` | 12-tok SciQ answer-length AUROC & Mean-NLL breakdown |
| 4_ood_and_figure/sciq_length_and_nll_8tok.json | 3,045 | `b6ef959aea4583200fd13386441dc5f265a7cbd95d563b426963d71199073a17` | 8-token appendix: SciQ answer-length AUROC & Mean-NLL breakdown |
| 4_ood_and_figure/sciq_ood_kaggle.json | 905 | `2bd97a2391c75e6932eb4520c4125d8a11cc434eb4e520c6485f5cfa50ff924f` | Deployment review artifact |
| 5_scripts_and_env/analyze_sciq_length_and_nll.py | 8,547 | `c653ed20f56c7d4358c4a6e4c3469c7a32d715ac5441c4d8e1278052126032c2` | Deployment review artifact |
| 5_scripts_and_env/deploy_phi2_detector.py | 15,502 | `93112347e4dc9d05c1dda3c691fdb02bb9700c295a69b0d56e28bfb847364dc2` | Deployment review artifact |
| 5_scripts_and_env/diff_generation_settings.py | 8,891 | `2aba78043ddde6b967a3cc50b74fb0c6d99fdb911d74ee484d7cbcb5f002a3dd` | Deployment review artifact |
| 5_scripts_and_env/document_splits_hash.py | 5,217 | `d265b02179fd7c5b826419af6c8ef9b5cff390ff0509dcb069ab2cc76d8df7c0` | Deployment review artifact |
| 5_scripts_and_env/extended_alignment_check.py | 28,444 | `0d3b68836509f49c3c841d9fa9cdfcd60df239b19f3fd5301c8640f81ecdac46` | Deployment review artifact |
| 5_scripts_and_env/fit_deployment_probe.py | 8,942 | `d9805053d566aa227e231615b055e065b34ff53a26a907b645dee4fccb8e7d9c` | Deployment review artifact |
| 5_scripts_and_env/k7_local_measure.py | 5,370 | `37072577f71d7747cddd320e96fd33506602f9922e4cc63b2ca49a66d7a66137` | Deployment review artifact |
| 5_scripts_and_env/k7_sensitivity.py | 14,187 | `5519594371dafb8c2ce6f4d0bbb2668579e10372ebddea48b27d099a4b2c2487` | Deployment review artifact |
| 5_scripts_and_env/k7b_ood_runner.py | 9,893 | `c74c1c4b193f155f1ecdabec191d52f6a646c495d5045953fae5f90759066dd4` | Deployment review artifact |
| 5_scripts_and_env/measure_latency.py | 11,182 | `05c167bc44ac498c9960011489aae9a887c3e7894d302cc63d9ced6e3f2479c3` | Deployment review artifact |
| 5_scripts_and_env/measure_latency_controlled.py | 16,328 | `3cff2429320d9e2e8512683263d9b8d1c7cb0109d80e84e4001ffcd3c811532f` | Deployment review artifact |
| 5_scripts_and_env/ood_eval.py | 10,188 | `cd342c2e6b469d5ffad38675a515555d32544d0540ad4126e676c786b5aa7ed5` | Deployment review artifact |
| 5_scripts_and_env/ood_sciq_baselines.py | 17,387 | `5d829137621389e8ce118f791caf69760a6324f7eff1562e9025b4053d8ca2a4` | Deployment review artifact |
| 5_scripts_and_env/paired_auroc_diffs.py | 7,562 | `c6bc87fff3ab752a1e19f61e616b96d8204017ec11a1d094dbe6a7401a6eaee6` | Deployment review artifact |
| 5_scripts_and_env/pip_freeze_filtered.txt | 169 | `c679e9a4dfcd92f508d9f24153c7a57f78330fda00d1e8c96ba4859d4674a587` | Deployment review artifact |
| 5_scripts_and_env/pip_freeze_full.txt | 3,457 | `2eaddb24fa5f9f3617b5524d99c7e179bffd52938b0c58dd35882223f7ad42c8` | Deployment review artifact |
| 5_scripts_and_env/plot_cost_vs_auroc.py | 17,939 | `b9f3ca80e0b3511f106188f89a129034c290ebdef7399dd87cf6970212e5ac3a` | Deployment review artifact |
| 5_scripts_and_env/plot_cost_vs_auroc_v2.py | 14,075 | `e9bbe42d95acbe5c830b670afd325334d3c59767764adf4b523df260f765f4f9` | Deployment review artifact |
| 5_scripts_and_env/plot_cost_vs_auroc_v3.py | 11,634 | `04fc7bed0b6f92718e6242032ba5fece0315fbf09e2dfb0a106e83e3b6f4ce9e` | Deployment review artifact |
| 5_scripts_and_env/plot_cost_vs_auroc_v4.py | 13,312 | `1d8ea6c29a6e7939f97d54aa9607a17872e8c8e9a78efe623b1965e5745e5d91` | Deployment review artifact |
| 5_scripts_and_env/plot_cost_vs_auroc_v5.py | 11,874 | `93045f5198f77f5190c623fe7ad4d7f2206bcf128424d329a95c909e7ca4e582` | Deployment review artifact |
| 5_scripts_and_env/position_offset_diagnostic.py | 12,006 | `fce637313881391061b15351eb2523e1007dbe06328dc38543abbd256d116ec1` | Deployment review artifact |
| 5_scripts_and_env/recompute_variantb.py | 9,208 | `3fef2ca5405dd76a65c21e43d088afe995aef8bd4762b76159a8c7e64d9dbae4` | Deployment review artifact |
| 5_scripts_and_env/reproduce_auroc.py | 16,007 | `1c14cacf5d69359ea5faafd998192a542cfd975aebeb1cab0547d9cce4787415` | Deployment review artifact |
| 5_scripts_and_env/run_final_part1_k9_extended_c.py | 22,131 | `024098b651496918a3bd5b52af5abe07e31664c0353cd4fc1cc0693811d72bdf` | Deployment review artifact |
| 5_scripts_and_env/system_environment_v2.json | 342 | `332da8bbdefb5013ab552657bf630b655774bbb5dce54c7a745ce4b4f1d21d2b` | Recorded system CPU model name (AMD Ryzen 7 5800HS) and Windows power plan |
| 6_reference/final_protocol_report_v2.md | 45,084 | `3b801c5691ff7dac5f4c23b64183ad08e57351d2266646b0e5c410df06b65175` | Deployment review artifact |
| 6_reference/final_protocol_report_v3.md | 63,389 | `ce6b25497b191be263747615b695e9b3f44be8d88cdb73fdf9ff53872cc6fe93` | Deployment review artifact |
| 6_reference/k5b-rta.log | 8,341 | `1500121c869f7c5d4e63665e47752c5f569166919ec0e67fa7e422f7ef23ccd5` | Deployment review artifact |
| 6_reference/k5b_heldout_predictions.json | 76,928 | `40d323211c5206dab514bc14ee4eb89baf45553566b2b98b7839b23a84537676` | Deployment review artifact |
| 6_reference/k5b_oof_predictions.json | 398,335 | `c0d6c141a5a1e50f69e991295783b51d6e4d8fdce5df1f2dc6f71b5129effbdf` | Deployment review artifact |
| 6_reference/nested_cv_results_k5b.json | 1,179 | `7ac7aa2217985bf5990d804f287d837d721518dc9d99fe8d21a0217e74207496` | Deployment review artifact |
| 6_reference/splits.json | 435,097 | `4aedd897091bbf32a794a60be11372c19b9b70f69479aa5fdb28ba255341ee8e` | Deployment review artifact |
| 7_fix_logs/task4_k7_sensitivity_100q.log | 2,729 | `c862f12b6526f198a75615f122407fe1d3da54d22e9210c7139adffeac0e4b98` | Deployment review artifact |
| 7_fix_logs/task5_extended_alignment.log | 6,152 | `f42d3426af56875cbf7f5078f4475eecc30f52ab13d02a31f9babffc43340797` | Deployment review artifact |
| 7_fix_logs/task6_k9_extended_c.log | 1,810 | `7e336817c9d77bf2e8b0604cccc43d241418bf7eb476f923212215bee645f213` | Deployment review artifact |
| 7_fix_logs/task8_ood_sciq_baselines.log | 3,118 | `d8246a3eb195d588629ab8133e1f54c1d6b1f3329b553a2091a441b874f9c9a3` | Deployment review artifact |
| 8_logs/extended_alignment_12tok_cap8.log | 14,608 | `db13670bec233a3c035be2b8541b245470982958f4a01f65d754e622bd65ff5d` | Deployment review artifact |
| 8_logs/extended_alignment_12tok_cap8_posfixed.log | 9,360 | `2db417e4ae4a6e0b4a7b7bac6e9e54598bc1c047bca976e11fd0bb96832d0de1` | Deployment review artifact |
| 8_logs/extended_alignment_12tok_tau.log | 6,672 | `ece01d470de528a29f30560d6ff06d2a334a64b5d75a4d05b7c545790266b63e` | Deployment review artifact |
| 8_logs/extended_alignment_stored_ids.log | 6,396 | `736a77bce681c9d4366ca39a3ed6e04cc946777c5d83f09ddb1a49d25a8019b3` | Deployment review artifact |
| 8_logs/k7_sensitivity_containment.log | 686 | `729ee66ca9159d7415f3b8f6d3f43184c17532397882891a6c5d3065c9c68bf5` | Deployment review artifact |
| 8_logs/measure_latency_12tok.log | 18,899 | `b48111e39822d4045edd951501805116c4ca2a91be3bdd09fdd75e5168f77337` | Deployment review artifact |
| 8_logs/measure_latency_12tok_cap8.log | 18,909 | `184014cab1813a6da0b7ad2128e58fafaab1f85e1097488fc690f86f60d888fa` | Deployment review artifact |
| 8_logs/measure_latency_controlled_v4.log | 11,022 | `dcbabd5856ed5102752618ca41b402cc3bab2cdb0449149053f1392f74ef47f1` | Deployment review artifact |
| 8_logs/ood_eval_12tok.log | 3,129 | `8d80db831359ec245138cdc175d5fb4e806a791c43ff4c6dcc267304ffbd1e78` | Deployment review artifact |
| 8_logs/ood_eval_12tok_cap8.log | 3,157 | `4afae304bd257adceca022b17675270bc6f4164c460132ec65a40517f24c862a` | Deployment review artifact |
| 8_logs/ood_eval_12tok_cap8_posfixed.log | 6,964 | `b2545050463a2f1f99880d9abf744ececc621463df1dda2c66fefbdfb36817fa` | Deployment review artifact |
| 8_logs/ood_sciq_baselines_12tok.log | 3,134 | `8a5c88d6746f64f98987666aa0a94732887c746db407092d51a985986c933362` | Deployment review artifact |
| 8_logs/paired_auroc_diffs.log | 4,684 | `46b5ed2bd55512d30a2d5eb77210e1eea927b7c4653615318709391b882e426a` | Deployment review artifact |
| 8_logs/plot_cost_vs_auroc_v3.log | 712 | `3e69e50e4550f07a1a89e81ac07a11f4e76e78dfa46dea210bcd475d95d4e5ea` | Deployment review artifact |
| 8_logs/plot_cost_vs_auroc_v4.log | 1,442 | `f7768a83fa49ef4e27649432fb3b269a312705ad03f6e083bfb832f17310f4ac` | Deployment review artifact |
| 8_logs/plot_cost_vs_auroc_v5.log | 524 | `e5734c55383c25d2c396c741ec66b7418a83b4de7eb2c7ae7b8ca5a6ce425ddc` | Deployment review artifact |
| 8_logs/position_offset_diagnostic.log | 10,306 | `126f3008f6ef3a2c8b60e24f985d69429bc90fc63af0d5f5f725eac2bda724d4` | Deployment review artifact |
| 8_logs/reproduce_auroc_variantb_12tok.log | 2,944 | `5a3cb7e254cdbd64109cd774c82aaf2f39d89dceb9135267ed2024efca1c0dc7` | Deployment review artifact |
| 8_logs/reproduce_auroc_variantb_12tok_cap8.log | 3,023 | `e8e03e79685f3bfa42870accc84a2a5b794d30511766729bc14125f05f9a0037` | Deployment review artifact |
| 8_logs/reproduce_auroc_variantb_12tok_cap8_posfixed.log | 6,700 | `c5d1bc948df2dc8c285049588107ff69a5267e8901db8bee2328c85645e5bb08` | Deployment review artifact |
| 8_logs/sciq_length_and_nll_12tok.log | 1,536 | `4c6f0daa15e270172e1dd18951c4bf7a4e567107681668ac09d1ec66e8b2b2b1` | Deployment review artifact |
| 8_logs/sciq_length_and_nll_8tok.log | 1,534 | `5544410c1fc1e3b142b69bb306dfacf03eb6c80a669c848b1f451d7536e41175` | Deployment review artifact |
| PACKAGE_CHECK.md | 11,569 | `225997bddadeaa3207f9bfc3f7ed6472e1a2236e189028c0a03bb10fdd1886d7` | Deployment review artifact |

Total files (excluding MANIFEST.md): 140 (7.93 MB uncompressed)
