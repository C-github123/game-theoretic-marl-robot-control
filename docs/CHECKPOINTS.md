# Canonical checkpoint manifest

The six `model_3000.pt` files are distributed in the `paper-checkpoints-3seed.tar.gz` GitHub
Release artifact, not in Git history. Extract the archive at the repository root before running
`scripts/eval_paper_3seed.sh`.

| Method/seed | Relative path | SHA-256 |
|---|---|---|
| Cooperative s1 | `logs/rough_go2_mappo_main3seed/May22_14-24-57_baseline_s1_3000/model_3000.pt` | `78ba1583895275acc987c57ca2baee51d43c312d64b7748e4c100548b6fca6a3` |
| Ours s1 | `logs/rough_go2_mappo_main3seed/May22_16-04-19_zero_sum_q0015_s1_3000/model_3000.pt` | `23acd0e96f6fddd8f5f52d5480b4ddd36d7707266a5bfbec17251aa1342c3dbc` |
| Cooperative s2 | `logs/rough_go2_mappo_main3seed_fixed/May23_18-28-50_baseline_s2_3000/model_3000.pt` | `d209018519f98bf5d6fd6fa5eea57a2d931acecbc103c2be8922959959216a57` |
| Ours s2 | `logs/rough_go2_mappo_main3seed_fixed/May23_19-52-14_zero_sum_q0015_s2_3000/model_3000.pt` | `75eb0538fc915a3bdc012bf87066850286fe661e780640f417c3a8d856caa8e3` |
| Cooperative s3 | `logs/rough_go2_mappo_main3seed_fixed/May23_21-04-32_baseline_s3_3000/model_3000.pt` | `833bcd95d38d92b006f0edd6b77cd98bdd431bc837bb4b9e328c95fcdc2b6f08` |
| Ours s3 | `logs/rough_go2_mappo_main3seed_fixed/May23_22-05-04_zero_sum_q0015_s3_3000/model_3000.pt` | `0c22159ffabca993d689514402b066439d41cab55aea036a5bf184456464766e` |

Checkpoint metadata contains the model state, three optimizer states and `iter=3000`. It does not
contain the resolved configuration, source commit, or the two reward EMA states.

Release archive checksums:

```text
cf9ce7237a790151a08766e57c6e20e29f63b7ac26b9d9146b3d3d277115cd72  paper-checkpoints-3seed.tar.gz
bc91da523b816048b66bc8c27232dd42da6318548737d5fd3e97163b71079d00  paper-scalars-3seed.tar.gz
```
