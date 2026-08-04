# 论文代码说明（中文）

本仓库从实验目录 `new/mappo_zero` 中提取论文主线代码，保留双角色 actor、双角色
centralized critic、CTDE/MAPPO、EMA 标准化零和奖励、最终 robustness evaluator 和三 seed
结果。15 GB 训练日志、4.3 GB 视频、中间权重及缓存均未进入 Git 历史。

最终参数见 [`configs/paper_final.yaml`](configs/paper_final.yaml)，训练与评估入口分别是：

```bash
bash scripts/train_paper_3seed.sh
bash scripts/eval_paper_3seed.sh
```

论文 checkpoint 和六份 scalar history 放在 GitHub Release 附件中。原始 robustness 数据位于
`paper_results/robustness/robustness_eval.csv`。

当前仍有三个必须公开说明的问题：论文 T90 无法由保留数据复现；nominal reward ratio 的
seed-2 baseline 配对有误；command-change episode length 的原始 sample std 是 96.4，而非
论文中的 45.1。完整说明见 [`docs/REPRODUCIBILITY_NOTES.md`](docs/REPRODUCIBILITY_NOTES.md)。

当前还缺失上游所引用的 Go2 assets/dependencies 专用许可证文件，因此在确认资源许可前，
建议保持 GitHub 仓库为 private。

