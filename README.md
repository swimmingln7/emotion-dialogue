# 数字人情感对话模型

根据对话历史生成陪伴回复、16 类情绪标签及性格、兴趣、表达风格三类用户画像。项目包含 Qwen2.5-1.5B 本地调试、Qwen3-4B-Instruct-2507 云端 QLoRA 微调，以及困难样本上的继续 SFT 与 DPO 对照实验。

## 实验结果

在 900 段公开验证对话的 2,354 个预测点上，原 SFT 的情绪准确率最高。继续 SFT 的 Macro F1 略高。DPO 改善了三类画像的 Micro F1，同时降低了情绪识别准确率。实验没有直接衡量回复的共情质量。

| 模型 | 情绪准确率 | 情绪 Macro F1 | 性格 F1 | 兴趣 F1 | 风格 F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基础模型 | 29.01% | 21.52% | 0.16% | 4.01% | 2.04% |
| 原 SFT | 74.34% | 64.53% | 28.08% | 37.29% | 27.83% |
| 继续 SFT | 73.92% | 65.11% | 25.90% | 34.44% | 31.24% |
| DPO | 62.66% | 59.80% | 32.24% | 50.99% | 36.69% |

[实验设计与结论](experiment_records/dpo3_final/情感对话后训练实验报告.md) · [分类指标与配对区间](experiment_records/dpo3_final/分析结果/)

## 代码导航

| 想做什么 | 从哪里开始 |
| --- | --- |
| 理解输入输出、推理和提交格式 | [推理说明](participant/README.md)、[数据结构](训练-验证-数据集/) |
| 在 RTX 3060 上调试训练 | [本地操作手册](LOCAL_TRAINING.md)、local3060/、configs3060/、deploy/ |
| 在 RTX 4090 上训练 4B 模型 | [云端操作手册](cloud/CLOUD_TRAINING.md)、cloud/cloud_train/、cloud/scripts/ |
| 比较继续 SFT 和 DPO | [实验流程](dpo3/README.md)、[损失函数与训练](dpo3/experiment.py) |
| 查看早期倾听意图实验 | [试验设计](pilot3d/README.md) |

本地、云端、DPO 各自保留对应的推理入口。云端脚本设置了确定性环境，DPO 从原 SFT 元数据读取提示词。请在各自的工作目录执行命令。两份 submission/技术报告.md 是训练阶段的模板，最终对照结果见上方实验报告。

## 从仓库开始

无需模型和数据即可用 Python 3.11 检查源码语法。

~~~bash
python -m compileall -q local3060 deploy participant cloud dpo3 pilot3d experiment_records build_dpo3.py
~~~

训练和复现实验需要自行取得授权数据。仓库不分发对话、审核表、模型权重、逐条预测、训练日志和历史压缩包。历史手册中的打包、解压与校验命令仅适用于持有对应归档的环境。

- **本地训练**  在训练-验证-数据集/train/ 和 val/ 下分别放入 train_public.jsonl 和 val_public.jsonl，在根目录放入 test_inference_data.jsonl。按本地手册安装依赖，先执行 python -m local3060.check_env。
- **云端训练**  将含 Schema 和数据的整个训练-验证-数据集目录及样例放到 cloud/ 下。在 Linux 上以 cloud/ 为工作目录。scripts/verify_upload.py 只校验原上传包，克隆源码后跳过此步。
- **DPO 检查**  将原实验的 data/ 和 sft/ 目录放入 dpo3/，在配好 PyTorch 和 Transformers 的环境中进入 dpo3/，执行 python test_local.py。重新构建数据时，build_dpo3.py 还依赖原 submission/AI*ln7/evidence/report_records/ 及 cloud_downloads/full_all_adapter.tar.gz，会重新生成部分实验源码，建议在独立副本中运行。
- **复算指标**  在 experiment_records/dpo3_final/ 放入 dpo3_final_experiment.tar.gz 与 val_groups.json，安装 NumPy 后运行 python experiment_records/dpo3_final/analyze.py。脚本会校验归档摘要并重算汇总表和配对区间。

API 密钥通过环境变量 EVALUATION_API_KEY 提供。推送前请确认赛题代码与资料的授权范围。
