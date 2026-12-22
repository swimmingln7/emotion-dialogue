# 三天任务书｜困难样本上，DPO 比继续 SFT 更有效吗？

目标是在相同的原始 SFT 适配器上，用同一批困难样本分别继续 SFT 和进行 DPO，比较情绪分类与画像提取。预算为单张 RTX 4090 24 GB、三个自然日。先留出约 8～12 个 GPU 小时，视实测调整，含排错余量，不含模型下载。第一天有明确退出条件。暂不做 GRPO、共情质量优化或官方镜像提交。

## 交付与验收

- [ ] 留存困难样本来源、抽样种子、审核记录、最终偏好对数量和文件哈希。
- [ ] 两组分别从原始 full_all SFT 权重启动。通过 10 对试训、保存和 3 条重载生成检查。
- [ ] 每组在同一批 2,354 个公开验证 ID 上完成推理。记录原始结构合规率、情绪 Accuracy、16 类 Macro F1 和三类画像 Micro F1。
- [ ] 至少分析 5 个改对、5 个改错的案例。若不足，列出全部。给出结论、限制与实际耗时。无提升也保留实验。

本包独立于旧 pilot3d 倾听意图实验。已包含 SFT Adapter、归档提示词、训练候选、完整公开验证集、历史预测和评估脚本。**不含 4B 底座和 GPU 环境。** 仅在有权处理赛题数据的私有实例使用。请勿公开原始数据、权重或包含对话的日志。

## Day 1｜确认云端环境，找出值得训练的错误

### 1. 本地到云端

在咪咕仝学平台进入原训练实例，或使用同样能访问 CUDA 的 Linux PyTorch 镜像。建议至少预留 25 GB 可用磁盘。将 dpo3_cloud.tar.gz 上传至 /root。新开终端执行下方命令。已有 /root/dpo3 时直接进入原目录继续，勿重复解压覆盖实验记录。

~~~bash
cd /root
tar --keep-old-files -xzf dpo3_cloud.tar.gz
cd /root/dpo3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate conda_env
nvidia-smi
df -h .
python -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.is_bf16_supported())'
python run.py report
~~~

原训练环境使用 conda_env。新镜像若没有该环境，选择已带 CUDA PyTorch 的环境，最后两个布尔值都应为 True。原环境不必重装。缺依赖时在独立实验环境执行 python -m pip install -r requirements-cloud-train.txt。该文件不含 PyTorch。实验代码使用 PyTorch、PEFT 和 Transformers 实现 DPO，不依赖 TRL。

report 应显示 base 29.014%、full_all 74.342% 的情绪准确率，以及 1,148 条改对、81 条改错。此步骤只核验历史预测，不代表新训练成功。

### 2. 选择一种底座准备方式

**原实例仍有模型**，优先复用。首次创建链接，之后只跑 check。

~~~bash
cd /root/dpo3
ln -s /root/work_cloud/models/qwen3_4b_base base
python run.py check
~~~

**新实例没有模型**，跳过上面的链接命令。联网可用时下载归档指定的 Qwen/Qwen3-4B-Instruct-2507 固定版本，随后校验权重、配置和分词器。

~~~bash
cd /root/dpo3
python run.py download
~~~

须看到 BASE OK。下载受限时可从原实例复制完整 qwen3_4b_base 目录（含 model_manifest.json）作为 base，再执行 check。不要用 1.5B 本地模型或已经合并过 SFT 的模型替代。若 2 小时内仍无法得到可信底座，暂停租卡，不盲目换版本。

### 3. 生成困难样本

~~~bash
python run.py mine review
~~~

mine 对 1,600 个训练输入做贪心推理。按历史吞吐外推约 1.4 小时，实际以 logs/mine.log 为准。review 只读取训练预测。成功后产生 review.csv。中途断开可先查看 mine/status.json 和日志，应显示 completed 与 1600；若 mine 已成功而 review 失败，只需单独运行 python run.py review。

候选来自原训练集的去重映射，随机种子 42，按情绪轮流取样，每段对话最多一条，覆盖 16 类，2,048 token 内。训练候选与完整验证集的历史输入无精确重复。训练错误来自模型见过的样本，不代表泛化误差。

| 构造规则 | 正例 chosen | 负例 rejected |
|---|---|---|
| 情绪误判优先 | 官方目标，memory_refs 置空 | 仅将情绪改为 SFT 实际误判的标签 |
| 情绪正确但画像有误 | 同上 | 仅换为 SFT 预测画像，忽略数组排列差异 |

这属于由真实错误构造的合成偏好对。中文回复完全相同，不用于证明共情能力提升。排除结构不合规、达到生成上限及任一分支超长的样本。两种错误同时出现时只改情绪。

### 4. 审核并冻结训练对

下载 review.csv，按 field 查看。优先检查标签明显矛盾、两种标签都合理、历史信息不足和画像缺乏依据的样本。将不可靠行的 keep 改为 0，保留为 1。默认 1 只代表规则通过。时间有限时每类随机抽查至少 30 条，不足则全查，记录抽查数量和剔除理由。不要声称未查部分经人工标注。以 UTF-8 CSV 原列名保存，上传回 /root/dpo3/review.csv。只读 id 和 keep，勿改动 id。

~~~bash
python run.py lock
~~~

目标 200 条情绪加 100 条画像，哪类不足由另一类补足，总数最多 300 对。少于 80 对时脚本停止，这是三天预算的取舍。80～149 对按可行性试验报告。若某一类为零，只报告实际训练到的方向。禁止用公开验证答案补训练对。记录 pairs.jsonl 的 SHA256，不再修改。候选少时可只做错误分布分析，结束租卡。

## Day 2｜先小批量验收，再跑两组对照

~~~bash
cd /root/dpo3
python run.py smoke
~~~

两组各用前 10 对，梯度累积 8，分别完成两次更新。检查 logs/smoke.log 中的 loss、grad_norm、SAVED，以及 reload_sft 和 reload_dpo 两个目录内的 submission.jsonl。初始 DPO loss 应接近 ln(2) 即 0.693，首步梯度应非零、有限。3 条重载只验证接口，性能报告的 100 条延迟检查不适用。任何一组出现 NaN、零梯度或不能重载，都不要开始正式训练。

~~~bash
python run.py sft dpo
~~~

两组都重新加载 sft/，不会接着试训权重或对方的训练结果。run_sft 为继续 SFT，run_dpo 为 DPO。查看各自 training_metadata.json 中的 n、parent、data_sha256 和 peak_GiB。两组前 3 项应一致。保留 logs/ 下的日志。

| 项目 | 共同设置 |
|---|---|
| 底座与适配器 | Qwen3-4B-Instruct-2507，4bit NF4，BF16，复用 rank 8 LoRA |
| 预算 | 同样的样本顺序、1 epoch、微批 1、梯度累积 8、种子 42 |
| 优化器 | AdamW，常数学习率 5e-6，梯度裁剪 1，关闭 dropout |
| 继续 SFT | 只用 chosen，按样本平均答案 token 交叉熵 |
| DPO | beta 0.1，使用完整答案的序列对数概率和。更新前缓存初始 SFT 策略的正负对数概率差作为固定参考 |

DPO 对每对计算策略与参考之间的偏好差，采用负对数 sigmoid 损失。为节省显存，先无梯度计算系数，再逐分支反传，避免同时保留两份计算图。两组更新步数相同，计算量不同。不要直接比较两种训练 loss 的绝对大小。

## Day 3｜完整公开验证与复盘

建议第二天训练完成后就开始本步骤。用平台持久终端或 tmux，避免关闭页面终止进程。两组按历史记录估算共需约 4～5 小时，需预留额外时间。

~~~bash
cd /root/dpo3
python run.py val_sft val_dpo report
~~~

每组采用与归档一致的提示词、贪心解码、最多 1,200 个新 token、最大 batch 16、批次 32,768 token。每个目录检查 status.json 为 completed，local_metrics.json 中 samples 为 2354。若生成成功而算分失败，单独用 python run.py score_sft 或 python run.py score_dpo。最后 python run.py report。输出依次是情绪准确率、Macro F1、原始结构合规率、性格/兴趣/风格 Micro F1。fixed/regressed 相对于上一行，最后一组是 DPO 与继续 SFT 的逐题比较。两组都完成后 changed.jsonl 会列出情绪改对和改错的案例。

| 模型 | Accuracy | Macro F1 | 原始合规率 | 性格 F1 | 兴趣 F1 | 风格 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Base 历史 | 29.01% | 21.52% | 1.06% | 0.16% | 4.01% | 2.04% |
| 原 SFT 历史 | 74.34% | 64.53% | 99.49% | 28.08% | 37.29% | 27.83% |
| 继续 SFT | | | | | | |
| DPO | | | | | | |

以 DPO 相对于继续 SFT 的情绪 Macro F1 差值为主要比较，同时报告相对原始 SFT 的差值。查看各类别 support 和 F1、结构和画像是否回退。两个新组是同环境对照，前两行来自归档。若新旧环境有差异且卡时充足，另跑一次原 SFT 基线。公开验证集包含开发样本，不是官方隐藏测试成绩。单随机种子、小差异只作描述，不声称显著提升或证明共情改善。

归档后再关机，先确认下列文件存在。若有缺失，按实际完成阶段选择文件。

~~~bash
tar -czf ../dpo3_results.tar.gz logs changed.jsonl review.csv pairs.jsonl run_sft run_dpo val_sft val_dpo mine/status.json mine/submission.jsonl mine/raw_outputs.jsonl experiment.py run.py
tar -tzf ../dpo3_results.tar.gz | head
~~~

下载 /root/dpo3_results.tar.gz 到本地，确认能解压再释放实例。避免把含原始数据的归档直接发到公开代码仓库。

## 故障与停止条件

- 输出目录已存在时，先看 status.json。已完成的步骤不重复执行。中断的目录改名留档后仅重跑该阶段。训练无断点恢复，重新从 sft 启动。smoke 重试前归档 test_sft、test_dpo、reload_sft、reload_dpo 中已存在的目录。
- 生成 OOM 会自动缩批。单条仍失败先看 nvidia-smi，确认有空闲显存。训练微批已为 1，增加梯度累积不能降低单条峰值。试训排错超过两小时就停止，不牺牲完整验证来赶工。
- 时间不足时优先保留成对比较。若只完成训练或试跑，简历只写实际跑通的部分。可写“基于 SFT 真实误判构建 N 对结构化偏好样本，设计等更新步数的继续 SFT 与 DPO 对照，在 2,354 条公开验证样本上评估情绪与画像指标”。仅在全部完成后使用，并把 N 替换成实际数量。

## 本地已做的检查

在项目根目录用 build_dpo3.py 生成独立实验包的数据和原始代码副本。无需重新构建。云端解压后可以执行 python test_local.py 检查样本、分词、配对与小模型梯度。CPU 自检不覆盖 4B 权重加载、GPU 显存和实际训练收益。遇到问题时保留运行命令、日志末尾 30 行和显卡状态，避免传出令牌或私有对话。
