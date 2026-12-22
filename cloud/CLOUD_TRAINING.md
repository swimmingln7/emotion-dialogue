# 单张 RTX 4090 云端训练、成果下载与咪咕镜像提交教程

编写日期为 2026 年 11 月 8 日，北京时间。

本教程面向准备在新项目中自行编写代码的参赛者。主线采用咪咕仝学、单张 RTX 4090 24GB、Qwen3-4B-Instruct-2507 和 4bit QLoRA，按环境准备、数据处理、基线、训练、验证、导出、备份与镜像提交逐步操作。

仓库中的 cloud/ 对应教程里的 /root 工程目录。脚本与配置已随仓库提供，历史上传包、平台环境、数据及训练产物需自行准备。下文保留原实验的操作步骤，正式比赛要求以当前专项通知为准。

## 1 先明确目标、资源和当前提交窗口

你已经在 RTX 3060 Laptop 上完成过 1.5B 模型、100 条数据、1 epoch 的微调，并比较了同一批 20 条验证样本。下一阶段将训练、验证与部署迁到云端，保留完整运行记录。

本教程的默认选择如下。

| 项目 | 默认选择 | 选择理由 |
|---|---|---|
| 开发平台 | 咪咕仝学 | 可以从实例进入大赛镜像上传流程 |
| GPU | 单张 RTX 4090，24GB | 适合先进行 4B 模型 QLoRA 实验 |
| 主机内存 | 优先选择 32GB 或更多 | 下载、模型加载、导出和数据处理需要 CPU 内存 |
| 工作磁盘 | 优先预留约 60～100GB 可用空间 | 基础权重、导出权重、依赖、缓存和备份会同时占用空间 |
| 基础模型 | Qwen/Qwen3-4B-Instruct-2507 | 4B 指令模型，适合结构化对话任务的首轮云端尝试 |
| 训练方式 | 4bit NF4 QLoRA | 降低训练显存需求 |
| 训练起点 | 100 条流程确认，再做 2,000 条实验 | 用实际显存、耗时和验证结果决定扩大规模 |
| 提交方式 | 基于指定基础镜像构建，在咪咕上传大赛镜像 | 与已核读的初赛交付流程对应 |

Qwen3-4B-Instruct-2507 本次采用的固定 revision 为 `cdbee75f17c01a7cc42f958dc650907174af0554`，模型许可证为 Apache-2.0。新项目下载时保存来源、准确 revision、许可证和文件清单。[官方模型仓库](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

开始产生云端费用前，先在账号中确认报名与当前提交窗口、数字人指定基础镜像、可用卡时、实例与镜像存储计费、停机后的文件保留规则。此前记录的初赛截止时间为 2026 年 10 月 20 日 23:59，当前是否存在延期、补交或其他阶段的入口需要查看最新通知。

数字人正式评测资源、时限、指标权重和允许的工程改动范围，按专项规则确认。单卡 4090 在这里是开发方案，正式评测硬件需要另行核对。[赛事技术赛道细则](https://ai.migudm.cn/interactive/rules/AI%E6%8A%80%E6%9C%AF%E8%B5%9B%E9%81%93%E5%8F%82%E8%B5%9B%E7%BB%86%E5%88%99.html)

## 2 先理解三个最终产物

| 产物 | 包含什么 | 保存或使用方式 |
|---|---|---|
| 训练成果备份 | adapter、可选检查点、配置、代码、数据清单、日志和验证结果 | 下载到本地，并验证 SHA256 |
| 完整推理模型 | 原始基础模型与选定 adapter 合并后的权重，以及 tokenizer 和配置 | 放到云端 /root/participant/model |
| 正式参赛镜像 | 模型、程序、依赖、启动入口、配置和专家材料包 | 按咪咕平台流程上传并正式提交 |

QLoRA 保存的 adapter 需要匹配训练时的基础模型。备份时记录基础模型的准确 revision，后续才能正确重新加载与合并。

最终专家材料包放在镜像 `/root` 下，队名为 ln7 时使用以下名称。

```text
AI技术赛道-数字人综合情感对话模型-ln7.zip
```

材料需要包含技术方案、实验设计与报告、训练日志和调优过程。实际队名变化时替换名称中的 ln7。原始 README 只规定命名和存放要求，具体压缩格式与平台字段还需要核对当前提交说明。

## 3 后续新项目应该创建什么结构

建议新项目在云端以 `/root` 为工程根目录。上传的是下面各目录和文件，使比赛入口实际位于 `/root/participant/start.sh`。如果先在 `/root/my_project` 开发，交付时需要把入口、模型、配置和运行依赖按官方路径重新部署并验收。

```text
/root/
├── participant/                              官方推理工程
│   ├── start.sh                              固定入口，接收两个位置参数
│   ├── run_inference.py                      官方推理与结果整理程序
│   ├── requirements.txt
│   ├── configs/inference_config.json
│   ├── templates/
│   └── model/                                最终导出后生成完整模型
├── cloud_train/                              新项目需要编写的 Python 包
│   ├── __init__.py
│   ├── common.py
│   ├── check_env.py
│   ├── download_model.py
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── export_model.py
│   ├── check_submission.py
│   ├── configure_inference.py
│   ├── package_report.py
│   └── package_backup.py
├── configs/cloud_4b_qlora.json
├── requirements-cloud-train.txt
├── requirements-cloud-inference.txt
├── 训练-验证-数据集/                           官方原始数据
├── test_inference_data.jsonl                  官方3条调试样例
├── work_cloud/
│   ├── models/qwen3_4b_base/
│   ├── data/prepared/
│   ├── runs/
│   ├── results/
│   ├── release/
│   └── cache/
├── artifacts/
│   ├── environment/
│   ├── logs/
│   ├── backups/
│   └── submission_receipts/
└── submission/技术报告.md
```

`work_cloud` 与 `artifacts` 在程序运行时生成。模型目录开始可以使用空占位文件，导出程序只有在目标为空或只有占位文件时才发布新模型，已有模型使用新版本目录保留。

以下代码职责需要在新项目中落实。

| 模块 | 应实现的职责 | 本教程使用的接口 |
|---|---|---|
| common.py | 工程根目录解析、JSONL、hash、官方 prompt、模型身份 | 被其他模块调用 |
| check_env.py | CUDA、精度、量化、反向传播和内存检查 | --output、--model、--training-smoke |
| download_model.py | 固定 revision 下载、续传和文件完整性清单 | --model-id、--revision、--output |
| prepare_data.py | 数据校验、去重、监督掩码、固定划分和不同规模训练清单 | --raw-root、--model、--max-length、--seed、--output |
| train.py | QLoRA、Trainer、检查点、恢复、计时、状态与日志 | --config、--data、--output、--epochs、--max-steps、--save-steps、--resume-from-checkpoint |
| evaluate.py | 生成与指标分开执行，保存原始输出 | generate、metrics 两个子命令 |
| export_model.py | 读取同 revision 基础模型与 adapter，合并独立模型 | --base、--adapter、--output、--dtype |
| check_submission.py | ID、条数、字段、Schema、耗时记录与文件 hash | --inputs、--results、--sample-compat、--require-performance-complete |
| configure_inference.py | 填写推理模型路径、实际硬件、后端与性能轮数 | --hardware-label |
| package_report.py | 汇集真实材料，生成专家评审 ZIP | --run、--data、--results、--report、--team、--output |
| package_backup.py | 制作可恢复备份、清单和校验值 | --run、--data、--results、--report、--output、可选 --include-checkpoints |

所有模块的相对路径按工程根目录解析。数据、训练、评估和导出默认拒绝覆盖已有成果。中断恢复需要显式指定完整检查点，同一训练目录同时只允许一个写入进程。

## 4 创建云端实例并进入 Linux

在咪咕仝学创建单张 4090 实例，选择赛方当前指定的数字人基础镜像，记录实例名称、ID、机房、GPU、基础镜像名称与版本。平台界面、可选镜像和计费项目以实际账号为准。[咪咕仝学](https://aigpu.migu.cn/home)

通过平台终端或实例提供的 SSH 入口进入环境，先执行系统检查。

```bash
pwd
ls -la /root
nvidia-smi
df -h /root
free -h
python --version
command -v conda
```

检查 GPU 是否为预期的 4090、可见数量是否为1、显存是否约24GB，以及 `/root` 的可用磁盘容量。镜像保存是否包含某个挂载目录，要查看平台说明。交付所需文件应位于平台确认会进入镜像的文件系统内。

云端项目安装的是 Linux 版本依赖，按云端 Python、CUDA 和基础镜像重新配置。Windows 本地环境的 lock 文件可以作为版本参考。

后续 Bash 命令中的 `/root` 均指云端目录。PowerShell 中的 `D:\...` 路径用于本地操作，上传时根据文件内容维持工程结构。

## 5 准备固定的 conda_env 和依赖

官方启动脚本约定激活 `conda_env`。先查询现有环境。

```bash
conda info --envs
conda info --base
```

当 conda 命令可用但当前 shell 尚未初始化时，可以执行以下命令。

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate conda_env
```

如果 conda 命令本身不可用，先通过平台的环境说明确定安装位置，再 source 实际的 `etc/profile.d/conda.sh`。记录这一绝对位置，供非交互启动和镜像恢复使用。

如果 `conda_env` 尚不存在，根据基础镜像提供的方式创建。在当前 base 已经能够使用 CUDA、且平台允许克隆时，可选择以下方式。

```bash
conda create -n conda_env --clone base
conda activate conda_env
```

环境克隆会增加磁盘占用，完成后检查 `df -h /root`。实际基础环境名称和可用版本以实例为准。Python 3.11 或 3.12 可作为本方案候选环境，所有阶段保存实际版本。

在激活的 `conda_env` 中检查 PyTorch。

```bash
which python
python --version
python -c 'import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

优先复用基础镜像中 CUDA 已可用的 PyTorch。需要重新安装时，按驱动和 Python 选择 PyTorch 官方支持的 Linux CUDA wheel，并记录安装命令。先确认兼容组合，再开始长训练。[PyTorch 官方安装版本列表](https://pytorch.org/get-started/previous-versions/)

新项目的 `requirements-cloud-train.txt` 可从以下候选版本组合起步。后续编码时创建该文件，安装后实际验证。

```text
transformers==4.56.2
accelerate==1.10.1
peft==0.17.1
bitsandbytes==0.47.0
huggingface-hub==0.34.4
safetensors>=0.6.2,<0.7
numpy>=1.26,<3
jsonschema>=4.23,<5
psutil>=6,<8
```

`requirements-cloud-inference.txt` 收录最终推理所需的已验证依赖。合并完整模型后的 Transformers 推理可使用较小依赖集合，实际安装版本仍需随镜像保存。

```bash
cd /root
python -m pip install -r requirements-cloud-train.txt
python -m pip check
mkdir -p artifacts/environment artifacts/logs
python -m pip freeze > artifacts/environment/requirements-cloud.lock.txt
nvidia-smi > artifacts/environment/nvidia-smi.txt
```

## 6 每个新终端先设置会话环境

云端使用 Linux UTF-8 环境，项目文件显式按 UTF-8 读写。以下设置在启动 Python 前执行。

```bash
cd /root
set -o pipefail
export PYTHONHASHSEED=0
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export HF_HOME=/root/work_cloud/cache/huggingface
export PIP_CACHE_DIR=/root/work_cloud/cache/pip
mkdir -p work_cloud/cache artifacts/environment artifacts/logs
```

官方提示词的情绪枚举来自 Python set，`PYTHONHASHSEED=0` 用于稳定顺序。训练数据中保存格式化后的实际 prompt 与 hash，推理时比较，及时发现版本、模板或枚举顺序差异。

Linux 的 UTF-8 设置按本节执行。此前 Windows 下遇到的 bitsandbytes 子进程中文解码问题，有对应的 Windows 本地编码处理，迁到 Linux 后按实际系统环境配置。

在新项目完成 `check_env.py` 后记录环境。

```bash
python -m cloud_train.check_env --output artifacts/environment/environment.json
```

这个模块应核对 CUDA、实际 GPU、BF16 支持、系统内存、空闲显存和软件版本。模型下载完成后，再由你执行一次带反向传播的检查。

## 7 下载4B模型并检查完整性

新项目的下载模块应支持完整40位 revision，记录下载请求，允许相同请求中断续传，并拒绝把其他模型混入同一目录。

```bash
python -m cloud_train.download_model \
  --model-id Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output work_cloud/models/qwen3_4b_base
```

下载结果需要包含完整权重及分片索引、config.json、tokenizer 配置与文件、chat template、generation_config 和许可证。文件清单记录各文件的字节数与 SHA256。程序只有在所有必需文件完成并写出 model_manifest.json 后才显示成功。

4B 模型的 BF16/FP16 权重大约8GB量级，实际大小以仓库文件为准。最终独立导出的权重还会占用一份空间，加上环境、缓存和其他成果，需要按实际容量规划镜像。

遇到网络重置、SSL 或代理错误时，保留已完成文件，修复连接后重新执行同一下载请求。进度条达到100%后，仍以整个脚本的完成状态和文件清单为准。此前本地出现过权重已下载、config.json 缺失的情况，这类缺失会阻止加载。

基础模型准备好后执行一次量化训练检查。

```bash
python -m cloud_train.check_env \
  --model work_cloud/models/qwen3_4b_base \
  --training-smoke \
  --output artifacts/environment/training_smoke.json
```

此检查使用一条明确标记的合成短样本，验证前向、反向、参数更新与显存峰值。至少一个 LoRA 参数张量应发生变化，loss 与梯度应为有限值。把检查样本与正式实验记录分开标记。

## 8 编写数据处理，固定训练和验证清单

上传官方原始数据和 Schema，保持来源可追踪。当前本地版本曾核对到以下规模。

| 项目 | 数量 |
|---|---:|
| 训练对话 | 8,338 |
| 原始训练预测点 | 18,657 |
| 回复顺序异常点 | 4 |
| 排除异常后重复输入的额外出现次数 | 508 |
| 排除异常并去重后的训练输入 | 18,145 |
| 官方验证预测点 | 2,354 |

18,145 尚未经过4B tokenizer 的长度筛选。新项目重新统计这些数量并保存原始文件 hash，数据版本变化时以重新统计结果为准。

prepare_data.py 需要完成以下处理。

1. 按 Schema 检查字段、类型、枚举和 turn ID。
2. 对每个预测点截取截至 target_user_turn_id 的历史，以对应 user 发言结束。
3. assistant_response_turn_id 必须在目标用户句之后，异常点写入明细。
4. 按 history 的 role/content 序列计算输入 hash，去重并保存所有来源。冲突目标隔离并报出。
5. 训练目标保留参考回复、情绪和三类画像，按当前参考接口将 memory_refs 规范为 []。
6. 使用4B模型自己的 tokenizer 和 chat template。
7. 输入区与 padding 的 labels 设为 -100，完整目标 JSON 与答案结束标记参与监督。
8. 对超过总长度预算的样本单独记录，首轮选择完整输入与目标均能放入预算的样本。
9. 按 conversation_id 对官方验证集进行开发池和留出池分组，同一对话进入同一池。
10. 检查训练与验证是否存在完全重复输入，参考答案和输入文件分开保存。

训练 messages 与官方入口保持一致，官方程序把带角色标记的整段 history 拼到一条 user 消息中。程序应复用官方 prompt 和 history 格式，保存实际渲染结果。

首轮总长度预算采用2048，先统计覆盖比例与各情绪保留率。需要更长历史时，先以少量代表性样本测试3072或4096的显存和速度，再决定是否调整。改变长度策略后记录新的数据版本。

长度合格样本不足2000条时，数据处理程序报告实际数量和筛选原因，再决定缩小首轮规模或调整预算。验证抽样不足时也保留分组与类别信息，避免静默改变数据划分。

建议一次数据准备固定输出 train100、train2000 和所有长度合格训练样本，并保持嵌套抽样。验证清单一次确定，后续实验复用。

```bash
python -m cloud_train.prepare_data \
  --raw-root 训练-验证-数据集 \
  --model work_cloud/models/qwen3_4b_base \
  --max-length 2048 \
  --seed 42 \
  --output work_cloud/data/prepared
```

后续模块应生成以下约定文件。

```text
work_cloud/data/prepared/
├── train100.jsonl
├── train2000.jsonl
├── train_all.jsonl
├── dev100.inputs.jsonl
├── dev100.answers.jsonl
├── holdout200.inputs.jsonl
├── holdout200.answers.jsonl
├── full_val.inputs.jsonl
├── full_val.answers.jsonl
├── mapping.jsonl
├── skipped.jsonl
├── preview.json
└── data_report.json
```

dev100 选开发池中本地预算内的样本，并报告类别和长度偏差。holdout200 从留出池固定选择，可以包含长历史，留到版本确定后复核。full_val 包含全部2,354个验证点，报告中说明其中包含开发样本，另列留出结果。

人工检查 preview 中至少3条样本。解码所有非 -100 的 labels，应看到完整目标 JSON 和结束标记。完整序列与生成 prompt 的 token 前缀要一致，模板边界不一致时直接报错。

## 9 编写云端训练配置

新项目创建 `configs/cloud_4b_qlora.json`，以下为待短测确认的起点。

```json
{
  "model_path": "work_cloud/models/qwen3_4b_base",
  "max_seq_length": 2048,
  "load_in_4bit": true,
  "bnb_4bit_quant_type": "nf4",
  "bnb_4bit_use_double_quant": true,
  "compute_dtype": "bfloat16",
  "lora_r": 8,
  "lora_alpha": 16,
  "lora_dropout": 0.05,
  "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
  "batch_size": 1,
  "gradient_accumulation_steps": 8,
  "num_train_epochs": 1,
  "learning_rate": 0.0001,
  "warmup_ratio": 0.03,
  "lr_scheduler_type": "cosine",
  "gradient_checkpointing": true,
  "logging_steps": 5,
  "save_steps": 50,
  "save_total_limit": 2,
  "seed": 42
}
```

BF16 需要通过环境检查。若改为 FP16，同时修改量化 compute dtype、模型 dtype 与 Trainer 精度开关，并使用相应梯度缩放。加载API使用当前候选 Transformers 版本支持的 `dtype`。

模型创建顺序为 BitsAndBytesConfig、加载基础模型、prepare_model_for_kbit_training、创建 LoRA、交给 Trainer。训练时 use_cache=False，推理时恢复为 True。动态 padding 只按当前批量实际长度补齐，padding 的 labels 为 -100。

第一版使用 batch size 1，保持行为容易核对。显存和速度测量后可以尝试 batch size 2，同时调整梯度累积，并重新记录有效 batch 与耗时。每次变化都保留独立实验目录和配置。

Trainer 管理优化器、学习率、梯度累积和检查点恢复。训练代码保存实际参数、原始数据 hash、tokenizer 身份、prompt hash、代码版本和依赖版本。中间检查点也要能关联同一份训练元数据。

## 10 先测4B基础模型的基线

新项目 evaluate.py 的 generate 子命令只读取输入，metrics 子命令生成后读取参考答案。第一次比较采用相同4bit精度、相同样本顺序和相同生成参数。

```bash
python -m cloud_train.evaluate generate \
  --base work_cloud/models/qwen3_4b_base \
  --inputs work_cloud/data/prepared/dev100.inputs.jsonl \
  --output work_cloud/results/base_dev100 \
  --max-input-tokens 2048 \
  --max-new-tokens 1200

python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/dev100.answers.jsonl \
  --results work_cloud/results/base_dev100
```

保存 submission.jsonl、raw_outputs.jsonl、local_metrics.json、performance_report.json 和 status.json。每条原始输出记录输入token数、输出token数、是否触及生成上限、耗时和解析状态。

使用 do_sample=False 的贪心生成时，把 temperature、top_p、top_k 设为所用版本的默认值，避免模型自带采样配置产生提示。保留实际生成配置，供训练前后对比。

指标至少包括情绪准确率、固定16类Macro F1、每类support与F1、三类画像micro F1和exact match、原始JSON合法率、原始目标合规率、整理后字段合规率与解析失败数量。

额外计算“总猜验证集中最多情绪”的准确率作为多数类基线。你之前的20条中有8条焦虑，总猜焦虑可达40%，因此需要同时关注类别覆盖和Macro F1。

原始输出与整理后字段分别评分。解析器把非法字段转换为空数组时，invalid_samples可能为0，但画像内容仍可能错误。回复是否贴合上下文、尊重偏好和自然，需要人工配对抽查。

本地开发模块的计时范围应写清。正式性能报告由官方入口生成，两个报告分别保留。

## 11 训练100条，验证新云端项目

先运行一次100条训练，确认4B模型、云端环境与新项目代码配合正常。

```bash
set -o pipefail
python -m cloud_train.train \
  --config configs/cloud_4b_qlora.json \
  --data work_cloud/data/prepared/train100.jsonl \
  --epochs 1 \
  --save-steps 10 \
  --output work_cloud/runs/smoke100 \
  2>&1 | tee artifacts/logs/smoke100.log
```

pipefail 让管道保留训练失败状态，tee 把输出同时写到屏幕和日志。命令返回后立即执行 `echo $?` 查看上条命令退出码，0表示进程正常退出，再结合 status.json 与 finished.json 判断训练完成状态。

batch size 1、梯度累积8时，100条、1 epoch大约13个参数更新步骤。检查点保存训练状态，最终 adapter 保存到运行目录内。

```text
work_cloud/runs/smoke100/
├── run_config.json
├── trainer_state.json
├── step_times.jsonl
├── status.json
├── finished.json
├── checkpoint-10/
└── adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    ├── training_metadata.json
    └── tokenizer相关文件
```

训练代码至少检查有限loss、可训练参数数量、LoRA参数实际更新、显存峰值和最终global_step。正式保存的checkpoint应包含optimizer、scheduler和随机状态，adapter目录用于部署与评估。

训练进程结束后，用新进程加载保存结果。

```bash
python -m cloud_train.evaluate generate \
  --base work_cloud/models/qwen3_4b_base \
  --adapter work_cloud/runs/smoke100/adapter \
  --inputs work_cloud/data/prepared/dev100.inputs.jsonl \
  --output work_cloud/results/smoke100_dev100 \
  --max-input-tokens 2048 \
  --max-new-tokens 1200

python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/dev100.answers.jsonl \
  --results work_cloud/results/smoke100_dev100
```

先比较格式，再查看情绪与画像及具体回复。格式提升和内容能力的变化分别记录。100条用于确认流程，选用更大数据规模前查看实际失败类型。

## 12 测速度、验证恢复，再安排长训练

4090上4B的速度需要实测，3060上1.5B的8.4分钟记录用于理解流程。不同模型、上下文和硬件的速度需要分别测量。

### 12.1 60步速度测量

```bash
python -m cloud_train.train \
  --config configs/cloud_4b_qlora.json \
  --data work_cloud/data/prepared/train2000.jsonl \
  --max-steps 60 \
  --output work_cloud/runs/benchmark60 \
  2>&1 | tee artifacts/logs/benchmark60.log
```

使用与计划训练相近长度分布的样本，前10个optimizer step热身，后50步计时。GPU计时段前后调用 torch.cuda.synchronize。记录每步处理样本数和token数，检查30分钟后是否因散热或其他任务改变速度。

耗时估算如下。

```text
总optimizer step数 ≈ ceil(N / batch_size / gradient_accumulation_steps) × epochs
纯训练时间 ≈ 总optimizer step数 × 实测平均optimizer step秒数
```

batch size 1、累积8、2000条、1 epoch约250步。以下是计算示例，实际速度由刚才的短测替换。

| 假设每步实测耗时 | 2000条纯训练时间 |
|---|---:|
| 10秒 | 约42分钟 |
| 20秒 | 约1小时23分钟 |
| 40秒 | 约2小时47分钟 |

模型加载、保存检查点、验证生成、导出、上传与镜像验收另行计时。不要把全部剩余卡时分配给训练，给验证、备份和交付留出时间。

### 12.2 恢复演示

演示从一开始就把最终总步数设为20，保持学习率计划一致。

```bash
python -m cloud_train.train \
  --config configs/cloud_4b_qlora.json \
  --data work_cloud/data/prepared/train100.jsonl \
  --max-steps 20 \
  --save-steps 10 \
  --output work_cloud/runs/resume_demo
```

看到checkpoint-10完整写入后，手动中断训练。检查该checkpoint的adapter、trainer_state、optimizer、scheduler和随机状态文件齐全，再恢复。

```bash
python -m cloud_train.train \
  --config configs/cloud_4b_qlora.json \
  --data work_cloud/data/prepared/train100.jsonl \
  --max-steps 20 \
  --save-steps 10 \
  --output work_cloud/runs/resume_demo \
  --resume-from-checkpoint work_cloud/runs/resume_demo/checkpoint-10
```

确认global_step延续，数据、模型、代码与配置身份一致。中断发生在保存过程中时，选择最近一个完整checkpoint。存在训练锁时，先确认没有对应进程，再处理遗留锁。

仅关闭SSH或浏览器不会自动关闭实例。长训练可在tmux会话中运行，断开后重新连接会话查看日志。

```bash
tmux new -s ln7_train
```

在tmux中激活环境、设置第6节变量并启动训练。按 Ctrl+B 后再按 D 暂时离开，之后用 `tmux attach -t ln7_train` 返回。平台未安装tmux时，使用平台支持的终端保持方式，并保留可恢复检查点。

## 13 训练2000条，再依据结果扩大

```bash
set -o pipefail
python -m cloud_train.train \
  --config configs/cloud_4b_qlora.json \
  --data work_cloud/data/prepared/train2000.jsonl \
  --epochs 1 \
  --output work_cloud/runs/pilot2000 \
  2>&1 | tee artifacts/logs/pilot2000.log
```

在另一个终端可以查看GPU与日志。

```bash
nvidia-smi
tail -n 40 /root/artifacts/logs/pilot2000.log
```

训练结束后，用与基线一致的dev100生成与算分。

```bash
python -m cloud_train.evaluate generate \
  --base work_cloud/models/qwen3_4b_base \
  --adapter work_cloud/runs/pilot2000/adapter \
  --inputs work_cloud/data/prepared/dev100.inputs.jsonl \
  --output work_cloud/results/pilot2000_dev100 \
  --max-input-tokens 2048 \
  --max-new-tokens 1200

python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/dev100.answers.jsonl \
  --results work_cloud/results/pilot2000_dev100
```

配对人工检查至少20条，记录前文利用、用户偏好、共情具体程度、画像证据和JSON格式。按失败类型决定下一轮只改哪一个因素，例如长度覆盖、样本分布、学习率或训练步数。

需要扩大时，用train_all.jsonl在独立运行目录训练。记录实际长度合格样本数。训练更多数据是否值得，以相同开发集的结果和回复抽查决定。

按中间checkpoint选版时，在滚动清理之前单独保留候选adapter及训练元数据。新项目的评估模块需要能读取这些身份信息。选定版本写入 work_cloud/release/selection.json，记录运行目录、checkpoint、配置、指标和理由。

## 14 留出评估与正式导出精度复核

版本确定后，使用holdout200复核，长输入上限按实际prompt长度、模型上下文和显存测试决定。

```bash
python -m cloud_train.evaluate generate \
  --base work_cloud/models/qwen3_4b_base \
  --adapter work_cloud/runs/pilot2000/adapter \
  --inputs work_cloud/data/prepared/holdout200.inputs.jsonl \
  --output work_cloud/results/pilot2000_holdout200 \
  --max-input-tokens 32768 \
  --max-new-tokens 1200

python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/holdout200.answers.jsonl \
  --results work_cloud/results/pilot2000_holdout200
```

32768是本教程的预检上限示例，预先统计prompt长度并核对显存。输入超出预算时明确记录错误，完整验证保留这些样本的状态。正式入口读取官方提供的完整历史，支持范围需要与赛方约束一致。

QLoRA在量化基础模型上训练。合并导出使用同一原始基础权重以BF16或FP16加载，因此部署精度变化可能影响输出。选定版本还要在最终部署精度下用同一dev100复核，必要时在相同精度下重跑基础模型作对比。

## 15 导出完整模型到比赛目录

export_model.py 应核对基础模型revision、权重hash、tokenizer和adapter身份，使用非量化基础模型加载adapter，再安全合并并保存。

```bash
python -m cloud_train.export_model \
  --base work_cloud/models/qwen3_4b_base \
  --adapter work_cloud/runs/pilot2000/adapter \
  --dtype bfloat16 \
  --output participant/model
```

选择其他版本时替换adapter路径。输出已经有模型时，使用新的候选目录，验收后再把最终选择部署到官方路径。

完整模型包含config、所有权重分片及索引、tokenizer、chat template、generation_config、许可证和export_manifest。完成发布前在临时目录写入，保存成功后再切换目标，避免中断留下貌似完整的最终模型。

导出后，用新进程加载完整模型运行dev100。

```bash
python -m cloud_train.evaluate generate \
  --base participant/model \
  --full-precision \
  --inputs work_cloud/data/prepared/dev100.inputs.jsonl \
  --output work_cloud/results/final_merged_dev100 \
  --max-input-tokens 2048 \
  --max-new-tokens 1200

python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/dev100.answers.jsonl \
  --results work_cloud/results/final_merged_dev100
```

evaluate.py 需要让 --full-precision 使用导出模型实际配置的精度，并写进运行记录。检查模型没有依赖镜像外缓存、软链接或其他临时文件。

## 16 官方怎样测试你的作品

正式测试数据由主办方在评测环境中提供，文件路径作为参数传入。假设平台提供 `/data/test_hidden.jsonl`，会按如下接口调用。

```bash
bash /root/participant/start.sh /data/test_hidden.jsonl /root/result
```

第一个参数是测试输入，第二个参数是结果目录。程序读取样本ID与history，调用模型并生成以下两个文件。

```text
/root/result/
├── submission.jsonl
└── performance_report.json
```

主办方读取结果进行自动测评。训练集和公开验证集用于开发与自测，正式测试输入在评测运行时提供。入口需要接收实际传入的路径，逐条保留输入ID，处理全部样本。

结果目录允许预先存在，并可能有其他文件。按官方约定只覆盖两个规定结果文件，其他文件保留。耗时统计使用前100条，输入多于100条时仍然需要生成全部预测。

## 17 填写推理配置并做离线入口测试

新项目 configure_inference.py 设置 Transformers 后端、完整模型路径、实际硬件标签和100轮性能口径。

```bash
python -m cloud_train.configure_inference --hardware-label RTX4090-single
```

对应关键配置如下，其他字段按官方参考程序保持完整。

```json
{
  "backend": "transformers",
  "model_path": "./model",
  "trust_remote_code": false,
  "performance_rounds": 100,
  "hardware_label": "RTX4090-single",
  "generation": {
    "max_new_tokens": 1200,
    "do_sample": false,
    "temperature": 1.0,
    "top_p": 1.0
  }
}
```

入口需要在非交互shell中正确初始化并激活conda_env。把实际初始化路径写入可随镜像保存的启动逻辑，使用新终端验证。脚本保存为Linux可读的LF换行。Transformer后端直接执行本地模型推理，先用这一条路线完成交付。

准备阶段下载完成后，启用离线设置。

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONHASHSEED=0
mkdir -p /root/artifacts/logs
cd /tmp
bash /root/participant/start.sh /root/test_inference_data.jsonl /root/result3 \
  > /root/artifacts/logs/official_entry3.log 2>&1
echo $?
```

读取日志并检查结果。

```bash
tail -n 60 /root/artifacts/logs/official_entry3.log
cd /root
python -m cloud_train.check_submission \
  --inputs test_inference_data.jsonl \
  --results /root/result3 \
  --sample-compat
```

官方3条调试样例的test1_前缀与Schema的test_正则存在已知差异。sample-compat只针对这3个已知ID单列提示，字段、条数和其他检查照常执行。正式ID逐字沿用输入，并按赛方指定Schema处理。

3条的complete=false符合少于100条的统计情况。再运行100条开发输入，检查完整性能统计。

```bash
cd /tmp
bash /root/participant/start.sh \
  /root/work_cloud/data/prepared/dev100.inputs.jsonl \
  /root/result100 \
  > /root/artifacts/logs/official_entry100.log 2>&1
echo $?

cd /root
python -m cloud_train.check_submission \
  --inputs work_cloud/data/prepared/dev100.inputs.jsonl \
  --results /root/result100 \
  --require-performance-complete

python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/dev100.answers.jsonl \
  --results /root/result100
```

退出码为0后，还要检查预测ID和条数、非空回复、合法情绪、画像枚举、memory_refs、JSON结构以及100条性能统计。parse_failure_count为0时仍然检查字段空值和内容。

最后通过同一官方入口跑holdout200与full_val，保留最长历史的显存和耗时记录。条件允许时进行真正断网测试，验证推理没有其他远程依赖。输入token加生成预算需处于模型支持范围内，正式最大输入长度按专项要求核对。

全量验证的示例命令如下。结果覆盖整个公开验证集，耗时统计仍使用前100条。

```bash
cd /tmp
bash /root/participant/start.sh \
  /root/work_cloud/data/prepared/full_val.inputs.jsonl \
  /root/result_full_val \
  > /root/artifacts/logs/official_full_val.log 2>&1
echo $?

cd /root
python -m cloud_train.check_submission \
  --inputs work_cloud/data/prepared/full_val.inputs.jsonl \
  --results /root/result_full_val \
  --require-performance-complete
python -m cloud_train.evaluate metrics \
  --answers work_cloud/data/prepared/full_val.answers.jsonl \
  --results /root/result_full_val
```

## 18 编写真实技术报告并打包专家材料

后续在新项目填写 submission/技术报告.md，至少包含以下内容。

1. 任务、输入输出、采用的官方资料版本与规则待确认项。
2. 模型ID、revision、许可证、GPU、镜像、Python和依赖版本。
3. 预测点展开、去重、异常处理、长度策略、验证隔离与memory_refs约定。
4. QLoRA设置、训练规模、步数、耗时、检查点和恢复方式。
5. 基线、100条、2000条及最终版本的真实结果，分别列开发与留出指标。
6. 至少20条配对人工抽查、失败案例、用户画像证据和选版理由。
7. 离线入口、完整模型目录、镜像恢复测试及复现命令。
8. 开源组件与AI辅助使用情况，队伍实际承担的开发和验证工作。

指标为空时写明实际状态，保留训练退步和失败记录。报告中的数字应能对应JSON、日志和文件hash。材料打包代码应拒绝未完成的占位报告，并确认选定训练完成与结果文件一致。

```bash
cd /root
python -m cloud_train.package_report \
  --run work_cloud/runs/pilot2000 \
  --data work_cloud/data/prepared \
  --results work_cloud/results/base_dev100 work_cloud/results/pilot2000_dev100 work_cloud/results/pilot2000_holdout200 /root/result100 \
  --report submission/技术报告.md \
  --team ln7 \
  --output /root
```

结果目录应包含预测、性能报告与local_metrics。若最后选用其他运行，替换所有相关路径并核对材料一致性。ZIP直接位于/root，名称符合官方README要求。

## 19 训练成果怎样下载到自己的电脑

先制作一个能恢复训练成果的备份，下载后核对完整性。轻量备份包含以下内容。

- 选定adapter与training_metadata。
- run_config、finished、status、trainer_state和训练日志。
- 代码、训练配置、环境lock、数据hash、映射和处理统计。
- 基线与微调验证结果、人工抽查和技术报告。
- 基础模型ID、准确revision、许可证与文件清单。

需要继续训练时，额外包含最近一个完整checkpoint及其optimizer、scheduler和随机状态。完整模型可以另外单独备份，容量约数GB到十余GB，取决于模型与精度。

```bash
python -m cloud_train.package_backup \
  --run work_cloud/runs/pilot2000 \
  --data work_cloud/data/prepared \
  --results work_cloud/results/base_dev100 work_cloud/results/pilot2000_dev100 work_cloud/results/pilot2000_holdout200 \
  --report submission/技术报告.md \
  --include-checkpoints \
  --output artifacts/backups/ln7_cloud_backup_20261108.tar.gz

sha256sum /root/artifacts/backups/ln7_cloud_backup_20261108.tar.gz
```

日期替换为实际备份日期，多次备份使用独立版本名。package_backup实现时记录备份清单和内部校验值，生成过程成功后再发布最终文件，避免把中断产物识别为完整备份。

下载方法可以使用平台文件管理器，或WinSCP、FileZilla的SFTP功能连接训练实例。使用实例实际提供的SSH主机、端口、用户名与认证方式。

也可以在本地PowerShell中使用scp。以下是占位示例，需要填写实例实际信息。

```powershell
New-Item -ItemType Directory -Force -Path 'D:\ln7_cloud_backup'
scp -P 实际SSH端口 用户名@实际SSH主机:/root/artifacts/backups/ln7_cloud_backup_20261108.tar.gz 'D:\ln7_cloud_backup\'
Get-FileHash -LiteralPath 'D:\ln7_cloud_backup\ln7_cloud_backup_20261108.tar.gz' -Algorithm SHA256
```

对比本地和云端SHA256，两边一致后再解压，并检查adapter、配置、日志和备份清单。下载进度100%与校验完成分别记录。此前本地备份曾在94%断开，这次以最终文件校验结果确认完整性。

## 20 保存镜像后，从同一份镜像重新验证

最终实例中需要存在以下主要文件。

```text
/root/
├── participant/
│   ├── start.sh
│   ├── run_inference.py
│   ├── configs/inference_config.json
│   ├── templates/
│   └── model/                                完整模型和tokenizer
├── AI技术赛道-数字人综合情感对话模型-ln7.zip
└── artifacts/                                可核对的运行证据
```

系统、conda_env、Python、CUDA运行库和推理依赖也要进入最终镜像，路径按基础镜像确定。检查入口和模型的实际绝对路径，排除仅在外部挂载、缓存或某个已激活终端中才可用的依赖。

在平台要求的状态下保存镜像，记录名称、版本和大小。根据平台流程从这一份保存后的镜像新建或恢复一个干净实例，重新进行以下测试。

1. 新shell中直接运行官方start.sh，事先不手工激活环境。
2. 从/tmp等其他工作目录启动。
3. 传入不同于默认样例的有效输入路径与输出目录。
4. 输出目录预先存在无关文件，确认该文件保留。
5. 3条样例和100条数据全部生成，ID、字段和性能报告通过检查。
6. 离线加载模型与依赖成功，检查长历史与输入规模。
7. 保存镜像版本、执行命令、完整日志和退出码。

上次记录为上传前实例内测试通过，正式测评显示“推理阶段失败”，具体原因尚未取得日志。保存后的镜像二次验证是本次需要补齐的工程步骤，结果应写入报告。

## 21 上传、正式提交和回执

按咪咕实际页面要求，从实例或镜像操作中的“上传大赛镜像”进入上传流程。平台要求关机时，先完成成果保存与文件校验，再按页面操作。

后续核对上传成功状态，进入赛事作品提交页面，选择咪咕来源和对应镜像，完成正式提交。保存提交编号、时间、作品名称、镜像版本、审核状态和测评结果。

你上次的competition.tar由平台一键上传流程自动生成。文件名称需要结合来源和关联镜像核对，实际运行正确性通过镜像测试与官方回执确认。

已核读的初赛细则规定最多5次成功测评机会，最后一次成功结果计入排名，镜像运行失败不占成功机会。当前剩余次数和可提交状态在实际页面核对。

清理资源前，先核对备份完整性、赛事是否保留独立镜像以及删除源镜像对测评、复核和重新提交的影响。实例算力、实例存储与私有镜像存储分别按实际账单处理。之前的私有镜像产生过单独存储费用，停机后的费用与数据保留需要按平台现行规则确认。

## 22 正式测评失败时怎样定位

优先收集本次正式运行的证据，逐步缩小范围。

| 现象或错误 | 应核对的内容 |
|---|---|
| 启动入口不存在 | 实际镜像内 /root/participant/start.sh 的路径和文件 |
| conda初始化或环境激活失败 | 非交互shell中的conda路径、固定conda_env及镜像内依赖 |
| 找不到config或tokenizer | 模型目录、完整下载清单、导出结果、挂载或软链接 |
| 模型架构或API导入错误 | Python、Transformers和模型要求的实际版本 |
| CUDA或bitsandbytes加载失败 | 驱动、torch CUDA、量化库、GPU可见性与依赖 |
| 显存不足 | 模型精度、输入长度、生成预算、KV cache和其他进程 |
| 超时 | 官方输入规模、长历史、生成长度、平均和P95耗时 |
| 输出校验失败 | ID、条数、字段、合法标签、空值和JSON结构 |
| 只有“推理阶段失败” | 索取实际启动命令、stderr、退出码及超时或显存信息 |

页面没有日志入口时，向技术支持提供队名、提交编号、镜像版本、时间与失败截图，请求本次正式测评的实际命令、最后100行stderr、退出码和评测资源配置。此前实例内日志用于复现对照，正式错误仍以该次运行证据定位。

修复后使用新版本目录和镜像，重复离线入口与保存镜像后的验收，再提交。日志中包括实际错误时，针对相应阶段处理，保留修复前后的记录。

## 23 控制卡时的执行顺序

| 阶段 | 需要完成的事 | 进入下一阶段的条件 |
|---|---|---|
| 开机前 | 完成新项目代码、依赖清单、脚本参数和报告框架 | 文件可上传，接口已实现 |
| 环境与下载 | 指定基础镜像、conda_env、模型、环境记录 | 量化模型单步更新通过 |
| 数据与基线 | 固定数据清单、dev100、原模型输出 | 无泄漏，长度与类别分布清楚 |
| 小实验 | 100条训练、保存重载、速度和恢复检查 | 能恢复，能估算主训练耗时 |
| 主训练 | 2000条或合格全量，固定参数 | 根据开发结果选定版本 |
| 最终验证 | 留出集、全量验证、人工抽查、部署精度复核 | 真实结果与选版理由齐全 |
| 交付 | 导出、报告、备份、镜像恢复验收、正式提交 | 备份可恢复，官方回执可核对 |

训练程序结束后及时保存成果并安排下一项工作。暂停使用实例时按平台规则处理算力状态，提前确认停止、保存和恢复操作对文件和费用的影响。

## 24 在新项目里先编写哪些代码

推荐按以下次序实现，先完成必要接口，再按教程逐节手动运行。

1. common、check_env与固定版本下载模块。
2. prepare_data，优先完成10条可读样本和监督掩码检查。
3. train，完成单步更新、100条、保存与恢复、速度记录。
4. evaluate，完成基线、原始输出和独立指标计算。
5. export_model、configure_inference和check_submission。
6. package_report、package_backup及镜像恢复验收记录。

代码和报告放在后续新项目中实现，本教程里的默认路径、文件名、命令行参数和输出格式可以作为该项目的交付约定。

## 25 参考依据

- [官方资料包总说明与材料要求](../docs/participant.md)
- [官方推理工具README](./participant/README.md)
- [官方推理程序](./participant/run_inference.py)
- [官方提交Schema](./participant/templates/submission_schema.json)
- [赛事技术赛道细则](https://ai.migudm.cn/interactive/rules/AI%E6%8A%80%E6%9C%AF%E8%B5%9B%E9%81%93%E5%8F%82%E8%B5%9B%E7%BB%86%E5%88%99.html)
- [咪咕仝学平台](https://aigpu.migu.cn/home)
- [平台产品手册入口](https://www.kdocs.cn/l/cuxPZDwgX2z3)
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [PEFT量化微调](https://huggingface.co/docs/peft/developer_guides/quantization)
- [bitsandbytes安装说明](https://huggingface.co/docs/bitsandbytes/installation)
- [PyTorch安装版本列表](https://pytorch.org/get-started/previous-versions/)

现有资料明确了固定入口、结果文件、专家材料及镜像交付流程。当前提交窗口、基础镜像具体版本、正式评测资源与评分权重，在开始新一轮提交前按最新专项信息核对。
