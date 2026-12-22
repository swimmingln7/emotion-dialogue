# 本地小样本微调与咪咕打包操作说明

默认模型为 Qwen2.5-1.5B-Instruct，训练方式为 4bit QLoRA。默认准备 100 条训练样本和 20 条短验证样本，总训练长度预算为 1024 token。环境版本组合需要通过你手动执行后的实际结果确认。

当前项目包含训练和交付所需的工程代码。模型权重、真实训练记录和完成的技术报告由后续运行产生。正式提交窗口、基础镜像版本和本地日志能否满足“平台运行记录”要求仍需要向赛方核对。

## 1 目录与文件用途

```text
项目根目录/
├── participant/                         比赛运行工程
│   ├── start.sh                         固定入口，接收两个位置参数
│   ├── run_inference.py                 官方推理程序
│   ├── configs/inference_config.json    官方运行配置
│   ├── templates/                       官方输出模板与 Schema
│   └── model/                           云端导出后生成独立模型
├── local3060/                           新增训练和交付代码
│   ├── common.py                        路径、官方提示词和元数据
│   ├── check_env.py                     你可以手动执行的环境检查
│   ├── download_model.py                固定 revision 下载与清单
│   ├── prepare_data.py                  数据展开、去重、分词和监督掩码
│   ├── train.py                         QLoRA、检查点与恢复
│   ├── evaluate.py                      独立生成与指标计算
│   ├── export_model.py                  云端合并导出
│   ├── check_submission.py              输出格式与性能记录检查
│   └── package_report.py                专家材料 ZIP
├── configs3060/qlora_1p5b.json           本地训练参数
├── requirements-train.txt               本地训练依赖
├── deploy/
│   ├── configure_cloud.py               填写云端硬件和官方推理配置
│   └── requirements-cloud.txt           云端导出与推理辅助依赖
├── submission/技术报告.md               需要填写真实结果的报告模板
├── 训练-验证-数据集/                     官方原始数据
├── test_inference_data.jsonl            官方3条调试样例
└── work3060/                            运行后生成的模型、数据、日志和结果
```

Python 模块内的相对路径按项目根目录解析。下面使用 `python -m` 从项目根目录启动。工作目录和运行输出需要选择新路径，程序会拒绝覆盖已有训练、数据或评估结果。

## 2 Windows 环境准备

先安装 Python 3.11 64 位，确认 py 启动器能够找到它。在项目根目录打开 PowerShell，然后逐条运行。

```powershell
$env:PYTHONUTF8 = '0'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONHASHSEED = '0'
$env:PIP_CACHE_DIR = Join-Path (Get-Location).Path 'work3060\cache\pip'
$env:HF_HOME = Join-Path (Get-Location).Path 'work3060\cache\huggingface'

py -3.11 -m venv .venv3060
$trainPython = Join-Path (Get-Location).Path '.venv3060\Scripts\python.exe'
& $trainPython -m pip install --upgrade pip
& $trainPython -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $trainPython -m pip install -r requirements-train.txt
& $trainPython -m pip check
& $trainPython -m pip freeze | Set-Content -Encoding utf8 requirements-local.lock.txt
& $trainPython -m local3060.check_env
```

每个新 PowerShell 窗口重新设置 trainPython、PYTHONHASHSEED 和缓存变量。PYTHONHASHSEED 必须在启动 Python 前设置，官方提示词中的情绪列表使用 set，需要保持顺序稳定。

Windows 下使用 PYTHONUTF8=0，让第三方库按系统默认编码读取原生命令的输出。当前 bitsandbytes 0.47.0 导入时会执行含 grep 的硬件探测命令，Windows 的中文提示可能采用本地编码，强制 UTF-8 会触发 subprocess 后台解码异常。PYTHONIOENCODING=utf-8 用于 Python 的标准输入输出，项目数据文件的读写在代码中显式指定 UTF-8。

check_env 会写 environment.json。如果 CUDA 不可用，先看环境记录，确认当前解释器和安装的 PyTorch。带 --training-smoke 的检查会执行一次真实参数更新，需要下载模型后由你手动调用。

## 3 下载固定模型

```powershell
& $trainPython -m local3060.download_model
& $trainPython -m local3060.check_env --training-smoke --output work3060/environment_training.json
```

默认下载到 work3060/models/base。模型 revision 固定为 989aa7980e4cf806f80c7fef2b1adb7bc71aa306。下载中断后可重新运行相同命令续传，同一目录中不同下载请求会被拒绝。

如果进程被强制结束，可能留下 .download.lock 或 .training.lock。确认没有对应运行进程后，才手动移除旧锁文件并继续。程序正常退出或抛出异常时会清理自己创建的锁文件。

环境烟雾检查使用一条明确标记的合成短样本，训练更新只发生在内存中，不保存为参赛模型。

## 4 准备100条训练样本与20条验证样本

```powershell
& $trainPython -m local3060.prepare_data --train-samples 100 --validation-samples 20 --max-length 1024
```

生成的主要文件位于 work3060/data/small。

| 文件 | 用途 |
|---|---|
| train.jsonl | 100 条样本，含 input_ids 和答案区域 labels |
| preview.json | 3 条可读样本与监督区域解码，优先人工检查 |
| data_report.json | 原始文件 hash、过滤统计、tokenizer 和 prompt 身份 |
| skipped.jsonl | 顺序异常、重复输入和超长样本的来源及原因 |
| validation.inputs.jsonl | 20 条短开发输入，仅含 id/history |
| validation.answers.jsonl | 开发参考答案，生成完成后用于算分 |
| holdout.inputs.jsonl、holdout.answers.jsonl | 对话分组后的留出池，包含长历史 |
| full_val.inputs.jsonl、full_val.answers.jsonl | 官方验证集的全部展开样本 |
| *.mapping.jsonl | 开发 ID 与原始对话、预测点的映射 |

样本历史只到目标用户句。目标回复顺序异常点被跳过，训练输入重复时记录去重来源，冲突答案直接报错。原始数据保持可核对。

长度筛选保留完整输入和完整目标。达不到指定样本数时程序会报错，需要查看长度分布、减少样本数或调整长度预算。程序不会通过切断目标 JSON 凑足长度。

验证对话按固定 seed 分成开发池和留出池，20 条短样本从开发池选择，代表的分布需要结合报告解释。完整留出池和全量验证建议在云端运行。

## 5 先跑基线

```powershell
& $trainPython -m local3060.evaluate generate --output work3060/results/base20
& $trainPython -m local3060.evaluate metrics --results work3060/results/base20
```

生成阶段只读取 inputs，参考答案在 metrics 命令中读取。保存 submission.jsonl、raw_outputs.jsonl、performance_report.json 和 local_metrics.json。原始 JSON 合法率与解析后的字段有效率分别记录。

本地默认使用 4bit 推理，并沿用官方默认 1200 的生成上限，实际生成长度记录在原始输出中。max-input-tokens 默认 1024，超出时明确报错。云端评估长样本时显式增加这一上限。

本地 performance_report 标明开发用途及独立计时范围。正式性能以官方 start.sh 生成的报告为准。

## 6 训练100条

```powershell
& $trainPython -m local3060.train
```

默认读取 configs3060/qlora_1p5b.json，输出到 work3060/runs/smoke100。主要参数如下。

```text
4bit NF4，double quantization
FP16 compute
LoRA rank 8，alpha 16，dropout 0.05
q_proj、k_proj、v_proj、o_proj
batch size 1，梯度累积8
1 epoch，学习率0.0001
动态padding，梯度检查点
每10个optimizer step保存，最多保留2个滚动检查点
```

100 条、1 epoch 大约有 13 个 optimizer step，最后的不足批量由 Trainer 处理。输出包括 run_config.json、status.json、checkpoint-*、step_times.jsonl、finished.json 和 adapter/。

Trainer 使用 FP16 梯度缩放。输入历史和 padding 的 labels 为 -100，仅完整目标及结束标记参与损失。保存 adapter 后可以在新进程中评估。

显存不足时，先关闭占用 GPU 的程序。再考虑将 target_modules 减为 q_proj/v_proj、减小长度预算或切换0.5B模型。改变模型或长度预算时重新准备数据，并使用新运行目录。

## 7 重新加载微调模型并对比

```powershell
& $trainPython -m local3060.evaluate generate --adapter work3060/runs/smoke100/adapter --output work3060/results/tuned20
& $trainPython -m local3060.evaluate metrics --results work3060/results/tuned20
& $trainPython -m local3060.check_submission --inputs work3060/data/small/validation.inputs.jsonl --results work3060/results/tuned20
```

检查 local_metrics.json，对比基线与微调模型的情绪准确率、固定16类Macro F1、画像micro F1和集合完全一致率、原始JSON合法率、字段有效率。人工对照 raw_outputs.jsonl，观察是否尊重用户偏好和利用前文。

20 条结果的性能报告 complete=false 符合不足100条的统计情况。check_submission 默认接受这个情况，--require-performance-complete 则要求统计满100条。

## 8 手动验证恢复与速度

默认每10步保存一次，可以先执行一个独立恢复实验。

```powershell
& $trainPython -m local3060.train --max-steps 10 --output work3060/runs/resume_demo
& $trainPython -m local3060.train --max-steps 20 --output work3060/runs/resume_demo --resume-from-checkpoint work3060/runs/resume_demo/checkpoint-10
```

恢复使用相同模型、数据、代码和配置。--max-steps 表示本次希望达到的总 optimizer step 数。延长总步数会改变预期调度时长，正式长训练应先设定最终步数，再从中断检查点恢复。

想测速度，可以在独立运行目录执行60步。前10步热身，finished.json 会记录之后的平均 optimizer step 秒数。100条会被重复遍历，这次运行属于速度检查。

```powershell
& $trainPython -m local3060.train --max-steps 60 --output work3060/runs/benchmark60
```

预计总训练时间约为 ceil(训练样本数 / batch size / 梯度累积) × epoch × 实测平均步耗时，再加模型加载、检查点、验证和部署时间。step_times 主要测量训练步，保存检查点的时间另外计入。

## 9 扩大到2000条

```powershell
& $trainPython -m local3060.prepare_data --train-samples 2000 --validation-samples 100 --max-length 1024 --output work3060/data/pilot2000
& $trainPython -m local3060.evaluate generate --inputs work3060/data/pilot2000/validation.inputs.jsonl --output work3060/results/base100
& $trainPython -m local3060.evaluate metrics --answers work3060/data/pilot2000/validation.answers.jsonl --results work3060/results/base100
& $trainPython -m local3060.train --data work3060/data/pilot2000/train.jsonl --output work3060/runs/pilot2000
& $trainPython -m local3060.evaluate generate --adapter work3060/runs/pilot2000/adapter --inputs work3060/data/pilot2000/validation.inputs.jsonl --output work3060/results/tuned100
& $trainPython -m local3060.evaluate metrics --answers work3060/data/pilot2000/validation.answers.jsonl --results work3060/results/tuned100
```

模型和长度条件一致时，固定 seed 的抽样保持可复现。新目录的验证样本数增加后，重新跑对应基线以保持公平。--train-samples 0 表示使用全部长度合格的训练样本。

## 10 云端准备与导出

使用当前赛事指定的数字人基础镜像。把 participant、local3060、deploy、configs3060、submission 上传至云端 /root，使 /root/participant/start.sh 存在。

上传选定运行的 adapter、run_config.json、finished.json、status.json、日志、数据处理统计与开发结果，并维持相同的 work3060 相对布局，便于材料打包。实际训练输入可以本地留存，云端材料整理只读取统计和结果。

在云端固定的 conda_env 环境中安装 deploy/requirements-cloud.txt。保留基础镜像中已验证的 CUDA PyTorch，记录实际 Python、torch、CUDA 和依赖版本。导出需要 PEFT，正式加载完整模型使用 Transformers。

云端 Bash 的示例命令如下。请先确保 conda_env 可以激活，再在 /root 执行。

```bash
cd /root
conda activate conda_env
export PYTHONHASHSEED=0
python -m pip install -r deploy/requirements-cloud.txt
python -m local3060.download_model
python -m local3060.export_model --base work3060/models/base --adapter work3060/runs/smoke100/adapter --output participant/model
python -m deploy.configure_cloud --hardware-label RTX4090-single
```

根据选定版本替换 adapter 路径。基础模型必须使用训练时相同 revision。导出使用非量化FP16基础模型加adapter，并保存独立权重、tokenizer、配置、许可证和导出清单。最终目录约数GB，以实际文件为准。

导出后的精度和本地4bit开发推理不同，正式选版前需要在云端重新验证。导出过程本身没有自动执行生成测试。

## 11 官方入口的手动验收

start.sh 保留官方两个位置参数。新增了非交互 conda 初始化和 PYTHONHASHSEED=0，vLLM 单卡参数改为1。官方 run_inference.py 和解析、计时逻辑沿用原文件。

start.sh 会查找当前 conda 的 base，或 /opt/conda、/root/miniconda3、/root/anaconda3、/opt/miniconda3 下的初始化脚本。平台安装在其他位置时，按实际路径设置 COMPETITION_CONDA_BASE，并验证新shell和保存后的镜像能继承正确配置。

```bash
export PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd /tmp
bash /root/participant/start.sh /root/test_inference_data.jsonl /root/result3 > /root/entry3.log 2>&1
```

检查上条命令的退出码和 entry3.log，再从项目根目录运行格式检查。

```bash
cd /root
python -m local3060.check_submission --inputs test_inference_data.jsonl --results /root/result3 --sample-compat
```

sample-compat 只允许官方3条调试样例已知的test1_前缀差异，其他字段照常校验。正式测试ID始终沿用输入。100条及以上验证输入使用严格格式，并要求性能统计完整。

```bash
bash /root/participant/start.sh /root/work3060/data/pilot2000/validation.inputs.jsonl /root/result100 > /root/entry100.log 2>&1
python -m local3060.check_submission --inputs work3060/data/pilot2000/validation.inputs.jsonl --results /root/result100 --require-performance-complete
python -m local3060.evaluate metrics --answers work3060/data/pilot2000/validation.answers.jsonl --results /root/result100
```

随后运行完整留出池和full_val，检查最长历史、不同启动目录、已有结果目录中的无关文件是否保留。代码中的离线开关约束模型下载，实际断网测试由你在云端单独完成。

## 12 技术报告与镜像提交

填写 submission/技术报告.md 中的真实实验结果、环境、20条人工配对抽查、失败案例和选版理由。打包程序遇到“待填写”会拒绝生成最终材料ZIP。

下面为100条小实验材料的打包示例。

```bash
cd /root
python -m local3060.package_report --run work3060/runs/smoke100 --data work3060/data/small --results work3060/results/base20 work3060/results/tuned20 --team ln7 --output /root
```

选择2000条实验时，相应改用pilot2000、base100和tuned100。材料包包含真实运行记录、配置、代码、数据统计、验证结果、技术报告和文件校验值。

最终应存在以下主要内容。

```text
/root/
├── participant/
│   ├── start.sh
│   ├── run_inference.py
│   ├── configs/inference_config.json
│   └── model/                           完整可加载模型
└── AI技术赛道-数字人综合情感对话模型-ln7.zip
```

保存最终镜像后，从同一份镜像恢复一个干净实例，再手动重复3条和100条入口测试。把镜像版本、命令、退出码和日志保留下来。通过咪咕“上传大赛镜像”进入作品提交页面，核对审核、正式回执和测评结果。

正式提交需要实际模型、依赖、材料、镜像验收和开放的提交窗口全部满足条件。当前工程中的 model 目录只有占位文件，技术报告包含待填写内容。
