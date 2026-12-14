# MapDR 复现

这里包含 MapDR 论文规格的 VLE 分组、VLE 规则理解和 MEE 车道关联代码。VLE 的两个阶段各自加载 DeiT 和 BERT 初始化并独立训练。模型结构和公开设置见 [论文第 5 节](https://arxiv.org/html/2410.23780v3#S5) 与 [补充材料 I.2–I.3](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Chang_Driving_by_the_CVPR_2025_supplemental.pdf)。

端到端方案见 [RuleVLM 复现](rulevlm/README.md)，包含兼容官方模型的 MEE 预训练、LoRA SFT 和批量评测。

## 上传与运行

从仓库根目录执行命令。[MapDR 官方仓库](https://github.com/MIV-XJTU/MapDR)提供 MapDR-mini 下载入口。将数据解压为 `类别/场景 UID/` 结构后，用 `prepare_mee_data --dataset-root` 生成关联清单，并用 `prepare_vle_data batch` 生成各划分的标牌裁剪和 OCR 结果。批量命令见下方「批量评测」，训练前分别准备 `train` 和 `val`。按符号补充方案复现已有实验还需要自行提供文中所述的手工标注。

在已配置 CUDA PyTorch 和匹配 torchvision 的 Python 环境中运行：

```bash
conda activate mapdr
cd "/root/autodl-tmp/map_vlm/mapdr_paper_repro"
python -m venv --system-site-packages ".paper-venv"
".paper-venv/bin/python" -m pip install -r "requirements.txt"
```

先启动 VLE 分组。VLE 首次启动会下载初始化权重。可以将 Hugging Face 缓存放在 AutoDL 数据盘，并把 `OMP_NUM_THREADS` 设为有效整数。

```bash
export HF_HOME="/root/autodl-tmp/.cache/huggingface"
export OMP_NUM_THREADS=2
".paper-venv/bin/python" -m mapdr_modular.train_vle cluster --device cuda --bf16
```

确认分组训练已保存权重后，再启动理解头和 MEE。

```bash
".paper-venv/bin/python" -m mapdr_modular.train_vle understand --device cuda --bf16
".paper-venv/bin/python" -m mapdr_modular.train_mee --device cuda
```

VLE 默认 50 轮、batch size 32。MEE 默认 120 轮、有效 batch size 48。三个入口分别保存 `vle_cluster_best.pt`、`vle_understand_best.pt`、`mee_paper_best.pt` 到 `mapdr_modular/` 下。

### Hugging Face 连接失败

如果 AutoDL 报 `Network is unreachable`，在同一终端运行 `source /etc/network_turbo`，然后重新启动分组训练。[AutoDL 学术资源加速](https://api.autodl.com/docs/network_turbo/)

仍无法下载时，在能访问 Hugging Face 的本地机器上用 `hf` 建立缓存。下面只下载当前代码读取的文件。

```bash
hf download google-bert/bert-base-chinese \
  config.json tokenizer_config.json tokenizer.json vocab.txt model.safetensors \
  --cache-dir "mapdr_hf_cache"
hf download timm/deit_base_patch16_224.fb_in1k model.safetensors \
  --cache-dir "mapdr_hf_cache"
```

在 AutoDL 建立 `/root/autodl-tmp/.cache/huggingface/hub/` 后，用 `rsync -aP` 把本地 `mapdr_hf_cache/` 的内容上传到该目录。保留缓存里的 `refs`、`snapshots` 和 `blobs` 目录与符号链接。回到 AutoDL 终端，使用离线模式启动同一条训练命令。

```bash
export HF_HOME="/root/autodl-tmp/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
".paper-venv/bin/python" -m mapdr_modular.train_vle cluster --device cuda --bf16
```

## 代码入口

| 模块 | 用途 |
| --- | --- |
| `prepare_mee_data.py` | 生成场景划分、地图矢量与规则关联清单 |
| `prepare_vle_data.py`、`ocr_vle.py`、`detect_vle_arrows.py`、`detect_vle_symbols.py`、`prepare_vle_groups.py` | 准备标牌候选和分组监督。重新运行 OCR 时，`batch --ocr-python` 指向安装 PaddleOCR 的 Python。 |
| `vle_data.py`、`vle.py`、`train_vle.py` | 两阶段 VLE 的数据、网络和训练 |
| `mee_data.py`、`mee.py`、`train_mee.py` | MEE 的场景输入、网络和训练 |
| `infer_vle.py`、`infer_mee.py` | 将候选分组并输出规则，再将规则关联到原始中心线 ID |

推理示例从验证集里的方向标牌提取规则，再传给 MEE。

```bash
vle_scene="mapdr_modular/vle_batch_val/val/DirectionLane/79e9c06f70c1441b82762c324facbb34"
".paper-venv/bin/python" -m mapdr_modular.detect_vle_arrows "$vle_scene/sign.png" \
  --output "/tmp/mapdr_paper_symbols.json"
".paper-venv/bin/python" -m mapdr_modular.infer_vle "$vle_scene/sign.png" \
  --detections "$vle_scene/ocr_detections.json" \
  --detections "/tmp/mapdr_paper_symbols.json" \
  --output "/tmp/mapdr_paper_rules.json"
".paper-venv/bin/python" -m mapdr_modular.infer_mee "/tmp/mapdr_paper_rules.json" \
  --uid "79e9c06f70c1441b82762c324facbb34"
```

## 批量评测

在项目根目录准备完整的 `test` 划分。`--ocr-python` 指向可以运行 PaddleOCR 的解释器。

```bash
python -m mapdr_modular.prepare_vle_data batch "mapdr_modular/vle_batch_test" \
  --ocr-python "/home/robot/miniconda3/envs/mapdr-ocr/bin/python" \
  --split test
```

把生成的 `mapdr_modular/vle_batch_test/` 和评测入口 `evaluate_modular.py`、更新后的 `infer_vle.py` 与 `infer_mee.py` 同步到服务器。在已有三套训练权重的 AutoDL 项目根目录运行：

```bash
HF_HOME="/root/autodl-tmp/.cache/huggingface" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
  ".paper-venv/bin/python" -m mapdr_modular.evaluate_modular --device cuda
```

结果写入 `mapdr_modular/vle_batch_test/evaluation.json`。R.E. 按八个字段全对计算规则命中，Overall 按规则和中心线同时正确计算关联命中。重复预测逐条计数，每条标注最多匹配一次。测试使用已有 OCR，并在已知类别为 `DirectionLane` 的场景补充自动箭头候选。批量评测读取裁剪图和 OCR 结果，标注规则用于评分。[MapDR 评测定义](https://arxiv.org/html/2410.23780v3#S4.SS2)

标牌候选沿用本项目已准备的 MapDR-mini OCR、箭头候选和训练用手工标注。手工符号框记录在 `vle_manual_symbols.json`，手工选帧和可辨认的漏识别文字记录在 `vle_manual_sources.json`。论文未公开候选检测器、具体掩码排布、聚类解码以及 `momentum` 和 `alpha` 的用法。本实现使用交替的实例内与实例间注意力、完全链接聚类与 `0.5` 的推理阈值，训练按公开描述实现对应的监督损失。

### 空候选场景的符号补充

`--symbol-fallback` 在 OCR 和已有箭头检测均没有结果时启用。补充流程从裁剪图提取蓝底浅色图形和红边圆牌，使用 `vle_batch_train/` 与 `vle_manual_symbols.json` 中的训练集图形匹配汽车、自行车、公交车和箭头。验证集、测试集的规则区域仅用于覆盖率统计。

用相同划分检查候选覆盖。以下命令无需模型权重：

```bash
".paper-venv/bin/python" -m mapdr_modular.evaluate_modular --split val --candidates-only
".paper-venv/bin/python" -m mapdr_modular.evaluate_modular --split val --candidates-only --symbol-fallback
```

两份候选报告分别为 `candidate_coverage.json` 和 `candidate_coverage_symbol_fallback.json`。运行端到端评测时，去掉 `--candidates-only` 并传入使用的 VLE、MEE 权重。启用补充时，端到端报告默认写入 `evaluation_symbol_fallback.json`。
