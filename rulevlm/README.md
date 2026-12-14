# RuleVLM 端到端复现

RuleVLM 输入标牌裁剪图、带候选车道编号的前视图和矢量地图，生成结构化交通规则及对应的车道编号。这里记录基于 MapDR-mini 的独立复现实验，沿用作者发布的模型、数据生成器和官方 adapter。脚本用于梯度检查、MEE 编码器预训练、LoRA SFT 和评测。原论文及上游资源见 [MapDR 项目](https://github.com/MIV-XJTU/MapDR#rulevlm) 和 [RuleVLM 模型页](https://modelscope.cn/models/MIV-XJTU/RuleVLM/summary)。

| 入口 | 用途 |
| --- | --- |
| `prepare_rulevlm_qa.py` | 从关联清单复用官方生成器，制作 QA、标牌裁剪、车道提示图和帧索引 |
| `check_single_backward.py` | 验证 LoRA、MEE 和投影的梯度 |
| `pretrain_rulevlm_mee.py` | 用规则与中心线关联标签预训练可载入 RuleVLM 的 MEE 编码器 |
| `train_rulevlm_smoke.py` | 加载已有 adapter 续训，或从基座和预训练的 MEE 开始 SFT |
| `evaluate_rulevlm_sft.py` | 对一个或多个 adapter 评测规则抽取和完整关联 |

## 准备环境和数据

在有可用 BF16 CUDA GPU 的机器上配置训练环境。下面从本仓库根目录开始，使用 Python 3.10。运行时所需的官方 RuleVLM 文件、MapDR-mini、Qwen-VL-Chat 权重分别从上游取得，下载和生成文件放在 Git 忽略的目录。

1. 按 [RuleVLM 模型页](https://modelscope.cn/models/MIV-XJTU/RuleVLM/summary) 下载官方文件到 `rulevlm/upstream/`，保留其中的 `dataset/gen_data.py`、`qwen-vl-chat/`、`adapter_weights/checkpoint-2020/` 和 `requirements.txt`。将 [Qwen-VL-Chat](https://huggingface.co/Qwen/Qwen-VL-Chat/tree/main) 的十个 `pytorch_model-*-of-00010.bin` 分片放入该目录的 `qwen-vl-chat/`，保留 RuleVLM 自带的模型源码和配置。离线时提前准备官方 tokenizer 需要的 `SimSun.ttf`，放在 `rulevlm/upstream/`。
2. 从 [MapDR 官方仓库](https://github.com/MIV-XJTU/MapDR) 提供的入口下载 MapDR-mini，解压为 `data/MapDR-mini/mapdr_mini/类别/场景 UID/`。也可以用其他解压目录，相应修改 `--dataset-root`。
3. 把复现脚本复制到上游模型目录并生成数据。以下命令会生成 144 个训练、18 个验证和 18 个测试场景。

```bash
python -m pip install -r "rulevlm/upstream/requirements.txt"
python -m pip install einops matplotlib pyyaml tiktoken tqdm
cp -- "rulevlm/"*.py "rulevlm/upstream/"

python -m mapdr_modular.prepare_mee_data --dataset-root "data/MapDR-mini/mapdr_mini"
python "rulevlm/upstream/prepare_rulevlm_qa.py" \
  --manifest "mapdr_modular/mini_associations.json" \
  --output "data/qa_rulevlm_mini_sft"
```

将 `rulevlm/upstream/qwen-vl-chat/config.json` 的 `mapdr_dir` 设置为数据脚本打印的 `mapdr_flat` 绝对路径。生成的 QA 使用图片绝对路径，在训练所在机器上生成，或者在搬迁后同步更新。数据生成使用官方的固定车道编号和答案序列化方式，包括原生成器以 `RuleIndex` 为键的行为。同场景出现重复 `RuleIndex` 时，后写入的规则会覆盖前一条。

## 运行实验

```bash
cd "rulevlm/upstream"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1

python -u "train_rulevlm_smoke.py" \
  --qa-dir "../../data/qa_rulevlm_mini_sft" --check-data --check-files

python -u "pretrain_rulevlm_mee.py" \
  --manifest "../../mapdr_modular/mini_associations.json" \
  --uid2ts "../../data/qa_rulevlm_mini_sft/uid2ts.json" \
  --device cuda --epochs 5 --grad-accum 6 --learning-rate 1e-4 \
  --output "runs/mee_rulevlm_mini_init.pt"

python -u "train_rulevlm_smoke.py" \
  --qa-dir "../../data/qa_rulevlm_mini_sft" \
  --mee-init "runs/mee_rulevlm_mini_init.pt" \
  --samples 144 --steps 24 --grad-accum 6 --learning-rate 1e-4 \
  --output "runs/rulevlm_mini_fresh_epoch1"

python -u "evaluate_rulevlm_sft.py" \
  --qa-dir "../../data/qa_rulevlm_mini_sft" --split val \
  --adapter "adapter_weights/checkpoint-2020" \
  --adapter "runs/rulevlm_mini_fresh_epoch1" \
  --output "runs/rulevlm_mini_fresh_epoch1_val_comparison.json"
```

指定 `--mee-init` 时，脚本读取公开 adapter 的 LoRA 配置，加载预训练的 MEE 编码器，并初始化新的 LoRA 和投影。省略 `--mee-init` 时，`--adapter` 指向要加载的完整 adapter。脚本只保存 adapter 权重，续训会重新初始化优化器。评测报告包含严格规则匹配 RE、规则与中心线联合匹配 Overall，以及逐场景解析结果。

已有 AutoDL 运行目录时，可以把上述 Python 脚本放到原有的 RuleVLM 根目录，沿用之前的 QA 和模型配置。目录中的训练脚本是 MapDR-mini 实验实现，对应固定编号的答案监督。作者发布版本的使用说明和许可见 [RuleVLM 模型页](https://modelscope.cn/models/MIV-XJTU/RuleVLM/summary)。
