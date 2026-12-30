# CollectiveKV ReChorus 复现（机器学习理论课大作业）

本仓库是对 ICLR 2026 论文 **CollectiveKV: Decoupling and Sharing Collaborative Information in Sequential Recommendation** 的课程复现。目标不是修改原论文的 FuxiCTR CTR 代码，而是在课程要求的 **ReChorus 2.0** 框架中，把论文的跨用户 KV 解耦、共享、top-1 路由与辅助损失忠实迁移到 `SASRec` 自注意力骨干，并在框架数据集上完成与同类序列模型的对比。

- 课程大作业：2026 年秋季机器学习理论课，**机器学习39组**。
- 代码仓库：<https://github.com/qinhcx/CollectiveKV-ReChorus>
- 原论文：Li J, Du Z, Zhu Q, et al. *CollectiveKV: Decoupling and Sharing Collaborative Information in Sequential Recommendation*. ICLR 2026. [arXiv:2601.19178](https://arxiv.org/abs/2601.19178)
- 开源声明：论文附录指向 `https://github.com/Lee-Jingyu/CollectiveKV`；撰写时该仓库仅有许可证与“基准尚未公开、暂不能开源”的说明，因此本实现的全部模型代码为按论文公式独立编写，未复制作者代码。

## 1. 交付物结构

| 路径 | 说明 |
| --- | --- |
| `ReChorus-master/` | 原始 ReChorus 2.0；仅新增模型文件并生成数据缓存，不改动框架训练逻辑 |
| `ReChorus-master/src/models/sequential/CollectiveKV.py` | **核心实现**：CollectiveKV 多头注意力、路由、门控、两损失及 ReChorus 模型封装 |
| `scripts/prepare_movielens.py` | 按仓库 `MovieLens-1M.ipynb` Top-k 协议生成 `MovieLens_1M_seq` |
| `scripts/run_experiments.py` | 一键复现主实验（原始日志、控制台输出、检查点） |
| `scripts/collect_results.py` | 解析日志，生成 `results/leaderboard.csv` 与 `results/results.json` |
| `scripts/cache_accounting.py` | 每 token/每层 KV 缓存位宽与压缩率核算 |
| `scripts/make_figures.py` | 生成结构图、缓存图、对比图、训练曲线 |
| `scripts/markdown_to_docx.py` | 将报告 Markdown 渲染为带图表的 Word 文档 |
| `tests/test_collectivekv.py` | 前向形状、路由梯度、推理无辅助损失、压缩核算单元测试 |
| `report/大作业报告.md` / `.docx` / `.pdf` | 3000–5000 字报告（最终数字由真实日志解析） |
| `results/` | 汇总表、完整日志解析、缓存核算、原始运行日志副本 |
| `figures/` | 报告插图 |
| `artifacts/experiments/console/` | ReChorus 原始控制台日志（含每 epoch 验证指标） |

GitHub 上传版保留全部文本、数据与日志文件（共 153 个），但**不包含 `artifacts/experiments/models/*.pt` 二进制权重检查点**（9 个文件、约 20 MB，可由代码重新训练生成），以减小首次推送体积、提高网络不稳定时的成功率；对分易正式提交包仍保留这些检查点（164 个文件）。

## 2. 方法适配

原论文将每个历史位置的 K/V 分成：

- **user-specific KV**：`K_u = S W_k + b_k`、`V_u = S W_v + b_v`，低维，按用户缓存；
- **collective KV**：路由器 `M = S W_r + b_r` 对每个位置取 `I_i = argmax_j M_ij`，从所有用户共享的可学习池 `P_k, P_v ∈ R^{m×d_g}` 中查表；
- **最终 KV**：`K = concat(K_u, K_c)`、`V = concat(V_u, V_c)`。

训练时选中池行乘 `sigmoid(M[i,I_i])`，推理时直接取池行（门控为 1）；峰值损失 `L_peak = -mean log sigmoid(max logit)` 使门控趋近 1，负载均衡损失是平均路由分布相对均匀分布的 KL 散度。总损失为 ReChorus 的 BPR 排序损失加两项辅助损失。

**在 ReChorus SASRec 中的具体配置**：`emb_size=64, num_layers=1, num_heads=1, user_kv_dim=1, pool_size=1024`。单头下 `d_u=1` 占头维度 1.56%，`d_g=63`，每个 pool 形状 `1024×63`；K 与 V 各有独立路由器与池。该实现未改变 Q、位置嵌入、因果掩码、残差、LayerNorm、FFN、输出点积或 Top-k 评估协议。`user_kv_dim`、`pool_size`、`share_k`、`share_v`、`peak_weight`、`balance_weight` 均暴露为命令行参数，便于消融。为便于 CPU 训练，已开启 `torch.set_flush_denormal(True)`，避免 sigmoid 饱和后非规格化浮点导致数量级降速。

**资源差异**：原论文默认 `m=10000`、峰值/均衡权重 `0.01/1.0`。本文主实验保留原损失权重，把池缩到 `1024`（数据集用户/物品规模及 CPU 上限）；这是在 ReChorus 上的资源缩放适配，不声称复现原论文的 CTR 表格。最终报告同时报告了门控校准对照。

## 3. 环境安装

本机测试环境：Windows、Python 3.10.11、PyTorch 2.5.1+cpu、NumPy 2.2.6、pandas 2.2.3、Python 3.10 虚拟环境（--system-site-packages，以复用已有 NumPy/Matplotlib），24 逻辑核 CPU。GPU 版 PyTorch 亦可，`--gpu 0` 会自动使用 CUDA。

```powershell
# 在仓库根目录
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 如使用 CUDA，请按 https://pytorch.org 安装与驱动匹配的 PyTorch；本复现正文为 CPU 结果
```

原始 `ReChorus-master/requirements.txt` 为上游较旧版本（PyTorch 1.12 等），本实现已在较新的 Python 3.10 / PyTorch 2.5 CPU 环境验证，无需降级。Windows 下建议 `--num_workers 0`；Linux 可提高。

## 4. 数据准备

- `Grocery_and_Gourmet_Food` 随 ReChorus 压缩包提供，无需下载，位于 `ReChorus-master/data/Grocery_and_Gourmet_Food`。
- `MovieLens_1M_seq` 按 `ReChorus-master/data/MovieLens_1M/MovieLens-1M.ipynb` 的 **Top-k** 单元处理：只保留 `rating>=4`、迭代 5-core、按 day 的 80%/90% 时间切分、过滤验证/测试中的冷启动用户物品、连续重编号、为每条样本采样 99 个所有交互中未见过的负样本（验证 seed 1，测试 seed 2）。
- 原始 `ml-1m.zip` 来自 GroupLens：<https://files.grouplens.org/datasets/movielens/ml-1m.zip>。本次从 GitHub 只读镜像 `mukeshmk/toy-datasets` 取得同一文件，MD5 `c4d9eecfca2ab87c1945afe126590906` 与原版一致。解压到 `artifacts/raw_ml1m/ml-1m/` 后运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\prepare_movielens.py --raw-dir artifacts\raw_ml1m --out-dir ReChorus-master\data\MovieLens_1M_seq
```

处理结果（`MovieLens_1M_seq/stats.json`）：6032 用户、3125 物品、训练 568731、验证 2589、测试 2877 条；原始正反馈 575281 条，5-core 后 574376 条。该时间切分使验证/测试远小于训练，是仓库笔记本协议的结果，解读测试指标时需注意。

## 5. 运行方法

### 5.1 一键运行主实验

在仓库根目录、激活或直接调用 `.venv\Scripts\python.exe`：

```powershell
# 全部 4 模型 × 2 数据集；已完成（日志含 Test After Training）的运行会自动跳过
.\.venv\Scripts\python.exe -X utf8 scripts\run_experiments.py --max-parallel 3 --threads-per-job 8
# 只跑某模型/数据集
.\.venv\Scripts\python.exe -X utf8 scripts\run_experiments.py --only CollectiveKV --dataset MovieLens_1M_seq --threads-per-job 8
```

脚本内部从 `ReChorus-master/src` 启动 `main.py`，超参数见 `scripts/run_experiments.py`：基线采用 `docs/demo_scripts_results/Topk_Amazon.sh` 的公开配置；CollectiveKV 为本仓库新增模型。每个运行写 `artifacts/experiments/logs/*.txt`、`console/*.log`（含逐 epoch dev 与最终 test）和 `models/*.pt`。CPU 上 `CollectiveKV` 在 MovieLens 较慢，脚本的 ML-1M 预算上限为 SASRec 30 轮、其余 15 轮；本次报告实际让 SASRec 早停于第 25 轮、GRU4Rec 于第 15 轮停止、CollectiveKV 于第 8 轮后停止。对提前停止的运行，用同一参数加 `--load 1 --train 0` 回取验证集最佳检查点并测试（其 `Test After Training` 输出追加到对应 `console/*.log`，`collect_results.py` 会把最佳轮次回填）。在全量复现或 GPU 环境可按需要调大 `--epoch`。

等价的单条命令（PowerShell，在 `ReChorus-master/src` 目录）：

```powershell
..\..\.venv\Scripts\python.exe -X utf8 main.py --model_name CollectiveKV `
  --dataset Grocery_and_Gourmet_Food --path ../data/ `
  --emb_size 64 --num_layers 1 --num_heads 1 --user_kv_dim 1 --pool_size 1024 `
  --peak_weight 0.01 --balance_weight 1.0 --lr 1e-3 --l2 1e-4 `
  --history_max 20 --batch_size 256 --num_workers 0 --epoch 40 --early_stop 8 `
  --save_final_results 0 --log_file ../../artifacts/experiments/logs/demo.txt --model_path ../../artifacts/experiments/models/demo.pt
```

在 Linux 上路径分隔符/反斜杠相应调整；`--gpu 0` 使用 GPU。若要复现报告中的门控校准，改 `--peak_weight 0.2 --balance_weight 0.1`（或 `1.0/0.1`），日志使用带 `__tune_...` 的 tag 以免覆盖主实验。

### 5.2 汇总、核算、绘图与测试

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\collect_results.py      # results/leaderboard.csv, results.json
.\.venv\Scripts\python.exe -X utf8 scripts\cache_accounting.py      # results/cache_accounting.json
.\.venv\Scripts\python.exe -X utf8 scripts\make_figures.py          # figures/*.png
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -X utf8 scripts\markdown_to_docx.py report\大作业报告.md report\大作业报告.docx
```

`collect_results.py` 自动识别 PowerShell 重定向产生的 UTF-16 日志；`leaderboard.csv` 只含主实验（tag=main），`results.json` 含所有完整日志（含校准对照）与逐 epoch 曲线。

## 6. 实验结果

最终测试结果（随机种子 0；最佳检查点按验证集 NDCG@5 选取；HR/NDCG 越高越好）：

| 数据集 | 模型 | 最佳轮次 | 参数量 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grocery | SASRec | 40 | 580096 | 0.4786 | 0.3235 | 0.5848 | 0.3502 |
| Grocery | GRU4Rec | 37 | 613960 | 0.4764 | 0.2996 | 0.6040 | 0.3317 |
| Grocery | NARM | 32 | 670900 | 0.4750 | 0.2927 | 0.6023 | 0.3248 |
| Grocery | CollectiveKV | 6 | 834050 | 0.4398 | 0.2846 | 0.5497 | 0.3121 |
| MovieLens-1M | SASRec | 20 | 222464 | 0.6590 | 0.4309 | 0.8137 | 0.4702 |
| MovieLens-1M | GRU4Rec | 13 | 256328 | 0.6496 | 0.3963 | 0.8029 | 0.4353 |
| MovieLens-1M | CollectiveKV | 4 | 476418 | 0.6062 | 0.3745 | 0.7727 | 0.4168 |

MovieLens-1M 的 NARM 因 CPU 预算未运行；两个数据集均有至少两个同类基线（SASRec、GRU4Rec）。CollectiveKV 在 MovieLens-1M 上训练 8 轮后按预算停止并回取第 4 轮检查点，其测试 HR@5/NDCG@5 为 0.4526/0.3251。完整逐 epoch 曲线在各 `artifacts/experiments/console/*.log`，机器可读结果在 `results/leaderboard.csv`、`results/results.json`。

### 6.1 理论缓存压缩

对 64 维单头、`d_u=1,m=1024`：原 KV 每 token 每层 `2×64×32=4096 bit`；本文缓存 `2×1×32 + 2×10=84 bit`，压缩率 **84/4096=2.0508%**（减少 97.95%）。工程上用两个 `uint16` 下标为 96 bit、2.3438%。论文 `m=10000` 时本配置为 92 bit、2.2461%。每个共享池 252 KiB，K/V 合计 504 KiB/层（一次性、全用户共享）；模型总参数 834050，对比 SASRec 580096，增加了路由器与池参数。详见 `results/cache_accounting.json` 与图 2。

### 6.2 结果分析

**Grocery：** CollectiveKV 测试 HR@10/NDCG@10 为 0.4398/0.2846，三个基线为 SASRec 0.4786/0.3235、GRU4Rec 0.4764/0.2996、NARM 0.4750/0.2927，目标模型均最低。相对 GRU4Rec、NARM、SASRec，HR@10 分别低 7.68%、7.41%、8.11%，NDCG@10 分别低 5.01%、2.77%、12.02%。但其收敛更快：第 6 轮即达到最佳验证 HR@5/NDCG@5=0.4026/0.3028，随后训练损失从第 1 轮 0.4868 降到第 13 轮 0.0720，验证指标却回落，表现明显过拟合。每轮平均 43.3 s，慢于 SASRec 17.1 s 与 GRU4Rec 24.1 s，与 NARM 43.2 s 接近；参数比 SASRec 多约 25 万。

**MovieLens-1M：** CollectiveKV 测试 0.6062/0.3745（HR@10/NDCG@10），低于 GRU4Rec 0.6496/0.3963 与 SASRec 0.6590/0.4309；HR@10 分别低 6.68%、8.01%，NDCG@10 分别低 5.50%、13.09%，HR@20、NDCG@20 也均落后。最佳验证 NDCG@5 出现在第 4 轮（HR@5/NDCG@5=0.4465/0.3151），第 5–8 轮未再超过，预算停止后回取该检查点。目标模型每轮约 221.6 s，远慢于 SASRec 约 82.9 s（GRU4Rec 前段受竞争影响约 143.6 s）；因 ML-1M 物品数更少，其参数量 476418 也高于 SASRec 222464。

**结论：** 在本文资源缩放适配下，CollectiveKV 的存储压缩机制正确且收益明确（2.05%），但短序列小数据 Top-k 精度在两个数据集上均未超过基线；这是诚实的负结果，而非原论文 FuxiCTR 长序列 CTR 结论的反证。门控校准也未改善测试精度，说明过拟合/路由过硬比门控尺度差更主导。详见 `report/大作业报告.pdf` 的图 3、图 4 与表 2。

## 7. 消融、复现偏差与局限

1. **门控校准对照**（Grocery，其他配置不变）：主配置 `peak=0.01,balance=1.0` 最佳 dev HR@5/NDCG@5 为 0.4026/0.3028，测试 HR@10/NDCG@10 为 0.4398/0.2846；`peak=0.2,balance=0.1` 为 dev 0.4009/0.3015、test 0.4340/0.2815；`peak=1.0,balance=0.1` 为 dev 0.3923/0.2982、test 0.4346/0.2821。更强门控并未带来收益，说明小数据上路由过硬与过拟合比训练/推理差异更主导。该对照同时改变两个权重，不是严格单因素消融；原论文的 Table 3/4 损失与 K/V 分离消融结果见报告第 4.2 节，未宣称在本文复现。
2. **任务与骨干差异**：原文为 FuxiCTR 的长序列 CTR（SIM/SDIM/ETA/TWIN/HSTU；MicroVideo/KuaiVideo/EBNERD；AUC/GAUC/Logloss）；本文为 ReChorus SASRec 短序列 Top-k（HR/NDCG），池从 10000 缩至 1024，64 维单头。绝对数值不可直接对比。
3. **算力与随机性**：仅 CPU、随机种子 0、单次运行，无多随机种子置信区间。MovieLens 时间切分的验证/测试样本量小，指标波动大；本次目标模型在 ML-1M 实际训练 8 轮后按预算停止并回取第 4 轮最佳检查点（脚本上限 15 轮）。论文的 A100 延迟微基准未在 CPU 上冒称复现。
4. **代码来源**：原论文匿名/公开仓库在本次工作时未放出核心代码（仅有 LICENSE 与暂不能开源声明），故按公式独立实现；ReChorus 框架、基线、数据读取器均为上游原版。
5. **课程提交信息**：2026 年秋季机器学习理论课**机器学习39组**；代码仓库为 <https://github.com/qinhcx/CollectiveKV-ReChorus>。GitHub 版本仅标明组别，不标注成员姓名和学号；对分易正式提交压缩包按课程要求保留组员信息。

## 8. 结论

在 ReChorus 中实现了论文核心的跨用户 KV 解耦与共享：低维用户特有投影保存残差，全局可学习池保存协作信息，逐位置 top-1 路由 + 训练门控 + 峰值/负载均衡损失。缓存核算显示每用户 KV 仅需原 2.05%（bit-packed），推理只需低维缓存与索引；但实测在小规模 Top-k 数据上，额外池/路由器易于快速拟合训练集，最终测试精度低于 SASRec/GRU4Rec（详见第 6 节），因此这是一个“机制可运行、存储收益明确、但短序列小数据精度未获提升”的诚实复现结果。后续可尝试更小池/自适应温度、路由器和骨干分离学习率、多随机种子、更大长序列数据与 GPU 延迟基准。

## 9. 引用

```bibtex
@inproceedings{ICLR2026_4078c8b6,
  author = {Li, Jingyu and Du, Zhaocheng and Zhu, Qianhui and Li, kaiyuan and ZHANG, ZHICHENG and Wu, Wu and Li, Chaolang and Dai, Pengwen},
  title = {CollectiveKV: Decoupling and Sharing Collaborative Information in Sequential Recommendation},
  booktitle = {International Conference on Learning Representations},
  pages = {38185--38200},
  volume = {2026}, year = {2026},
  url = {https://proceedings.iclr.cc/paper_files/paper/2026/file/4078c8b648dc107aedbdf561dd4edc2a-Paper-Conference.pdf}
}
```

同时引用 ReChorus2.0（RecSys 2024）、SASRec（ICDM 2018）、GRU4Rec（ICLR 2016）、NARM（CIKM 2017），详见报告参考文献。上游 ReChorus 采用 MIT License，本仓库新增代码仅用于课程学习，不改变上游许可；原论文与数据归各自作者/机构所有。
