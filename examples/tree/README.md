# Qwen3-8B Domino Tree 实现与配置

配套 vLLM 为 `garrygale/vllm` 的 `draftv2-030-tree` 分支，核对版本为 `62dfbc3c6b`。本目录的两个 YAML 均使用 Ascend V2 runner、BF16 和 Catlass A2。预算计量单位是**目标模型本轮验证的 query 位置数，含每条参与请求的一个 anchor**。

| 部署 | YAML | 分配效果 |
|---|---|---|
| 固定 B8，BS1 至 BS4 | [固定预算](qwen3_8b_fixed_b8.yaml) | 每条最多 1 个 anchor + 7 个草稿节点。运行时只有一条请求也能使用。要限定单请求，可设 `max-num-seqs: 1`。 |
| 共享 B8，BS1 至 BS4 | [共享预算](qwen3_8b_shared_b8.yaml) | 每条参与请求贡献 8 个位置。1/2/3/4 条分别贡献 8/16/24/32 个位置。同批各行按候选分数竞争，BS4 可以分为 [2,6,12,12]。 |
| 固定总池 | 从共享配置移除 `shared_tree_budget_per_request` | 每轮使用同一个总预算上限。实际可用节点还受参与行数、单行容量及有效候选数限制。 |

## 启动

在服务器工作区执行。先将 YAML 中的目标权重、草稿权重和 `catlass_library` 指向实际文件。两个示例默认用框架 TopK；已有独立 TopK 库可按下表启用。

```bash
cd /home/h00961868/vllm30
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/vllm:$PWD/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=4 VLLM_USE_V2_MODEL_RUNNER=1 TASK_QUEUE_ENABLE=0
vllm serve --config vllm-ascend/examples/tree/qwen3_8b_shared_b8.yaml
```

固定预算服务将文件名换成 `qwen3_8b_fixed_b8.yaml`。两种配置切换 FA 的方式相同，在 `additional-config.native_tree_config` 中设 `catlass_kv_splits: 2` 后重启。切换预算或 K 值可以复用含对应 ABI 的同一份动态库。

## 一轮执行链路

1. **草稿模型产生候选。** Domino backbone 输出 checkpoint 的各预测位置。GRU 沿一条贪心 token 链推进；每个位置保留自己的 TopK，并在这些候选上计算 `log_softmax`。开启批量选择时，先用逐位置 Top1 推进 GRU，再把深度和 batch 两维展平做 TopK 与归一化；原生 TopK 超过 40 行时分块。相同最大值的候选会与 GRU 实际选中的 token 对齐。
2. **建树并分预算。** 各位置分布在本轮固定。路径分数为各边 log 概率之和。固定预算按请求独立选择祖先闭合的节点；共享预算先为每行构建有界候选前沿，再跨行选择到达概率最高的节点，相同分数在截止处按行、行内顺序处理。每个参与行先预留一个 anchor，分配器只分剩余节点。优化目标是草稿分布估计的总接受长度，实际接受由目标模型决定。
3. **送回调度。** Catlass 路径把 token、父节点、深度和祖先位图留在 worker；按请求标识保存拓扑，处理 batch 重排、调度截断和槽复用。共享模式借用原输出事件回传每行实际草稿数，调度器收到相应长度的占位列表。下一轮 runner 用设备侧草稿和对应请求的拓扑准备验证。
4. **目标模型验证。** 物理 token 和 KV slot 按展平顺序放置；RoPE 位置根据深度计算。每个节点可看到历史、自己和祖先。固定满宽 batch 和共享变长 batch 可调用一次 packed FA 处理多行；混合批次按实际布局走适用的路径。K=2 使用两个流分别计算 KV 分段，再用 FACombine2 合并；历史太短无法切页时两段执行相同的 masked attention，以保持图回放的调用形状。
5. **采样与提交。** 每个父节点的目标 logits 按该请求的采样参数产生下一 token。从 anchor 开始，若命中子节点则继续向下，否则输出当前目标 token 并结束本轮。只提交该路径的 KV、hidden、辅助 hidden 和输入 token；重叠搬移先读后写。调度器根据实际生成数与拒绝数更新状态，继续下一轮。

## YAML 配置

下表覆盖 `additional-config.native_tree_config` 的全部字段。默认值来自 `NativeTreeConfig`。

| 字段 | 默认 | 作用与约束 |
|---|---|---|
| `candidate_width` | 20 | 每个草稿位置保留的候选数。正整数，不超过词表大小；独立 A2 TopK 支持到 32。 |
| `attention_backend` | `reference` | `catlass_a2` 使用本报告的 Qwen3-8B 单行/多行 FA；`reference` 保留原有固定预算、参考 attention 和混合层 GDN 路径。 |
| `catlass_library` | 空 | Catlass 后端必填。指向实现 Tree FA ABI 的 `libtree_attn_a2.so`。 |
| `catlass_kv_splits` | 1 | 1 为常规 FA；2 为 Split-KV，单行和多行都可用，单请求验证宽度最多 32。 |
| `fuse_qkv_rope` | true | Catlass 目标模型 Tree forward 使用融合 split-QKV、Q/K RMSNorm、RoPE，要求标准 Qwen3Attention、完整 NeoX RoPE 及一致的 Q/K epsilon。 |
| `candidate_topk_library` | 空 | 可选 A2 候选库路径。适配的 BF16 ND 布局调用独立算子；未配置或输入形状不适配时走框架 TopK。指定的库无法加载会报错。 |
| `batched_candidate_selection` | false | true 在 Catlass 优化 GRU 路径按深度和 batch 合并候选选择；false 逐位置选择。两者使用相同的候选归一化定义。 |
| `shared_tree_budget` | 空 | 正整数，开启 Catlass 跨请求分配。范围为 `max-num-seqs` 至 `max-num-seqs × tree_budget`。省略即固定每请求预算。 |
| `shared_tree_budget_per_request` | 空 | 每条参与请求贡献的 query 数，含 anchor，整数 ≥2。需要总池至少覆盖 `max-num-seqs × 此值`。 |
| `shared_tree_extra_graph_shapes` | 空 | 可选额外目标图 `[[请求数, 总query数], ...]`，要求配置每请求贡献。例 `[[3,23]]` 还需将 23 加入 capture sizes，图只对实际匹配的 decode 批次生效。 |
| `fused_shared_tree_builder` | false | true 用融合算子处理已剪枝前沿和父节点重映射，需要开启共享预算。 |

**与原生 vLLM 的连接项**

- `speculative-config.method: domino`、匹配的草稿 `model` 与 `tree_budget` 启用 Domino Tree；同时提供 `native_tree_config`。固定模式下 `tree_budget` 是单行预算，共享模式下它是单行容量。若显式设置 `num_speculative_tokens`，必须等于 `tree_budget - 1`。树预算范围还受 `2 ≤ tree_budget ≤ 1 + candidate_width × 草稿 block_size` 约束。此处草稿 block_size 是 checkpoint 的预测深度。
- `draft_sample_method: greedy` 指草稿递推。目标请求支持 `temperature: 0` 和随机采样（例如 temperature=0.6、top_k=20、top_p=0.95）。当前要求纯文本、默认惩罚参数，未实现约束语法、用户 logits processors、logprobs 等请求特性。
- Catlass A2 要求 Qwen3，32 个 Q 头、8 个 KV 头、head dim 128，BF16，`block-size: 128`（KV 页），ND KV，TP=DP=1，同步调度。PP/PCP/DCP 均为 1，关闭 EP、DBO、prefix caching、FlashComm1，使用 `mamba-cache-mode: none`。LoRA、KV/EC transfer、watermarking 不在当前实现范围。共享模式不能叠加另一套动态草稿长度策略。
- 多请求或共享模式下 Catlass 单行容量最高为 32；固定 BS1、K=1 可以使用最高 64，超过 32 要求库导出宽树接口。要比较 fixed/shared B4，将固定容量设为 4，共享池设为 16、每行贡献设为 4；捕获总 query 大小改为 [4,8,12,16]，最大值 16。共享的单行容量可以设为 16。
- 目标 `enforce-eager: true` 可用于 eager 验证。Catlass 图模式使用 `enforce-eager: false`、`compilation-config.mode: 0` 和 `cudagraph_mode: FULL_DECODE_ONLY`；关闭冲突编译 pass（fuse_attn_quant、fuse_qk_norm_rope_kvcache、enable_sp、fuse_gemm_comms）。`speculative-config.enforce_eager` 独立控制草稿图。参考后端使用 eager 或 PIECEWISE。
- 固定预算回放要求所有行满宽且形状精确匹配。按行贡献的共享模式按 (BS, BS × 贡献) 捕获；恒定总池模式按 (max-num-seqs, 总池) 捕获。共享图需总 query 数已列入 `cudagraph_capture_sizes`，且调度出的每行满足 anchor + 本行草稿数。prefill、未捕获形状等走常规执行。目标图、草稿图和 KV 提交的捕获边界各自独立。
- `profiler-config` 是原生服务配置，可选 torch、torch_profiler_dir 和 torch_profiler_with_stack；服务的 host、port、模型路径、max-model-len、显存比例等保持 vLLM 语义。

## 代码索引与本次清理

| 模块 | 修改的职责 |
|---|---|
| 配套 vLLM 的 config/speculative.py、config/vllm.py、DFlash speculator | 区分验证容量和草稿深度；模型 lookahead、草稿采样位置和 buffer 大小由 checkpoint 深度决定。 |
| ascend_config.py、native_tree_config.py、platform.py、envs.py | 解析 Tree 配置，校验引擎与请求，读取 raw ACL 所需的 task queue 设置。 |
| worker/v2/spec_decode 的入口、domino/speculator.py、models/qwen3_domino.py、aclgraph_utils.py | 选择 Tree proposer，注册 Ascend Domino 草稿类，提供 pure prefix 递推用的优化 GRU 门计算，并通过图包装器转发。 |
| tree_speculator.py、tree_topk.py、tree_proposals.py | 生成每个位置的候选、适配原生/框架 TopK、构建参考树。本次删除未被服务调用的全词表实验剪枝，以及加载时已拒绝的 correction warmup / shared embedding readout 热路径。保留 pure_draft_prefix_len。 |
| tree_device.py、tree_budget.py、tree_layout.py | 设备侧建树、祖先 mask、共享预算、路径遍历和压实；请求拓扑的绑定与截断。旧规则 BFS 只用于测试造数，已移出运行时代码。 |
| model_runner.py、tree_runtime.py、attention/attention_v1.py、ops/gdn.py | 接入原生调度、attention 元数据、采样和缓存提交。删除无消费方的 warmup 回写、每轮调试列表和日志构造。 |
| tree_sampling.py、tree_tp_control.py、tree_ops.py | 参考路径的目标采样、跨 TP rank 决策一致性、参考 attention/GDN 状态计算。Catlass 模式另有 TP=1 限制。 |
| tree_catlass.py、tree_commit_graph.py、tree_aclgraph.py | 单/多行 FA 和 Split-KV、物理 KV 寻址、固定形状提交图、共享变长目标图。本次统一 K 值选择，去掉写死的 BS4/32 分支，并将额外图形状接入捕获候选。 |
| tools/build_tree_attn_a2.sh、verify_tree_operator_sources.sh、tree_operator_sources.sha256 | Tree FA 和 TopK 分别由独立源码工程构建，仓内保留构建入口、哈希和设备测试。删除重复维护的 csrc/tree_attn_a2 源码。 |
| tests/ut/worker/test_native_tree*.py | 保留固定/共享分配、祖先闭合、请求重排、随机采样、KV 重叠、变长 FA、K=2 和图回放覆盖。删除旧全词表实验用例与依赖仓外实验脚本的重复比较。 |

## 验证

在含 `vllm/` 和 `vllm-ascend/` 的服务器工作区执行。两份版本化源码包放在 `operator-src/`；`CATLASS_ROOT` 指向用于构建的独立 Catlass checkout（41bf90da655bba3c66d0acd7e00abe33960ecfd6）。单独构建 FA 时也可用 `TREE_ATTN_ROOT` 指定已解压的独立 Tree FA 工程。

```bash
VLLM_SOURCE_ROOT="$PWD/vllm" python3 -B -m unittest discover \
  -s vllm-ascend/tests/ut/worker -p 'test_native_tree*.py'
ASCEND_RT_VISIBLE_DEVICES=4 TASK_QUEUE_ENABLE=0 \
  bash vllm-ascend/tools/verify_tree_operator_sources.sh "$PWD/operator-src"
```

服务验收建议使用同一权重、prompt 集和采样参数分别跑固定/共享，每种都覆盖 BS1 与 BS4；再以同样输入比较 K=1/K=2。报告接受长度时分母用参与验证的全部请求轮次，含只取得 anchor 的行。平均值为 `1 + 接受草稿节点总数 / 请求轮次总数`。算子单测、服务生成、目标图回放率和吞吐分别记录。
