# HY4 独立 Decode 的适配器改动

本分支从 `main`（`d94484b0`）创建，保留 2026-12-25 17:57 至 12-28 本次会话中用于 vLLM 0.33 的实测版本。当前主线已升级到 0.36，其稀疏索引接口与测试容器不同，因此默认安装继续使用主线实现。

[适配器补丁](1225_d/target9k/sgate_adapter.patch) 基于容器原装包，便于审阅。对应的[两个源文件](1225_d/target9k/source/sgate/hcu_adapter) 将分页 MQA 和 top-k 选择接入插件，并从实验目录读取 INT8 矩阵乘法计划。

复现时使用同一分支名下 `vllm-plugin-das/experiments/hy4_decode` 中的说明和完整补丁。完整补丁已包含这里的两处改动，无需重复应用。
