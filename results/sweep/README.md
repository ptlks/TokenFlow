# 多给一些 KV 位置，哪类请求先受益

[离线交互图](index.html) · [汇总](summary.csv) · [逐题配对](paired.csv) · [逐条回放结果](requests.csv) · [环境](conditions.csv)

[上一轮](../blocking/README.md)里，上限 256 的 96 条请求有 68 条没排上。这次固定 adaptive-turn 调度规则，换三组新题，每组都测三种预算。

|逻辑预算|上限 32 完成|上限 96 完成|上限 256 完成|总完成|两秒内首字且完成|可见 token|
|---:|---:|---:|---:|---:|---:|---:|
|640|63|54|22|139|136|12004|
|1024|51|50|36|137|134|14256|
|8192|43|46|41|130|122|14098|

每档输出上限各 72 条，每种预算共 216 条。上限 256 的完成数从 22 条增至 41 条。但四个槽都有人时，再多的 KV 也没法让第五条立即开始。上限 32 的完成数反而从 63 条降到 43 条。8192 组实际预留峰值只到 1170。这里的长短按用户给的输出上限划分，无法知道没排上队的请求最终会输出多少。

三组各 72 个 OASST1 英文首问，组间无重叠，同组保持题序和上限。每秒 6 条，排队限时两秒，shadow 模式。第 1 组测试顺序为 640、1024、8192，后两组各向左轮换一位。每次启动先预热 24 条，不计分。RTX 4070 Laptop，Qwen2.5-3B-Instruct Q4_K_M，llama.cpp b13689。三种设置下引擎都分配 8192 个逻辑位置，不能用这组实验推断物理显存节省。

从项目根目录执行。第一行复算已归档记录，需要先编译 CPU 版。后两行重新采集和分析，需要模型和 OASST1。

~~~bash
python3 tools/kv_report.py results/sweep build/sweep-check
python3 tools/kv_experiment.py build/sweep-new
python3 tools/kv_report.py build/sweep-new build/sweep-report
~~~
