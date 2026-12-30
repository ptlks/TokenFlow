# 追问等上一条收完再发，会更快吗？

[逐条对照两个计时起点](index.html) · [配对数据](paired.csv) · [统计汇总](summary.csv) · [逐请求](requests.csv) · [运行条件](conditions.csv)

[执行槽实验](../width/README.md)里，没命中前缀的追问都在上一条完成前就获准执行。这次固定 8 个执行槽，让客户端试两种发法。第一组按计划时刻发出所有请求。第二组只在同一会话的上一条还没收完时推迟追问，其他会话继续按计划发送。

**两组都从原计划时刻开始计时**，等待组的追问首字 P95 从 1204.1 ms 降到 794.6 ms。48 对追问里，31 条提前、17 条推迟。改善主要来自发送更密的第二轮。

![每轮 24 对追问，比较从相同计划时刻到首字的延迟差](followup.png)

## 等待要算在谁头上？

|追问指标|按时发送|等上条收完|
|---|---:|---:|
|前缀命中|19/48|47/48|
|从实际发送到首字 P95|1204.0 ms|312.4 ms|
|从计划发送到首字 P95|1204.1 ms|794.6 ms|
|从计划发送到收完 P95|1972.3 ms|1415.9 ms|
|从实际发送计时的达标数|18/48|31/48|
|从计划发送计时的达标数|18/48|24/48|

等待组有 25 条追问因上一条未收完而延后发送。只从实际发送开始计时，会多算 7 条达标。例如第 2 轮第 3 条请求，等待组命中 256 个 token，发送后 232.1 ms 就看到了首字。但它在发送前等了 539.1 ms，从原计划算一共 771.3 ms，比按时发送的 311.7 ms 晚了 459.6 ms。

## 其他会话也受影响

|轮次|计划首发到末发|按时发送组追问命中|等待组追问命中|按时发送组全部达标|等待组全部达标|
|---|---:|---:|---:|---:|---:|
|1|9.55 s|19/24|24/24|37/48|41/48|
|2|6.06 s|0/24|23/24|0/48|21/48|

两轮合计，达标数从 37/96 增至 62/96。新增的 25 条中，首轮请求净增 19 条，追问净增 6 条。实际预填充从 44694 降到 34006 个 token。第二轮每次模型调用的平均活跃请求数从 7.13 降到 5.06。发送节奏、组批和复用同时变化，无法分离各自的贡献。

这次测的是客户端发送规则，服务端仍按 FCFS 调度。追问内容取自数据集，已知下一条要发送的消息，不依赖模型当场生成的文字。等待组仍有一次未命中。两轮回放不足以决定其他负载的默认行为。

## 换两份计划再测，命中更多就一定更快吗？

保留对话、设备、模型、可执行文件和达标门槛，按顺序使用第 3、4 轮的随机种子。换了到达间隔与会话顺序，重新启动四次服务，共 192 条请求，全部完成。复测独立汇总，没有并入上面的两轮结果。

|轮次|计划首发到末发|按时发送命中|等待组命中|按时发送首字 P95|等待组首字 P95|等待组首字提前|
|---|---:|---:|---:|---:|---:|---:|
|3|9.15 s|15/24|24/24|902.8 ms|660.8 ms|19/24|
|4|9.20 s|16/24|24/24|650.0 ms|765.8 ms|13/24|

表里只比较追问，统一从计划时刻计时。**第 4 轮全部命中，首字 P95 仍然增加了 115.7 ms。** 如果从实际发送才开始计时，等待组这一项只有 296.4 ms，会得出相反的判断。

![第 3、4 轮逐条比较追问首字时间](repeat/followup.png)

复测两轮合计，等待组 48 条追问里 32 条提前、16 条推迟，配对提前量中位数只有 2.5 ms。按两项延迟门槛同时判定，追问达标从 29/48 增至 33/48，全部请求从 67/96 增至 81/96。不同轮次的收益差别很大，不建议仅凭命中率决定是否让追问等待。

[复测逐条对照](repeat/index.html) · [复测配对数据](repeat/paired.csv) · [复测汇总](repeat/summary.csv) · [运行条件](repeat/conditions.csv)

## 复算和重跑

- WSL2、RTX 4070 Laptop、Qwen2.5-3B-Instruct Q4_K_M、llama.cpp b13689。8 个执行槽、8 个序列编号、8192 个 KV 位置、空闲前缀上限 4096、按 64 分块及对齐，开启分阶段计时。四次启动各预热 16 条，192 条正式请求全部完成，每条输出 24 个可见 token。
- 每轮复用同一份 24 段 OASST1 对话和每秒 6 条的计划，首轮先测按时发送，再测等待，第二轮反向。两组都重新采集。每个会话发送一次 3 条消息的历史，再追加到 5 条。
- `planned_ttft_ms = lag_ms + ttft_ms`。逐条相加后取最近秩 P95。`held_ms` 是等待组从计划时刻到上一条收完之间必须等的时间，最低为零。`send_overhead_ms` 是剩余的发送偏差。每条从计划时刻起 500 ms 内收到首字、服务端平均输出间隔不超过 25 ms 才计入 `planned_met`。达标吞吐分母是各轮从首条计划时刻到末次收完的时长之和。
- 图中只给追问编号。[页面](index.html)从 1 开始给该轮全部请求编号，CSV 的 `index` 从 0 开始。`saved_ms` 为按时发送组减去等待组的首字延迟，两边均含发送前等待。

离线复算需要 Python 3.11+ 标准库。绘图另需 [Matplotlib](../../tools/requirements-plot.txt) 和中文字体。

~~~bash
python3 tools/followup_report.py results/followup build/followup-check
python3 tools/plot_followup.py results/followup build/followup-check
~~~

按[运行说明](../../docs/usage.md)准备模型和服务、[OASST1](../dialogue/README.md) 及分词工具。确保本机 18098 端口空闲，采集到新目录。

~~~bash
python3 tools/width_load.py build/new-followup --followups
python3 tools/followup_report.py build/new-followup build/new-followup-report --verify-data
~~~

复测使用第 3、4 轮。用 `--first-trial` 选择两轮中第一轮的编号，采集、复算和绘图要使用同一个值。前两行可直接复算已归档的复测，后两行在本地重新采集。

~~~bash
python3 tools/followup_report.py results/followup/repeat build/followup-repeat-check --first-trial 3
python3 tools/plot_followup.py results/followup/repeat build/followup-repeat-check --first-trial 3
python3 tools/width_load.py build/new-repeat --followups --first-trial 3
python3 tools/followup_report.py build/new-repeat build/new-repeat-report --first-trial 3 --verify-data
~~~
