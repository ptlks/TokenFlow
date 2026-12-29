# 被超过一次以后，什么时候该轮到它

[逐条回放](index.html) · [配对结果](contrasts.csv) · [分组统计](outcomes.csv) · [运行条件](conditions.csv)

[上次实验](../dispatch/README.md)里，第 49 条请求被超过了三次。只有一次，当时的空位足够它开跑。假如第一次被超过后就禁止所有人往前走，空位又会白白浪费。

## 五条请求就能看出区别

在项目根目录编译好 CPU 版后，分别跑下面三行。时间单位是模拟轮次。

~~~bash
build-cpu/replay traces/turn.tsv --capacity 100 --slots 2 --policy adaptive --detail
build-cpu/replay traces/turn.tsv --capacity 100 --slots 2 --policy adaptive --skip-limit 1 --detail
build-cpu/replay traces/turn.tsv --capacity 100 --slots 2 --policy adaptive-turn --detail
~~~

1 号占 60 个位置，还剩 40 个。2 号需要 70 个，3 号需要 40 个。第 1 轮来了个更短的 4 号，先跑两轮。第 3 轮空位还回来，5 号也到了。

- `adaptive` 先选更短的 5 号。
- `adaptive-one` 只允许被超过一次。2 号进不去，后面的人只能一起等到第 20 轮。
- `adaptive-turn` 此时保护 3 号。因为它已经让过一次，而且现在放得下。2 号还放不下，暂时不挡路。

[调度器](../../src/scheduler.cpp)从前往后扫描，记住符合保护条件的请求中最大的一笔预留。后面的候选必须留下一个执行槽和至少这么多位置。取最大值只够保护一次选择机会，不保证同时跑完所有等待者。原来的四次上限和两秒等待保护仍生效。

## 换到真实模型

RTX 4070 Laptop、Qwen2.5-3B-Instruct Q4_K_M、4 个槽、640 个逻辑 KV 位置。用 72 条新 OASST1 英文首问，每秒发 6 条，输出上限 32、96、256 各 24 条。第二轮反转题序和策略顺序。每次启动先预热 24 条，六次启动共回放核对 18838 轮。排队满两秒才拒绝，预测只做记录。

|策略|第一轮按时|第二轮按时|完成|上限 256 完成|让过一次后又丢掉可用机会的请求|
|---|---:|---:|---:|---:|---:|
|adaptive|48|37|88|17|14|
|adaptive-one|39|41|84|15|0|
|adaptive-turn|45|53|98|15|0|

每轮分母 72。按时指客户端两秒内收到首段非空文本且流正常结束，达到输出上限也算完成。两轮合计，新规则让 29 条从没赶上变成赶上，另有 16 条反过来。两轮用的是同一批题，结果方向又相反，所以固定规则后另外做了[四组复测](../replications/README.md)。

## 复算

第一行读取存档，无需显卡。第二行在[准备好模型和数据](../../README.md)的机器上重新采集，使用新目录。

~~~bash
python3 tools/trace_report.py --turns results/turns build/turn-check
python3 tools/trace_collect.py --turns build/new-turns
~~~
