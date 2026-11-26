# LongBench Qasper 小样本

来源：[LongBench 官方数据](https://huggingface.co/datasets/zai-org/LongBench)，`data.zip` 中 `data/qasper.jsonl` 的前 8 条，保持原始文件顺序和记录字段，没有按实验效果选择样本。

Qasper 原始数据由 Allen Institute for AI 发布：Pradeep Dasigi、Kyle Lo、Iz Beltagy、Arman Cohan、Noah A. Smith、Matt Gardner，*A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* (2021)。[原始数据集及许可](https://huggingface.co/datasets/allenai/qasper)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。LongBench 构建者对原数据进行了基准格式转换；本仓库仅选取前 8 条，不改写正文或问题。请保留这些来源与署名。

`manifest.json` 保存原始压缩包、子集的 SHA256 和样本 ID。子集约 200 KB，随仓库分发以免云端重新下载完整数据。

实验使用完整问题及正文；超出长度预算时，仅保留正文的首尾 token，并在结果中记录原长、实际长度和截断标记。512/1024/2048 是受控输入长度上限，不是原数据集的天然长度分布。脚本比较缓存完整性、多步生成一致性和固定 KV 池完成率，不计算标准 LongBench QA 分数。
