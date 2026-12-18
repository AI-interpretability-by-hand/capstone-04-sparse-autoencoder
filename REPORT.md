# P4 · Reference report / 参考报告

[Brief · 任务](README.md) · [Saved measurements · 逐项结果](reference.json) · [Code · 代码](solution.py)

## Train a sparse autoencoder

**Across three seeds, increasing the penalty from 0 to 0.12 raised median coverage from zero to seven of eight directions while increasing reconstruction error.**

| Penalty | Median relative squared error | Median active units | Coverage by seed (7, 17, 27) |
|---|---:|---:|---|
| 0 | 0.000058 | 9.11 | 0, 0, 0 |
| 0.035 | 0.005052 | 2.07 | 3, 5, 4 |
| 0.12 | 0.032388 | 1.26 | 5, 8, 7 |

Every run reported zero dead units on this evaluation set. The strongest penalty recovered more ground-truth directions on each paired seed. It sacrificed reconstruction accuracy. The expected true active count is 8 × 0.13 = 1.04.


### What could invalidate the interpretation?

Coverage is a thresholded geometric score. An active atom can align well and still respond to unrelated mixtures. A reversal under another preregistered cosine threshold would limit the penalty ranking to the original matching rule.


### Transfer study

Train on activations from a fixed layer, splitting by document. Before inspecting test documents, name one behavior and define a size-matched random-direction control for feature removal. Report both loss and the behavior score.


## 训练稀疏自编码器

**在三组种子下，把稀疏惩罚从 0 增至 0.12，找回的方向数中位数从 0 增至 7 个，代价是重建误差上升。**

三种惩罚从小到大，相对平方误差中位数分别约为 0.000058、0.005052、0.032388，平均活跃单元数的中位数为 9.11、2.07、1.26。评估集上九次训练都没有死单元。最大惩罚在三个配对种子上都找回更多真实方向，同时牺牲了重建精度。真实活跃源数的期望是 8 × 0.13 = 1.04。

### 什么会推翻解释？

覆盖数是几何阈值指标。方向对齐的活跃单元仍可能响应无关混合。若另一项预设阈值下排序反转，关于惩罚优劣的结论就只能限定在原匹配规则内。

### 迁移研究设计

在固定层激活上训练，按文档切分。看测试文档前指定一种行为和同等大小的随机方向移除对照。同步报告损失与行为分数。

The measurements above come from the packaged calculation. The transfer study is a proposed experiment. 上述测量取自本目录的实际计算。迁移研究为待执行的实验设计。
