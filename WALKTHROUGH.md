# P4 · Train a sparse autoencoder / 训练稀疏自编码器

[Project brief · 项目说明](README.md)

## 1. Predict the winning dictionary · 先押一个字典

[starter.py · 31](starter.py#L31)

Imagine receiving two dictionaries for a set of hidden states. The first reconstructs almost every number to four decimal places. The other makes visible errors but uses very few coefficients. Which would you trust to identify the directions that generated the states? We will construct those directions ourselves and then withhold them from the learning algorithm.

两本字典中，一本几乎能把每个数恢复到小数点后四位，另一本误差明显却只用少量系数。哪本更可能识别产生状态的方向？我们先亲自构造这些方向，训练时再把它们藏起来。

## 2. Construct a ground truth · 建立已知答案

[solution.py · 12](solution.py#L12)

Start with the five coordinate axes. Add a direction pointing against the first two axes together, another against the next pair, and one combining the last two axes with unequal signs. Normalize all eight rows. The dictionary now contains more directions than the dimension of the state space, so the rows cannot all be mutually perpendicular.

从五条坐标轴开始，增加同时指向前两轴反向的方向、指向接下来两轴反向的方向，再用不同符号组合最后两轴。归一化八行。方向数超过状态维数，它们不可能全部相互垂直。

## 3. Draw a sparse mixture · 抽出混合系数

[solution.py · 20](solution.py#L20)

For each of seven hundred and sixty eight rows, sample eight independent switches. Each switch turns on with probability thirteen percent. Multiply active entries by a random amplitude between zero point four and one point six. Compute the expected number of active sources per row. Eight times thirteen hundredths gives one point zero four, including the occasional completely silent row.

七百六十八行各抽八个独立开关，每个以百分之十三的概率开启，开启后乘零点四到一点六的随机幅度。每行活跃源数的期望是八乘零点一三，得到一点零四，偶尔也有全静默行。

## 4. Hide the source labels · 把答案隔离

[solution.py · 21](solution.py#L21)

Multiply the source coefficients by the known dictionary, then add a small independent noise term. The saved file contains a split flag and only the five observed coordinates. The optimization gets five hundred and seventy six training rows. Reserve the remaining one hundred and ninety two for evaluation. Never pass the source atoms into the training function.

系数乘真实字典，加少量独立噪声。文件只含切分标记和五个观测坐标。五百七十六行训练，其余一百九十二行留作评估。不要把真实方向传入训练函数。

## 5. Align the shapes · 对齐矩阵维度

[solution.py · 44](solution.py#L44)

We give the learner twelve candidate directions. The decoder has twelve rows and five columns. The encoder has five rows and twelve columns. It begins at half the transpose of the decoder and evolves independently afterward. Draw the matrix products for a batch of ten examples. The intermediate code should have ten rows and twelve columns.

学习器有十二条候选方向。解码器十二行五列，编码器五行十二列，初始化为解码器转置的一半，之后独立更新。画出十个样本的矩阵乘法，中间编码应有十行十二列。

## 6. Build the loss · 逐项写损失

[starter.py · 31](starter.py#L31)

Task one asks for a scalar loss and three gradients. Begin with a matrix product and a broadcast bias. Apply the positive part of each preactivation. Multiply that nonnegative code by the decoder and subtract the input. Square each error entry, sum across coordinates and examples, and multiply by one half. Keep the penalty separate for now.

第一题输出标量损失和三组梯度。先矩阵乘法加广播偏置，逐项取正部。非负编码乘解码器再减输入。误差逐项平方，对坐标和样本求和再乘二分之一。惩罚先单列。

## 7. Average over examples · 按样本求平均

[solution.py · 35](solution.py#L35)

The code is nonnegative, so its absolute sum reduces to an ordinary sum. Multiply it by the sparsity coefficient and add it to the squared error term. Divide both terms by the number of examples. If you averaged one over all coordinates and the other over all latent units, you would implicitly change the balance between the two objectives.

编码非负，绝对值和等于普通求和。乘稀疏系数，加到平方误差项上，两项一起除以样本数。若一项按坐标平均、另一项按潜变量平均，会暗中改变两者的相对权重。

## 8. Differentiate the decoder · 从解码器反传

[solution.py · 37](solution.py#L37)

Follow a perturbation of one decoder entry. Its contribution to reconstruction scales with the activation of that latent unit. Multiply the transpose of the code by the error matrix and divide by the number of examples. The result must have the decoder shape. The sparsity term has no direct decoder dependence because the encoder weights are separate.

只改一个解码器元素，重建变化按对应潜变量的激活缩放。编码转置乘误差矩阵再除以样本数，形状应与解码器相同。编码器参数独立，所以稀疏项对解码器没有直接依赖。

## 9. Cross the ReLU gate · 经过激活门

[solution.py · 38](solution.py#L38)

Propagate the error through the transposed decoder. Add the penalty coefficient at every active latent coordinate. Multiply by the indicator that the preactivation was positive. We choose a derivative of zero exactly at the kink. Finally multiply by the input transpose for the encoder gradient and sum over examples for the bias gradient. Divide by the batch size once.

通过解码器转置反传误差。活跃坐标加稀疏系数，再乘预激活为正的指示量，折点处导数取零。输入转置左乘得到编码器梯度，沿样本求和得到偏置梯度。批量大小只除一次。

## 10. Check gradients numerically · 以差分检查梯度

[test_project.py · 19](test_project.py#L19)

Before training, inspect the gradient test. It deliberately uses three input coordinates and four latent units, making hard coded shapes fail immediately. Perturb each parameter up and down by one millionth. Subtract the two losses and divide by twice the perturbation. Restore the exact original parameter before moving on to the next entry.

训练前看梯度测试。故意用三维输入和四个潜变量，写死形状就会失败。每个参数上下各动百万分之一，损失差除以两倍扰动。检查下一项前先精确恢复原参数。

## 11. Control dictionary scale · 为什么约束长度

[solution.py · 25](solution.py#L25)

Take any decoder row and double its length. Halve the matching encoder column and its bias. Positive homogeneity of the activation leaves the reconstruction unchanged, but the contribution of this latent unit to the penalty drops by half. This is a loophole in the objective. Project decoder rows back to unit length after every update.

某条解码方向长度翻倍，对应编码列和偏置减半。激活的正齐次性使重建不变，但该单元的惩罚减半。这是目标函数的漏洞。因此每次更新后把解码行投回单位长度。

## 12. Allocate optimizer state · 建立两组状态量

[starter.py · 44](starter.py#L44)

Task two uses Adam. Allocate two arrays per parameter with matching shapes. The first tracks an exponential average of gradients. The second tracks an exponential average of squared gradients, entry by entry. Initialize both to zero. Do this once outside the training loop. Initializing inside the loop would discard the accumulated history at every step.

第二题用 Adam。每个参数配两个同形数组，分别跟踪梯度和逐元素梯度平方的指数均值。循环外初始化为零。若放进循环，每一步都会丢掉历史。

## 13. Derive the first step · 还原第一步

[solution.py · 53](solution.py#L53)

Start the update counter at one. The first gradient enters the moving average with weight one tenth, and its square enters the other average with weight one thousandth. Divide by the corresponding bias correction factors. At the first step these corrections recover the current gradient and its square exactly, giving you a useful numerical test.

更新计数从一开始。首次梯度以十分之一进入均值，平方以千分之一进入另一均值。分别除以对应偏差校正项。第一步恰好还原当前梯度及其平方，正好可用来做数值测试。

## 14. Check the parameter references · 查参数与引用

[test_project.py · 54](test_project.py#L54)

Run the first step test. It computes the expected update directly, using the same small constant outside the square root, then normalizes the decoder. A common failure here is assigning a new decoder array to a local variable while the parameter list still references the old array. Use a slice assignment to update the existing object.

运行首步测试。直接计算预期更新，根号外加同一小常数，再归一化解码器。常见错误是局部变量改指向新数组，而参数列表仍指旧数组。用切片赋值更新原对象。

## 15. Choose four measurements · 选择四类指标

[starter.py · 50](starter.py#L50)

Task three needs four measurements. Relative reconstruction error compares total squared error with total squared input magnitude. The average active count measures the size of a code. A dead unit never fires above our threshold on the evaluation split. Coverage asks which known directions have at least one close, active decoder match. Keep every metric in your output.

第三题有四个指标。相对重建误差是总平方误差除以输入总平方和，平均活跃数衡量编码大小，死单元在评估集始终不超过阈值，覆盖数统计有活跃解码方向接近的真实方向。四项都保留。

## 16. Exclude inactive rows · 先去除死单元

[solution.py · 68](solution.py#L68)

Use a threshold of one millionth to count activations. Reduce over examples to identify live units. Now compare the source atoms with only those decoder rows. A unit that never contributes could have a perfect geometric match by accident. The dead unit test constructs exactly this case, using the correct directions and a completely silent encoder.

活跃阈值为百万分之一。沿样本轴识别活单元，只拿它们的解码方向和真实方向比较。完全不参与计算的单元也可能碰巧几何吻合。死单元测试使用正确方向和全静默编码器构造这一情况。

## 17. Interpret coverage · 解释覆盖率

[solution.py · 70](solution.py#L70)

The atoms and decoder rows have unit length. Their matrix of dot products gives cosine similarities. For each source atom, take the largest signed cosine and count it as covered at zero point nine five or above. Using absolute values would also reward directions facing backward, which have a different meaning when activation coefficients are constrained to be positive.

真实方向和解码行都是单位向量，点积矩阵给出余弦。每条真实方向取最大带符号余弦，至少零点九五算覆盖。若取绝对值，反方向也会获奖，但正系数约束下反方向含义不同。

## 18. Pair the nine runs · 配对九次训练

[solution.py · 76](solution.py#L76)

Keep the data fixed. Train with no sparsity cost, then with coefficients of zero point zero three five and zero point one two. Use the same three initialization seeds for each condition. This gives nine runs arranged in three matched groups. Within a seed, changes in the initialization cannot explain differences between penalty settings.

固定数据，用零、零点零三五和零点一二三个惩罚值训练，每种条件复用三组初始化种子，形成九次训练、三个配对组。同一种子内的差异不能归因于初始化变化。

## 19. Inspect the dense solution · 读无惩罚结果

[reference.json · 5](reference.json#L5)

Look at the first seed with no penalty. The reconstruction error is less than one ten thousandth of the input energy. Almost ten latent units are active on average. Yet none of the eight source directions clears the coverage threshold. This is a concrete warning about interpreting low reconstruction error as recovery of the underlying factors.

看无惩罚的首个种子。重建误差低于输入能量的万分之一，平均接近十个单元活跃，却没有一条真实方向达到覆盖阈值。把低重建误差直接理解为找回潜在因子会出错。

## 20. Read the middle penalty · 查看中间惩罚

[reference.json · 30](reference.json#L30)

At the middle penalty, the active count falls to roughly two. Check all three rows and sort the coverage counts by hand. You should see three, four and five recovered directions. The errors increase compared with the dense setting. Do not silently pick the seed that finds the largest number of atoms. Keep all three outcomes in the report.

中等惩罚下活跃数降到约两个。手动排序三个种子的覆盖数，得到三、四、五。误差比稠密条件更大。不要只挑找回最多方向的种子，三次结果都放进报告。

## 21. Compare the strongest penalty · 比较强惩罚

[reference.json · 52](reference.json#L52)

The largest penalty gives coverage counts of five, eight and seven across the three seeds. Their median is seven. Reconstruction now costs roughly three percent of the input energy. Decide whether that exchange would make sense for a downstream experiment that depends on one specific source direction. Overall coverage cannot tell you which source was missed.

最大惩罚下三个种子找回五、八、七条，中位数为七。重建误差约为输入能量的百分之三。如果下游只依赖某一条方向，这种交换值得吗？总覆盖数没告诉你漏掉的是哪一条。

## 22. Vary the matching rule · 改变判定阈值

[solution.py · 69](solution.py#L69)

Save the best cosine for every source before thresholding. Repeat the count at zero point eight and zero point nine nine. Use the very same fitted dictionary. Differences in these counts now come from your definition of recovery alone. Show a small table of thresholds alongside the training results so that readers can inspect this sensitivity.

阈值化之前保存每条真实方向的最佳余弦。对同一本训练好的字典改用零点八和零点九九重算。计数差异只来自对恢复的定义。把阈值表和训练结果放在一起展示敏感性。

## 23. Change the co-occurrence rate · 让特征更常共现

[solution.py · 20](solution.py#L20)

For a transfer experiment, sample a fresh evaluation batch with each source active half the time. Keep amplitudes, noise and dictionary fixed. Compare relative errors on both distributions. A dictionary that works on isolated directions can fail when many directions combine, even if every source has a close match. Record the activation count alongside reconstruction error.

迁移实验重新生成评估批次，让每个源有一半时间活跃。保持幅度分布、噪声和字典不变，比较两种分布的误差。单方向效果好并不保证多方向组合也好。重建误差旁记下活跃数。

## 24. Transfer to model states · 迁移到模型激活

[test_project.py · 42](test_project.py#L42)

To extend the study to real hidden states, split by document and train your dictionary on one fixed layer. True source atoms are then unavailable. Replace oracle coverage with a held out intervention on a named behavior, using equally sized random controls. Specify which outcome would make you reject a proposed feature interpretation even if reconstruction stays excellent.

推广到真实隐状态时按文档切分，固定一层训练字典。没有已知真实方向，就改用指定行为的留出干预，并配上等规模随机对照。写明即使重建极佳，什么结果仍会让你放弃该特征解释。
