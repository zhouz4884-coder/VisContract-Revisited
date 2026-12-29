# A1 与 A2 端点检查

原始页号按旧清单。Reg 是首词定位，Old 是原私有源，Mech 是实际全局源。主体分支只使用自己当前的查询与生成历史。首词相同不能证明完整生成闭合。

## 旧私有作用范围

旧输出一致率按每页每臂的首问和自主二问同时一致计。仅当主程序正式传入评分器时，最后一列才有任务分。旧版的原生加差联合移植与整体重建端点分列。

|组|旧回归|end/joint 分叉页|end/cc11|old/cc00|旧无操作|旧局部最大差|joint−end U|
|---|---|---|---|---|---|---|---|
|OldB 1.25|408/408|2|1|1|0|0.0845394|0|
|OldE 1.25|408/408|0|0|3|0|0.0335331|0|
|OldN 1.25|408/408|2|2|2|0|0.0180812|4.00641|
|OldM 1.25|408/408|2|1|2|0|0.0190196|8.33333|

### 旧版 end 与 joint 的首个自主分叉

按旧运行顺序给出第一处不同的生成词，词次从 1 起算并包含真实终止符。层号从 0 起算。这里只在输入历史相同且确有该步钩子时解释层内差异。

|组|旧槽|页号|阶段|第几词|同输入|词元 ID|前二间隔|起始层|注意力差|投影后差|层后差|查询首差层|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|OldB 1.25|5|10|own|1|True|9231/20002|0.09375/0.0625|4|0.125|0.5|0.5|5|
|OldN 1.25|11|5|own|4|True|106/573|0/0.4375|4|0.015625|0.03125|2|5|
|OldM 1.25|18|35|first|4|True|106/236764|0/0.125|4|0.015625|0.0078125|4|5|

## 物理源与数值控制

映射从实际读取层指向档案物理源。逐页核对所有读者与分组，未重复计价。attention softcap 来自调用参数，不能凭它判断最终词表是否有 softcap。

|组|页数|读层→源|查询头/KV头/维度|缩放|注意力 softcap|
|---|---|---|---|---|---|
|OldB 1.25/J|24|4→4、9→9|8/1/512|1|无|
|OldE 1.25/J|24|5→5、11→11、17→17|8/2/512|1|无|
|OldN 1.25/J|24|4→4、9→9、14→14|8/2/256|1|无|
|OldM 1.25/J|24|4→4、9→9、14→14|8/2/256|1|无|

FP32 误差按有效查询位置取最大。容差比为分量误差除以 1e−5 加 1e−4 倍参考绝对值。FP64 仅覆盖详细定位页的末个有效预测查询。末两种 logits 差限制在相同提示、前一回答词均相同的步骤。

|组|两公式差|容差比|超限页|FP64 显式差|FP64 平移差|原生与直接差|direct/shift logits|direct/split logits|关钩失败/已查|
|---|---|---|---|---|---|---|---|---|---|
|OldB 1.25/J|4.19617e-05|0.531773|0|1.71853e-05|2.92297e-05|0.0840664|0|1.9375|0/2|
|OldE 1.25/J|1.14441e-05|0.166118|0|1.39476e-05|1.38181e-05|0.0357952|0|1.17188|0/1|
|OldN 1.25/J|7.62939e-06|0.165563|0|5.39979e-06|5.67483e-06|0.0193133|0|1.375|0/2|
|OldM 1.25/J|8.10623e-06|0.194779|0|3.4178e-06|4.74871e-06|0.0195322|0|3.03125|0/2|

## 序列分叉

每格按 LS/IP 给出至少一处不一致的页数，逐词含实际终止符。固定二问只记首词，后续自主问答独立运行。Reg 只检查首词。

|组|单条/同批原生|原生/split|原生/shift|direct/split|direct/shift|
|---|---|---|---|---|---|
|OldB 1.25/J|2/0|2/3|2/0|0/3|0/0|
|OldE 1.25/J|4/0|1/0|4/0|5/0|0/0|
|OldN 1.25/J|2/3|2/1|1/2|1/2|0/0|
|OldM 1.25/J|1/2|2/1|1/1|1/2|0/0|

### 每项首个分叉例

按旧清单选最早一页，词序号从 0 起。若第二问历史已不同，不把后续分歧视为同输入偏差。缺少详细钩子时不补推层号。

|组|条件|分叉页数|首个页号|阶段|词序号|同提示|前二间隔|首层|首个差异点|
|---|---|---|---|---|---|---|---|---|---|
|OldB 1.25|J/solo0__split00|1|51|first|0|True|0/0.15625|—|—|
|OldB 1.25|J/native0__split00|2|51|first|0|True|0.15625/0.15625|—|—|
|OldB 1.25|J/solo0__shift00|1|51|first|0|True|0/0.125|—|—|
|OldB 1.25|J/native0__shift00|2|51|first|0|True|0.15625/0.125|—|—|
|OldB 1.25|J/solo0__native0|2|51|first|4|True|0.125/0.1875|—|—|
|OldB 1.25|J/solo1__split11|3|51|first|0|True|0.03125/0.0625|—|—|
|OldB 1.25|J/native1__split11|3|51|first|0|True|0.046875/0.0625|—|—|
|OldB 1.25|J/direct1__split11|3|51|first|0|True|0.078125/0.0625|—|—|
|OldB 1.25|legacy/end__joint|2|10|own|0|True|0.09375/0.0625|4|attention|
|OldB 1.25|legacy/end__cc11|1|51|first|0|True|0.140625/0.046875|—|—|
|OldB 1.25|legacy/old__cc00|1|51|first|0|True|0.09375/0|—|—|
|OldB 1.25|legacy/joint__cc11|1|10|own|0|True|0.0625/0.25|4|attention|
|OldE 1.25|J/solo0__split00|5|79|own|0|True|0/0.125|—|—|
|OldE 1.25|J/native0__split00|1|88|own|0|True|0/0.125|—|—|
|OldE 1.25|J/direct0__split00|5|10|fixed|0|True|0.125/0|—|—|
|OldE 1.25|J/solo0__shift00|3|79|own|0|True|0/0.125|—|—|
|OldE 1.25|J/native0__shift00|4|10|fixed|0|True|0/0.125|—|—|
|OldE 1.25|J/solo0__native0|4|79|own|0|True|0/0.125|—|—|
|OldE 1.25|legacy/old__cc00|3|79|own|0|True|0/0.125|—|—|
|OldN 1.25|J/native0__split00|2|10|own|0|True|0.25/0.125|—|—|
|OldN 1.25|J/direct0__split00|1|10|own|0|True|0.125/0.125|—|—|
|OldN 1.25|J/solo0__shift00|1|10|own|0|True|0.5/0.125|—|—|
|OldN 1.25|J/native0__shift00|1|92|first|8|True|0.1875/0.125|—|—|
|OldN 1.25|J/solo0__native0|2|10|own|0|True|0.5/0.25|—|—|
|OldN 1.25|J/solo1__split11|2|51|own|11|True|0.25/0|—|—|
|OldN 1.25|J/native1__split11|1|5|first|1|True|0.115234/0.214294|—|—|
|OldN 1.25|J/direct1__split11|2|5|first|1|True|0.0957031/0.214294|4|attention|
|OldN 1.25|J/solo1__shift11|2|5|first|1|True|0.0385742/0.0957031|—|—|
|OldN 1.25|J/native1__shift11|2|5|own|3|True|0.0625/0.125|—|—|
|OldN 1.25|J/solo1__native1|3|5|first|1|True|0.0385742/0.115234|—|—|
|OldN 1.25|legacy/end__joint|2|5|own|3|True|0/0.4375|4|attention|
|OldN 1.25|legacy/end__cc11|2|5|first|1|True|0.108521/0.0935059|4|attention|
|OldN 1.25|legacy/old__cc00|2|10|own|0|True|0/0.125|—|—|
|OldN 1.25|legacy/joint__cc11|1|5|first|1|True|0.00683594/0.0935059|4|attention|
|OldM 1.25|J/solo0__split00|1|60|first|2|True|0.0625/0.125|—|—|
|OldM 1.25|J/native0__split00|2|60|first|2|True|0/0.125|—|—|
|OldM 1.25|J/direct0__split00|1|60|first|2|True|0/0.125|—|—|
|OldM 1.25|J/native0__shift00|1|51|own|2|True|0/0.375|—|—|
|OldM 1.25|J/solo0__native0|1|51|own|2|True|0.125/0|—|—|
|OldM 1.25|J/solo1__split11|1|25|first|0|True|0.4375/0|—|—|
|OldM 1.25|J/native1__split11|1|5|first|1|True|0.381592/0.234863|—|—|
|OldM 1.25|J/direct1__split11|2|5|first|1|True|0.0222473/0.234863|—|—|
|OldM 1.25|J/solo1__shift11|1|5|first|1|True|0/0.0222473|—|—|
|OldM 1.25|J/native1__shift11|1|25|first|0|True|0.4375/0.25|—|—|
|OldM 1.25|J/solo1__native1|2|5|first|1|True|0/0.381592|—|—|
|OldM 1.25|legacy/end__joint|2|35|first|3|True|0/0.125|4|attention|
|OldM 1.25|legacy/end__cc11|1|25|first|0|True|0.25/0.25|—|—|
|OldM 1.25|legacy/old__cc00|2|60|first|2|True|0/0.1875|—|—|
|OldM 1.25|legacy/joint__cc11|1|35|first|3|True|0.125/0|4|attention|

## 分级

私有单布局不含两策略 H。主判级与补充原生偏置分别报告。严格联合要求两路都达到原生闭合。仍需主程序核对完整旧批、模型组和预设方向。

|组|显式双实现|原生偏置|严格联合|原生序列|匹配序列|局部|关钩|
|---|---|---|---|---|---|---|---|
|OldB 1.25/J|UNRESOLVED|—|—|False|False|True|True|
|OldE 1.25/J|UNRESOLVED|—|—|False|False|True|True|
|OldN 1.25/J|UNRESOLVED|—|—|False|False|True|True|
|OldM 1.25/J|UNRESOLVED|—|—|False|False|True|True|
