# A1 与 A2 端点检查

原始页号按旧清单。Reg 是首词定位，Old 是原私有源，Mech 是实际全局源。主体分支只使用自己当前的查询与生成历史。首词相同不能证明完整生成闭合。

## 物理源与数值控制

映射从实际读取层指向档案物理源。逐页核对所有读者与分组，未重复计价。attention softcap 来自调用参数，不能凭它判断最终词表是否有 softcap。

|组|页数|读层→源|查询头/KV头/维度|缩放|注意力 softcap|
|---|---|---|---|---|---|
|SecondB 1.25/J|48|4→4、9→9、14→14、19→14、24→14、29→14、34→14|8/1/512|1|无|
|SecondB 1.25/F|48|4→4、9→9、14→14、19→14、24→14、29→14、34→14|8/1/512|1|无|
|SecondB 1.5/J|48|4→4、9→9、14→14、19→14、24→14、29→14、34→14|8/1/512|1|无|
|SecondB 1.5/F|48|4→4、9→9、14→14、19→14、24→14、29→14、34→14|8/1/512|1|无|
|SecondE 1.25/J|48|5→5、11→11、17→17、23→23、29→23、35→23、41→23|8/2/512|1|无|
|SecondE 1.25/F|48|5→5、11→11、17→17、23→23、29→23、35→23、41→23|8/2/512|1|无|
|SecondN 1.25/J|48|4→4、9→9、14→14、19→19、24→19、29→19|8/2/256|1|无|
|SecondN 1.25/F|48|4→4、9→9、14→14、19→19、24→19、29→19|8/2/256|1|无|
|SecondM 1.25/J|48|4→4、9→9、14→14、19→19、24→19、29→19、34→19|8/2/256|1|无|
|SecondM 1.25/F|48|4→4、9→9、14→14、19→19、24→19、29→19、34→19|8/2/256|1|无|
|SecondM 1.5/J|48|4→4、9→9、14→14、19→19、24→19、29→19、34→19|8/2/256|1|无|
|SecondM 1.5/F|48|4→4、9→9、14→14、19→19、24→19、29→19、34→19|8/2/256|1|无|

FP32 误差按有效查询位置取最大。容差比为分量误差除以 1e−5 加 1e−4 倍参考绝对值。FP64 仅覆盖详细定位页的末个有效预测查询。末两种 logits 差限制在相同提示、前一回答词均相同的步骤。

|组|两公式差|容差比|超限页|FP64 显式差|FP64 平移差|原生与直接差|direct/shift logits|direct/split logits|关钩失败/已查|
|---|---|---|---|---|---|---|---|---|---|
|SecondB 1.25/J|4.19617e-05|0.531773|0|3.77043e-05|3.82407e-05|0.0864239|0|1.375|0/2|
|SecondB 1.25/F|5.34058e-05|0.616569|0|3.84936e-05|3.80407e-05|0.0880451|0|2.0332|0/2|
|SecondB 1.5/J|4.19617e-05|0.530704|0|4.87771e-05|4.71082e-05|0.0864239|0|2.75|0/2|
|SecondB 1.5/F|5.34058e-05|0.539567|0|4.18784e-05|4.27874e-05|0.0880451|0|2.38281|0/2|
|SecondE 1.25/J|1.52588e-05|0.171654|0|1.39476e-05|1.38181e-05|0.0396242|0|4.03125|0/1|
|SecondE 1.25/F|1.43051e-05|0.191428|0|1.80207e-05|1.80952e-05|0.0379066|0|1.20312|0/1|
|SecondN 1.25/J|9.05991e-06|0.173709|0|5.39979e-06|5.67483e-06|0.0193133|0|1.53125|0/2|
|SecondN 1.25/F|8.10623e-06|0.250574|0|5.44624e-06|6.14693e-06|0.0193267|0|1.4375|0/2|
|SecondM 1.25/J|8.58307e-06|0.194779|0|4.53513e-06|4.74871e-06|0.0195322|0|2.79688|0/2|
|SecondM 1.25/F|8.10623e-06|0.181858|0|4.44012e-06|5.93086e-06|0.0195308|0|2.22852|0/2|
|SecondM 1.5/J|8.58307e-06|0.194779|0|4.28725e-06|4.74871e-06|0.0195322|0|1.875|0/2|
|SecondM 1.5/F|8.10623e-06|0.181858|0|4.44012e-06|5.93086e-06|0.0195308|0|1.48438|0/2|

## 序列分叉

每格按 LS/IP 给出至少一处不一致的页数，逐词含实际终止符。固定二问只记首词，后续自主问答独立运行。Reg 只检查首词。

|组|单条/同批原生|原生/split|原生/shift|direct/split|direct/shift|
|---|---|---|---|---|---|
|SecondB 1.25/J|3/1|2/2|3/2|3/2|0/0|
|SecondB 1.25/F|4/1|4/1|3/2|5/2|0/0|
|SecondB 1.5/J|1/4|1/2|2/2|1/0|0/0|
|SecondB 1.5/F|3/4|4/3|5/3|1/0|0/0|
|SecondE 1.25/J|6/0|6/0|6/1|7/1|0/0|
|SecondE 1.25/F|3/2|4/2|4/0|0/2|0/0|
|SecondN 1.25/J|3/1|2/0|1/2|1/2|0/0|
|SecondN 1.25/F|3/2|5/1|3/1|4/2|0/0|
|SecondM 1.25/J|4/5|4/3|1/5|3/3|0/0|
|SecondM 1.25/F|0/1|1/0|2/1|3/1|0/0|
|SecondM 1.5/J|1/1|3/0|1/2|2/2|0/0|
|SecondM 1.5/F|1/2|2/3|0/1|2/2|0/0|

### 逐头偏置和零偏置

8 槽的原生与零偏置分支使用不同掩码形状。零偏置逐位检验、非零 nshift 的局部误差及相应序列检查分开。不能用同槽的 local_ok 取代完整轨迹检查。

|组|掩码|原生/假|原生/端点|假/端点|零掩码差异页|假干预差|自移植偏置|ORIG 对已用掩码 FP32|两公式容差比|
|---|---|---|---|---|---|---|---|---|---|
|SecondB 1.25/J|bf16|0/0|0/0|0/0|0|0|0|0.0804062|0.230442|
|SecondB 1.25/F|bf16|0/0|0/0|0/0|0|0|0|0.0752983|0.361956|
|SecondB 1.5/J|bf16|0/0|0/0|0/0|0|0|0|0.0804062|0.229524|
|SecondB 1.5/F|bf16|0/0|0/0|0/0|0|0|0|0.0752983|0.280862|
|SecondE 1.25/J|bf16|0/0|0/0|0/0|0|0|0|0.0182147|0.0548694|
|SecondE 1.25/F|bf16|0/0|0/0|0/0|0|0|0|0.0179453|0.0526269|
|SecondN 1.25/J|bf16|0/0|0/0|0/0|0|0|0|0.010766|0.06082|
|SecondN 1.25/F|bf16|0/0|0/0|0/0|0|0|0|0.0114853|0.0613212|
|SecondM 1.25/J|bf16|0/0|0/0|0/0|0|0|0|0.0109131|0.0713694|
|SecondM 1.25/F|bf16|0/0|0/0|0/0|0|0|0|0.0110993|0.0585797|
|SecondM 1.5/J|bf16|0/0|0/0|0/0|0|0|0|0.0109131|0.0731079|
|SecondM 1.5/F|bf16|0/0|0/0|0/0|0|0|0|0.0110993|0.0513342|

### 每项首个分叉例

按旧清单选最早一页，词序号从 0 起。若第二问历史已不同，不把后续分歧视为同输入偏差。缺少详细钩子时不补推层号。

|组|条件|分叉页数|首个页号|阶段|词序号|同提示|前二间隔|首层|首个差异点|
|---|---|---|---|---|---|---|---|---|---|
|SecondB 1.25|J/solo0__split00|4|51|first|0|True|0/0.25|—|—|
|SecondB 1.25|J/native0__split00|2|51|first|0|True|0.15625/0.25|—|—|
|SecondB 1.25|J/direct0__split00|3|92|own|4|True|0/0.125|—|—|
|SecondB 1.25|J/solo0__shift00|2|51|first|0|True|0/0.0625|—|—|
|SecondB 1.25|J/native0__shift00|3|51|first|0|True|0.15625/0.0625|—|—|
|SecondB 1.25|J/solo0__native0|3|51|first|4|True|0.125/0.1875|—|—|
|SecondB 1.25|J/solo1__split11|1|33|first|3|True|0.03125/0.09375|—|—|
|SecondB 1.25|J/native1__split11|2|81|first|3|True|0.125/0.125|—|—|
|SecondB 1.25|J/direct1__split11|2|72|first|0|True|0.125/0.25|—|—|
|SecondB 1.25|J/solo1__shift11|3|72|first|0|True|0.125/0.125|—|—|
|SecondB 1.25|J/native1__shift11|2|72|first|0|True|0.1875/0.125|—|—|
|SecondB 1.25|J/solo1__native1|1|81|first|3|True|0.125/0.125|—|—|
|SecondB 1.25|J/solo0__nshift00|3|51|first|4|True|0.125/0.125|—|—|
|SecondB 1.25|J/native12_0__native8_0|1|14|first|3|True|0.25/0|—|—|
|SecondB 1.25|J/solo1__nshift11|4|14|first|1|True|0.25/0|—|—|
|SecondB 1.25|J/native12_1__native8_1|3|14|first|1|True|0.125/0|—|—|
|SecondB 1.25|F/solo0__split00|2|80|first|5|True|0.109375/1.375|—|—|
|SecondB 1.25|F/native0__split00|4|92|first|0|True|0.09375/0.125|—|—|
|SecondB 1.25|F/direct0__split00|5|34|first|0|True|0/0.125|—|—|
|SecondB 1.25|F/solo0__shift00|5|34|first|0|True|0.125/0|—|—|
|SecondB 1.25|F/native0__shift00|3|92|first|0|True|0.09375/0.03125|—|—|
|SecondB 1.25|F/solo0__native0|4|92|first|0|True|0.1875/0.09375|—|—|
|SecondB 1.25|F/solo1__split11|1|33|first|0|True|0.125/0|—|—|
|SecondB 1.25|F/native1__split11|1|33|first|0|True|0/0|—|—|
|SecondB 1.25|F/direct1__split11|2|72|first|0|True|0/0.0625|—|—|
|SecondB 1.25|F/solo1__shift11|2|72|first|0|True|0.1875/0|—|—|
|SecondB 1.25|F/native1__shift11|2|72|first|0|True|0.125/0|—|—|
|SecondB 1.25|F/solo1__native1|1|33|first|0|True|0.125/0|—|—|
|SecondB 1.25|F/solo0__nshift00|2|92|first|0|True|0.1875/0|—|—|
|SecondB 1.25|F/native12_0__native8_0|2|34|first|0|True|0.125/0.125|—|—|
|SecondB 1.25|F/solo1__nshift11|2|78|first|0|True|0.375/0.0625|—|—|
|SecondB 1.25|F/native12_1__native8_1|2|78|first|0|True|0.3125/0.0625|—|—|
|SecondB 1.5|J/native0__split00|1|62|first|1|True|0/0.125|—|—|
|SecondB 1.5|J/direct0__split00|1|80|first|0|True|0.5625/0.125|—|—|
|SecondB 1.5|J/solo0__shift00|1|80|first|0|True|0.5/0.5625|—|—|
|SecondB 1.5|J/native0__shift00|2|80|first|0|True|0.171875/0.5625|—|—|
|SecondB 1.5|J/solo0__native0|1|62|first|1|True|0.125/0|—|—|
|SecondB 1.5|J/solo1__split11|2|80|first|8|True|0.125/0.125|—|—|
|SecondB 1.5|J/native1__split11|2|81|first|3|True|0/0.125|—|—|
|SecondB 1.5|J/solo1__shift11|2|80|first|8|True|0.125/0.125|—|—|
|SecondB 1.5|J/native1__shift11|2|81|first|3|True|0/0.25|—|—|
|SecondB 1.5|J/solo1__native1|4|80|first|8|True|0.125/0.25|—|—|
|SecondB 1.5|J/solo0__nshift00|2|80|first|0|True|0.5/0.53125|—|—|
|SecondB 1.5|J/native12_0__native8_0|1|80|first|0|True|0.171875/0.53125|—|—|
|SecondB 1.5|J/solo1__nshift11|3|80|first|8|True|0.125/0.1875|—|—|
|SecondB 1.5|J/native12_1__native8_1|1|81|first|3|True|0/0.25|—|—|
|SecondB 1.5|F/solo0__split00|3|34|own|13|True|0/0.3125|—|—|
|SecondB 1.5|F/native0__split00|4|74|first|2|True|0/0.125|—|—|
|SecondB 1.5|F/direct0__split00|1|93|own|0|True|0.125/1.125|—|—|
|SecondB 1.5|F/solo0__shift00|4|34|own|13|True|0/0.375|—|—|
|SecondB 1.5|F/native0__shift00|5|74|first|2|True|0/0.125|—|—|
|SecondB 1.5|F/solo0__native0|3|74|first|2|True|0.375/0|—|—|
|SecondB 1.5|F/solo1__split11|1|80|first|8|True|0.4375/0.125|—|—|
|SecondB 1.5|F/native1__split11|3|31|own|0|True|0.09375/0.0625|—|—|
|SecondB 1.5|F/solo1__shift11|1|80|first|8|True|0.4375/0.0625|—|—|
|SecondB 1.5|F/native1__shift11|3|31|own|0|True|0.09375/0.15625|—|—|
|SecondB 1.5|F/solo1__native1|4|31|own|0|True|0/0.09375|—|—|
|SecondB 1.5|F/solo0__nshift00|3|74|first|2|True|0.375/0|—|—|
|SecondB 1.5|F/native12_0__native8_0|2|34|own|13|True|0/0.1875|—|—|
|SecondB 1.5|F/solo1__nshift11|3|31|own|0|True|0/0.0625|—|—|
|SecondB 1.5|F/native12_1__native8_1|1|44|first|0|True|0.0625/0.125|—|—|
|SecondE 1.25|J/solo0__split00|8|10|fixed|0|True|0.125/0.125|—|—|
|SecondE 1.25|J/native0__split00|6|79|own|0|True|0.125/0|—|—|
|SecondE 1.25|J/direct0__split00|7|79|own|0|True|0.125/0|—|—|
|SecondE 1.25|J/solo0__shift00|7|79|own|0|True|0/0.125|—|—|
|SecondE 1.25|J/native0__shift00|6|10|fixed|0|True|0/0.125|—|—|
|SecondE 1.25|J/solo0__native0|6|79|own|0|True|0/0.125|—|—|
|SecondE 1.25|J/direct1__split11|1|81|first|0|True|0/0.125|—|—|
|SecondE 1.25|J/solo1__shift11|1|81|first|0|True|0.125/0|—|—|
|SecondE 1.25|J/native1__shift11|1|81|first|0|True|0.125/0|—|—|
|SecondE 1.25|J/solo0__nshift00|7|59|own|0|True|0.125/0|—|—|
|SecondE 1.25|J/native12_0__native8_0|9|79|own|0|True|0.125/0|—|—|
|SecondE 1.25|J/solo1__nshift11|2|81|first|0|True|0.125/0|—|—|
|SecondE 1.25|J/native12_1__native8_1|2|81|first|0|True|0.125/0|—|—|
|SecondE 1.25|F/solo0__split00|1|88|own|0|True|0/0.125|—|—|
|SecondE 1.25|F/native0__split00|4|88|own|0|True|0/0.125|—|—|
|SecondE 1.25|F/solo0__shift00|1|88|own|0|True|0/0.125|—|—|
|SecondE 1.25|F/native0__shift00|4|88|own|0|True|0/0.125|—|—|
|SecondE 1.25|F/solo0__native0|3|80|first|1|True|0/0.125|—|—|
|SecondE 1.25|F/native1__split11|2|34|own|0|True|0.125/0|—|—|
|SecondE 1.25|F/direct1__split11|2|34|own|0|True|0.125/0|—|—|
|SecondE 1.25|F/solo1__shift11|2|34|own|0|True|0/0.125|—|—|
|SecondE 1.25|F/solo1__native1|2|34|own|0|True|0/0.125|—|—|
|SecondE 1.25|F/solo0__nshift00|1|5|first|3|True|0.125/0.125|—|—|
|SecondE 1.25|F/native12_0__native8_0|4|5|first|3|True|0/0.125|—|—|
|SecondE 1.25|F/solo1__nshift11|2|34|own|0|True|0/0.125|—|—|
|SecondN 1.25|J/solo0__split00|1|26|first|0|True|0/0.375|—|—|
|SecondN 1.25|J/native0__split00|2|10|own|0|True|0.25/0.125|—|—|
|SecondN 1.25|J/direct0__split00|1|10|own|0|True|0.125/0.125|—|—|
|SecondN 1.25|J/solo0__shift00|2|10|own|0|True|0.5/0.125|—|—|
|SecondN 1.25|J/native0__shift00|1|92|first|8|True|0.1875/0|—|—|
|SecondN 1.25|J/solo0__native0|3|10|own|0|True|0.5/0.25|—|—|
|SecondN 1.25|J/solo1__split11|1|14|first|0|True|0/0.125|—|—|
|SecondN 1.25|J/direct1__split11|2|92|first|7|True|0.09375/0.34375|—|—|
|SecondN 1.25|J/solo1__shift11|1|92|first|7|True|0.109375/0.09375|—|—|
|SecondN 1.25|J/native1__shift11|2|92|first|7|True|0.078125/0.09375|—|—|
|SecondN 1.25|J/solo1__native1|1|14|first|0|True|0/0.25|—|—|
|SecondN 1.25|J/solo0__nshift00|1|26|first|0|True|0/0.125|—|—|
|SecondN 1.25|J/native12_0__native8_0|2|10|own|0|True|0.25/0|—|—|
|SecondN 1.25|J/solo1__nshift11|3|5|first|1|True|0.0639648/0.176697|—|—|
|SecondN 1.25|J/native12_1__native8_1|2|5|first|1|True|0.0722656/0.176697|—|—|
|SecondN 1.25|F/solo0__split00|3|80|own|5|True|0.125/0|—|—|
|SecondN 1.25|F/native0__split00|5|6|own|3|True|0.125/0.1875|—|—|
|SecondN 1.25|F/direct0__split00|4|34|own|0|True|0.1875/0.1875|—|—|
|SecondN 1.25|F/solo0__shift00|1|34|own|0|True|0.3125/0.1875|—|—|
|SecondN 1.25|F/native0__shift00|3|6|own|3|True|0.125/0.125|—|—|
|SecondN 1.25|F/solo0__native0|3|6|own|3|True|0.375/0.125|—|—|
|SecondN 1.25|F/solo1__split11|1|81|first|4|True|0/0.125|—|—|
|SecondN 1.25|F/native1__split11|1|92|first|7|True|0.0625/0|—|—|
|SecondN 1.25|F/direct1__split11|2|92|first|7|True|0.203125/0|—|—|
|SecondN 1.25|F/solo1__shift11|1|92|first|7|True|0.109375/0.203125|—|—|
|SecondN 1.25|F/native1__shift11|1|81|first|4|True|0.125/0|—|—|
|SecondN 1.25|F/solo1__native1|2|92|first|7|True|0.109375/0.0625|—|—|
|SecondN 1.25|F/solo0__nshift00|2|34|own|12|True|0.375/0.125|—|—|
|SecondN 1.25|F/native12_0__native8_0|2|6|own|3|True|0.125/0.5625|—|—|
|SecondN 1.25|F/solo1__nshift11|3|51|own|11|True|0.4375/0|—|—|
|SecondN 1.25|F/native12_1__native8_1|3|51|own|11|True|0.375/0|—|—|
|SecondM 1.25|J/native0__split00|4|51|own|2|True|0/0.1875|—|—|
|SecondM 1.25|J/direct0__split00|3|58|first|0|True|0/0.125|—|—|
|SecondM 1.25|J/solo0__shift00|3|58|first|0|True|0.25/0|—|—|
|SecondM 1.25|J/native0__shift00|1|51|own|2|True|0/0.5|—|—|
|SecondM 1.25|J/solo0__native0|4|51|own|2|True|0.125/0|—|—|
|SecondM 1.25|J/solo1__split11|2|5|first|1|True|0.00622559/0.205078|—|—|
|SecondM 1.25|J/native1__split11|3|25|first|0|True|0.3125/0.3125|—|—|
|SecondM 1.25|J/direct1__split11|3|5|first|1|True|0.0981445/0.205078|—|—|
|SecondM 1.25|J/solo1__shift11|3|35|first|3|True|0/0.125|—|—|
|SecondM 1.25|J/native1__shift11|5|5|first|1|True|0.261536/0.0981445|—|—|
|SecondM 1.25|J/solo1__native1|5|5|first|1|True|0.00622559/0.261536|—|—|
|SecondM 1.25|J/solo0__nshift00|2|51|own|2|True|0.125/0|—|—|
|SecondM 1.25|J/native12_0__native8_0|2|58|first|0|True|0/0.25|—|—|
|SecondM 1.25|J/solo1__nshift11|2|5|first|1|True|0.00622559/0.240479|—|—|
|SecondM 1.25|J/native12_1__native8_1|3|35|first|3|True|0.375/0|—|—|
|SecondM 1.25|F/solo0__split00|1|35|first|0|True|0.75/0.125|—|—|
|SecondM 1.25|F/native0__split00|1|35|first|0|True|0.28125/0.125|—|—|
|SecondM 1.25|F/direct0__split00|3|51|own|2|True|0.125/0|—|—|
|SecondM 1.25|F/solo0__shift00|2|51|own|2|True|0.1875/0.125|—|—|
|SecondM 1.25|F/native0__shift00|2|51|own|2|True|0.1875/0.125|—|—|
|SecondM 1.25|F/solo1__split11|1|34|own|15|True|0.375/0.25|—|—|
|SecondM 1.25|F/direct1__split11|1|34|own|15|True|0.0625/0.25|—|—|
|SecondM 1.25|F/solo1__shift11|1|34|own|21|True|0.375/0.0625|—|—|
|SecondM 1.25|F/native1__shift11|1|34|own|15|True|0.625/0.0625|—|—|
|SecondM 1.25|F/solo1__native1|1|34|own|15|True|0.375/0.625|—|—|
|SecondM 1.25|F/solo0__nshift00|3|10|own|2|True|0.3125/0.21875|—|—|
|SecondM 1.25|F/native12_0__native8_0|3|10|own|2|True|1.28125/0.21875|—|—|
|SecondM 1.25|F/solo1__nshift11|2|34|own|15|True|0.375/0.375|—|—|
|SecondM 1.25|F/native12_1__native8_1|1|81|first|2|True|0.125/0.125|—|—|
|SecondM 1.5|J/solo0__split00|3|80|first|0|True|0.25/0.0625|—|—|
|SecondM 1.5|J/native0__split00|3|80|first|0|True|0.0625/0.0625|—|—|
|SecondM 1.5|J/direct0__split00|2|80|first|0|True|0.0625/0.0625|—|—|
|SecondM 1.5|J/solo0__shift00|2|80|own|6|True|0.875/0|—|—|
|SecondM 1.5|J/native0__shift00|1|44|first|0|True|0/0.25|—|—|
|SecondM 1.5|J/solo0__native0|1|80|own|6|True|0.875/0|—|—|
|SecondM 1.5|J/solo1__split11|1|15|first|12|True|0.0351562/0.0664062|—|—|
|SecondM 1.5|J/direct1__split11|2|58|first|2|True|0/0.5|—|—|
|SecondM 1.5|J/solo1__shift11|1|58|first|2|True|0.375/0|—|—|
|SecondM 1.5|J/native1__shift11|2|58|first|2|True|0.375/0|—|—|
|SecondM 1.5|J/solo1__native1|1|15|first|12|True|0.0351562/0.0703125|—|—|
|SecondM 1.5|J/solo0__nshift00|2|80|own|6|True|0.875/0|—|—|
|SecondM 1.5|J/native12_0__native8_0|2|80|own|12|True|0.0625/0.25|—|—|
|SecondM 1.5|J/solo1__nshift11|3|14|first|2|True|0.125/0|—|—|
|SecondM 1.5|J/native12_1__native8_1|2|14|first|2|True|0.25/0|—|—|
|SecondM 1.5|F/solo0__split00|1|6|own|3|True|0.8125/0.1875|—|—|
|SecondM 1.5|F/native0__split00|2|6|own|3|True|0.09375/0.1875|—|—|
|SecondM 1.5|F/direct0__split00|2|6|own|3|True|0.40625/0.1875|—|—|
|SecondM 1.5|F/solo0__shift00|1|35|first|7|True|0.625/0|—|—|
|SecondM 1.5|F/solo0__native0|1|35|first|7|True|0.625/0|—|—|
|SecondM 1.5|F/solo1__split11|1|81|first|0|True|0.1875/0.125|—|—|
|SecondM 1.5|F/native1__split11|3|14|own|1|True|0.375/0.125|—|—|
|SecondM 1.5|F/direct1__split11|2|81|first|0|True|0.25/0.125|—|—|
|SecondM 1.5|F/solo1__shift11|1|15|first|12|True|0.111084/0.175781|—|—|
|SecondM 1.5|F/native1__shift11|1|14|own|1|True|0.375/1.625|—|—|
|SecondM 1.5|F/solo1__native1|2|14|own|1|True|1.25/0.375|—|—|
|SecondM 1.5|F/solo0__nshift00|1|35|first|7|True|0.625/0|—|—|
|SecondM 1.5|F/solo1__nshift11|1|15|first|12|True|0.111084/0.0332031|—|—|
|SecondM 1.5|F/native12_1__native8_1|1|14|own|1|True|0.375/0.25|—|—|

## 分级

私有单布局不含两策略 H。主判级与补充原生偏置分别报告。严格联合要求两路都达到原生闭合。仍需主程序核对完整旧批、模型组和预设方向。

|组|显式双实现|原生偏置|严格联合|原生序列|匹配序列|局部|关钩|
|---|---|---|---|---|---|---|---|
|SecondB 1.25/J|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondB 1.25/F|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondB 1.5/J|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondB 1.5/F|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondE 1.25/J|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondE 1.25/F|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondN 1.25/J|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondN 1.25/F|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondM 1.25/J|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondM 1.25/F|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondM 1.5/J|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|
|SecondM 1.5/F|UNRESOLVED|UNRESOLVED|UNRESOLVED|False|False|True|True|

|组|路径|D00|D10|D01|D11|I|H|Cα|Cm|逐页接近量|总体接近量|
|---|---|---|---|---|---|---|---|---|---|---|---|
|SecondB 1.25|solo|26.8023|—|—|3.46734|23.3349|—|—|—|—|—|
|SecondB 1.25|native|23.6773|—|—|3.27794|20.3993|—|—|—|—|—|
|SecondB 1.25|direct|25.7606|—|—|3.08855|22.6721|—|—|—|—|—|
|SecondB 1.25|nbase|24.7189|—|—|3.87656|20.8424|—|—|—|—|—|
|SecondB 1.25|split|28.9844|6.43562|22.7224|3.27794|25.7065|16.2868|20.9966|4.70984|13.8382|16.2868|
|SecondB 1.25|shift|25.7606|4.86636|21.8296|3.08855|22.6721|16.9632|19.8176|2.85443|14.1358|16.9632|
|SecondB 1.25|nshift|24.7189|4.86636|20.7297|3.87656|20.8424|15.8633|18.3528|2.48954|15.9647|15.8633|
|SecondB 1.5|solo|6.12584|—|—|-0.337302|6.46314|—|—|—|—|—|
|SecondB 1.5|native|4.04251|—|—|0.366162|3.67635|—|—|—|—|—|
|SecondB 1.5|direct|4.13309|—|—|-0.337302|4.47039|—|—|—|—|—|
|SecondB 1.5|nbase|4.04251|—|—|0.366162|3.67635|—|—|—|—|—|
|SecondB 1.5|split|6.12584|-0.378788|3.89701|-0.337302|6.46314|4.27579|5.36947|1.09367|3.16468|4.19282|
|SecondB 1.5|shift|4.13309|0.176768|3.73497|-0.337302|4.47039|3.5582|4.0143|0.456094|3.88228|3.5582|
|SecondB 1.5|nshift|4.04251|-0.378788|3.73497|0.366162|3.67635|4.11376|3.89505|-0.218705|3.32672|2.62386|
|SecondE 1.25|solo|24.0879|—|—|-7.82986|31.9177|—|—|—|—|—|
|SecondE 1.25|native|22.0046|—|—|-7.82986|29.8344|—|—|—|—|—|
|SecondE 1.25|direct|27.9941|—|—|-7.82986|35.824|—|—|—|—|—|
|SecondE 1.25|nbase|24.0879|—|—|-7.82986|31.9177|—|—|—|—|—|
|SecondE 1.25|split|26.1712|0.156469|25.3996|-7.82986|34.0011|25.2431|29.6221|4.37897|21.129|25.2431|
|SecondE 1.25|shift|27.9941|0.156469|27.4829|-7.82986|35.824|27.3265|31.5752|4.24876|23.2123|27.3265|
|SecondE 1.25|nshift|24.0879|-1.92686|25.3996|-7.82986|31.9177|27.3265|29.6221|2.29563|23.2123|27.3265|
|SecondN 1.25|solo|2.7355|—|—|-0.538712|3.27421|—|—|—|—|—|
|SecondN 1.25|native|1.23953|—|—|1.54462|-0.305088|—|—|—|—|—|
|SecondN 1.25|direct|0.949783|—|—|-0.538712|1.48849|—|—|—|—|—|
|SecondN 1.25|nbase|2.7355|—|—|1.62475|1.11075|—|—|—|—|—|
|SecondN 1.25|split|2.65046|-0.805806|-1.93636|1.54462|1.10584|-1.13055|-0.012356|1.1182|6.50834|1.13055|
|SecondN 1.25|shift|0.949783|-0.632195|-2.31209|-0.538712|1.48849|-1.67989|-0.0956999|1.58419|6.30622|1.67989|
|SecondN 1.25|nshift|2.7355|-0.805806|-2.06407|1.62475|1.11075|-1.25827|-0.0737601|1.18451|6.0334|1.25827|
|SecondM 1.25|solo|11.0565|—|—|-0.0934829|11.15|—|—|—|—|—|
|SecondM 1.25|native|11.0565|—|—|-2.08333|13.1399|—|—|—|—|—|
|SecondM 1.25|direct|11.0565|—|—|-1.01941|12.076|—|—|—|—|—|
|SecondM 1.25|nbase|10.7589|—|—|0|10.7589|—|—|—|—|—|
|SecondM 1.25|split|11.0565|-0.221197|6.86508|-2.08333|13.1399|7.08628|10.1131|3.0268|6.90182|7.08628|
|SecondM 1.25|shift|11.0565|-0.127714|6.86508|-1.01941|12.076|6.99279|9.53437|2.54158|6.9953|6.99279|
|SecondM 1.25|nshift|10.7589|-0.127714|7.1131|0|10.7589|7.24081|8.99987|1.75906|11.41|6.98538|
|SecondM 1.5|solo|8.92526|—|—|-0.127714|9.05298|—|—|—|—|—|
|SecondM 1.5|native|8.92526|—|—|-0.127714|9.05298|—|—|—|—|—|
|SecondM 1.5|direct|8.92526|—|—|-0.127714|9.05298|—|—|—|—|—|
|SecondM 1.5|nbase|8.92526|—|—|-0.127714|9.05298|—|—|—|—|—|
|SecondM 1.5|split|9.05298|0|4.63088|-0.127714|9.18069|4.63088|6.90579|2.2749|9.05549|4.63088|
|SecondM 1.5|shift|8.92526|0|4.63088|-0.127714|9.05298|4.63088|6.84193|2.21105|9.05549|4.63088|
|SecondM 1.5|nshift|8.92526|-0.127714|6.84193|-0.127714|9.05298|6.96965|8.01131|1.04167|11.3942|6.96965|
