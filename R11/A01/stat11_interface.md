# R11 固定统计接口

在 A01 中使用 stat11.py。模块只处理调用方传入的旧页数值和冻结预测，不加载标签、模型、目录或数据集。不得在开分后按观测值修改规则。另一路独立实现应直接用冻结预测和逐页 U 重算，不导入本模块。

~~~python
import stat11
# parents 由调用方逐项核实 allow10，原序为前24 DEV2、后24 DEV1。
data = dict(parents=[...], units={
    'B_rot':dict(
        groups=[[4],[9],[14]],
        U={
            '12':{'0':[...], 'C':[...], 'ZERO':[...], 'IP':[...],
                  'residual00':[...], 'residual10':[...],
                  'residual01':[...], 'residual11':[...],
                  'shift00':[...], 'shift10':[...], 'shift01':[...], 'shift11':[...]},
            'A150_H':{'0':[...], 'C':[...]},
            'A150_K0':{'0':[...], 'C':[...], 'AVG1':[...], '-C':[...], 'ORACLE':[...],
                        'CONST1':[...], 'IP1':[...]},
            # 其余同名实际端点……
        },
        pred={
            'A150':{'main':{'R':[...], 'P':[...]}, 'kl':{'R':[...], 'P':[...]}, ...},
            'A22':{...},
        },
        valid=True, controls=True, closed={'12':True,'21':True},
        single={'A150_K0':{'0':[...], 'C':[...]}, ...},
        override={'A150':False,'A22':False},
    ),
    # E_rot、N_rot、M_rot、Q_rot、B_rtn、M_rtn、Q_rtn
})
signals = stat11.triggers(data)
out = stat11.run(data, dest='analysis/stat11')
~~~

所有 U 都是长度 48 的 0–100 分，按固定身份顺序。未有测量的单条位置用 None，整臂缺失则不传该臂。建议仍保留失败臂的技术记录。实际传入的 parents 必须已经通过源文件和题号验证，不能从模型输出推定身份。允许附每个 unit 的 parents，若有则逐项再核。每个单元 groups 是按物理源顺序的列表；各布局编号 K0、K1、V0 等表示此列表的零基组序，不能直接用物理层号。U 的布局键包括 11、12、21、22、CF、J、Jrot1 等和 A150_H、A150_K0…、A22_H、A22_K0…、A22_V0…，其他布局原样列出。组数按 B=3、E/N/M=4、Q=7。第 5 节 0 为实际原生单条，ZERO 为同核零表，第 6 节 0 为同核零表。每个方法的 R、P 是按组顺序的冻结风险差，main 是预定主预测，kl 及其他方法不参与主判决。其余方法均按相同集合平均并附上结果。若提供完整主风险评分表，则原始风险、重建误差、旧先验等方法直接由调用方命名。

所有额外单条结果通过 single 与批量 U 分开；换号检查只比较同一组文档的同一指标。按 §4.1 在 0/C 的公共测量位置检查两批前四页的全组、各组和全部 48 页的极值。若批量和单条任务差正负相反且至少一侧绝对值达 2 U，或关键判决改变，记录须扩大到的完整单元。复测完成时在 override 中将相应面板明确标记为 True，要求主统计涉及的单条臂完整，不补入旧批量；旧批量保留单列。超出主门槛的方向差也应由调用方复核并保留。

valid 和 controls 允许 True 或分组字段 uniform、A150、A22 的布尔字典。valid 确认输入、评分、同价、解码、无窗口截断与无待解决技术差异。controls 确认偏置方向、同文件、负向干预与零动作核验。closed 是两套均匀布局分别的端点状态布尔或 CLOSED_NATIVE 等字符串，不能以任务分一致代替完整序列判级。缺项无法用于通过。技术状态未知时按不能核实处理。额外单元传入 missing_reason 文本说明不可用原因。

主量键由字符串 '1' 到 '12'。1 为四个 ROT Gemma 均值 I_IP，2/3 为 B、E 的 residual 和 shift 的 H，4 为 Q_rot 的 I_IP。5–8 是 G、Qr、Gr、Qx 的 A150 平均恢复。9–10 是 X 的 T_R、T_P，11–12 是 X 的反序 R、P。X 权重为 Q_rot 1/3、B_rtn 和 M_rtn 各 1/6、Q_rtn 1/3。不存在反序的单元仍以 0 参与；缺少整个必要条件则不构造 X。每个主量输出 mean、ordinary、adjusted、dev2_dev1、n_nonzero、wins、losses、ties、min_loo、max_loo、stable_numeric、robust。分组与逐页细节均可回查。判决结果的 verdict 是唯一状态，flags 包括 F、M、A、E、P，另列各自的技术状态及门槛差。固定主族分母始终为 12。
## 数据形状支持与复测

同一个 u = data['units'][cell] 附加以下字段即可调用 stat11_gap.run(data, out='analysis/gaps', stats=out)。程序只使用已准许的 A01/observed.json 中的 absolute_gap 和 seen 复核历史，其他信息来自函数参数。产物写入 A01 的新目录。历史脚本不被预测器导入。

~~~python
u['layouts'] = {'11': [[1,1],...], 'A150_H': [...], ...}
u['width']   = [1,1,...]
u['glob']    = [4,9,14]
u['bytes']   = {'A150_H': [48个逐页实付整数], ...}
u['metrics'] = {'first': {...},'second': {...},'kl': {...},'both': {...},
                'empty1': {...},'empty2': {...},'cut1': {...},'cut2': {...}}
u['single_metrics'] = {...}
~~~

metrics 的每个值与 U 同布局键、读法键、48 个按父源等权的实测值。若传来每页两轮 KL，先按两轮等权得到页内数值。单条复测替换相应面板后，仍保留原批量；未扩测的局部单条核验分开记录。A150 只要求组内对比 K、V 的直方图各自不变；J 的循环移位还要求 K/V 成对位宽直方图不变。程序按相同成本分层，以右循环的等价步数列出所有不同移位，并重新核实逐页费用；不会假定输入生成器的正负移位方向。

统计程序返回和落盘：
* primary.csv 为 12 项主要量，primary_by_parent.csv、leave_parent.csv、leave_model.csv 和 primary_split.csv 保留逐父源对比及两批分层。留模型数字只作为描述性敏感性，移除同一检查点时跨编码器同时移除并对剩余固定权重按比例归一；不得用来替代 X。
* uniform.csv、A150.csv、A22.csv 单列各条件和同权汇总，含误差恢复、剩余价值、控制差异、等价性供第 7 节查看的比较及整组范围；其区间是普通描述性。ctrl/方法/net_vs 对应按 main 降位相对指定对照降位的 U 增量。预测全平时所有组等权。原始风险控制按原始风险最低组降位并按冻结 C 评分，不能把其不变部分误算成恢复回报。
* group_scores.csv 是每组和对照任务，prediction_summary.csv 保留秩相关、平局和符号准确度，reverse_pairs.csv 保留反序组及实际对比。paired.json 和 results.json 保留页级值。单条检查见 single_checks.json，若需要复测该组保持未识别，直到以完整可配对单条矩阵替换。若发生额外的门槛变更，调用方可在 data['verdict_changed'] 给 [(unit,panel),...] 添加确定的复测需求。
* stat11_gap 的 historical.csv 与 historical_pairs.csv 记录旧条件、供款方、位宽变化与复算；panels.csv 与 placement_pairs.csv 保留先差分取绝对值和先均值后取绝对值、低组和高组的变化与边界；controls.csv、rotations.csv 及 fees.csv 保留 J 循环与面板等费证据。区间落入 ±2 仅作为特定预设对照的描述，不支持整个搜索空间等效。
* 所有主要量保留普通和同时区间。配对符号翻转以每个父文档的效应在零点对称为假设，非零不超过 18 逐一枚举，超过则以固定种子做 100,000 次并使用加一校正。它是敏感性，不替换主区间。分层重抽使用相同种子生成 50,000×48、0–23 的均匀整型矩阵，后 24 列再加 24。所有方向和位宽选择来自冻结预测，不随重抽变化。
