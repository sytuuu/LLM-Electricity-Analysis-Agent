# 基于 LLM Agent 的居民用电数据智能分析与负荷预测系统

## 1. 项目介绍

本项目通过分析居民历史用电数据，研究不同时段的用电变化规律，并结合大语言模型实现自动化数据分析与报告生成。
V2.0 新增逐户 24 小时负荷预测、历史回测和误差诊断。可从 [自动报告](example/report.md)、[预测明细](example/next24.csv) 和 [回测指标](example/metrics.csv) 查看运行结果。基础预测不依赖语言模型。

![最后 72 小时回测与后续 24 小时预测](example/prediction.png)

## 2. 主要功能

- 用电数据读取及数据质量检查
- 缺失值、重复值和异常值处理
- 时间序列数据处理及特征提取
- 居民用电峰谷规律分析
- 工作日与周末用电差异分析
- 用电数据可视化
- 基于 LLM Agent 的统计分析工具选择
- CSV 文件上传及分析报告自动生成

## 3. 数据集

项目采用 UCI 公开数据集 Individual Household Electric Power Consumption。
该数据集记录了法国一个家庭从 2006 年 12 月至 2010 年 11 月的用电情况，采样间隔为 1 分钟，共包含 2,075,259 条记录。
主要使用以下字段：

| 字段 | 含义 | 单位 |
| --- | --- | --- |
| Date | 日期 | — |
| Time | 时间 | — |
| Global_active_power | 有功功率 | kW |
| Voltage | 电压 | V |
| Global_intensity | 电流 | A |

数据集地址：[UCI Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

## 4. 项目结构

```text
├── forecasting.py           # 24 小时预测及回测
├── test_forecasting.py      # 预测边界及上传测试
├── main.py                  # 主程序
├── processing.py            # 数据预处理及特征工程
├── report.py                # 数据可视化及报告生成
├── agent.py                 # 大语言模型调用
├── app.py                   # Web 服务
├── test_pipeline.py         # 测试代码
├── requirements.txt         # 基础依赖
├── requirements-agent.txt   # 大模型相关依赖
├── example/                 # 分析结果示例
│   ├── metrics.csv
│   ├── next24.csv
│   ├── prediction.png
│   ├── load.png
│   ├── quality.json
│   └── report.md
└── README.md                # 项目说明
```

## 5. 环境配置与运行

本项目使用 Python 3.12 开发，主要依赖 Pandas、NumPy、Matplotlib、Seaborn 、SciPy 和 scikit-learn。
以下命令在 Windows PowerShell 环境下执行。

### 5.1 安装依赖

```powershell
python -m pip install -r requirements.txt
```

### 5.2 运行数据处理程序

```powershell
python main.py
```

首次运行时会自动下载数据集，处理结果保存在 results 目录下。
如果已经下载数据集，也可以指定本地文件路径。

```powershell
python main.py --input data/uci.zip
```

### 5.3 启动网页服务

```powershell
$env:ELECTRICITY_PORT = "8766"
python app.py
```

浏览器访问 [http://127.0.0.1:8766](http://127.0.0.1:8766)，上传用电数据文件后即可进行自动分析并下载分析报告。
网页支持上传 UCI 原始 TXT 文件或包含 timestamp 和 electricity_consumption 字段的小时级 CSV 文件。

### 5.4 启用大语言模型

安装大模型相关依赖。

```powershell
python -m pip install -r requirements-agent.txt
```

下载 [Qwen2.5-0.5B-Instruct](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct) 模型文件，放入 models/qwen 目录。
运行大模型分析程序。

```powershell
python main.py --model models/qwen
```

如果需要在网页中启用大语言模型，可执行以下命令。

```powershell
$env:LOCAL_MODEL = "models/qwen"
$env:ELECTRICITY_PORT = "8766"
python app.py
```

模型在本地运行，无需调用外部 API。

### 5.5 运行测试

```powershell
python -m unittest -v
```

模型目录需包含 config.json、tokenizer_config.json、tokenizer.json、model.safetensors。默认仅使用本地文件。启用模型前请先停止同端口的旧服务。网页仅面向本机可信文件。

## 6. 数据处理与特征工程

首先对原始数据进行缺失值、重复值及异常值检查，统一时间格式，并按照时间顺序排列数据。
将分钟级有功功率转换为小时用电量，每小时使用 60 个有效分钟读数进行计算。对于数据不完整的小时，保留对应的时间位置并将用电量标记为空值。
在此基础上构建以下特征。

| 特征类型 | 特征内容 |
| --- | --- |
| 时间特征 | 小时、日期、星期、月份、季节 |
| 日历特征 | 是否为周末 |
| 滞后特征 | 前1小时、前24小时用电量 |
| 滑动窗口特征 | 过去24小时用电量均值及标准差 |

构建历史用电特征时，按用户分别计算，仅使用当前预测时刻之前的数据，避免数据泄漏。

## 7. 实验结果

对完整数据集进行处理后，得到以下结果。

| 统计指标 | 结果 |
| --- | ---: |
| 原始数据量 | 2,075,259 |
| 缺失记录数 | 25,979 |
| 重复记录数 | 0 |
| 有效小时记录数 | 34,085 |
| 有效小时覆盖率 | 98.54% |
| V1.0 单步特征完整行数 | 32,449 |
| 小时平均用电量 | 1.090 kWh |
| 用电高峰时刻 | 20:00 |
| 用电低谷时刻 | 04:00 |

### 7.1 数据可视化

![居民用电数据分析](example/load.png)

从分析结果可以看出，该家庭在晚间的用电量较高，凌晨的用电量相对较低。其中，20 时的平均用电量为 1.898 kWh，凌晨 4 时的平均用电量为 0.444 kWh。

### 7.2 工作日与周末用电分析

选取 138 个数据完整的自然周，采用配对 t 检验比较工作日与周末的日均用电量。
结果显示，周末日均用电量比工作日高约 4.767 kWh，差异具有统计显著性。
由于数据来源于单个家庭，且相邻周的用电情况可能存在相关性，分析结果具有一定的局限性。
完整分析报告见 [示例报告](example/report.md)。

### 7.3  预测方法与验证

V1.0 的特征表用于逐小时预测。若直接用其中的 lag_1 预测第 2 至 24 个小时，就会读到预测开始后才知道的电量。V2.0 单独构建特征，一次给出后续 24 个小时的电量（kWh）。

每户独立训练梯度提升回归树，使用 scikit-learn 的 HistGradientBoostingRegressor。输入包括目标小时、星期、月份，前 24、48、168 小时的电量和过去七天同一钟点的均值。另取截至目标前 24 小时的日、周滑动均值。若预测起点为 T，最后一个目标为 T+23，最晚可用读数为 T−1。缺失标签不训练，缺失特征由模型处理。

初始七天用于积累历史。末尾约 20% 的时间按整块 24 小时留作测试。模型在测试前拟合一次，随后每隔 24 小时更新已知历史，不在测试段重新拟合。每个时点都与昨日同刻电量比较。回测结束后再用全部可用历史重训，生成样本外 24 小时预测。

回测从 2010 年 2 月 11 日 21 时开始，训练使用 27,259 个有效标签。测试覆盖 288 个预测窗口，共 6,912 小时。因实测值或基线缺失，331 个小时不参与比较。以下误差在相同的 6,581 个小时上计算。

| 方法 | 平均绝对误差 MAE（kWh） | 均方根误差 RMSE（kWh） |
|---|---:|---:|
| 前一天同一小时 | 0.5306 | 0.7865 |
| 梯度提升回归树 | 0.4339 | 0.5938 |

相对基线，MAE 降低 18.2%，RMSE 降低 24.5%。按模型选择的时段工具复查，18:00 至 22:00（不含 22:00）的 MAE 为 0.6064 kWh，其余时段为 0.3994 kWh。晚间误差仍较大，整体指标不能代替晚高峰表现。

原始文件最后一小时只有 3 条分钟读数，因此从 2010 年 11 月 26 日 21 时起预测，至次日 20 时起始的小时结束。24 小时预测合计 33.146 kWh，最高小时为 11 月 27 日 18 时，预测 2.431 kWh。这是相对于数据末尾的预测，尚无完整实测值用于验证。

## 8. LLM Agent 实现

项目采用本地运行的 Qwen2.5-0.5B-Instruct 模型，根据分析目标选择相应的统计分析工具。
目前支持按小时分析用电高峰和按星期分析用电差异。具体统计计算由 Pandas 完成，模型根据计算结果选择后续分析建议，最终由程序生成 Markdown 格式的分析报告。

V2.0 将回测明细提供给误差诊断工具。Qwen 根据目标选择按晚间或周末分组，程序计算同一批时点上两种方法的 MAE。未加载模型时默认按晚间分组。诊断结果不参与模型训练。可用 `python main.py --model models/qwen --goal "比较周末与工作日"` 尝试另一目标，工具选择取决于模型输出。

## 9. 输出文件说明

程序运行完成后，分析结果保存在 results 目录下。

| 文件名 | 内容 |
| --- | --- |
| hourly.csv | 清洗后的小时用电数据 |
| forecast.csv | 单步特征表，不是未来预测结果 |
| daily.csv | 每日用电统计 |
| weekly.csv | 每周用电统计 |
| monthly.csv | 每月用电统计 |
| quality.json | 数据质量检查结果 |
| load.png | 用电数据可视化图表 |
| report.md | 自动生成的分析报告 |
| next24.csv | 每户后续 24 小时的起点、步长、预测和昨日同刻基线 |
| backtest.csv | 历史滚动回测的实测、预测和基线，缺测处保留空值 |
| metrics.csv | 按户统计训练时数、测试边界、共同有效数和误差 |
| prediction.png | 首个符合条件的用户最后 72 小时回测及后续 24 小时预测 |

上传小时 CSV 时使用 timestamp、electricity_consumption（每小时 kWh），多户需加 user_id。请使用脱敏数据。每户至少需要 35 天跨度、672 个有效小时、336 个训练标签、24 个共同可评分时点。允许末尾一个小时不完整，之前须有连续 24 个有效小时。若无用户合格，仅输出基础分析，报告中列出跳过原因。每次运行建议通过 `--out` 指定独立结果目录。

示例数据由 Hebrail 与 Berard（2006）提供，[UCI 数据来源](https://doi.org/10.24432/C58K54)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可使用，已清洗、聚合并派生统计和预测结果。
