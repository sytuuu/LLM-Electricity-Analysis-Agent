# 基于 LLM Agent 的居民用电数据智能分析与负荷预测系统

## 1. 项目介绍

本项目通过分析居民历史用电数据，研究不同时段的用电变化规律，并结合大语言模型实现自动化数据分析与报告生成。
项目使用 Python 完成数据清洗、特征工程、统计分析及数据可视化，通过本地部署 Qwen2.5 模型实现统计分析工具的选择，为后续居民用电负荷预测提供数据基础。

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
├── main.py                  # 主程序
├── processing.py            # 数据预处理及特征工程
├── report.py                # 数据可视化及报告生成
├── agent.py                 # 大语言模型调用
├── app.py                   # Web 服务
├── test_pipeline.py         # 测试代码
├── requirements.txt         # 基础依赖
├── requirements-agent.txt   # 大模型相关依赖
├── example/                 # 分析结果示例
│   ├── load.png
│   ├── quality.json
│   └── report.md
└── README.md                # 项目说明
```

## 5. 环境配置与运行

本项目使用 Python 3.12 开发，主要依赖 Pandas、NumPy、Matplotlib、Seaborn 和 SciPy。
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
| 可用预测样本数 | 32,449 |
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

## 8. LLM Agent 实现

项目采用本地运行的 Qwen2.5-0.5B-Instruct 模型，根据分析目标选择相应的统计分析工具。
目前支持按小时分析用电高峰和按星期分析用电差异。具体统计计算由 Pandas 完成，模型根据计算结果选择后续分析建议，最终由程序生成 Markdown 格式的分析报告。

## 9. 输出文件说明

程序运行完成后，分析结果保存在 results 目录下。

| 文件名 | 内容 |
| --- | --- |
| hourly.csv | 清洗后的小时用电数据 |
| forecast.csv | 负荷预测特征数据 |
| daily.csv | 每日用电统计 |
| weekly.csv | 每周用电统计 |
| monthly.csv | 每月用电统计 |
| quality.json | 数据质量检查结果 |
| load.png | 用电数据可视化图表 |
| report.md | 自动生成的分析报告 |
