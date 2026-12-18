# NSW 道路交通事故严重程度分类

[English](README.md)  ·  [作品集中的本项目](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p2)

## 哪些事故类别最容易漏判？

合并两版 TfNSW 主表并按事故编号去重，排除伤亡人数等事后信息。用 2016 至 2022 年数据调参，在 2023 年比较四个模型，最后用 2024 年 **18,939 起事故**评估选出的分类朴素贝叶斯模型。

五类 Macro F1 为 **0.365**。死亡事故召回率仅 **18.8%**（56/298），远低于无伤亡拖车事故的 66.2%。这些输入不足以支持紧急调度决策。

![2024 年各类别召回率](assets/results.png)

[清洗与特征](src/nsw_crash_severity/data.py) · [时间验证](src/nsw_crash_severity/modeling.py) · [Streamlit](app.py) · [测试](tests/)

本次运行的图表来源（运行后在本地生成）：`results/test_class_report.csv`

## 项目流程

1. 下载官方的 2016-2020 与 2020-2024 CRASH 数据文件。
2. 以 Crash ID 去重，对重叠年份优先保留较新的公开版本。
3. 仅使用明确列出的早期可观察特征，并输出缺失值报告。
4. 在 2016-2022 训练期内进行五个逐年扩展验证折和四模型调参。
5. 用 2023 数据选择模型，2024 数据只用于一次最终测试。
6. 输出可复现的评估结果，并用 Streamlit 展示 EDA、模型比较和案例探索。

## 数据来源

数据来自 [TfNSW NSW Crash Data](https://opendata.transport.nsw.gov.au/dataset/nsw-crash-data)，发布机构为 Transport for NSW，[官方目录](https://data.nsw.gov.au/data/en/dataset/2-nsw-crash-data)标注为 Creative Commons Attribution，具体条款以对应版本为准。下载后会在 `data/raw/source_manifest.json` 记录 URL、访问时间和 SHA-256 哈希。

原始 XLS/XLSX、完整处理数据、模型文件和生成结果均被 `.gitignore` 排除，不会进入 Git 提交。

## 本地运行

建议使用 Python 3.11 或 3.12，在本仓库根目录下使用独立虚拟环境。首次获取数据需要联网。

```powershell
python -m pip install -e ".[dev]"
python -m nsw_crash_severity.pipeline
python -m streamlit run app.py
```

若直链失效，请从官方目录下载以下两版 CRASH 主表（不是 TRAFFIC UNIT），按下列路径保存后执行：

- `data/raw/nsw_road_crash_data_2016-2020_crash.xlsx`
- `data/raw/nsw_road_crash_data_2020-2024_crash.xlsx`

```powershell
python -m nsw_crash_severity.pipeline --skip-download
```

测试命令：

```powershell
python -m pytest
```

## 方法说明

目标包含五类：Fatal、Serious Injury、Moderate Injury、Minor/Other Injury 与 Non-casualty (towaway)。主指标为 Macro F1，强制纳入全部五类，未被预测到的类别 F1 记为 0；同时报告 balanced accuracy、weighted F1、accuracy、混淆矩阵和类别级结果。

比较四个模型：Categorical Naive Bayes、决策树、随机森林、Elastic-Net Logistic Regression。伤亡数量、事后处置结果和其他结果型字段不会被用于预测。

## 课程关联与负责任使用

本项目基于在校作业的研究主题和分析流程进行独立复刻，但不包含悉尼大学课程材料、课程题目、已提交作业、组员成果、原始代码、原始图表、报告、Notebook 或任何个人身份信息。

分析仅用于解释性比较，不构成投资建议、因果推断、紧急调度系统或替代专业人员判断的安全建议。
