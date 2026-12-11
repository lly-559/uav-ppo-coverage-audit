# AI 使用与实验来源

用户任务：在无人机通信领域完成 11 月 30 日综述和 12 月 20 日期末论文；指定 ARIS 仓库并优先延续现有强化学习项目。

本轮实际由助手执行：读取既有项目和实验记录；下载固定版本 ARIS 与 CVPR 2026 模板；检索并核对参考文献；编写独立 CSV 分层聚合和动作分布数值实验；生成图表、英文论文与中文说明；调用原生独立上下文审稿；编译并检查 PDF；整理本地代码/源文件包。

历史训练证据：

- E1：来自 task2-runtime-20261103-LaEPkI/analyzed-jwwzTf/summary，1,400 回合，无新增训练；原训练种子 42/142/242。
- E2：来自 task2-action-20261103/analyzed-FbGWiq，6 个训练模型、153,600 环境步、920 评估回合。
- E3：来自 task2-actor-init-20261103-v2/analyzed-final-6aDZtQ，3 个新增训练模型、76,800 环境步，另复用 E2 的 6 个模型；1,340 评估回合。

这些实验在本轮之前已经完成，不冒称本轮重新训练。新建的 data/ 是经过明确选择的逐场景数据副本，不包含 Lly/tmp 的 synthetic-summary-qa 测试数据。data/experiment_metadata.json 保存配置、批次和依赖版本。

本轮新数值实验仅测量标准高斯潜变量通过不同动作适配器后的分布，每个标准差 100 万样本，不使用任何训练模型，也不产生覆盖得分。

ARIS 使用范围：按照其 Codex mirror 的 research-lit、research-pipeline、paper-writing、paper-claim-audit 和 citation-audit 规则组织阶段产物。调用 run_state.py 跟踪状态，调用 reviewer_route.py 解析原生审稿路线。合同复核与论文/数字/引文复核由实际创建的独立上下文代理执行，报告路径可审查。未假称调用 Claude、Gemini 或 ARIS CLI；同家族结果属于 provisional，不是跨模型接受。

学生需亲自阅读稿件与代码，确认哪些内容能解释、哪些历史工作属于自己或合作者，并据真实情况填写作者、致谢和最终 AI 使用说明。本文不代替学生声明个人经历，也不声称已经收到助教评分。
