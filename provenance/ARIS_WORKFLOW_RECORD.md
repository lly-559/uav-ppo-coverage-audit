# ARIS 流程执行记录

源码： https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep ，固定提交 f76ec8d6b77792e2242cca049e08d0cbb7d54e19。

本项目调用和遵循的 Codex mirror 技能：

- research-lit：以一手来源检索，记录元数据、来源深度和不确定项；输出 SEARCH_LOG.md、LITERATURE_MATRIX.csv、sources/*.json。
- research-pipeline：研究简报、实验/证据计划、分阶段跟踪；实际调用原仓库 tools/run_state.py。
- paper-writing：计划、可核对验收合同、图表、论文、编译、两轮冷审与修订。
- paper-claim-audit：两个实际 fresh-context 数字核对任务，最终以逐场景 CSV 和配置/源码核对。
- citation-audit：实际联网核验 27 条文献及 65 次引用使用，输出逐条审计记录。

原生审稿路线由实际运行 tools/reviewer_route.py --project coursework_2026 --host codex --tier regular 解析为 Codex native，requested model 为 gpt-6-astra；常规任务 xhigh，最终数字审计 ultra。模型身份未作跨模型承诺，全部语义审查为 same-family provisional。

实际代理任务与输出：

| 任务标识 | 范围 | 输出 |
|---|---|---|
| /root/contract_review | 三轮验收合同复核 | CONTRACT_REVIEW.md |
| /root/paper_review_round1 | 首轮稿件和版面审阅 | PAPER_REVIEW_ROUND1.md |
| /root/claim_audit | 初次零上下文数字核对 | PAPER_CLAIM_AUDIT.md/.json |
| /root/paper_review_round2 | 第二轮冷审 | PAPER_REVIEW_ROUND2.md |
| /root/citation_audit | 一手来源、元数据与引用语境 | CITATION_AUDIT.md/.json |
| /root/final_claim_audit | 最终零上下文数字核对 | FINAL_PAPER_CLAIM_AUDIT.md/.json |

实际工具调用提示在当前 Codex 对话记录中；本目录保留范围说明和原代理输出，不把本说明冒充逐字提示或外部平台回执。工作流状态在 .aris/runs/uav-course-20261105.json。确定性重算和编译验收只接受它们真正验证的范围，语义审查保持 provisional。

没有声称运行过 ARIS CLI、调用 Claude/Gemini、重新训练历史检查点、上传 arXiv 或收到助教审稿。课程提交文件与在线发布的状态在 README.md、SUBMISSION_INFO.md 中明确说明。
