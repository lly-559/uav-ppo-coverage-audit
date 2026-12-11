# 参考文献审计

审计日期：2026-11-05。对象：`papers/survey.tex`、`papers/research.tex`、`papers/references.bib` 与 `research/sources/*.json` 中的 27 条书目元数据。未读取既往审稿、研究叙述、实验记录或本地参考 PDF；未修改两篇稿件及书目。

结论：**PASS_WITH_NOTES（同模型家族的暂定核查）**。27 条文献均在实际查询的一手 arXiv/Crossref/出版社来源中存在；现有书目均可 **KEEP**。未发现需要 FIX、REPLACE 或 REMOVE 的已证实条目错误或核心论点错引。该结论不是外部审稿接受、独立跨模型认可或课程得分保证。部分细节仍有下述核验边界，因此不能表述为“所有引用均经全文穷尽核实”。

## 方法与边界

逐一打开 24 条 arXiv 登记页并读取题名、作者、首发年、修订记录和摘要；三篇期刊论文重新调用 Crossref REST API，另核对 IEEE/MDPI 出版社可访问的摘要与出版信息。缓存 JSON 只用于与稿件逐项比对，没有代替实际联网。对具体机制补读 attention、PPO、VDN、旋翼能量、MADDPG、MAPPO、sharing、mcpp、uavconnect 的相关全文段落；CleanRL 的实现细节另查作者维护的官方代码。

KEEP 表示当前引用有真实且合适的来源；不等于替来源论文担保全部结论。FIX 只用于本稿可证实的元数据或语境错误，REPLACE/REMOVE 只在来源不合适时使用。本轮未发现后三类问题。ASCII 转写、大小写、连字符和 arXiv 首发年与后续期刊年的差别不被误报为虚构文献。

## 必须保留的核查说明

1. **uavconnect 存在来源自身的登记页/正文不一致。** 官方 [v2 登记页](https://arxiv.org/abs/2603.16141v2) 的题名含 “Decentralized”，作者顺序为 Fan、Chen、Shan、Nahrstedt、Caesar、Kim；[v2 PDF 首页](https://arxiv.org/pdf/2603.16141v2) 与 [v2 HTML](https://arxiv.org/html/2603.16141v2) 的题名不含该词，作者顺序为 Fan、Shan、Chen、Nahrstedt、Caesar、Kim。现有书目忠实采用登记页，而全文语境与 v2 内容匹配。不能据此指控本稿添加作者，也不宜无说明地交换作者顺序。可保留当前著录，在研究来源说明中记录核查的正文版本及该差异。
2. **首发年份与修订版本年份必须区分。** 多条未版本化 arXiv 引用使用首发年，这种做法本身可接受；并不意味着读取的是 v1。例如 [sharing 的 v1](https://arxiv.org/abs/2005.13625v1) 是另一题名和六人作者表，而[当前 v8](https://arxiv.org/abs/2005.13625) 与现有五人作者表、题名一致；2020 是该 arXiv ID 的首发年。hgam 的 v1/v2 也有题名与作者变化，但均在 2025 年。survey:23 的 “citation years refer to the cited version” 可以更精确地说成 “arXiv entries use the first-submission year, while metadata follow the cited arXiv record”，以免读者把它理解为所有年份都是本轮阅读修订版的年份。这是版本说明的澄清，不是要求改引期刊版或机械添加版本锁定。
3. **chen2024 的核验深度有限。** 实时 Crossref 与 [IEEE 摘要](https://ieeexplore.ieee.org/document/10423879/) 足以确认书目、Transformer、参数共享、基线辅助预训练、模仿学习和 TD(1) 初始化。IEEE 全文入口受到访问限制。按本轮读取范围没有打开本地参考 PDF，因此 survey:13 的服务频率定义、research:47 的具体维度和注意力头数差异没有在本轮重新进行全文逐项复核；未发现反证，不应判为错引，也不能谎称已完成该部分全文核实。
4. 正文正确区分预印本与期刊版本、critic 注意力与执行期通信、探索覆盖与无线服务、从零 PPO 改编与原文预训练系统，以及课程仿真实验与外部性能结论。不要求穷尽新增文献或补做实验。

## 逐条核查

下列行号基于本轮读取的 TeX 源文件；同一条目在两稿的所有显式引用位置均列出。元数据中的年份按现有书目口径核对，具体修订时间另外记录。

### 1. access2019 — KEEP

**Accessing From The Sky: A Tutorial on UAV Communications for 5G and Beyond**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2019-03-13；当前 v2 2019-03-14。 [一手来源 1](https://arxiv.org/abs/1903.05289)。

引用位置：survey:11,61,94；research:20。

语境核对：无人机运动、信道、干扰与资源分配耦合，以及 LoS 等传播因素：与教程范围及摘要一致。综述表中将其列为物理/通信基础而非学习基准，正确。

核验深度：登记页与摘要。

### 2. agarwal — KEEP

**Deep Reinforcement Learning at the Edge of the Statistical Precipice**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2021-08-30；当前 v4 2022-01-05。2021 是预印本首发年。 [一手来源 1](https://arxiv.org/abs/2108.13264)。

引用位置：survey:146；research:24。

语境核对：少量独立训练运行时点估计不确定性大：直接受到摘要支持。正文将其作为统计警示，没有把自身三种子结果包装成该文推荐方法的完整实施。

核验深度：登记页与摘要。

### 3. attention — KEEP

**Attention Is All You Need**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2017-06-12；当前 v7 2023-08-02。2017 是预印本首发年。 [一手来源 1](https://arxiv.org/abs/1706.03762)、[一手来源 2](https://arxiv.org/html/1706.03762v7)。

引用位置：survey:114；research:22。

语境核对：查询/键产生权重并聚合值的 scaled dot-product attention：全文 §3.2.1 与公式 (1) 支持。用于说明基础表示机制，未冒充 UAV 性能证据。

核验深度：登记页、摘要与全文 §3.2.1。

### 4. baisurvey — KEEP

**Toward Autonomous Multi-UAV Wireless Network: A Survey of Reinforcement Learning-Based Approaches**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。IEEE Communications Surveys & Tutorials 25(4), 3038–3067, 2023；DOI、六名作者及卷期页吻合。Jantti 是 Jäntti 的 ASCII 转写。 [一手来源 1](https://api.crossref.org/works/10.1109/COMST.2023.3323344)、[一手来源 2](https://ieeexplore.ieee.org/document/10283826/)。

引用位置：survey:15。

语境核对：将其用于说明已有多 UAV 无线网络 RL 综述，出版社摘要明确涵盖数据采集、资源分配、移动边缘计算、轨迹等应用，语境正确。

核验深度：实时 Crossref API 与 IEEE 出版社摘要。

### 5. chen2024 — KEEP

**Transformer-Based Reinforcement Learning for Scalable Multi-UAV Area Coverage**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。IEEE Transactions on Intelligent Transportation Systems 25(8), 10062–10077, 2024；DOI、六名作者及卷期页吻合。 [一手来源 1](https://api.crossref.org/works/10.1109/TITS.2024.3358010)、[一手来源 2](https://ieeexplore.ieee.org/document/10423879/)。

引用位置：survey:13,25,101,119；research:13,47。

语境核对：Transformer、参数共享、变数量实体、baseline-assisted pretraining、模仿学习和 TD(1) critic 初始化均由出版社摘要明确支持。正文正确把从零开始 PPO 研究与原文完整预训练系统区分。survey:13 的服务频率及 research:47 的具体维度/头数差异不能仅凭摘要完成逐项复核；本轮无法获取出版社全文，不能据此宣称这些细节错误，也不把它们标成已经全文核实。

核验深度：实时 Crossref API 与 IEEE 出版社摘要；两个细节保留核验限制。 限制：IEEE 正文页面要求 JavaScript/机器人验证；stamp 与 Crossref 所列 PDF 路径未能读取。按任务读取范围未打开本地参考 PDF。

### 6. cleanrl — KEEP

**CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv:2111.08819 v1，2021-11-16，四名作者与书目一致。不得用后来期刊版的不同作者表否定此预印本。 [一手来源 1](https://arxiv.org/abs/2111.08819)、[一手来源 2](https://arxiv.org/html/2111.08819v1)、[一手来源 3](https://raw.githubusercontent.com/vwxyzjn/cleanrl/master/cleanrl/ppo_continuous_action.py)。

引用位置：survey:84；research:22。

语境核对：单文件实现方便检查性能相关细节：原预印本支持。research:22 将本研究权重缩放与 CleanRL 正交初始化区分，官方 PPO 连续动作代码 layer_init 和 actor_mean 输出层支持该区分。未声称复现 CleanRL。

核验深度：登记页、预印本全文与官方实现。 限制：当前官方代码验证一般实现惯例，不被当作 2021 预印本所附代码的历史快照。

### 7. commnet — KEEP

**Learning Multiagent Communication with Backpropagation**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2016-05-25；当前 v2 2016-10-31；题名、三名作者一致。 [一手来源 1](https://arxiv.org/abs/1605.07736)。

引用位置：survey:124。

语境核对：通信与合作策略联合学习的高层介绍准确；摘要明确说明连续通信与策略共同学习。稿件另外要求无线传输模型属于作者建议，并未归给 CommNet。

核验深度：登记页与摘要。

### 8. dial — KEEP

**Learning to Communicate with Deep Multi-Agent Reinforcement Learning**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2016-05-21；当前 v2 2016-05-24；题名、四名作者一致。 [一手来源 1](https://arxiv.org/abs/1605.06676)。

引用位置：survey:124。

语境核对：可微代理通信与合作学习对应原文 DIAL；摘要明确区分训练期间反向传播与分散执行。稿件没有声称其已有实际无线 MAC/时延模型。

核验深度：登记页与摘要。

### 9. energy2019 — KEEP

**Energy Minimization for Wireless Communication with Rotary-Wing UAV**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv:1804.02238 v1，2018-04-06。year=2018 正确；内部 key 含 2019 不构成出版年份错误。 [一手来源 1](https://arxiv.org/abs/1804.02238)、[一手来源 2](https://arxiv.org/html/1804.02238v1)。

引用位置：survey:68,95；research:20。

语境核对：旋翼推进与通信能量共同建模、轨迹/服务时长耦合及飞行/悬停区分与原文相符。稿件没有把自身物理参数说成已由该文校准。

核验深度：登记页、摘要与全文能量模型（含附录公式 63–66）。

### 10. explore — KEEP

**On-policy Actor-Critic Reinforcement Learning for Multi-UAV Exploration**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv:2409.11058 v1，2024-09-17；题名、三名作者一致。 [一手来源 1](https://arxiv.org/abs/2409.11058)。

引用位置：survey:104。

语境核对：表中归为未知区域、多 UAV、on-policy 探索任务正确；摘要明确 PPO、二维未知区域与碰撞避免。稿件恰当区分探索覆盖与无线服务。

核验深度：登记页与摘要。

### 11. gae — KEEP

**High-Dimensional Continuous Control Using Generalized Advantage Estimation**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2015-06-08；当前 v6 2018-10-20。2015 是预印本首发年。 [一手来源 1](https://arxiv.org/abs/1506.02438)。

引用位置：survey:84；research:22。

语境核对：将 GAE 作为优势估计基础，吻合原文指数加权估计的定位。未把 GAE 原文的 trust-region 控制实验称为本研究 PPO 结果。

核验深度：登记页与摘要。

### 12. gat — KEEP

**Graph Attention Networks**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2017-10-30；当前 v3 2018-02-04。Velickovic/Lio 是 Veličković/Liò 的 ASCII 转写，不是虚构作者。 [一手来源 1](https://arxiv.org/abs/1710.10903)。

引用位置：survey:114；research:22。

语境核对：图邻域上的掩码自注意力、节点特征聚合由摘要直接支持。稿件把 UAV 邻居语义作为应用解释，没有说 GAT 原文验证了 UAV 覆盖。

核验深度：登记页与摘要。

### 13. henderson — KEEP

**Deep Reinforcement Learning that Matters**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2017-09-19；当前 v3 2019-01-30。2017 是预印本首发年。 [一手来源 1](https://arxiv.org/abs/1709.06560)。

引用位置：survey:146；research:24。

语境核对：RL 复现困难、运行波动及实验报告规范与摘要一致。用于解释多个随机种子和实现细节的必要性，语境正确。

核验深度：登记页与摘要。

### 14. hgam — KEEP

**Breaking the Pre-Planning Barrier: Adaptive Real-Time Coordination of Heterogeneous UAVs**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。当前六名作者、当前题名对应 v2 2025-04-15。v1 2025-01-24 为四名作者且较长旧题名；这是实际版本演变，现有未带版本号的登记页引用并未误写 v1。 [一手来源 1](https://arxiv.org/abs/2501.14488)、[一手来源 2](https://arxiv.org/abs/2501.14488v1)。

引用位置：survey:105,121。

语境核对：异构任务 UAV 与充电 UAV、局部异构图、实时协调：当前摘要直接支持。没有引用其未经本研究复现的百分比优势。

核验深度：登记页、v1/v2 元数据与当前摘要。

### 15. maac — KEEP

**Actor-Attention-Critic for Multi-Agent Reinforcement Learning**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2018-10-05；当前 v2 2019-05-27。2018 是预印本首发年。 [一手来源 1](https://arxiv.org/abs/1810.02912)。

引用位置：survey:77,99；research:22。

语境核对：集中计算 critic 通过注意力选择相关代理信息、分散策略执行是摘要明确的方法。稿件区分 critic attention 与执行期无线消息协议，正确。

核验深度：登记页与摘要。

### 16. maddpg — KEEP

**Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2017-06-07；当前 v4 2020-03-14；六名作者一致。 [一手来源 1](https://arxiv.org/abs/1706.02275)、[一手来源 2](https://arxiv.org/html/1706.02275v4)。

引用位置：survey:77,96。

语境核对：多代理 actor-critic 利用其他代理信息训练并执行局部策略的基础定位准确；未把其原始混合合作竞争实验转写为 UAV 覆盖证据。

核验深度：登记页、摘要与全文引言/§4.1。

### 17. mappo — KEEP

**The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2021-03-02；当前 v4 2022-11-04。2021 是预印本首发年，不是 NeurIPS 2022 的出版年份误写。 [一手来源 1](https://arxiv.org/abs/2103.01955)、[一手来源 2](https://arxiv.org/html/2103.01955v4)。

引用位置：survey:84,98；research:22。

语境核对：合作任务中 PPO 的强基线作用及实现/超参数影响受摘要支持。稿件明确自身 local value head 不等于完整 MAPPO，没有错认算法。

核验深度：登记页、摘要与全文 §§3.2–3.3。

### 18. marlreview — KEEP

**Multi-agent Reinforcement Learning: A Comprehensive Survey**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2023-12-15；当前 v2 2024-07-03；两名作者与题名一致。 [一手来源 1](https://arxiv.org/abs/2312.10256)。

引用位置：survey:15。

语境核对：作为通用 MARL 背景综述与两篇 UAV 专题综述并列，可保留。该文是广义 MARL 综述；survey:15 的组合引用不应被解释为三篇全都专门研究 UAV，当前并无具体错误归因。

核验深度：登记页与摘要。

### 19. mcpp — KEEP

**Communication and Energy-Aware Multi-UAV Coverage Path Planning for Networked Operations**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2024-11-05；当前 v3 2025-04-21。首版与当前版题名/作者一致，且 v1 已包含实机实验。2024 不是把 2025 新增实验提前引用。 [一手来源 1](https://arxiv.org/abs/2411.02772)、[一手来源 2](https://arxiv.org/abs/2411.02772v1)、[一手来源 3](https://arxiv.org/html/2411.02772v3)。

引用位置：survey:13,25,68,72,103,171；research:20。

语境核对：能耗与连通半径权衡、覆盖路线规划、mesh 约束和三机实测均受 v3 正文支持，v1 摘要也有实测。稿件没有引用来源内部 99%/99.9% 数字差异，也没有把离线路线与持久在线服务分数混排。

核验深度：登记页、v1 摘要、v3 全文 §§III–V。

### 20. ppo — KEEP

**Proximal Policy Optimization Algorithms**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2017-07-20；当前 v2 2017-08-28；五名作者和题名一致。 [一手来源 1](https://arxiv.org/abs/1707.06347)、[一手来源 2](https://arxiv.org/pdf/1707.06347)。

引用位置：survey:84；research:22。

语境核对：clipped policy-ratio surrogate 由全文 §3、公式 (7) 支持。稿件用 PPO 指代自身采用的 clipping 方案符合常见用法；没有声称 PPO 只有一个可能目标。

核验深度：登记页与全文 §3。

### 21. qmix — KEEP

**QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2018-03-30；当前 v2 2018-06-06；作者姓名次序与登记一致。 [一手来源 1](https://arxiv.org/abs/1803.11485)。

引用位置：survey:82,97。

语境核对：单调混合个体 action-value 支持分散动作选择：摘要直接支持。连续 UAV 控制需要额外动作处理是稿件的比较边界，不是伪称原论文实验。

核验深度：登记页与摘要。

### 22. sharing — KEEP

**Revisiting Parameter Sharing in Multi-Agent Deep Reinforcement Learning**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。未版本化 arXiv 记录当前为 v8 2023-10-31，题名及五名作者匹配现有书目。2020 是该 arXiv ID 的首发年。v1 的题名为 Parameter Sharing is Surprisingly Useful for Multi-Agent Deep Reinforcement Learning，作者为 Terry、Grammel、Hari、Santos、Black、Manocha；不能把现有作者表说成 2020 v1 作者表。 [一手来源 1](https://arxiv.org/abs/2005.13625)、[一手来源 2](https://arxiv.org/abs/2005.13625v1)、[一手来源 3](https://arxiv.org/abs/2005.13625v6)、[一手来源 4](https://arxiv.org/pdf/2005.13625v8)。

引用位置：survey:79；research:22。

语境核对：共享网络减少每代理独立参数、共享与 critic 信息范围为不同设计轴：原文 §2.3 支持。可变团队数量仅被表述为软件接口能力，且明确不保证零样本性能，未过度延伸。

核验深度：登记页、v1/v6 版本记录、v8 全文 §2.3。

### 23. tarmac — KEEP

**TarMAC: Targeted Multi-Agent Communication**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2018-10-26；当前 v2 2020-02-22。Theophile 对应 Théophile 的 ASCII 转写。 [一手来源 1](https://arxiv.org/abs/1810.11187)。

引用位置：survey:100,124。

语境核对：目标消息寻址以及行动前多轮通信均由摘要明确支持；稿件要求另建无线传输模型属于合理比较边界，没有错误归因。

核验深度：登记页与摘要。

### 24. uavconnect — KEEP

**Communication-Aware Multi-Agent Reinforcement Learning for Decentralized Cooperative UAV Deployment**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv 首发 2026-03-17；当前 v2 2026-08-06。书目题名及作者顺序匹配官方 abs/v2 登记页；该源的 v2 PDF/HTML 首页却省去题名中的 Decentralized，且把第二、三作者顺序改为 Shan、Chen。属于来源内部元数据/正文不一致，不是本稿虚构作者。 [一手来源 1](https://arxiv.org/abs/2603.16141)、[一手来源 2](https://arxiv.org/abs/2603.16141v2)、[一手来源 3](https://arxiv.org/html/2603.16141v2)、[一手来源 4](https://arxiv.org/pdf/2603.16141v2)。

引用位置：survey:25,102,121；research:13。

语境核对：局部实体注意力、SNR 门限邻居图及 CTDE 受 v2 全文 §§III–IV 支持，部署与持久服务的区分合理。Fan et al. 的正文署名引用不受第二、三作者顺序冲突影响。

核验深度：登记页、明确 v2 登记页、v2 HTML 与 PDF 首页及全文 §§III–IV。

### 25. uavsurvey2025 — KEEP

**A Survey on UAV Control with Multi-Agent Reinforcement Learning**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。Drones 9(7), article 484, 2025；四名作者、DOI、卷期和文章号与实时 Crossref/MDPI 一致。 [一手来源 1](https://api.crossref.org/works/10.3390/drones9070484)、[一手来源 2](https://www.mdpi.com/2504-446X/9/7/484)。

引用位置：survey:15。

语境核对：综述 UAV 控制与 MARL 的分类确为其主题，正文仅用于已有综述背景，没有移植其跨论文性能表来宣称本稿算法优势。

核验深度：实时 Crossref API 与 MDPI 出版社页面。

### 26. vdn — KEEP

**Value-Decomposition Networks For Cooperative Multi-Agent Learning**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv:1706.05296 v1，2017-06-16；11 名作者及题名一致。 [一手来源 1](https://arxiv.org/abs/1706.05296)、[一手来源 2](https://arxiv.org/html/1706.05296v1)。

引用位置：survey:82,97。

语境核对：团队值为个体项之和以及学习后局部分散贪婪执行，受全文 Value-Decomposition Networks 部分支持。稿件明确原基础方法不是 UAV 覆盖基准。

核验深度：登记页、摘要与全文分解公式附近。

### 27. zeng2016 — KEEP

**Wireless Communications with Unmanned Aerial Vehicles: Opportunities and Challenges**

存在与元数据：真实存在；题名、作者及文献身份匹配官方登记。arXiv:1602.03602 v1，2016-02-11；三名作者一致。相关期刊 DOI 的存在不要求替换已明确标注的预印本。 [一手来源 1](https://arxiv.org/abs/1602.03602)。

引用位置：survey:11,94；research:20。

语境核对：机动、能量约束、LoS 信道与无人机辅助网络设计挑战属于原文范围。用于引出物理与通信耦合合适。

核验深度：登记页与摘要。
