# 化学研究方向与模型任务

Shuai Wu 负责模型开发，Zhijun Wang 担任化学专家顾问。作者身份以项目提供的研究者标识和论文署名交叉核对。[Shuai Wu 的 ORCID](https://orcid.org/0009-0007-7657-6208) · [Zhijun Wang 的 ORCID](https://orcid.org/0009-0000-0742-6985) · [Zhijun Wang 的作者主页](https://www.researchgate.net/profile/Zhijun-Wang-31)

截至 2026 年 11 月 30 日，ResearchGate 页面列有 23 条成果。合并同一研究的英德文版本及预印本后，本项目核对了其中 14 项化学期刊研究。书目保存了文章题名、署名、年份与 DOI。锡催化和聚乳酸回收两项工作查阅了期刊正文，二硼与吡啶的环加成工作查阅了公开作者稿的机理和结论部分。另查阅六项 ACS 工作的作者补充材料，核对计算、表征和图注。其他书目信息依据摘要、作者主页和出版社记录。铁电池一文的聚合索引出现作者误配，书目采用 ACS 的署名与北达科他大学单位记录。[机器可读书目](chemistry-publications.json) · [ACS 出版记录](https://pubs.acs.org/doi/10.1021/acsnano.6c05834) · [锡催化全文](https://europepmc.org/articles/PMC11561055) · [二硼环加成作者稿](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/622d49bd10d1430697cde5ec/original/transition-metal-like-catalysis-with-tetraalkoxydibo-ron-4-isonicotinate-enabled-an-efficient-broad-scope-3-2-cycloaddition-of-cyclopropanes-and-alkenes.pdf)

| 研究问题 | 项目中的化学语言任务 | 研究依据 |
|---|---|---|
| 哪些证据能支持一个催化循环？ | 区分分离表征的中间体、由计算支持的路径和作者提出的解释，跟踪 Sn、Ge 的氧化态。 | [锡催化](https://doi.org/10.1038/s41467-024-54321-y) · [锗与锡的氧化还原平台](https://doi.org/10.1002/anie.202515638) |
| 自由基路径如何改变环系？ | 识别成键与断键、区域选择性和非对映选择性，区分环扩张与环加成。 | [哌啶环加成](https://doi.org/10.1002/anie.202406612) · [乙烯基环丙烷重排](https://doi.org/10.1021/acs.orglett.4c01724) · [双 σ 键环加成](https://doi.org/10.1021/jacs.2c13740) |
| 如何判断自由基如何传递、催化剂如何再生？ | 解释远程活化与催化循环的区别，辨认底物、配体和催化剂。 | [远程自由基传递](https://doi.org/10.1002/anie.202214507) · [二硼与吡啶体系](https://doi.org/10.1021/jacs.2c03673) · [光诱导氧化](https://doi.org/10.1039/d2qo01457b) |
| 底物变化会怎样改变选择性？ | 对比竞争路径，计算对映体过量与速率比，辨认文献所给的底物范围。 | [不对称还原胺化](https://doi.org/10.1002/anie.202303709) · [铬催化环化](https://doi.org/10.1021/acs.orglett.3c01156) · [铜催化串联环化](https://doi.org/10.1021/acs.orglett.2c02522) |
| 计算化学能区分哪些机理解释？ | 读懂自由能差、单位和计算条件，识别氢转移对于候选路径的影响。 | [吲哚嗪计算机理研究](https://doi.org/10.1039/d4qo00558a) |
| 催化机理怎样与材料行为联系？ | 区分反应物活化、配位环境变化与宏观性能指标。 | [聚乳酸醇解](https://doi.org/10.1016/S1872-2067%2825%2964811-X) · [水系铁电池正极](https://doi.org/10.1021/acsnano.6c05834) |

语料检索覆盖出版社、开放论文库、教材仓库、百科、Stack Exchange，以及 Reddit 和 Bluesky 的公开讨论。社交平台提供了教材与论文线索，正文取自带有来源和许可记录的语料快照。微博检索受到站点访问限制。研究方向决定专题语料选题，顾问个人论文的署名不构成训练授权。[社区教材讨论](https://www.reddit.com/r/chemistry/comments/18mwzkn/) · [催化研究团队公开动态](https://bsky.app/profile/epsrcboron.bsky.social)

ChemBench 作者在 LinkedIn 介绍了人工增删题目及更新人类对照的过程，本次评测记录了题库快照和题目 ID，便于复核具体版本。上海人工智能实验室的项目公告提供了 ChemLLM 的基座和任务背景，模型参数取自团队发布的固定版本。[ChemBench 作者的版本说明](https://www.linkedin.com/posts/kevin-maik-jablonka_we-posted-a-new-version-of-chembench-on-arxiv-activity-7259952859331407872-lfEa) · [ChemLLM 发布公告](https://www.shlab.org.cn/news/5443853.html)

聚乳酸回收研究区分了有机碱分别与聚合物、醇接触时形成的中间体。文中用核磁共振观察可交换质子的变化，并用反应速率与理论计算检验对中间体的解释。对化学语言模型而言，合适的阅读任务是分清哪些结论直接来自谱图，哪些依赖对催化路径的解释。[期刊全文](https://www.cjcatal.com/EN/article/downloadArticleFile.do?attachType=PDF&id=30643)

ACS 作者补充材料提供了三类可单独核查的证据。乙烯基环丙烷重排和铜催化串联环化给出振动频率判据，用来区分计算得到的过渡态与稳定结构。双 σ 键环加成同时提供计算结果与晶体学数据，分别约束反应路径解释和产物结构指认。铬催化环化的补充材料将循环写作机理提议。[重排计算](https://doi.org/10.1021/acs.orglett.4c01724.s001) · [铜催化计算](https://doi.org/10.1021/acs.orglett.2c02522.s001) · [双 σ 键环加成](https://doi.org/10.1021/jacs.2c13740.s001) · [铬催化机理图](https://doi.org/10.1021/acs.orglett.3c01156.s001)

水系铁电池工作在补充图 S26–S34 中区分了离线红外、原位 pH 和原位拉曼测量。适合模型的阅读题可以给出测量时点，让模型判断某项结果能支持哪一级结论。二硼与吡啶环加成的作者补充材料分别报告机理实验与计算，可据此设计证据分类题。[水系铁电池补充材料](https://doi.org/10.1021/acsnano.6c05834.s001) · [二硼与吡啶环加成补充材料](https://doi.org/10.1021/jacs.2c03673.s001)
