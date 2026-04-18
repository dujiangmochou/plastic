# 基于 VBD 与强化学习的弹塑性线缆残余形状编程研究规划

## 题目建议

### 首选题目

**Plastic-State-Aware Reinforcement Learning for Residual Shape Programming of Elastoplastic Cables**

### 可选题目 1

**Residual Shape Programming of Elastoplastic Cables with Plastic-State-Aware RL and Differentiable Virtual Unloading**

### 可选题目 2

**Parameter- and Plastic-State-Aware Reinforcement Learning for Residual Shape Programming of Elastoplastic Cables**

---

## 一句话摘要

本文研究**弹塑性线缆的残余形状编程**问题。不同于现有 DLO 控制方法主要优化加载过程中的瞬时形状，本文目标是控制线缆在卸载后的**永久残余形状**。为此，本文提出一个基于 **VBD 弹塑性线缆模拟器**的**塑性状态感知强化学习框架**，显式利用塑性内状态、残余曲率与虚拟卸载结果进行策略学习，并引入可微模块用于材料参数校准、塑性记忆估计和残余目标训练信号构造。

---

# 1. 研究背景与动机

现有可变形线性物体（Deformable Linear Objects, DLO）控制研究，大多围绕如下目标展开：

- 控制线缆或绳索在**加载过程中的当前形状**
- 通过闭环视觉反馈不断修正形状误差
- 在部分工作中进一步联合预测张力、安全边界或接触状态

然而，对于**弹塑性线缆**而言，仅优化加载中的当前形状是不够的。因为这类物体具有**塑性记忆（plastic memory）**：在外力解除后，物体会发生回弹，但同时保留一部分永久变形。也就是说，机器人真正需要控制的并不是“现在看起来像不像目标”，而是：

> **松手以后，线缆是否永久变成目标形状。**

这意味着任务目标必须从传统的 **loaded shape control** 转变为 **residual shape programming**。

另一方面，已有弹塑性 DLO 工作已经表明，仅依赖外在形状误差不足以学出正确策略，还必须引入**曲率、扭率等内在几何信息**。但是，已有方法通常只是把这类信息作为奖励项或状态特征，并未将其提升为控制器需要显式预测和操纵的**内部塑性状态**。

本文的切入点在于：你已经具备一个**基于 VBD 的弹塑性线缆模拟器**。VBD 的优势在于：

- 隐式变分求解，数值稳定
- 适合大变形和长时滚动
- 天然适合接触与摩擦
- 适合作为强化学习训练环境与预测核心

因此，一个自然且有潜力的研究方向是：

> **将 VBD 弹塑性线缆模型与强化学习结合，学习面向残余形状编程的塑性状态感知策略。**

---

# 2. 核心问题定义

## 2.1 任务定义

本文定义如下新问题：

## Residual Shape Programming for Elastoplastic Cables

给定一根弹塑性线缆的初始状态和目标残余形状，学习一个机器人操控策略，使线缆在经历加载、接触与释放后，**卸载后的最终残余形状**尽可能接近目标，同时将永久变形限制在期望区域，并满足张力、曲率、接触和机器人运动约束。

## 2.2 与传统 DLO 控制的区别

传统 DLO 控制关注的是：

- 当前形状是否接近目标
- 加载状态下是否对齐
- 视觉闭环修正是否有效

本文关注的是：

- **卸载后的残余形状是否正确**
- **塑性变形是否发生在正确区域**
- **是否需要通过过加载来获得目标永久形状**
- **是否能借助环境接触实现塑性成形**

---

# 3. 核心研究假设

本文的研究假设可以概括为以下三点：

## H1

对于弹塑性线缆，仅优化加载过程中的当前形状误差，无法得到正确的卸载后残余形状。

## H2

将塑性内状态显式纳入策略学习，并直接优化虚拟卸载后的残余结果，可以显著提高残余形状控制精度与屈服区域可控性。

## H3

借助 VBD 对接触与摩擦的稳定建模能力，塑性状态感知策略在接触辅助成形任务中将优于不考虑塑性记忆或接触预测的基线方法。

---

# 4. 方法总览

本文提出一个面向弹塑性线缆残余成形的强化学习框架：

## Plastic-State-Aware Reinforcement Learning (PSA-RL)

该方法包含四个核心组成部分：

1. **VBD 弹塑性线缆环境**
2. **塑性状态感知策略**
3. **虚拟卸载模块**
4. **可微校准与适配模块**

整体思想是：

- 用 VBD 模拟线缆在加载、接触与塑性演化过程中的真实动力学
- 用强化学习训练面向目标残余形状的策略
- 用虚拟卸载算子构造与最终残余结果直接相关的训练信号
- 用可微模块完成材料参数与塑性状态的估计和 real-to-sim 校准

---

# 5. 状态、动作与动力学建模

## 5.1 完整系统状态

定义系统状态为：

\[
x_t = [q_t, v_t, p_t, c_t, \theta, g]
\]

其中：

- \(q_t\)：线缆离散几何状态，如节点位置
- \(v_t\)：节点速度
- \(p_t\)：塑性内状态
- \(c_t\)：接触状态
- \(\theta\)：材料与接触参数
- \(g\)：目标残余形状

## 5.2 塑性内状态表示

建议显式定义为：

\[
p_t = [\kappa_t^p, \tau_t^p, y_t, h_t]
\]

其中：

- \(\kappa_t^p\)：每段残余曲率
- \(\tau_t^p\)：每段残余扭率
- \(y_t\)：塑性乘子或屈服指示变量
- \(h_t\)：硬化变量

如果第一版任务主要为平面弯曲，可简化为：

\[
p_t = [\kappa_t^p, y_t, h_t]
\]

也就是先不显式建模扭转塑性。

## 5.3 动作定义

第一版建议采用单臂抓取线缆一端，使用末端笛卡尔位移作为动作：

\[
a_t = \Delta x_t^{ee}
\]

如果需要控制姿态，可扩展为：

\[
a_t = [\Delta x_t^{ee}, \Delta \phi_t^{ee}]
\]

为了降低训练难度，建议第一版先采用**固定释放时刻**，即让策略只学习塑形过程，不同时学习“何时释放”。

## 5.4 环境动力学

采用你已有的 VBD 弹塑性线缆求解器作为环境动力学：

\[
x_{t+1} = F_{\text{VBD}}(x_t, a_t; \theta)
\]

其中 \(F_{\text{VBD}}\) 不是解析闭式动力学，而是基于隐式变分求解与局部 block descent 的数值模拟器。

其优势在于：

- 适合大变形和塑性演化
- 对接触和摩擦稳定
- 能支持长时滚动
- 非常适合作为强化学习训练环境

---

# 6. 强化学习问题建模

## 6.1 MDP 定义

将任务建模为 goal-conditioned reinforcement learning：

- **状态**：当前线缆几何、塑性状态、接触状态、材料参数和目标残余形状
- **动作**：机器人末端位移增量
- **奖励**：基于残余形状、残余曲率和屈服区域的组合奖励
- **终止条件**：达到最大步数或执行释放操作

## 6.2 现实可观测与部分可观测问题

真实机器人中，塑性内状态 \(p_t\) 往往不可直接测量。因此建议区分：

### 训练阶段

使用 privileged state，即可访问完整的塑性状态和接触信息。

### 部署阶段

仅使用观测量：

\[
o_t = [\hat q_t, \hat v_t, \hat c_t, \hat \theta, g]
\]

并通过历史编码器构造 latent memory：

\[
z_t = f_{\text{enc}}(o_{0:t}, a_{0:t-1})
\]

最终策略形式为：

\[
\pi(a_t \mid o_t, z_t)
\]

这样可以将不可观测的塑性记忆通过历史轨迹进行近似推断。

---

# 7. 策略设计

## 7.1 方法名称

建议将方法命名为：

## PSA-RL

**Plastic-State-Aware Reinforcement Learning**

## 7.2 策略输入

策略输入建议由三部分组成：

### 1）几何编码

- 当前线缆节点位置
- 当前线缆速度
- 必要时加入接触信息

### 2）目标编码

- 目标残余形状
- 目标残余曲率分布
- 目标塑性区域

### 3）参数与塑性记忆编码

- 估计材料参数 \(\hat \theta\)
- 当前塑性状态 \(p_t\)（训练时）
- 或历史编码得到的 latent plastic memory \(z_t\)（部署时）

## 7.3 推荐算法

第一版最推荐：

## Goal-conditioned SAC

原因如下：

- 动作为连续空间
- 动力学复杂且具有接触和塑性
- 任务本质上是 goal-conditioned
- SAC 在连续控制中通常更稳定、样本效率更高

如果目标形状较多且奖励较稀疏，可以进一步尝试：

- SAC + HER
- Recurrent SAC
- Parameter-conditioned SAC

---

# 8. 虚拟卸载模块

## 8.1 核心思想

本文最关键的设计之一是**虚拟卸载（Virtual Unloading）**。

定义卸载算子：

\[
(q_t^{res}, p_t^{res}) = \mathcal U(x_t; \theta)
\]

其含义是：

> 从当前状态出发，假设此刻立刻释放外部加载，在同一物理模型下执行一段无外载松弛过程，得到可能形成的最终残余形状与残余塑性状态。

## 8.2 作用

虚拟卸载模块可以解决强化学习中的一个核心问题：

### 传统奖励的问题

如果只在 episode 结束后释放并评估残余形状，奖励会非常稀疏，credit assignment 很困难。

### 虚拟卸载的作用

在训练过程中，每个时刻都可以问：

> 如果我现在松手，最后残余结果会不会更接近目标？

这使得“最终残余形状”能够在训练过程中形成**稠密训练信号**。

## 8.3 方法意义

这一步将任务从“当前形状控制”提升为“残余结果控制”，也是本文与传统 DLO 强化学习方法最本质的区别之一。

---

# 9. 奖励设计

本文的奖励应明确围绕**残余结果**展开，而不是只看加载中的当前外形。

## 9.1 终端奖励

在 episode 结束并释放后，定义最终残余奖励为：

\[
r_T =

- w_s \, d(q_T^{res}, q^\*)
- w_\kappa \, d(\kappa_T^{res}, \kappa^\*)
- w_y \, d(y_T^{res}, y^\*)
  \]

其中：

- 第一项：残余形状误差
- 第二项：残余曲率误差
- 第三项：屈服区域误差或塑性分布误差

## 9.2 虚拟卸载稠密奖励

在每个中间时刻，执行虚拟卸载：

\[
(q_t^{res}, p_t^{res}) = \mathcal U(x_t)
\]

并构造中间奖励：

\[
r_t^{vu} =

- \alpha \, d(q_t^{res}, q^\*)
- \beta \, d(\kappa_t^{res}, \kappa^\*)
- \gamma \, d(y_t^{res}, y^\*)
  \]

这使得策略学习不再只依赖最终释放时的单次反馈，而是持续优化“当前状态下的潜在残余结果”。

## 9.3 辅助奖励

为了改善早期探索，可加入小权重辅助奖励：

\[
r_t^{load} = -\epsilon \, d(q_t, q^\*)
\]

但应强调：

> 当前形状奖励只是辅助项，主体仍然必须是面向残余结果的奖励。

## 9.4 安全与控制代价

建议加入以下惩罚项：

- 张力超限惩罚
- 曲率超限惩罚
- 接触力过大惩罚
- 末端速度惩罚
- 动作变化惩罚
- 非目标区域屈服惩罚

---

# 10. 可微模块在 RL 中的角色

本文不采用 MPC，因此“可微”不用于在线动作序列优化，而是用于以下三个方面。

## 10.1 可微材料与接触参数校准

利用少量真实世界弯折-卸载轨迹，对材料与接触参数进行优化：

\[
\theta = [E, \sigma_y, H, \mu, \ldots]
\]

这使得训练环境与真实线缆更一致，为 sim-to-real 提供基础。

## 10.2 可微塑性状态估计

在真机中，塑性内状态通常不可直接观测，因此可利用可微仿真与观测轨迹拟合：

- 初始塑性偏置
- 残余曲率场
- 局部屈服区域

这样可以为策略提供更准确的状态估计或初始化。

## 10.3 可微虚拟卸载辅助训练

虚拟卸载本身可以设计为可微过程，使残余目标损失能够更稳定地构造与传递，从而改善训练信号质量。

## 10.4 核心叙事方式

在本文中，可微模块的定位应明确为：

> **Differentiability is used for calibration, adaptation, and residual-objective learning support, rather than for online control optimization.**

也就是说：

- 主方法是 RL
- 可微模块是训练与部署辅助工具
- 不是在线 MPC 替代品

---

# 11. 参数感知策略

为了提升不同材料线缆之间的泛化能力，建议将策略设计为**parameter-aware policy**。

## 11.1 参数随机化

训练时对以下参数进行随机化：

- 弹性模量
- 屈服阈值
- 硬化参数
- 接触摩擦系数
- 桌面摩擦系数

## 11.2 参数输入

将估计得到的参数 \(\hat \theta\) 与目标残余形状一起输入策略：

\[
\pi(a_t \mid q_t, g, \hat\theta, z_t)
\]

这样策略学到的不是“某一根线缆的固定动作”，而是：

> 对具有不同材料和塑性行为的线缆，应该采用什么样的塑形策略。

---

# 12. 训练流程

建议采用如下训练流程：

## 阶段 1：最小可行任务

- 无接触或仅桌面接触
- 固定材料参数
- 目标仅包含残余弧形
- 使用 goal-conditioned SAC

## 阶段 2：加入塑性状态与残余曲率奖励

- 引入 privileged plastic state
- 增加 residual curvature reward
- 增加 virtual-unloading dense reward

## 阶段 3：加入材料随机化与参数感知

- 随机化材料与摩擦参数
- 输入参数估计值 \(\hat \theta\)
- 训练 parameter-aware policy

## 阶段 4：加入接触辅助成形

- 圆柱 peg
- 导槽
- 边缘
- 模具表面

## 阶段 5：真机部署与适配

- 利用少量真实轨迹进行 differentiable calibration
- 对新线缆参数估计后执行策略

---

# 13. 实验设计

## 13.1 任务 1：Residual Arc Forming

### 描述

初始直线线缆，目标是在释放后形成指定圆弧。

### 目的

验证：

- 只优化 loaded shape 的策略在松手后会回弹
- PSA-RL 可以通过适当过加载获得正确残余弧形

---

## 13.2 任务 2：Residual Curvature Inversion

### 描述

目标要求线缆在释放后形成与初始弯曲方向相反的残余曲率。

### 目的

验证：

- 当前形状看起来接近目标，并不意味着残余塑形正确
- 只有显式建模塑性记忆的策略才能稳定完成残余曲率翻转

---

## 13.3 任务 3：Yield Localization

### 描述

目标规定仅允许中间区域发生永久变形，两端应尽量保持弹性。

### 目的

验证：

- 策略不仅要控制最终形状
- 还要控制“哪里塑，哪里不塑”

---

## 13.4 任务 4：Fixture-Assisted Residual Shaping

### 描述

利用 peg、导槽、边缘或模具实现接触辅助成形。

### 目的

验证：

- 接触预测与摩擦建模在塑性成形中具有重要作用
- VBD 在接触辅助塑形任务中具有明显优势

---

## 13.5 任务 5：Cross-material Generalization

### 描述

训练时随机化材料参数，测试时更换不同材料的线缆。

### 目的

验证：

- parameter-aware policy 的泛化能力
- differentiable calibration 对新线缆适配的有效性

---

# 14. 基线方法设计

建议至少设置以下基线。

## B1. Shape-Only RL

仅优化加载中的当前形状误差，不使用残余奖励，不建模塑性状态。

### 作用

这是最核心的对照，用来证明“当前形状控制”不能解决残余塑形问题。

## B2. Shape + Curvature RL

在奖励中加入当前曲率误差，但不显式建模塑性内状态，也不使用虚拟卸载。

### 作用

用于证明：

- 曲率信息确实有帮助
- 但仅靠当前曲率仍不足以替代 plastic memory 建模

## B3. No-Virtual-Unloading RL

保留残余终端奖励，但去掉中间的 virtual-unloading dense reward。

### 作用

用于验证虚拟卸载稠密奖励对训练稳定性和性能的影响。

## B4. No-Parameter-Conditioning RL

不输入材料参数 \(\hat \theta\)。

### 作用

用于验证参数感知策略对于跨材料泛化的重要性。

## B5. No-Differentiable-Calibration

不进行 differentiable calibration，直接使用默认参数或简单域随机化。

### 作用

用于验证可微校准对 sim-to-real 与新材料适配的贡献。

## B6. Elastic-Only Baseline

环境中去掉塑性，仅保留弹性。

### 作用

用于说明：

- 弹性模型无法正确表达残余成形任务
- 塑性建模是任务成功的必要条件

---

# 15. 评价指标

评价指标必须围绕“残余”与“塑性区域”设计，而不是只看 loaded shape RMSE。

## 15.1 主指标

### 1）Residual Shape Error

释放后残余形状与目标曲线之间的 RMSE、Chamfer distance 或 point-to-curve 距离。

### 2）Residual Curvature Error

释放后残余曲率分布与目标曲率分布的误差。

### 3）Yield Localization Error

实际塑性区域与目标塑性区域之间的误差。
可用如下形式衡量：

- segment-wise classification accuracy
- F1 score
- IoU
- 区域中心偏差

### 4）Over-Yield Rate

非目标区域发生永久塑性的比例。

### 5）Success Rate

满足残余形状误差、残余曲率误差和安全约束阈值的成功率。

## 15.2 安全指标

- 最大张力
- 最大曲率
- 最大接触力
- 关节或末端运动约束违例次数

## 15.3 效率指标

- 完成任务所需步数
- 平均 episode 长度
- 收敛速度
- 训练样本效率

## 15.4 泛化指标

- 新材料上的成功率
- 新摩擦系数下的性能
- 新目标形状上的性能
- 新接触场景中的迁移能力

---

# 16. 真机部署路线

本文虽然采用 RL 而非 MPC，但仍然具备较强的真机可行性。

## 16.1 真机整体流程

1. 获取当前线缆几何形状
2. 对新线缆执行少量标准弯折-卸载动作
3. 通过 differentiable calibration 估计材料与接触参数 \(\hat \theta\)
4. 将当前观测、目标形状和 \(\hat \theta\) 输入策略
5. 闭环执行机器人动作
6. 最终释放并评估残余结果

## 16.2 第一版真机建议

建议先从最小可行版本开始：

- 平面桌面场景
- 单臂抓取一端
- 目标为圆弧或 S 形残余成形
- 低速、准静态操作
- 不做高速动态甩动或复杂缠绕

## 16.3 真机实验分阶段推进

### Phase A：参数标定

执行标准实验拟合：

- 弹性参数
- 屈服阈值
- 硬化参数
- 摩擦参数

### Phase B：开环预测验证

执行固定轨迹，对比：

- 加载中形状
- 卸载后残余形状
- 残余曲率分布

### Phase C：闭环策略控制

测试：

- 残余弧形成形
- 残余曲率翻转
- 局部塑性区域控制

### Phase D：接触辅助成形

加入：

- peg
- 导槽
- 模具边缘

---

# 17. 论文贡献总结

建议最终在论文中将贡献浓缩为以下三点：

## 贡献 1

提出一个面向弹塑性线缆的新问题：**残余形状编程**，其目标是控制卸载后的永久形状，而非加载中的瞬时形状。

## 贡献 2

提出一个**塑性状态感知强化学习框架（PSA-RL）**，显式利用残余曲率、屈服状态和塑性记忆进行策略学习，并通过虚拟卸载直接优化残余结果。

## 贡献 3

基于 **VBD 弹塑性线缆模拟器**，引入用于参数校准、状态适配与残余目标构造的可微模块，并在残余成形、局部屈服控制、接触辅助成形和跨材料泛化任务中验证方法有效性。

---

# 18. 论文结构建议

## 1. Introduction

- DLO 操控的重要性
- 现有方法主要控制当前形状
- 弹塑性线缆的关键在于 plastic memory
- 提出 residual shape programming
- 提出 PSA-RL

## 2. Related Work

- DLO 形状控制
- Rope / DLO 的 differentiable simulation 与 real-to-sim
- Parameter-aware rope policy
- Elastoplastic DLO reinforcement learning
- VBD-based deformable simulation

## 3. Problem Formulation

- 状态
- 动作
- 残余目标
- 强化学习建模
- 评价标准

## 4. VBD-Based Elastoplastic Cable Environment

- 线缆建模
- 塑性状态
- 接触与摩擦
- 环境动力学

## 5. Plastic-State-Aware Reinforcement Learning

- 策略结构
- 观测设计
- 参数感知
- 历史编码
- 训练过程

## 6. Differentiable Virtual Unloading and Calibration

- 虚拟卸载算子
- 中间稠密奖励
- 材料参数校准
- sim-to-real 适配

## 7. Experiments

- 仿真实验
- 消融实验
- 泛化实验
- 真机实验

## 8. Conclusion

- 总结
- 局限
- 未来方向

---

# 19. 风险点与备选方案

## 风险 1：奖励稀疏，训练不稳定

### 解决方案

- 引入 virtual-unloading dense reward
- 保留小权重 loaded-shape 辅助奖励
- 使用 HER 或 curriculum learning

## 风险 2：塑性状态不可观测

### 解决方案

- 训练时使用 privileged state
- 部署时使用 history encoder
- 或通过 differentiable fitting 估计 latent plastic memory

## 风险 3：真机参数不准确

### 解决方案

- 引入 differentiable calibration
- 做少量标准加载-卸载示范
- 使用 parameter-conditioned policy

## 风险 4：接触任务过难

### 解决方案

- 第一版先做无接触或简单桌面接触
- 第二版再加入 peg、导槽、边缘

## 风险 5：任务过大导致论文发散

### 解决方案

第一篇只聚焦四件事：

- 残余弧形成形
- 残余曲率翻转
- 塑性状态感知策略
- 虚拟卸载奖励

---

# 20. 最小可行版本

为了尽快拿到第一版结果，建议先做如下最小系统：

## 环境

- 平面 VBD 弹塑性线缆
- 无接触或仅桌面接触

## 策略

- Goal-conditioned SAC
- 输入当前形状、目标残余曲率和 privileged plastic state

## 奖励

- 最终 residual shape reward
- 最终 residual curvature reward
- 中间 virtual-unloading reward

## 任务

- Residual Arc Forming
- Residual Curvature Inversion

## 消融

- 去掉 plastic state
- 去掉 curvature reward
- 去掉 virtual unloading

这个版本已经足以支撑一篇清晰的初稿。

---

# 21. 六周执行计划

## 第 1 周

整理 gym 风格环境接口：

- `reset()`
- `step()`
- `release()`
- `virtual_unload()`
- residual metrics 计算函数

## 第 2 周

完成最小任务：

- 固定材料
- 无接触
- residual arc forming
- goal-conditioned SAC baseline

## 第 3 周

加入：

- residual curvature reward
- virtual-unloading dense reward

完成第一组 ablation。

## 第 4 周

加入 privileged plastic state，比较：

- shape-only
- shape + curvature
- shape + curvature + plastic state

## 第 5 周

加入参数随机化与 parameter-aware conditioning。
接入 differentiable calibration。

## 第 6 周

完成：

- curvature inversion
- 论文图表
- 方法图
- 消融图
- 结果表格

---

# 22. 摘要草稿

## Abstract Draft

We study residual shape programming for elastoplastic cables. Unlike prior deformable linear object manipulation methods that primarily optimize the loaded shape during execution, we target the unloaded residual shape that remains after external forces are removed. We propose a plastic-state-aware reinforcement learning framework built on a VBD-based elastoplastic cable simulator. The policy is conditioned on geometric observations, target residual shape, and material parameters, while plastic internal variables are incorporated as privileged training signals or inferred latent memory. To address the long-horizon credit assignment of permanent deformation, we introduce a virtual unloading operator that evaluates the residual outcome of intermediate states and provides dense training signals based on residual shape and residual curvature. We further use differentiable simulation for real-to-sim calibration of material and contact parameters, enabling parameter-aware policy adaptation to new cables. Experiments on residual arc forming, curvature inversion, yield localization, and cross-material transfer show that optimizing only the current shape is insufficient, whereas our method achieves lower residual shape error, better residual curvature matching, and stronger generalization across elastoplastic cables.

---

# 23. 最终定位总结

本文最重要的三句话是：

1. **本文研究的是残余形状编程，而不是普通的当前形状跟踪。**
2. **本文学习的是塑性记忆控制策略，而不是只看外在几何的 DLO 策略。**
3. **可微模块用于参数校准、状态适配和残余目标训练支持，而不是在线 MPC。**

只要始终守住这三点，整篇论文的叙事就会非常清晰。

---
