## 1. Repository Architecture

* 顶层结构：
  * **newton/** 公共 API + 内部实现。
  * **newton/\_src/** 核心内部模块（sim/geometry/solvers/viewer/sensors/utils）。
  * **newton/examples/** 示例与演示。
  * **newton/tests/** 测试套件。
  * **docs/** 文档与 API 生成脚本。
  * **scripts/** CI 辅助脚本。
* 公共入口与导出：
  * **newton/init.py** 导出 **Model/ModelBuilder/State/Control/CollisionPipeline/solvers** 等。
  * **newton/solvers.py** 公开 solver 文档与导出（表中 **SolverVBD** 当前标注为不可微）。
* 主要运行入口：
  * 示例入口 **newton/examples/main.py**。
  * 测试入口 **newton/tests/main.py**。
* Build 系统：
  * **pyproject.toml** 使用 **hatchling**。
  * 核心依赖 **warp-lang>=1.12.0**，extras 含 **sim/importers/examples/dev/docs/notebook/torch-cu12/torch-cu13**。
  * **uv** 索引与源配置已定义（含 NVIDIA/PyTorch index）。
* 测试、示例、脚本：
  * 测试覆盖面大，DLO 相关重点在 **test\_cable.py**、**test\_vbd\_articulation\_rest\_pose.py**、**test\_softbody.py**。
  * DLO 示例重点在 **examples/cable/**。
  * DiffSim 参考流程在 **examples/diffsim/**（当前用 **SolverSemiImplicit**）。
  * 文档生成脚本 **docs/generate\_api.py**，本地文档服务 **docs/serve.py**。

## 2. Current DLO Simulation Pipeline

* DLO 建模主路径：
  * **builder.py** 的 **add\_rod()**、**add\_rod\_graph()**、**add\_joint\_cable()**。
  * 语义是“胶囊刚体链 + CABLE joint（6DOF: stretch/shear/shear + bend/bend/twist）”。
  * **add\_rod**/**add\_rod\_graph** 会按段长做刚度归一化（**EA/L**, **EI/L** 风格），并写入 **joint\_target\_ke/kd**。
* 状态与数据表示：
  * **model.py**：
    * 粒子：**particle\_q**, **particle\_qd**, **particle\_mass**, **particle\_radius**。
    * 刚体：**body\_q**, **body\_qd**, **body\_mass**, **body\_inertia**。
    * 约束/关节：**joint\_\***, **joint\_target\_\***, **joint\_limit\_\***, **joint\_axis**, **joint\_qd\_start**。
    * 几何与接触：**shape\_\***, **edge\_indices**, **tri\_indices**, **tet\_indices**, **soft\_contact\_\*** 参数。
  * **state.py** 动态状态：**particle\_q/qd/f**, **body\_q/qd/f**。
  * **control.py** 控制量：**joint\_target\_pos/vel**, **joint\_f**, **joint\_act**。
  * **contacts.py** 接触缓冲：**rigid\_contact\_\*** + **soft\_contact\_\***。
* 单步仿真执行（VBD/AVBD）：
  * **solver\_vbd.py** **SolverVBD.step()**：
    * **\_initialize\_rigid\_bodies()**：刚体前向预测、warmstart、接触邻接构建、Dahl 参数。
    * **\_initialize\_particles()**：粒子前向预测 **forward\_step**，可选自碰撞检测与截断。
    * **for iter\_num in range(self.iterations)** 固定迭代：
      * **\_solve\_rigid\_body\_iteration()**：累积刚体接触/关节力与 Hessian，**solve\_rigid\_body**，dual 更新。
      * **\_solve\_particle\_iteration()**：累积粒子弹性/接触力与 Hessian，**solve\_elasticity(\_tile)**，截断。
    * **\_finalize\_rigid\_bodies()**：更新刚体速度、drive torque、Dahl state。
    * **\_finalize\_particles()**：**update\_velocity**。
* 你问的组件映射：
  * Prediction：**forward\_step**（粒子），**forward\_step\_rigid\_bodies**（刚体）。
  * Energy/力/Hessian：**evaluate\_stvk\_force\_hessian**、**evaluate\_volumetric\_neo\_hookean\_force\_and\_hessian**、**evaluate\_dihedral\_angle\_based\_bending\_force\_hessian**、**evaluate\_joint\_force\_hessian**。
  * Newton/局部线性解：**solve\_elasticity**/**solve\_elasticity\_tile**、**solve\_rigid\_body**。
  * Line search：VBD 路径无 line search。
  * Damping：弹簧/三角/四面体/接触/关节中均有（**kd**、Rayleigh、速度项）。
  * Contact：**Model.collide()** -> **CollisionPipeline.collide()** + solver 内接触累积 kernel。
  * Constraints：**evaluate\_joint\_force\_hessian** + **update\_duals\_joint**。
  * State update：**state\_in** 在迭代中被原地推进，末尾拷贝/写入 **state\_out** 并更新速度。

## 3. Newton Solver Analysis

* Newton 迭代位置：
  * 主循环在 **solver\_vbd.py** **step()** 的 **for iter\_num in range(self.iterations)**。
* 固定迭代还是收敛停止：
  * 固定迭代数（无 residual-based early stop）。
* 线性求解器：
  * 粒子：每顶点 **3x3** 直接逆（**det** 门控后 **inverse**）。
  * 刚体：**6x6** 块系统 Schur 补，内部 **3x3** Cholesky (**chol33/chol33\_solve**)。
* 梯度/Hessian/残差：
  * Hessian与力在 element/contact/joint kernel 中显式累积。
  * 约束“残差/违约量”在 dual 更新中通过 **abs/penetration/err\_pos** 计算。
  * 没有单独“全局能量+全局梯度+全局 Hessian”对象。
* 对 unrolled differentiability 的兼容性：
  * 优点：固定迭代、显式 Python rollout 结构天然可 unroll。
  * 阻塞点：
    * **particle\_vbd\_kernels.py** 全模块 **enable\_backward=False**。
    * **rigid\_vbd\_kernels.py** 全模块 **enable\_backward=False**。
    * **narrow\_phase.py** 多 kernel **enable\_backward=False**。
    * **collide.py** 在 **requires\_grad=True** 时主动跳过 rigid narrow-phase。

## 4. Warp-Specific Analysis

* DLO 关键 Warp kernel（按功能）：
  * 粒子预测/求解：**particle\_vbd\_kernels.py** 的 **forward\_step**, **accumulate\_spring\_force\_and\_hessian**, **accumulate\_self\_contact\_force\_and\_hessian**, **accumulate\_particle\_body\_contact\_force\_and\_hessian**, **solve\_elasticity**, **solve\_elasticity\_tile**, **apply\_planar\_truncation\_parallel\_by\_collision**, **apply\_truncation\_ts**, **update\_velocity**。
  * 刚体 AVBD：**rigid\_vbd\_kernels.py** 的 **forward\_step\_rigid\_bodies**, **build\_body\_body\_contact\_lists**, **build\_body\_particle\_contact\_lists**, **warmstart\_\***, **accumulate\_body\_\*\_contacts\_per\_body**, **solve\_rigid\_body**, **update\_duals\_\***, **compute\_joint\_drive\_torque**, **update\_body\_velocity**, **compute\_cable\_dahl\_parameters**, **update\_cable\_dahl\_state**。
  * 碰撞/自碰撞：**collide.py**, **geometry/kernels.py**, **tri\_mesh\_collision.py**, **narrow\_phase.py**。
* 读写仿真状态的核心 kernel：
  * 直接写 **state**：**forward\_step**, **solve\_elasticity\***（经 **particle\_displacements** 推进后写回 **state\_in.particle\_q**）、**forward\_step\_rigid\_bodies**, **solve\_rigid\_body**（写 **state\_out.body\_q** 后回拷 **state\_in.body\_q**）、**update\_velocity**, **update\_body\_velocity**。
  * 写内部历史/缓存：**joint\_penalty\_k**, **body\_\*\_contact\_penalty\_k**, **joint\_sigma\_prev**, **joint\_kappa\_prev**, **truncation\_ts**, **particle\_forces/hessians**, **body\_forces/hessians**。
* 建议需要 **requires\_grad** 的数组（可微模式）：
  * 初始状态：**state\_0.body\_q/body\_qd**（rod/cable），或 **state\_0.particle\_q/qd**（粒子 DLO）。
  * 控制：**control.joint\_target\_pos/joint\_target\_vel/joint\_f**。
  * 模型参数：**model.joint\_target\_ke/joint\_target\_kd**（以及可选 **joint\_limit\_\***, **body\_mass/inertia**, **shape\_material\_\***）。
  * 软接触模式下：**contacts.soft\_contact\_body\_pos/body\_vel/normal** 已支持 grad 分配。
* 可能破坏反向传播的原地写/覆盖：
  * **state\_in.particle\_q**、**state\_in.body\_q** 在迭代中被原地更新。
  * **\*\_forces/\*\_hessians** 每迭代 **zero\_()**。
  * dual/历史状态 **joint\_penalty\_k**, **joint\_sigma\_prev** 等跨迭代原地更新。
  * **contacts.clear()** 只清计数（依赖只读 active range）。
* Warp Tape 可包裹点：
  * 外层 rollout（**collide** + **step** + **loss\_kernel**）可直接 **with wp.Tape():** 包裹。
  * 现状下只对已可微路径有效（主要是 SemiImplicit 示例和 soft-contact 部分），VBD 需要先解除 backward 禁用并收敛数据流。

## 5. Non-Smooth / Non-Differentiable Operations

* 硬分支接触开关：
  * **penetration\_depth <= 0** 直接无力无 Hessian（rigid/particle contact）。
  * **d < margin + radius** 才创建 soft contact。
  * 位置：**evaluate\_rigid\_contact\_from\_collision**, **evaluate\_body\_particle\_contact**, **create\_soft\_contacts**。
* **clamp/max/min/abs** 大量存在：
  * 驱动/限位模式切换 **resolve\_drive\_limit\_mode**。
  * 摩擦正则分段 **compute\_projected\_isotropic\_friction**。
  * 自碰撞与截断（DAT）中 **clamp/min/max/abs**。
* 硬投影/硬切换：
  * 关节投影器 **P = I - aa^T**（Revolute/Prismatic/D6）。
  * planar truncation 与 conservative bound truncation 是硬阈值过程。
* 库仑摩擦不光滑：
  * 静摩擦/动摩擦切换与正则分段在接触函数内显式实现。
* 早停/数据相关循环：
  * 迭代本身固定次数（这是好事），但碰撞检测触发频率依赖 **iter\_num** 与配置。
* 数据依赖拓扑变化：
  * broadphase/narrow-phase/self-contact BVH 查询结果每步变化。
  * contact list/collision pair 长度变化，overflow flag 触发后会截断有效接触。
* 对 backward 不友好的原地突变：
  * state、dual、历史缓冲、atomic 累积和计数器递增都高度原地化。

## 6. Proposed Differentiable Design (Smallest Viable)

* 可微 rollout API（最小增量）：
  * 在 **SolverVBD** 增加 **rollout\_differentiable(state0, controls, steps, dt, loss\_hooks, ...)**。
  * 保持现有 **step()** 不破坏，新增“可微模式分支”。
* 可微模型参数：
  * 第一优先：**model.joint\_target\_ke**, **model.joint\_target\_kd**（对应 rod/cable 材料刚度）。
  * 第二优先：**joint\_limit\_\***, **body\_mass/inertia**（后续）。
* 可微控制 / 抓手轨迹：
  * 优先支持 **Control.joint\_target\_pos/joint\_target\_vel/joint\_f** 时间序列。
  * 外部 kinematic 抓手可作为 **state\_t.body\_q** 轨迹参数（后续阶段）。
* 固定 Newton 迭代模式：
  * 明确 **iterations=K**，禁用任何收敛早停。
  * 可微模式下先冻结 dual 更新（固定 penalty）以稳定梯度。
* 可选 soft-contact 模式：
  * Phase A 默认 **no-contact**。
  * Phase D 再加入 **soft-contact-only**，并用平滑穿透/摩擦函数替代硬开关。
* Loss hooks：
  * 支持 step-wise / terminal loss 回调；内部统一累加到标量 loss buffer。
* Tape 集成：
  * 官方路径：**with wp.Tape(): rollout + loss; tape.backward(loss)**。
  * 提供统一 helper，避免用户手工拼装。
* FD 梯度校验：
  * 对参数梯度和控制梯度分别做 central-difference check（固定 seed、固定迭代、关闭接触）。

## 7. Implementation Plan (Concrete Files/Functions)

* Phase A: 最小可微无接触 rollout
  * 修改 **solver\_vbd.py**：新增可微模式配置与 rollout API；可微分支中禁用 rigid/particle contact 与 dual 更新。
  * 处理 kernel backward 开关：优先新建可微专用 kernel 模块（建议新文件 **rigid\_vbd\_kernels\_diff.py**），避免影响现有高性能路径。
  * 新增测试 **newton/tests/test\_vbd\_diffsim.py**：一条 cable 链、无接触、terminal pose loss 的梯度非零性与稳定性。
* Phase B: 参数梯度测试
  * 在同测试文件加入 **dL/d(joint\_target\_ke)** FD 对比。
  * 示例新增 **newton/examples/diffsim/example\_diffsim\_cable\_param.py**。
* Phase C: 控制梯度测试
  * 支持 control 序列输入（每步 **Control**）。
  * 增加 **dL/d(control.joint\_target\_pos or joint\_f)** FD 对比测试与示例。
* Phase D: soft contact / friction smoothing（可选）
  * 修改 **rigid\_vbd\_kernels.py**、**particle\_vbd\_kernels.py**、**collide.py**。
  * 增加 smooth penetration 与 smooth friction 模式开关。
* Phase E: 文档与示例
  * 更新 **newton/solvers.py** 文档表述。
  * 运行 **docs/generate\_api.py**。
  * 在 README/examples 区补充可微 cable 示例。

## 8. Risk Assessment

* 内存风险：
  * Tape 记录“时间步 × Newton迭代 × 大量中间数组”，显存占用会很快爆炸。
* 梯度稳定性风险：
  * 高刚度 + 矩阵求逆 + 分段摩擦/接触，极易出现梯度爆炸/噪声。
* 非光滑接触风险：
  * 硬阈值接触开关与 pair 拓扑变化造成梯度不连续。
* “unrolled 梯度 vs 隐式收敛解”偏差：
  * 固定 K 次迭代得到的是“截断迭代系统”的梯度，不等于无限收敛解。
* 代码模式重构风险：
  * 当前实现大量原地写、atomic、状态复用，需引入可微专用路径或更严格的数据流隔离。
