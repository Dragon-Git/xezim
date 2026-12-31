# GPU settle 拓扑分层方案：把 R 砍到 1

状态：S1–S3 已实现（2026-12-31）。目标分支 `gpu-event-scheduler`，基线 `72e5d0aa4`。

## 实测结果与结论修正（Ibex，release，2000 拍）

`XEZIM_SETTLE_STATS=1 XEZIM_REF_CYCLES=2000`（层序）与 `XEZIM_NO_TOPO=1`（现行块号序）各跑一次：

```
admission: signals=6875 rejected=0; program: 1372 blocks (26 clocked), 17343 insns, sig_stride=8057
[settle-stats] cycles=2000 mean=1.000 max=2 topo=1346 hist={1: 1999, 2: 1}   ← 层序
[settle-stats] cycles=2000 mean=1.000 max=2 topo=1346 hist={1: 1999, 2: 1}   ← XEZIM_NO_TOPO 对照
```

两条关键事实：

1. **R_eff = 1.000 已在两种序下成立**：CPU 模型在 `comb_compilation.rs::order_comb_entries`
   预先拓扑重排了 comb_entries，gpu_extract 继承的块号序本身就是依赖有效序，现行
   settle 本来就一遍收敛。方案原文"R≈3.5 → 1，收益 3–4×"的估算**对 Ibex 不成立**——
   真实收益 ≈ 0（层序输出与块号序等效；1346 comb 块无一环，`has_comb_cycle=false`）。
2. **每拍执行量的真实构成（R=1 下）**：17343 条 Op + 快照税（8057 word × 拷+比 × 1 轮 ≈
   1.6 万次平面访问）≈ 3.3 万次 storage 访问/拍/lane；GPU 实测 16.7 ms/拍 → **~500 ns/次**。
   单 lane 慢的根因是每次访问的设备成本，不是重复轮。

层序的真实价值（保留实现的理由）：

* **活跃块剪枝的基础设施**：层号 + 依赖结构正是"输入未变则跳过"所需的图；剪枝成为
  下一阶段第一优先级（CPU 侧经验活跃率 1/5–1/7，是 Ibex 上剩余最大的合法收益）。
* **通用性保障**：不再依赖 CPU 预排序恰好拓扑有效；环设计自动检出并整体回退
  （`has_comb_cycle` 标志 + 块号序），语义与现行逐位一致。
* **收敛自检**：`XEZIM_SETTLE_STATS` 把 R 分布变成可观测指标，任何设计都能一键审计。

## 0. 目标与非目标

**目标**：comb settle 从「无依赖序全块循环 × R 轮直到净差为零」改为「编译期拓扑分层，按层序执行一遍即收敛」，外循环仅作组合环兜底。

**非目标**：活跃块剪枝（下一阶段，基础设施已由本方案就位）、op 融合、dirty-bit 收敛（本方案保留现行快照机制）、workgroup storage。

## 0.5 已落地的实现差异（相对原方案）

* 环处理从"环块垫底 + 层序迭代"简化为**整体回退**：检出环（自环或信号级 SCC）时
  `settle_order` 保持块号序并置 `has_comb_cycle=true`，执行路径与现状逐位一致，零语义风险。
* 三执行器当前只有 **refcpu** 接入层序（S3）；两套 WGSL kernel 的接入是 S4，设备路径
  行为不变（kernel 忽略 `settle_order`，仍按块号序——与 refcpu 层序等效，因为层序是
  拓扑有效序）。

## 1. 现状与收益模型

三处执行器共享同一 settle 骨架（均为「快照 → 全块一遍 → 平面比较」）：

| 执行器 | 位置 | 快照载体 |
|---|---|---|
| refcpu | `refcpu.rs:2918-2953` | `settle_snapshot: Vec<u32>` |
| Private kernel | `shader.wgsl:2562-2589` | `var<private> SETTLE_SNAP(_X): array<u32,1024>` |
| Memory kernel | `shader_mem.wgsl:2778-2812` | `settle_shadow` storage（binding 22） |

每拍执行量 = clocked 块（1 遍）+ comb 块（17507 条 Op 中的 comb 部分 × R 轮）+ 快照税（每轮整平面拷+比）。R≈3–4：组合链深度要求多轮，mhpmevent「清零+重写」块的轮内中间态再贡献假阳性轮。

关键观察：**comb 块集合无环（SV 组合环非法）**。按依赖拓扑序执行一遍，每个块执行时其全部输入已取最终值，一遍即收敛。R 的重复劳动是纯粹没有依赖序造成的。层序一遍同时让「清零+重写」假阳性自动消失——该块一次性原子完成清零与重写，依赖它的块（层序保证在其后）只读到重写后的终值。

## 2. 语义分析：一遍层序的正确性与两个坑

### 2.1 正确性论证

comb 块 B 一遍执行即正确的条件：执行 B 时，所有「写 B 读集的 comb 块」均已执行，且之后不再有块写这些信号（无环下自动成立，NBA 见 2.3）。clocked 块在拍首连同 `commit_nba` 完成后才进入 settle，它们写的信号平面是 settle 的初始事实，不参与层序。

### 2.2 坑 A：多写者竞争（last-writer-wins 语义翻转）——必须处理

现行语义：每轮按**块号升序**执行，信号 `s` 的终值 = 块号最大的写者（同轮内后跑覆盖）。层序一遍会按层重排：无依赖的写者可能被排到深层写者**之前**，终值翻转。

**写者拉齐规则**：对每个信号 `s`，其全部 comb 写者取相同层号 = 各写者独立层号的最大值。层内保持块号升序 → 同信号写者之间的相对顺序仍是块号序，与现行一致。拉齐抬层会级联抬升依赖这些写者的块，用简单迭代到不动点（规模：1392 块、7042 信号，微不足道）。

拉齐只动层号、不动依赖边，不影响环检测与一遍收敛性（读者读到的是拉齐写者的终值，仍满足一遍条件）。

### 2.3 坑 B：NBA 与阻塞写的区分——读写集提取的核心细节

comb 块中的 NBA 赋值（`Op::NbaStore`/`WStoreNba`/`RangeStoreNba`/`NbaFromElem`）只追加 NBA 队列，`commit_nba` 才落平面。**settle 期间 NBA 队列对其他 comb 块不可见，NBA 写不计入平面写集**。只有阻塞类 store 计入：`SigStore`、`SigRangeStoreN/W`（非 NBA 变体）、`wide_range_store`/`narrow_range_store_w` 的非 NBA 变体、`ConstStore`、`FastDirectCopy` 目标、`BulkArrayCopy` 目标、`ElemStore`（comb 写 packed RAM 已被准入拒绝，提取时仍保守计入）。

漏算不是灾难：见 §5 的兜底——快照比较仍会发现净变化并进入兜底迭代，终态正确，只是退化为现行性能。

### 2.4 坑 C：读-改-写自环与假环

- **真自环**：块 B 读 ∩ 写 ≠ ∅（`assign x = x | e` 组合 latch）。层序一遍无法收敛，检测到即置 `has_comb_cycle = true`。
- **假环**：信号级读写集把不相交的位合并成环（A 写 s 读 t、B 写 t 读 s 但位不相交）。检测到环时**整体降级**：`settle_order` 仍生成（环 SCC 内的块放最高层），执行退化为「层序迭代」——首遍层序后照常走兜底轮，语义与现行一致，性能不劣于现状。位级读写集（RangeLoad/ElemLoad 自带范围）列为后续优化，第一版不做。

## 3. 编译期实现

新增 `src/compiler/gpu/layer.rs`，在 `gpu_extract` 完成 lowering、`Program` 组装后调用一次。

### 3.1 块级读写集：从两态 Op 流提取

对每个 comb 块（`k >= n_clocked`）扫描其 `[start, start+len)` 的 `Op` 流：

- **reads**：`SigLoad`、`SigRangeLoad`（窄/宽变体）、`SigBit`、`WSigRange`、`FastDirectCopy/FastDirectFanout/FastDirectFanoutFused` 的源信号、`BulkArrayCopy` 源段、`ElemLoad`（mem 单元，settle 期间 mem 只被 clocked 写，视为常量输入，仍保守计入）、case 跳表类不读信号平面（不计）。
- **writes**：§2.3 列出的阻塞类 store 目标。
- match 必须**穷尽**（不写通配臂），新增 Op 忘记登记时编译期报错——这是对「提取遗漏」的结构性防御。

### 3.2 依赖图与 Kahn 分层

- 节点：comb 块；边：`write(A) ∩ read(B) ≠ ∅` → A → B（A、B 均 comb）。
- 反向索引：`writers_of[s] -> Vec<block>`，建边 O(Σ_s |writers| × |readers|)，Ibex 规模毫秒级。
- Kahn 按层批量出队：`layer(B) = max(layer(A)) + 1` over 前驱。
- clocked 块的写不建边（它们在 settle 前完成）。

### 3.3 写者拉齐 + 环检测

1. Kahn 后剩余入度 > 0 的块 ∈ 环（真自环或假环）→ `has_comb_cycle = true`，这些块层号 = 已定层最大值 + 1（垫底，兜底迭代负责收敛）。
2. 拉齐：`for s: if |writers_of[s]| > 1 { L = max(layers); for w in writers_of[s] { layers[w] = L } }`，迭代至不动点（层抬升可能级联）。
3. 生成 `settle_order: Vec<u32>`：comb 块按 `(layer, block_id)` **stable** 升序排列。层内块号序保证写者拉齐后的 last-writer-wins 与现行一致。

### 3.4 Program 新字段（`ir.rs`）

```rust
/// comb 块按 (拓扑层, 块号) 升序的执行序，长度 = blocks.len() - n_clocked。
pub settle_order: Vec<u32>,
/// 存在读-改-写或信号级假环：settle 退化为层序迭代（语义=现行）。
pub has_comb_cycle: bool,
```

`program_hash`（manifest.rs:143）混入 `settle_order` 全部字与 `has_comb_cycle`。**已知影响**：tests 中 baseline manifest artifacts 的哈希会变，需重新生成基线（§7）。旧 manifest 无这两字段 → serde 用 `#[serde(default)]` 兼容，`settle_order` 为空时执行器回退现行块号序（向前兼容）。

## 4. 传输与 bind group

- `Params`（driver.rs:209）加 `n_comb: u32`（= `settle_order.len()`；0 表示无层序，回退块号序）。
- `settle_order` 上传为 storage buffer，新增 **binding 23**：两套 kernel 的 settle 都要用，Private/Memory bind group 布局**无条件**追加（吸取 binding 22「shader 未用 entry 被 wgpu 拒绝」的教训：这次两个 shader 都引用它，unconditional 是安全的；仍按 placement 分支生成 entries 的现有结构里各 append 一行）。
- driver：与 `settle_buf`（driver.rs:1120）同型的 `order_buf`，size `.max(4)`，`COPY_SRC`。

## 5. 执行器改造：三处同一个骨架

改动极小——只把「按块号序」换成「按 `settle_order` 序」，兜底循环原样保留：

```
// 统一骨架（refcpu / shader.wgsl / shader_mem.wgsl 一致）
for it in 0..max_settle {
    snapshot();                          // 现行快照机制不变
    for idx in 0..n_comb {
        k = (n_comb != 0) ? settle_order[idx] : (n_clocked + idx);  // 回退=现行
        rc = run_block(k);
        if rc != ST_OK { status/fault; break 'cycles }
    }
    changed = snapshot_differs();        // 含 xz 平面（四态）
    if !changed { settled = true; break }
}
```

- **refcpu**（`run_lane`）：`for k in n_clocked..len` 改为按 `settle_order` 索引；`XEZIM_SETTLE_DIAG` 钩子保留（实测 R_eff 的工具）。
- **两套 WGSL**：`settle_order` 为 uniform/storage 数组，循环体改 `let k = settle_order[idx];`。Private 的 `SETTLE_SNAP` 1024 上限维持现状（Private 仅用于小设计，bench 用 Memory）。
- **正确性安全网**：若 Op 提取漏建模某依赖，首遍层序后快照比较仍会发现净变化 → 兜底轮迭代修复，终态与现行严格一致（层序迭代是现行全块迭代在更优序下的特例）。提取错误只可能损失性能，不可能损失正确性。
- `event_mode` / `apply_pokes` 不受影响：只作用于 clocked 块与拍首 poke，settle 内部序无关。

## 6. 兼容性与风险清单

| 风险 | 缓解 |
|---|---|
| 多写者终值翻转 | 写者拉齐（§3.3）+ 106 差分测试全绿 + Ibex 终态与 CPU 四态对拍 |
| Op 读写登记遗漏 | 穷尽 match 编译期报错；漏算只会触发兜底迭代（正确性无损） |
| 假环降级导致收益丢失 | 实测 `has_comb_cycle`；若 Ibex 假环非零，升级到位级读写集（后续项） |
| manifest 基线哈希漂移 | 重新生成基线 artifacts（§7） |
| 旧 manifest 兼容 | `#[serde(default)]` + `settle_order` 空回退块号序 |
| Private 快照 1024 上限 | 维持现状（与本方案正交） |

## 7. 测试计划

1. **新单元测试**（`tests/gpu_backend.rs`）：链式传播、菱形、多写者拉齐序、自环降级、假环降级、`settle_order` 空回退。
2. **层序语义差分**：同一 mixed-width fixture，层序 refcpu vs CPU 四态全镜像对拍（含多写者竞争块，断言终值与块号序语义一致）。
3. **回归**：现有 106/106 全绿（最强安全网）；`gpu lib`/默认 lib/clippy。
4. **Ibex 端到端**：准入 1392 块 0 拒绝不变；断言 `has_comb_cycle == false`；`XEZIM_SETTLE_DIAG=1` 实测 R_eff（预期首遍即收敛，R_eff=1）；hello 终态与 CPU 四态对拍。
5. **性能**：`examples/ibex_bench.rs` 前后对比（预期单 lane ~5–6 ms/拍、64 lane ~0.11–0.13 ms/lane-拍），写回 test-report §2.4.5。
6. **基线重生成**：运行 manifest 基线测试的更新模式，提交新 artifacts。

## 8. 实施顺序（每步独立可验收）

| 步 | 内容 | 验收 |
|---|---|---|
| S1 | `layer.rs`：Op 读写集提取 + Kahn + 拉齐 + 环检测 + `settle_order`；单测 | 新单测绿 |
| S2 | Program 字段 + `program_hash` + serde 默认兼容 | lib 编译绿、hash 测试绿 |
| S3 | refcpu 接入（回退开关保留） | 106/106；新差分测试绿；Ibex refcpu R_eff 实测 |
| S4 | 两套 WGSL + driver buffer/binding/Params | 106/106（含 Private/Memory 两 placement）；device R_eff=1 |
| S5 | 基线重生成 + bench + 文档 | 性能数据入 §2.4.5，全部测试绿 |

S3 是语义验证闸门：先在 refcpu 上证明层序终态与 CPU 四态逐位一致，再上设备。

## 9. 预期收益核算

- comb 执行量：17507 × R(≈3.5) ≈ 6.1 万 op → ~1.75 万 op + 快照税 R 份 → 1 份。
- 单 lane：16.7 → **~5–6 ms/拍**（2.8–3.4×）；64 lane：0.385 → **~0.11–0.13 ms/lane-拍**。
- mhpmevent 假阳性轮自动归零；后续叠加活跃剪枝（对层序表做「输入未变则跳过」）与 op 融合，通往上一轮估算的 ~1.2 ms/拍。
