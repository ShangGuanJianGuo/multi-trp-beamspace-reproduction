"""Build the scale report only after full physical, learning, and mechanism coverage."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SIZES=("4x4","8x8","8x12")
GROUPS=("regular_central","regular_uniform","shift_uniform")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def interval(pair):
    return "["+", ".join(f"{x:+.4f}" for x in pair)+"]"


def table(header, rows):
    return "\n".join("|"+"|".join(map(str,row))+"|" for row in [header,["---"]*len(header),*rows])


def write_table(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        csv.writer(stream).writerows(rows)


def draw_contrasts(data, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels=[
        ([("D-B","Adding precoder prior"),("D-C","Adding weak-user weight"),
          ("D-Efull","Combined vs. full-grid IA")],"Beam selection"),
        ([("pfedmoe-physics_selector","vs. physics selector"),("pfedmoe-fedper_mlp","vs. FedPer-MLP"),
          ("pfedmoe-global_fed_moe","vs. global FedMoE")],"Personalized federated MoE")]
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),layout="constrained")
    for ax,(comparisons,title) in zip(axes,panels):
        ax.axvline(0,color="#888888",lw=1)
        for i,(s,color) in enumerate(zip(SIZES,("#376996","#00856e","#a6462d"))):
            for j,(key,label) in enumerate(comparisons):
                x=data[s]["contrasts"][key]["J"]
                low,high=x["ci95"]
                y=2-j+.17*(1-i)
                ax.hlines(y,low,high,color=color,lw=2)
                ax.plot(x["delta"],y,"o",ms=5,color=color,label=s if j==0 else None)
        ax.set_yticks([2,1,0],[v for k,v in comparisons],fontsize=9)
        ax.set_ylim(-.6,2.6)
        ax.set_title(title)
        ax.set_xlabel("Paired change in J (bit/s/Hz)")
        ax.grid(axis="x",alpha=.2)
        for side in ("top","right","left"):
            ax.spines[side].set_visible(False)
    axes[0].legend(title="TRPs x UEs",loc="lower left",ncols=3,fontsize=8)
    fig.savefig(dest,dpi=200,bbox_inches="tight")
    plt.close(fig)


def report():
    result=HERE/"results"
    new={s:read(result/f"{s}.json") for s in SIZES}
    low={s:read(result/f"{s}_lowdata.json") for s in SIZES}
    checks=read(result/"invariants.json")
    assert all(v["n"]==96 and len(v["window_hashes"])==96 and len(v["decisions"])==96 and
               v["signature"]==checks["new_signature"] for v in new.values())
    text=["# 4站4用户、8站8用户与8站12用户的配对复验",
          "每个规模有三个已知部署、每个部署 32 个新信道窗口，共 288 个规模–窗口组合。三个规模复用种子编号，单个规模内所有方法共享同一真实信道。跨规模的射线、噪声和历史会重新生成，不能解释成只给一张原有信道矩阵增加了几行。"]
    measures=[]; diagnostics=[]; physical=[]; neural=[]; budgets=[]; regimes=[]; width_table=[]; rank_table=[]
    actions=["A","B","C","D","E","Efull","physics_selector","local_moe","global_fed_mlp","fedper_mlp",
             "global_fed_moe","pfedmoe","uniform","swapped","oracle"]
    deltas={}; strata=[]; physical_records={}
    peer_burden=[]; menu_coverage=[]
    for size in SIZES:
        item=new[size]; stats=item["summary"]
        rows=[read(HERE/"windows"/size/f"{seed}.json") for seed in item["window_hashes"]]
        assert all(hashlib.sha256((HERE/"windows"/size/f"{w['seed']}.json").read_bytes()).hexdigest()==item["window_hashes"][str(w["seed"])] for w in rows)
        for w in rows:
            for c in w["methods"].values():
                assert len(c["rate"])==w["users"] and c["bits"]==item["bits"]
        groups={w["group"]:sum(x["group"]==w["group"] for x in rows) for w in rows}
        assert groups==dict.fromkeys(GROUPS,32)
        head=rows[0]
        for policy in ("energy_strong","role_strong","Efull","pfedmoe"):
            failures=[]
            for w in rows:
                action = item["decisions"][str(w["seed"])]["pfedmoe"]["action"] if policy=="pfedmoe" else policy
                peers=np.arange(w["users"])!=w["weak"]
                rate=np.asarray(w["methods"][action]["rate"])[peers]
                floor=.9*np.max(np.asarray(w["controls"])[:,peers],axis=0)
                failures.append(int(np.count_nonzero(rate<floor-4e-7)))
            total=len(rows)*(head["users"]-1)
            peer_burden.append([size,policy,f"{sum(failures)}/{total}",
                                f"{100*sum(failures)/total:.2f}%",sum(n>0 for n in failures),max(failures)])
        choices=["role_low","role_med","role_strong","role_extra","energy_strong","widenull_extra"]
        available=sum(any(w["methods"][a]["protected"] for a in choices) for w in rows)
        assert available==stats["oracle"]["n_pass"]
        for policy in ("physics_selector","fedper_mlp","global_fed_moe","pfedmoe"):
            passes=stats[policy]["n_pass"]
            assert passes<=available
            menu_coverage.append([size,policy,96-available,available-passes,passes])
        physical_records[size]={}
        for row in rows:
            assert row["seed"]!=262399999
            left=row["methods"]["role_strong"]; right=row["methods"]["Efull"]
            physical_records[size][row["seed"]]=dict(group=row["group"],
                outcome=(left["protected"],right["protected"]),
                delta=left["protected"]*left["actual"][0]-right["protected"]*right["actual"][0])
        for flags,label in (((True,True),"两者均通过"),((True,False),"仅D通过"),
                            ((False,True),"仅Efull通过"),((False,False),"两者均失败")):
            part=[v["delta"] for v in physical_records[size].values() if v["outcome"]==flags]
            strata.append([size,label,len(part),f'{sum(part)/96:+.5f}'])
        measures.append([size,head["all_physical_links"],2*head["users"],head["dmrs_re_per_slot"],
                         "/".join(map(str,head["sounding_re"])),"/".join(map(str,item["feedback_bits"])),
                         item["bits"],f'{item["median_window_seconds"]:.1f}'])
        for method in actions:
            e=stats[method]
            vals=[size,method,str(e["n_pass"])+"/96",f'{e["J"]:.4f}',f'{e["weak_se"]:.4f}',
                  f'{e["net_se"]:.4f}',f'{e["weak_bottom_quartile"]:.4f}']
            if method in actions[:6]:
                physical.append(vals)
            else:
                neural.append(vals+[f'{e["mae"]:.4f}' if "mae" in e else "—",e.get("false_approvals","—")])
        for name in ("D-B","D-C","D-Efull","D-A","pfedmoe-D","pfedmoe-physics_selector","pfedmoe-global_fed_mlp",
                     "pfedmoe-fedper_mlp","pfedmoe-global_fed_moe","pfedmoe-local_moe","pfedmoe-uniform","pfedmoe-swapped"):
            c=item["contrasts"][name]
            left,right=name.split("-")
            raw_percent=100*c["weak_se"]["delta"]/stats[right]["weak_se"]
            if name in ("D-B","D-C","D-Efull"):
                corrected=interval(c["J"]["ci6" if size!="4x4" else "ci3"])
            else:
                corrected="—"
            deltas[size,name]=[size,name,f'{c["J"]["delta"]:+.4f}',interval(c["J"]["ci95"]),corrected,
                               f'{100*c["passed"]["delta"]:+.2f}',f'{c["weak_se"]["delta"]:+.4f}',f'{raw_percent:+.2f}%',
                               f'{c["net_se"]["delta"]:+.4f}']
            regimes.append([size,name,*[f'{c["J"]["by_group"][g]:+.4f}' for g in GROUPS]])
        for method in ["role_strong","Efull"]:
            avail=np.array([(a["actual"][1]>=-4e-7,a["actual"][2]>=-4e-7) for w in rows for a in [w["methods"][method]]])
            weak_change=np.array([w["methods"][method]["actual"][0] for w in rows])
            stops=sum(w["methods"][method]["fallback"] for w in rows)
            diagnostics.append([size,method,int(avail[:,0].sum()),int(avail[:,1].sum()),int(avail.all(1).sum()),
                                int((weak_change>0).sum()),stops])
        assert set(low[size]["budgets"])=={"12","18","24"} and low[size]["folds"]==item["folds"]
        for budget,data in low[size]["budgets"].items():
            sx=data["summary"]
            c=data["contrasts"]["pfedmoe-fedper_mlp"]["J"]
            budgets.append([size,budget,sx["pfedmoe"]["n_pass"],sx["fedper_mlp"]["n_pass"],f'{c["delta"]:+.4f}',interval(c["ci95"])])
        width=[read(p) for p in sorted((HERE/"width_windows"/size).glob("*.json"))]
        rank=[read(p) for p in sorted((HERE/"rank_windows"/size).glob("*.json"))]
        assert len(width)==len(rank)==6 and {w["seed"] for w in width}=={w["seed"] for w in rank}=={w["seed"] for w in rows if w["seed"]%1000<2}
        lookup={w["seed"]:w for w in rows}
        for w in width:
            for label,original in (("os_role_aware_8","role_strong"),("os_energy_8","energy_strong")):
                np.testing.assert_allclose(w["methods"][label]["rate"],lookup[w["seed"]]["methods"][original]["rate"],rtol=0,atol=1e-8)
        for w in rank:
            np.testing.assert_allclose(w["methods"]["locked"]["rate"],lookup[w["seed"]]["methods"]["role_strong"]["rate"],rtol=0,atol=1e-8)
        for label in width[0]["methods"]:
            a=[w["methods"][label] for w in width]
            width_table.append([size,label,a[0]["bits"],sum(e["passed"] for e in a),
                                f'{np.mean([e["weak_se"] for e in a]):.4f}',f'{np.mean([e["net_se"] for e in a]):.4f}',
                                f'{np.mean([e["J"] for e in a]):.4f}'])
        for label in ("locked","joint"):
            a=[w["methods"][label] for w in rank]
            rank_table.append([size,label,sum(e["passed"] for e in a),sum(e["rank_one_cells"] for e in a),
                               sum(e["rank_cells"] for e in a),f'{np.mean([e["bits"] for e in a]):.1f}',
                               f'{np.mean([e["J"] for e in a]):.4f}'])
    metrics=["规模","方法","联合通过","平均 J","弱用户 SE","全网平均 SE","弱用户最低四分之一均值"]
    contrasts=["规模","配对差值","ΔJ","95% 区间","主比较家族校正区间","通过率差/百分点","Δ弱用户 SE","弱用户相对变化","Δ全网 SE"]
    text+=["## 规模与预算",table(["规模","真实链路","并发流","每时隙 DMRS RE","首时隙稀疏/宽探测 RE","稀疏/宽 CSI 载荷 bit","每个选束方案波形 bit","十候选整窗离线耗时中位数/s"],measures),
           "每站 32 个发射端口，每 UE 两个接收端口并由两站服务。每个规模内的所有主比较固定 Rank 2、每站八束。两种八站部署有相同站址和面积。每窗口 8 个时隙、48 RB，比较的是带噪接收器输出。净 SE 扣除配置内的探测与 DMRS 资源。反馈 bits 和前传波形 bits 分开计量，未将未建模的链路时延、历史归档传输或协议封装折成 SE。计时含场景生成、观测、十方案求解和评分，运行在共享 CPU。",
           "## 物理层归因与同预算对照",
           "A 为能量选束，B 在 A 上增加服务弱用户加权，C 增加起始预编码先验，D 两项都开。E 与 Efull 均按预测干扰下的增量速率选束，Efull 使用与 D 相同的全部预测时频点。",
           "每窗口选历史服务增益最低的 UE。每名同伴的净 SE 须达四个参考方案中其自身最佳值的 90%，全网均值同时至少达到四参考最佳均值减去 0.02。J 是通过窗口的弱用户净 SE 与长历史稀疏参考之差，失败窗口置零，允许通过时出现负增益。表中各 SE 均计入全部窗口，单位 bit/s/Hz。",
           table(metrics,physical),table(contrasts,[v for (s,k),v in deltas.items() if k.startswith("D-")]),
           "每规模按三个部署分层，对同一窗口的差值进行 8,000 次 bootstrap。校正列对两种扩展规模共六个主对比控制比较次数，4×4 单列三项；算法学习对照区间为探索性配对区间。",
           table(["规模","策略","同伴均通过/96","全网通过/96","联合通过/96","弱用户增益为正/96","预测回退/96"],diagnostics),
           "同伴数随规模从 3 增至 7 和 11。下表把逐同伴违约比例与至少一位同伴违约的窗口数并列，便于判断全员门槛降低通过数的程度。统计单位为同伴–窗口组合，推断的独立单位仍为窗口。",
           table(["规模","策略","违约同伴数/全部同伴数","同伴违约比例","同伴违约窗口/96","单窗最多违约同伴"],peer_burden),
           "## 学习模块的实际发送决策",
           "每种规模单独训练。对三个已知部署做分层四折，每窗口完整留出，标准化只读训练折。每折三个训练种子预测取均值，每客户端 24 个训练窗口，六项候选共享。互换项使用另外两个部署的本地参数预测后取均值，均匀项关闭学习的门控和专家缩放。Oracle 在六个动作中事后先找满足保护的最大弱用户增益，全部失败时选择最小裕量最大者。",
           table(metrics+["三输出平均绝对误差","预测接受但实际违约数"],neural),
           "六候选可行性按接收端逐窗穷举。每行三项计数之和为 96，可区分候选池覆盖不足和发送前选择失误。",
           table(["规模","决策器","六项均违约","至少一项达标但所选违约","所选达标"],menu_coverage),
           table(contrasts,[v for (s,k),v in deltas.items() if k.startswith("pfedmoe")]),
           "实际计数为 pFedMoE 749 个参数，含 15 个本地参数；FedPer-MLP 为 33→28→10→5，共 1,297 个参数，含 55 个本地参数。每客户端单方向 FP32 共享参数载荷分别为 2,936 和 4,968 字节。联邦训练使用 24 轮，每轮 2 个本地 epoch。在集中仿真中近端正则使用本地参数的跨客户端均值，上述核算只含共享参数。这里没有实测在线联邦报文字节或真实传输时延。",
           "## 客户端训练样本敏感性",table(["规模","每客户端每折训练窗口","pFedMoE通过/96","FedPer-MLP通过/96","ΔJ","配对95%区间"],budgets),
           "## 波束数量、码本与 Rank 压力检查",
           "每规模从预定三个部署各取前两个窗口，共六个。各候选均经过实际发包；全端口方案直接发 32 个端口系数。此处载荷随波束数而变。相同八束的两条支路逐用户回归至主试验。Rank 分支在锁定候选上追加每块每子带的单用户降秩候选，同一八束与最大载荷、同一预留导频和功率上限；允许最终发出更短的实际包。六窗仅用于机制和成本诊断。",
           table(["规模","码本与宽度","波形 bit","通过/6","弱用户 SE","全网 SE","平均 J"],width_table),
           table(["规模","Rank方案","通过/6","采用Rank1单元","总用户×时频块单元","平均报文bit","平均J"],rank_table),
           "## 按部署的差值",table(["规模","配对差值","常规中心 ΔJ","常规均匀 ΔJ","变化均匀 ΔJ"],regimes),
           "## 数值核验与适用范围",
           "新协议统一采用历史子空间导频和双站 RZF 启动波形，优化预览使用两时间块各一个时隙、每四 RB 取一个中心 RB。全时频接收端评价保留。跨规模结论使用新协议 4×4 作桥接，旧版 4×4 单列。各规模独立训练评价，证据覆盖这三个部署内的新窗口；没有单模型跨规模迁移、未知部署或硬件实时性结论。"]
    shifts=[]
    for left,right in (("8x8","4x4"),("8x12","8x8"),("8x12","4x4")):
        keys=sorted(physical_records[left])
        assert keys==sorted(physical_records[right])
        diff=np.array([physical_records[left][k]["delta"]-physical_records[right][k]["delta"] for k in keys])
        rng=np.random.default_rng(262401000)
        strata_ids=[np.array([i for i,k in enumerate(keys) if physical_records[left][k]["group"]==g]) for g in GROUPS]
        draws=np.concatenate([rng.choice(ix,(8000,len(ix))) for ix in strata_ids],axis=1)
        shifts.append([left+" 对 "+right,f'{diff.mean():+.4f}',interval(np.quantile(diff[draws].mean(1),[.025,.975]))])
    text+=["## 收益来自哪些窗口，随规模如何变化",
           "对每种规模，将 D−Efull 的总差值拆为四类窗口的贡献。每类均除以全部 96 个窗口，四行之和等于该规模 ΔJ。",
           table(["规模","通过类型","窗口数","对全部窗口平均 ΔJ 的贡献"],strata),
           "以下比较同一个算法差值随规模如何变化，按同一编号、同一部署配对。它同时包含业务负载、导频占比和传播拓扑随规模的变化，区间未做多重校正。",
           table(["规模变化","两个规模的 ΔJ(D−Efull) 之差","配对95%区间"],shifts)]
    (HERE/"规模复验报告.md").write_text("\n\n".join(text)+"\n",encoding="utf8")
    write_table(result/"配对比较.csv",[contrasts,*deltas.values()])
    write_table(result/"码本与宽度.csv",[["规模","方法","bits","通过数","弱用户SE","全网SE","J"],*width_table])
    draw_contrasts(new,result/"scale_contrasts.png")
    print("Checked 288 windows, OOF decisions, low-data variants and both supplemental panels.")


if __name__=="__main__":
    report()
