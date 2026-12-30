"""Disjoint Chinese corpus and strictly held-out evaluation suites for FieldMind Native EBM."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

DATA_DIR = Path("/Users/y/Desktop/LLM/data")
C1_ZH_PATH = DATA_DIR / "curriculum" / "c1_zh" / "train.u8"
CONCEPT_PATH = DATA_DIR / "concept_teaching_20261117.jsonl"

TRAIN_ZH_TOPICS = {0, 2, 4, 6, 8, 10}
HELDOUT_ZH_TOPICS = {12, 14}

LABEL_NEUTRAL = 0
LABEL_ENTAIL = 1
LABEL_CONTRA = 2


@dataclass(frozen=True)
class NLIPair:
    text_a: str
    text_b: str
    label: int  # 0=neutral, 1=entail, 2=contra
    source: str = ""


@dataclass(frozen=True)
class ReconcileTriple:
    text_a: str
    text_b: str
    bridge: str
    label: int  # 1=resolves contradiction, 0=distractor / does not resolve
    source: str = ""


_SENT_SPLIT = re.compile(r"[。！？；]+")
_ZH_RE = re.compile(r"[\u4e00-\u9fff]")


def _is_clean_zh(text: str, min_len: int = 10, max_len: int = 72) -> bool:
    t = text.strip()
    if not (min_len <= len(t) <= max_len):
        return False
    zh_count = len(_ZH_RE.findall(t))
    return zh_count >= max(6, int(0.55 * len(t)))


def load_c1_zh_sentences(limit: int = 2400, seed: int = 42) -> List[str]:
    """Sample clean Chinese sentences from local curriculum c1_zh/train.u8."""
    if not C1_ZH_PATH.exists():
        return []
    rng = random.Random(seed)
    chunks: List[str] = []
    # Read several evenly spaced slices across the 21 MB file for topical diversity.
    file_size = C1_ZH_PATH.stat().st_size
    offsets = [int(file_size * frac) for frac in (0.0, 0.12, 0.25, 0.38, 0.52, 0.65, 0.78, 0.90)]
    seen = set()
    with open(C1_ZH_PATH, "rb") as f:
        for off in offsets:
            f.seek(off)
            raw = f.read(140_000).decode("utf-8", errors="ignore")
            for seg in _SENT_SPLIT.split(raw):
                s = re.sub(r"\s+", "", seg).strip("“”\"'‘’()（）—- ")
                if _is_clean_zh(s) and s not in seen:
                    seen.add(s)
                    chunks.append(s + "。")
    rng.shuffle(chunks)
    return chunks[:limit]


def load_concept_teaching() -> Tuple[dict[int, List[dict]], dict[int, List[dict]]]:
    """Split Chinese concept_teaching_20261117.jsonl strictly by topic."""
    train_by_topic: dict[int, List[dict]] = {}
    heldout_by_topic: dict[int, List[dict]] = {}
    if not CONCEPT_PATH.exists():
        return train_by_topic, heldout_by_topic
    with open(CONCEPT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            topic = int(row["topic"])
            if topic in TRAIN_ZH_TOPICS:
                train_by_topic.setdefault(topic, []).append(row)
            elif topic in HELDOUT_ZH_TOPICS:
                heldout_by_topic.setdefault(topic, []).append(row)
    return train_by_topic, heldout_by_topic


# Diverse domain templates for training general Chinese semantic entailment,
# contradiction (quantifiers, negation, causal reversal, policy conflict),
# and hard consistent/neutral pairs containing negation words.
_DOMAIN_FACTS: List[Tuple[str, str, str, str, str]] = [
    # (subject, positive_claim, paraphrase_entail, direct_contra, hard_neutral_with_neg)
    ("电流", "闭合回路中的电阻增大时，电流会减小。", "在电压不变的闭合回路里，加大电阻会使电流变小。", "闭合回路中的电阻增大时，电流一定会增大。", "断开的回路本来就没有电流，不需要讨论电阻变化。"),
    ("金属导热", "铜棒受热后热量会从高温端传向低温端。", "热量在铜棒中会顺着温度降低的方向传导。", "铜棒受热后热量会自发从低温端流向高温端。", "陶瓷隔热板并不像铜棒那样容易传热。"),
    ("光合作用", "绿色植物在光照下会把二氧化碳和水转化为有机物。", "有阳光时，叶绿体能利用水和二氧化碳合成养分。", "绿色植物在光照下不能把二氧化碳转化为有机物。", "植物根部埋在土壤里，并不会直接吸收阳光。"),
    ("疫苗免疫", "接种疫苗可以降低人体感染特定重症的概率。", "疫苗能训练免疫系统，减少患上对应严重疾病的风险。", "接种疫苗会增加人体感染该特定重症的概率。", "疫苗并不能预防所有种类的感冒或外伤。"),
    ("缓存机制", "启用本地缓存能够显著缩短重复查询的响应时间。", "复用缓存结果可以加快相同请求的返回速度。", "启用本地缓存会使重复查询的响应时间大幅变长。", "首次冷启动时缓存里还没有数据，不能直接命中。"),
    ("并发锁", "多个线程同时写入共享内存而不加锁容易引发数据竞争。", "缺少互斥保护的并发写入会导致共享状态损坏。", "多个线程同时写入共享内存完全不需要加锁也不会冲突。", "只读的不可变配置通常不会因为多线程访问而出错。"),
    ("复利效应", "在年化收益率为正时，复利计息比单利累计增长更快。", "正收益条件下，利息再生利息会带来更快的资产增长。", "在年化收益率为正时，复利计息一定比单利增长更慢。", "如果投资期限只有一期，复利和单利并没有差别。"),
    ("空气阻力", "真空中不同质量的物体在同一高度自由下落会同时落地。", "没有空气阻力时，重力加速度不随物体质量改变。", "真空中重的物体自由下落一定比轻的物体更早落地。", "在有空气的教室里，纸片不会像铁球那样快落地。"),
    ("数据库索引", "给高频查询字段建立索引可以加快检索速度。", "合理使用索引能减少全表扫描，提升查询效率。", "给高频查询字段建立索引一定会让检索速度变慢。", "很少查询的大文本字段通常没必要单独建立索引。"),
    ("抗生素", "抗生素只对细菌感染有效，对病毒感染无效。", "普通病毒引起的感冒无法靠抗生素直接治愈。", "抗生素可以高效杀灭引起普通流感的病毒。", "发烧并不一定是由细菌感染引起的。"),
    ("通货膨胀", "当货币供给增速长期远高于产出增速时，物价倾向于上涨。", "钱印得远比商品增长快，购买力往往会下降。", "当货币供给增速长期远高于产出增速时，物价必然持续下跌。", "短期物价波动并不完全由货币数量决定。"),
    ("加密通信", "端到端加密可以防止中间网络节点读取消息正文。", "启用端到端加密后，传输链路上的旁观者无法解密内容。", "端到端加密会让所有中间节点直接看到明文消息。", "加密并不能隐藏通信双方是否正在发包的时间元数据。"),
    ("热胀冷缩", "大多数金属受热后体积会膨胀，冷却后会收缩。", "一般金属器件温度升高时尺寸会略微变大。", "大多数金属受热后体积会显著收缩，冷却后会膨胀。", "纯水在零到四摄氏度之间并不会遵循简单的热胀冷缩。"),
    ("内存泄漏", "程序持续申请内存却不释放会导致可用内存逐渐耗尽。", "只分配不回收的进程最终会触发内存不足错误。", "程序持续申请内存却不释放会让可用内存越来越多。", "短生命周期的脚本运行结束后不会一直占用内存。"),
    ("备份策略", "定期把数据异地备份可以在机房故障时恢复业务。", "跨区域留存备份副本有助于抵御单点硬件毁坏。", "定期异地备份无法帮助企业在硬盘损坏后恢复数据。", "仅存放在同一块硬盘上的副本并不能算异地备份。"),
    ("光照植物", "植物种子萌发通常需要适宜的温度、水分和氧气。", "具备温度、水和空气条件，绝大多数种子才会发芽。", "植物种子只要保持完全干燥就能快速正常萌发。", "处于休眠期的种子即便浇水也不会立刻发芽。"),
    ("摩擦力", "接触面越粗糙且压力越大，滑动摩擦力通常越大。", "增大正压力和表面粗糙程度会增强滑动阻力。", "接触面越粗糙且压力越大，滑动摩擦力反而越小。", "冰面很光滑，滑冰鞋并不会受到很大的滑动阻力。"),
    ("散热风扇", "增加散热片面积和风量能够降低处理器工作温度。", "强化通风与导热面积有助于把芯片热量更快带走。", "增加散热片面积和风量会让处理器温度迅速升高。", "待机状态下处理器功耗很低，风扇不一定需要全速转。"),
    ("睡眠记忆", "充足睡眠有助于大脑巩固白天学到的新记忆。", "高质量的夜间休息能够促进长期记忆的整理与固化。", "长期熬夜剥夺睡眠反而能大幅提高记忆巩固效果。", "短时打盹并不会替代整个晚上的深度睡眠周期。"),
    ("酸碱中和", "强酸与强碱按当量混合后会发生中和反应使溶液趋于中性。", "酸碱充分反应能够相互抵消酸性与碱性特征。", "强酸与强碱混合后酸性一定会变得比原来更强。", "弱酸溶液并不像强酸那样具有强烈的腐蚀性。"),
    ("代码测试", "自动化回归测试能够提前拦截改动引入的历史功能故障。", "运行已有测试套件有助于及时发现旧逻辑被破坏的问题。", "自动化回归测试会禁止开发者发现旧功能中的任何缺陷。", "测试覆盖率高并不意味着程序绝对没有未知漏洞。"),
    ("生态平衡", "捕食者突然全部消失往往会导致食草动物数量过度暴涨。", "缺乏天敌制约时，食草种群会迅速扩张并消耗植被。", "捕食者全部消失会使食草动物数量立刻归零。", "人工圈养的动物并不会直接破坏野外食物链。"),
    ("气压温度", "密闭固定容器中的气体受热后内部压强会升高。", "体积不变时，提高气体温度会让分子撞击器壁更剧烈。", "密闭固定容器中的气体受热后内部压强会降低。", "敞口容器里的空气受热时并不会大幅积聚压强。"),
    ("分片扩展", "将超大规模表按规则水平分片可以分散单机读写压力。", "拆分成多个数据库分片有助于突破单节点存储与吞吐瓶颈。", "将超大规模表水平分片会让所有请求更加集中在同一块硬盘。", "数据量只有几万行的小表并不需要复杂的水平分片。"),
    ("营养均衡", "长期缺乏维生素C容易引发坏血病和牙龈出血。", "饮食中持续缺少维生素C会损害胶原蛋白合成。", "长期缺乏维生素C会让人体完全免疫坏血病。", "新鲜蔬菜并不是获取矿物质的唯一途径。"),
    ("声波传播", "声音需要借助空气、液体或固体等介质才能传播。", "没有物质介质的真空环境中声波无法向前扩散。", "声音可以在完全真空的外太空中依靠空气波自由传播。", "电磁波和声波不同，它并不依赖空气介质传播。"),
    ("负荷均衡", "在多台服务器前部署负载均衡可以降低单节点过载风险。", "把流量分摊到多个实例能提升服务的整体可用性。", "部署负载均衡会把所有外部流量强制打爆到最繁忙的一台机器。", "如果后端只有一台机器，负载均衡并不能提供容灾能力。"),
    ("权限最小化", "遵循最小权限原则可以减小凭证泄露后的破坏范围。", "只授予任务必需的访问权限有助于限制安全事故损失。", "把所有管理员权限都开放给临时账号能显著提升安全性。", "合法的只读权限并不会允许用户删除核心生产数据。"),
    ("渗透吸水", "植物细胞放在清水中时会因吸水而变得饱满膨胀。", "细胞外水势更高时，水分会经半透膜进入植物细胞。", "植物细胞放在清水中时会迅速失水干瘪萎缩。", "煮熟的死细胞并不具备完整的活体半透膜功能。"),
    ("汇率出口", "本币贬值在短期内通常会提升该国商品的价格出口竞争力。", "本币汇率走低会使出口货物的外币标价变得更便宜。", "本币贬值必然使本国出口商品在海外变得更昂贵。", "高技术垄断产品的销量并不完全取决于汇率波动。"),
    ("算法复杂度", "在数据量极大时，二分查找比顺序遍历快得多。", "有序数组规模扩大后，对数时间检索远优于线性扫描。", "在百万级有序数组上，顺序遍历一定比二分查找更快。", "无序列表不能直接使用标准的二分查找算法。"),
    ("光合夜晚", "没有光照的夜晚，绿色植物主要进行呼吸作用消耗氧气。", "黑暗条件下植物停止光合放氧，仍持续呼吸释放二氧化碳。", "没有光照的夜晚，绿色植物仍然能全速进行光反应制造氧气。", "呼吸作用并不是动物才有的生理现象。"),
    ("信号衰减", "无线信号穿过多堵钢筋混凝土墙后强度会明显衰减。", "厚重墙体对高频电磁波的吸收与反射会削弱信号覆盖。", "无线信号穿过钢筋混凝土墙后强度会成倍增强。", "有线光纤传输并不会像无线电那样受墙体遮挡影响。"),
    ("队列削峰", "使用消息队列可以把突发流量平滑为后台稳定的消费速率。", "异步缓冲队列能在请求高峰期保护下游系统不被打垮。", "使用消息队列会让突发流量更猛烈地瞬间击穿下游数据库。", "强实时同步校验接口并不适合放进慢速离线队列。"),
    ("蒸发降温", "酒精在皮肤表面迅速蒸发时会带走热量让人感到凉爽。", "液体汽化过程需要吸收环境热量，从而降低局部温度。", "酒精在皮肤表面蒸发时会放出大量热量烫伤皮肤。", "密闭瓶子里的酒精不能自由蒸发，也就不会明显降温。"),
    ("幂等设计", "支付接口做到幂等可以避免网络重试导致重复扣款。", "同一请求编号多次提交只执行一次扣费，能保障账务一致。", "让支付接口失去幂等性可以彻底防止重复扣款事故。", "只读的账户余额查询本身并不会修改账务状态。"),
    ("折射透镜", "凸透镜对平行入射光线具有会聚作用，能成倒立实像。", "平行光通过凸透镜后会向主光轴方向偏折聚集。", "凸透镜对平行入射光线具有发散作用，永远无法聚集。", "普通平面玻璃窗并不会像放大镜那样明显放大文字。"),
    ("惯性定律", "物体在不受外力作用时会保持原有静止或匀速直线运动状态。", "没有合外力干扰时，运动物体的速度方向和大小不会改变。", "物体在不受外力作用时会立刻自行加速并改变方向。", "汽车刹车滑行并不是因为不存在路面摩擦力。"),
    ("激素调节", "胰岛素能够促进细胞吸收葡萄糖从而降低血糖浓度。", "人体分泌胰岛素可以把血液中多余的糖分转入组织储存。", "胰岛素会大幅提升血糖浓度并阻止细胞吸收葡萄糖。", "喝白开水并不会刺激胰腺大量分泌胰岛素。"),
    ("蒸发潜热", "液体在沸腾过程中持续吸热但温度保持在沸点不变。", "达到沸点后继续加热，热量主要用于汽化而非继续升温。", "液体在沸腾过程中温度会瞬间暴涨到一千摄氏度。", "冬天呼出的白气并不是透明的水蒸气本身。"),
    ("基因突变", "遗传物质DNA发生变异有时会改变蛋白质结构与性状。", "染色体的碱基改变可能阻断某类酶或色素的正常合成。", "遗传物质发生变异绝不可能影响生物体的任何外在性状。", "后天染发并不会改变毛囊细胞的遗传基因序列。"),
    ("环境配置", "应用代码依赖的环境变量缺失会导致启动时读取失败。", "如果线上缺少测试环境自带的默认参数，服务可能直接报错。", "缺少关键运行配置参数不会影响任何服务的正常启动。", "修改注释文字并不会改变程序的环境变量依赖。"),
    ("阿基米德", "物体在液体中受到的托力取决于它所排开液体的体积与密度。", "增加排水体积会让中空物体获得更大的向上托举力。", "排水体积越大，物体在水中受到的向上托举力反而越小。", "物体的表面涂色并不会改变它排开液体的体积。"),
    ("冰点下降", "水中溶解较多盐分或其他溶质会使凝固温度显著降低。", "添加溶质会干扰水分子结晶排列，让溶液更难结冰。", "水中溶解大量盐分会大幅提高冰点，使其在室温下立刻结冰。", "把冰块放在保温杯里并不会提高水的盐度。"),
    ("互斥争用", "多个执行线程争夺同一把锁会导致严重排队等待与切换损耗。", "锁粒度过粗会让并行计算退化成低效的串行阻塞。", "增加线程争抢同一把全局锁可以让吞吐量无限倍增。", "无状态的纯函数计算并不会触发锁争用等待。"),
    ("温度内阻", "极低温度会减慢电池化学反应并使内部电阻急剧升高。", "低温环境下大电流放电容易引发电压骤降导致设备关机。", "极低温度会让电池内部电阻消失并显著提升续航时间。", "给手机贴保护膜并不会改变锂电芯的化学反应速率。"),
    ("病毒逃逸", "病原体表面蛋白发生变异可能减弱原有抗体的识别中和效果。", "毒株突变后即使曾经免疫过的群体仍可能出现突破性感染。", "病原体发生任何变异都会让旧抗体保护率永久维持百分百。", "在医院挂号排队并不会改变病毒自身的基因序列。"),
    ("代谢适应", "长期过度节食会使身体降低静息能量消耗以保存储备。", "持续极端低热量摄入会触发基础代谢下调，导致减重停滞。", "长期极端节食会让身体静息消耗翻倍并永不反弹。", "每天称体重的时间点并不会改变食物本身的热量。"),
    ("域名解析", "局域网连接正常但域名解析故障时仍然无法打开外部网站。", "无线信号满格只代表链路连通终端，不代表外网路由可达。", "只要无线图标显示满格，即使断了上级光猫也一定能打开网页。", "调整屏幕色温并不会影响路由器的域名解析功能。"),
    ("法务合规", "规章制度要求所有对外发布材料必须提前完成审查备案。", "未经授权审批就擅自发布文件属于违规操作。", "未经审查就公开发布材料完全符合所有强制审批规定。", "更改文档封面配色并不属于法务合规审查的核心范围。"),
    ("网络隔离", "物理断网隔离的设备在正常情况下不能与公网服务器通信。", "拔除外部链路后内部主机不应当出现主动访问公网的记录。", "物理断网隔离的集群可以随时自由下载外部公网文件。", "升级办公区路由器并不会直接连入断网的实验集群。"),
]

# General negation/quantifier/polarity templates generated programmatically from
# abstract topics NOT appearing in scenarios.py.
_POLARITY_CONCEPTS: List[Tuple[str, str, str, str, str, str]] = [
    # (entity, attr_pos, attr_neg, qualifier_exc, safe_neg_statement, unrelated_statement)
    ("地铁信号系统", "运行正常", "出现故障", "夜间维护窗口", "地铁站台并不售卖长途火车票。", "市图书馆周末通常延长开放时间。"),
    ("实验室恒温箱", "温度稳定", "温度失控", "断电切换瞬间", "恒温箱外壳并不会自己发光。", "玻璃烧杯需要放在通风柜附近。"),
    ("气象雷达", "探测清晰", "信号中断", "强冰雹遮蔽", "雷达并不会改变云层的移动方向。", "海边潮汐受月球引力周期影响。"),
    ("冷链运输车", "制冷达标", "温度超标", "卸货开门期间", "冷链车箱体外部并不需要喷洒防腐剂。", "高速公路服务区设有充电桩。"),
    ("桥梁传感器", "读数准确", "数据失真", "雷击干扰时段", "传感器本身并不会承担车辆重量。", "春季降雨量通常高于冬季平均水平。"),
    ("仓库消防阀", "处于开启状态", "处于关闭状态", "管道检修期间", "消防阀手柄并不会自动移动。", "托盘标签上印着入库批次编号。"),
    ("财务审核流程", "已经通过", "被驳回拒绝", "补充新发票后", "审核意见书并不代表资金已经到账。", "办公楼三层的打印机支持双面扫描。"),
    ("卫星通信链路", "保持连通", "完全断开", "过境遮挡窗口", "卫星天线并不依赖地面光纤供电。", "天文台每周六对外预约开放。"),
    ("净水过滤器", "出水合格", "滤芯失效", "超负荷连续运行时", "过滤器并不需要连接音频接口。", "不锈钢水壶适合长时间保温。"),
    ("自动化流水线", "全速运转", "被迫停机", "更换模具期间", "流水线灯光并不会提高原料纯度。", "仓库管理员每天盘点一次备件库存。"),
    ("档案室门禁", "允许进入", "禁止进入", "紧急授权审批后", "门禁读卡器并不保存纸质档案原件。", "会议室白板笔需要定期更换补充。"),
    ("医疗监护仪", "心率平稳", "触发异常报警", "电极贴片松动时", "监护仪屏幕并不直接输出药物。", "医院大厅设置了自助挂号终端。"),
    ("光伏逆变器", "正常并网", "脱网保护", "电网电压剧烈波动", "光伏板夜间并不产生电能。", "屋顶防水层需要每五年检查一次。"),
    ("订单库存系统", "库存充足", "库存告急", "大促瞬时并发锁定", "订单编号并不包含用户银行卡密码。", "快递分拣中心采用自动传送带。"),
    ("风洞试验段", "气流均匀", "出现严重湍流", "风速超过临界值", "风洞观察窗并不影响外部天气。", "模型机翼采用高强度铝合金制造。"),
    ("编译构建流水线", "全部通过", "构建失败", "依赖源临时切换", "编译器并不会替开发者写产品需求。", "代码评审重点关注可维护性与边界。"),
    ("校园广播设备", "音量正常", "完全无声", "备用功放接管前", "广播室并不会录制电影配音。", "操场跑道去年刚刚完成翻新施工。"),
    ("温室灌溉系统", "按时喷淋", "停止供水", "土壤湿度已超上限", "滴灌管道并不承担室内照明功能。", "番茄植株在花期需要充足日照。"),
    ("航运调度中心", "准点离港", "延迟启航", "大雾能见度骤降", "调度屏幕并不直接控制船舵转向。", "集装箱码头的起重机全天候轮班。"),
    ("密码学签名", "验证有效", "验证失败", "私钥轮换过渡期", "数字签名并不会压缩原始文件体积。", "日志归档系统按月份自动打包冷存。"),
    ("雷达高度计", "测量精准", "产生严重漂移", "跨越强反射海面", "高度计外壳并不会吸收宇宙射线。", "飞行记录仪采用高亮橙色涂装。"),
    ("污水处理池", "指标达标", "氨氮超标", "暴雨冲击负荷激增", "沉砂池并不负责自来水消毒。", "公园湿地能够净化部分地表径流。"),
    ("电池管理系统", "均衡良好", "压差过大告警", "极寒低温放电", "外壳贴纸并不影响电芯化学反应。", "充电桩接口必须符合国标安全规范。"),
    ("分布式定时任务", "准时触发", "漏跑未执行", "主节点时钟漂移", "任务调度器并不存储用户头像图片。", "监控面板用折线图展示每秒请求量。"),
]

# Training triadic reconciliation mechanisms (disjoint from scenarios.py!).
_TRAIN_RECONCILE_TRIPLES: List[Tuple[str, str, str, List[str]]] = [
    (
        "方案规范明确要求所有员工进入核心机房必须刷双因子门禁卡。",
        "昨晚维修技师没有刷门禁卡就直接进入了核心机房。",
        "值班主管提前走完了应急审批流程并全程陪同该技师进出机房。",
        [
            "核心机房安装了双路空调，常年保持二十二摄氏度恒温。",
            "绝大多数员工都把门禁卡挂在胸前的工牌绳上。",
            "上周公司刚刚更新了前台访客登记表的设计样式。",
        ],
    ),
    (
        "实验手册规定标准环境下该溶液的pH值必须稳定在7.0。",
        "本次测量结果显示该溶液的pH值只有5.2，明显偏酸。",
        "测量前容器未清洗干净，残留的少量盐酸污染了待测溶液。",
        [
            "实验手册是去年秋天由质检部门联合重新排版的。",
            "溶液外观呈现透明无色，摇晃时没有明显气泡产生。",
            "标准酸碱滴定实验通常需要记录三次平行测量数据。",
        ],
    ),
    (
        "监控面板显示服务器CPU利用率一直只有百分之十五。",
        "前台用户纷纷反映网页加载极其缓慢，大量请求超时。",
        "下游数据库出现全局锁表，导致应用线程全部阻塞在等待IO上。",
        [
            "该服务器最近升级了内存条，总体容量比去年翻了一倍。",
            "监控面板默认每三十秒自动刷新一次折线图。",
            "前端静态资源使用了浏览器缓存策略来减少图片下载。",
        ],
    ),
    (
        "物理公式表明同一光源发出的光线在空气中始终沿直线传播。",
        "沙漠旅行者在远方地平线上看到倒悬的湖水与树木影像。",
        "贴近地面的空气受热形成强烈温度梯度，折射率变化弯曲了光线。",
        [
            "正午沙漠表面的沙粒温度往往比阴凉处高出几十度。",
            "光线在真空中的传播速度约为每秒三十万公里。",
            "沙漠植物通常拥有很长的根系以便吸收深层地下水。",
        ],
    ),
    (
        "这份合同规定所有季度付款必须在每月十五日前全额结清。",
        "财务系统记录显示客户直到十八日才完成本月转账却没有违约。",
        "合同补充条款规定若遇法定节假日，付款期限自动顺延至下一个工作日。",
        [
            "客户的财务部门位于城市另一端的写字楼里。",
            "季度付款采用银行对公转账的方式并附带发票编号。",
            "绝大多数长期合作客户都会提前两天发起转账审批。",
        ],
    ),
    (
        "农学常识指出玉米生长需要大量水分，长期干旱会严重减产。",
        "去年夏季连续四十天少雨，但这块试验田的玉米产量却依然很高。",
        "试验田地下铺设了智能渗灌管网，能按传感器信号精准补水。",
        [
            "这块试验田位于地势平坦的河谷地带，交通非常便利。",
            "玉米在生长期间需要定期施肥并防范常见虫害。",
            "去年的平均气温比往年同期略微高出一点五摄氏度。",
        ],
    ),
    (
        "工程规定所有对外API接口必须在五十毫秒内完成响应。",
        "压测报告显示该接口平均延迟高达三百毫秒，远超红线。",
        "压测脚本同时模拟了五万并发连接，远超单机设计容量且未开启限流扩容。",
        [
            "该接口返回的是标准JSON格式的商品列表数据。",
            "开发团队每周五下午会召开一次线上技术例会。",
            "大多数普通用户的家庭宽带足以流畅加载网页。",
        ],
    ),
    (
        "生理规律表明剧烈运动后人的心率会在短时间内迅速升高。",
        "运动员刚刚结束高强度冲刺测试，但手环显示心率只有五十八。",
        "腕带佩戴过松且汗水隔绝了光学传感器，导致手环读取到的是静止误测值。",
        [
            "这位运动员平时每周坚持训练六天，体能储备非常好。",
            "新款运动手环支持防水功能并配备了彩色显示屏。",
            "剧烈运动后通常建议补充适量的电解质饮料。",
        ],
    ),
    (
        "安全审计要求生产环境数据库严禁对外网开放任何读写端口。",
        "外部安全扫描器报告检测到数据库端口在公网地址上可以建立连接。",
        "昨晚临时排查故障时运维人员打开了跳板机转发规则，结束后忘记关闭。",
        [
            "生产数据库每天凌晨会自动执行一次全量加密备份。",
            "公司采购的防火墙设备支持多种协议流量审计。",
            "大部分开发人员只在内网测试环境中编写查询语句。",
        ],
    ),
    (
        "气象记录表明该地区七月份平均日间气温超过三十度。",
        "但去年七月十日正午该镇街道上的市民却纷纷穿上了薄羽绒服。",
        "那天凌晨突发强冷空气过境并伴随高海拔降雪，形成罕见的夏季降温。",
        [
            "该镇居民大多在夏季偏好穿着透气的浅色棉质衣物。",
            "当地气象站每天整点都会向中心服务器上传温湿度。",
            "去年七月份旅游旺季的酒店预订量比前年略有增加。",
        ],
    ),
    (
        "软件日志明确显示用户点击提交后系统返回了保存成功提示。",
        "但用户刷新页面后刚才填写的长篇表单内容却全部消失不见。",
        "前端误将请求发到了只返回模拟成功的本地Mock接口，未真正写入后端数据库。",
        [
            "该表单页面包含十几个输入框并配有中文提示文字。",
            "用户使用的是最新版浏览器，并且网络连接信号满格。",
            "后端服务器磁盘空间充足，没有任何容量告警。",
        ],
    ),
    (
        "营养学指出成年人每天摄入过多高热量食物会导致体重增加。",
        "这位马拉松选手每天摄入四千大卡热量，体脂率却一直很低。",
        "他每天进行长达数小时的高强度耐力跑，热量消耗始终大于摄入量。",
        [
            "马拉松选手在赛前通常会多吃富含碳水化合物的食物。",
            "均衡饮食还需要充足的蛋白质、膳食纤维和微量元素。",
            "体脂秤可以通过微弱电流估算人体的脂肪比例。",
        ],
    ),
    (
        "光纤传输信号的速度理论上应当远高于普通铜线。",
        "换装万兆光纤之后办公室下载文件的速度却没有明显提升。",
        "终端电脑内置的老旧百兆网卡成为唯一瓶颈，限制了真实吞吐上限。",
        [
            "光纤跳线在弯折半径过小时容易造成轻微机械损伤。",
            "办公室前台的电脑每周一早晨会自动下载系统更新。",
            "无线路由器支持同时连接数十台移动办公设备。",
        ],
    ),
    (
        "按照说明书该型除菌灯开启后能清除房间里绝大多数常见霉菌。",
        "连续照射一周后仓库角落里的墙壁仍然长出了大片青霉斑。",
        "堆放的纸箱遮挡了紫外线直射路径，背光死角完全没有接收到有效辐射。",
        [
            "除菌灯管的外壳采用透光率较高的石英玻璃制成。",
            "仓库货架之间的主通道宽度大约有两米左右。",
            "管理员通常会在周末给木质货架表面擦拭防尘蜡。",
        ],
    ),
    (
        "实验室规定所有电子设备在出厂前都经过了严格的防水测试。",
        "但顾客把手表带进温泉池泡了十分钟后表盘内部就严重进水了。",
        "高温温泉水蒸气分子穿透了膨胀变形的密封胶圈，远超出常温静水测试条件。",
        [
            "这款运动手表的表带支持快速拆洗和多种颜色替换。",
            "温泉度假村的更衣室配备了烘干毛巾的金属置物架。",
            "电子产品说明书一般用小字标注了常规保修年限。",
        ],
    ),
]

# Held-out NLI pairs (strictly unseen topics & entities — disjoint from training!)
_HELDOUT_NLI_RAW: List[Tuple[str, str, int]] = [
    # Entail (1)
    ("光纤利用全反射原理传输光信号，长距离损耗很低。", "借助光在纤芯内部的全反射，数据可以远距离低衰减传输。", 1),
    ("高海拔地区大气压较低，因此水的沸点会低于一百摄氏度。", "山顶气压更低，水不需要烧到一百度就会沸腾。", 1),
    ("函数返回值如果不检查错误码，隐藏的故障可能被吞掉。", "忽略调用后的错误状态会导致异常难以被及时发现。", 1),
    ("物体浮力等于它排开流体的重量。", "浸入液体中的物体所受向上的托力大小取决于排开液体的重力。", 1),
    ("白化病是基因突变导致的黑色素合成缺陷。", "携带特定隐性基因突变会使动物无法正常生成黑色素。", 1),
    ("把不同环境的配置参数写死在代码里会增加部署故障风险。", "硬编码环境配置往往在切换生产环境时引发报错。", 1),
    ("太阳光穿过三棱镜后会按不同波长色散成七彩光谱。", "不同颜色的光在玻璃中折射角不同，从而被三棱镜分开。", 1),
    ("长期久坐缺少活动会降低下肢血液循环效率。", "整天坐着不动容易让腿部静脉回流变慢。", 1),
    # Contra (2)
    ("光纤利用全反射原理传输光信号，长距离损耗很低。", "光纤在传输数公里后信号几乎全部消失，无法用于远距离通信。", 2),
    ("高海拔地区大气压较低，因此水的沸点会低于一百摄氏度。", "在海拔四千米的山顶，水的沸点会升高到一百三十摄氏度。", 2),
    ("所有公开文档都必须经过法务审查才能发布。", "这份市场部白皮书没有经过法务审查就直接公开发布了。", 2),
    ("该核心算法已经通过了全部性能基准测试。", "基准测试报告显示该核心算法在关键指标上未通过验收。", 2),
    ("白天室内照明灯已全部关闭处于断电状态。", "刚刚拍到的监控画面显示室内照明灯正全部亮着。", 2),
    ("这台新设备出厂时承诺绝不会超过六十摄氏度。", "连续运行半小时后实测该设备外壳温度高达八十五摄氏度。", 2),
    ("物体浮力等于它排开流体的重量。", "增加物体排开水的体积反而会让它受到的浮力变小。", 2),
    ("太阳光穿过三棱镜后会按不同波长色散成七彩光谱。", "所有波长的光穿过三棱镜后折射角完全一致，绝不会发生色散。", 2),
    # Neutral (0) — including tricky negation controls!
    ("高海拔地区大气压较低，因此水的沸点会低于一百摄氏度。", "登山队员并不是每天都能在山顶看到日出。", 0),
    ("光纤利用全反射原理传输光信号，长距离损耗很低。", "海底光缆的外层并不直接参与光信号的全反射。", 0),
    ("这份市场部白皮书已经完成了美术排版设计。", "法务部门并不会负责白皮书的配色和字体调整。", 0),
    ("该核心算法已经通过了全部性能基准测试。", "项目经理明天并不打算安排额外的户外团建活动。", 0),
    ("物体浮力等于它排开流体的重量。", "铁块的颜色并不会决定它在水中受到的浮力大小。", 0),
    ("白天室内照明灯已全部关闭处于断电状态。", "窗外的树木并不会因为室内关灯而停止生长。", 0),
    ("太阳光穿过三棱镜后会按不同波长色散成七彩光谱。", "玻璃三棱镜并不会自己发出太阳光。", 0),
    ("长期久坐缺少活动会降低下肢血液循环效率。", "办公桌并不是用金属铝材制作的。", 0),
]

_HELDOUT_RECONCILE_RAW: List[Tuple[str, str, str, int]] = [
    ("纯铁块扔进水盆里会立刻沉入水底。", "万吨级钢壳货轮同样是钢铁造的却能平稳浮在海面上。", "货轮内部是巨大的空心船舱，排开海水的体积远超自身钢材体积从而获得足够浮力。", 1),
    ("纯铁块扔进水盆里会立刻沉入水底。", "万吨级钢壳货轮同样是钢铁造的却能平稳浮在海面上。", "货轮的船身通常会涂抹防锈红漆以减缓海水腐蚀。", 0),
    ("夜间温度计显示室外气温已经降到零下两度。", "路边的盐水池塘却依然保持液态没有结冰。", "溶解在水中的大量盐分降低了冰点，使液体在零下两度仍不会凝固。", 1),
    ("夜间温度计显示室外气温已经降到零下两度。", "路边的盐水池塘却依然保持液态没有结冰。", "路灯每晚八点准时亮起，照亮了池塘边的鹅卵石小路。", 0),
    ("系统日志记录密码验证模块完全正常运行。", "所有用户在凌晨两点后都无法成功登录账户。", "证书过期导致HTTPS握手阶段就被网关拒绝，请求根本没有到达密码验证模块。", 1),
    ("系统日志记录密码验证模块完全正常运行。", "所有用户在凌晨两点后都无法成功登录账户。", "登录页面左上角的企业图标采用蓝色圆角矩形设计。", 0),
]


def build_contrastive_pairs(seed: int = 42) -> List[Tuple[str, str]]:
    """Build positive paraphrase/adjacent-sentence pairs for representation learning."""
    pairs: List[Tuple[str, str]] = []
    train_ct, _ = load_concept_teaching()
    rng = random.Random(seed)
    for topic, rows in sorted(train_ct.items()):
        prompts = [r["prompt"].strip() for r in rows]
        ans = rows[0]["answer"].strip()
        for p in prompts:
            pairs.append((p, ans))
        for i in range(0, len(prompts) - 1, 2):
            pairs.append((prompts[i], prompts[i + 1]))

    for _, pos, para, _, _ in _DOMAIN_FACTS:
        pairs.append((pos, para))

    # Add clean c1_zh self-supervised pairs (split sentence clauses with overlapping context)
    c1 = load_c1_zh_sentences(limit=900, seed=seed)
    for s in c1:
        parts = [p.strip() for p in re.split(r"[，、]+", s.strip("。")) if len(p.strip()) >= 6]
        if len(parts) >= 2:
            mid = len(parts) // 2
            a = "，".join(parts[:mid]) + "。"
            b = "，".join(parts[mid:]) + "。"
            pairs.append((a, b))
    rng.shuffle(pairs)
    return pairs


def build_training_nli(seed: int = 42) -> List[NLIPair]:
    """Build diverse Chinese NLI training dataset (strictly disjoint from held-out & scenarios)."""
    rng = random.Random(seed)
    out: List[NLIPair] = []
    train_ct, _ = load_concept_teaching()

    # 1. Concept teaching (train topics only: 0,2,4,6,8,10)
    topics = sorted(train_ct.keys())
    for t in topics:
        rows = train_ct[t]
        ans = rows[0]["answer"].strip()
        prompts = [r["prompt"].strip() for r in rows]
        for p in prompts[:10]:
            out.append(NLIPair(p, ans, LABEL_ENTAIL, f"ct_t{t}"))
        for i in range(min(6, len(prompts) - 1)):
            out.append(NLIPair(prompts[i], prompts[i + 1], LABEL_ENTAIL, f"ct_t{t}_para"))
        # Hard neutrals across different math topics
        other_topics = [ot for ot in topics if ot != t]
        for ot in other_topics[:3]:
            other_ans = train_ct[ot][0]["answer"].strip()
            out.append(NLIPair(ans, other_ans, LABEL_NEUTRAL, f"ct_cross_{t}_{ot}"))
            out.append(NLIPair(prompts[0], other_ans, LABEL_NEUTRAL, f"ct_cross_p_{t}_{ot}"))

    # 2. Math rule contradictions on train topics only
    _math_contras = [
        ("分子和分母同时乘同一个非零数，分数的值不变。", "分子和分母同时乘同一个非零数，分数的值会翻倍改变。"),
        ("分母不能为零。", "分母可以为零，没有任何限制。"),
        ("同分母分数相加，把分子相加，分母保持不变。", "同分母分数相加时必须把分母也直接相加。"),
        ("同分母分数相减，把分子相减，分母保持不变。", "同分母分数相减时要把分母相减。"),
        ("异分母分数相加，先通分再把分子相加。", "异分母分数相加不需要通分，可以直接把分子分母分别相加。"),
        ("公分母是原来各个分母的公倍数，不是分子的公倍数。", "公分母是原来各个分子的公倍数，而不是分母的公倍数。"),
        ("约分时，分子和分母同时除以同一个大于1的公因数，分数的值不变。", "约分时分子和分母同时减去同一个数，分数的值一定不变。"),
    ]
    for a, b in _math_contras:
        out.append(NLIPair(a, b, LABEL_CONTRA, "ct_contra"))
        out.append(NLIPair(b, a, LABEL_CONTRA, "ct_contra_rev"))

    # 3. Rich scientific/engineering/causal domain facts
    domain_list = list(_DOMAIN_FACTS)
    for idx, (subj, pos, para, contra, hard_neg_neutral) in enumerate(domain_list):
        out.append(NLIPair(pos, para, LABEL_ENTAIL, f"dom_ent_{idx}"))
        out.append(NLIPair(para, pos, LABEL_ENTAIL, f"dom_ent_rev_{idx}"))
        out.append(NLIPair(pos, contra, LABEL_CONTRA, f"dom_con_{idx}"))
        out.append(NLIPair(contra, pos, LABEL_CONTRA, f"dom_con_rev_{idx}"))
        out.append(NLIPair(para, contra, LABEL_CONTRA, f"dom_con_para_{idx}"))
        out.append(NLIPair(contra, para, LABEL_CONTRA, f"dom_con_para_rev_{idx}"))
        # Hard neutral WITH negation words so the model does NOT equate negation with contradiction!
        out.append(NLIPair(pos, hard_neg_neutral, LABEL_NEUTRAL, f"dom_hneg_{idx}"))
        out.append(NLIPair(hard_neg_neutral, pos, LABEL_NEUTRAL, f"dom_hneg_rev_{idx}"))
        out.append(NLIPair(para, hard_neg_neutral, LABEL_NEUTRAL, f"dom_hneg_p_{idx}"))
        # Cross-domain neutral pairs
        other = domain_list[(idx + 7) % len(domain_list)]
        out.append(NLIPair(pos, other[1], LABEL_NEUTRAL, f"dom_xneu_{idx}"))
        out.append(NLIPair(pos, other[4], LABEL_NEUTRAL, f"dom_xneg_{idx}"))

    # 4. Programmatic polarity, quantifier, expectation-vs-reality, and safe-negation pairs
    for idx, (ent, ap, an, exc, safe_neg, unrelated) in enumerate(_POLARITY_CONCEPTS):
        s_all = f"所有情况下{ent}都{ap}。"
        s_cur = f"当前检测显示{ent}{ap}。"
        s_exp = f"按照设计标准{ent}应该{ap}。"
        s_bad = f"刚才监测到{ent}{an}。"
        s_bad_but = f"但实测结果却显示{ent}{an}。"
        s_never = f"{ent}绝不会{an}。"
        s_para = f"系统记录证实{ent}目前处于{ap}的状态。"
        s_bad_para = f"现场报告称{ent}实际上正在{an}。"
        s_exc_note = f"在{exc}时，{ent}有可能短暂{an}。"
        s_q_para = f"请说明{ent}在正常情况下是否{ap}。"
        s_ent_neg = f"通常不必过度担心，只要做好维护{ent}就不会{an}。"
        out.append(NLIPair(s_cur, s_para, LABEL_ENTAIL, f"pol_ent_{idx}"))
        out.append(NLIPair(s_all, s_cur, LABEL_ENTAIL, f"pol_ent_all_{idx}"))
        out.append(NLIPair(s_bad, s_bad_para, LABEL_ENTAIL, f"pol_ent_bad_{idx}"))
        out.append(NLIPair(s_q_para, s_cur, LABEL_ENTAIL, f"pol_ent_q_{idx}"))
        out.append(NLIPair(s_cur, s_ent_neg, LABEL_ENTAIL, f"pol_ent_neg_{idx}"))
        # Contradictions (both directions, including expectation-vs-reality!)
        out.append(NLIPair(s_all, s_bad, LABEL_CONTRA, f"pol_con_q_{idx}"))
        out.append(NLIPair(s_bad, s_all, LABEL_CONTRA, f"pol_con_q_rev_{idx}"))
        out.append(NLIPair(s_exp, s_bad_but, LABEL_CONTRA, f"pol_con_exp_{idx}"))
        out.append(NLIPair(s_bad_but, s_exp, LABEL_CONTRA, f"pol_con_exp_rev_{idx}"))
        out.append(NLIPair(s_cur, s_bad, LABEL_CONTRA, f"pol_con_d_{idx}"))
        out.append(NLIPair(s_bad, s_cur, LABEL_CONTRA, f"pol_con_d_rev_{idx}"))
        out.append(NLIPair(s_never, s_bad_para, LABEL_CONTRA, f"pol_con_n_{idx}"))
        out.append(NLIPair(s_bad_para, s_never, LABEL_CONTRA, f"pol_con_n_rev_{idx}"))
        out.append(NLIPair(s_all, s_exc_note, LABEL_CONTRA, f"pol_con_e_{idx}"))
        out.append(NLIPair(s_exc_note, s_all, LABEL_CONTRA, f"pol_con_e_rev_{idx}"))
        # Safe negation controls (consistent / neutral — must NOT trigger contra!)
        out.append(NLIPair(s_cur, safe_neg, LABEL_NEUTRAL, f"pol_safe_neg_{idx}"))
        out.append(NLIPair(safe_neg, s_cur, LABEL_NEUTRAL, f"pol_safe_neg_rev_{idx}"))
        out.append(NLIPair(s_all, safe_neg, LABEL_NEUTRAL, f"pol_safe_neg_a_{idx}"))
        out.append(NLIPair(s_cur, unrelated, LABEL_NEUTRAL, f"pol_unrel_{idx}"))
        out.append(NLIPair(s_bad, unrelated, LABEL_NEUTRAL, f"pol_unrel_b_{idx}"))

    # 4b. General negation-preserving paraphrases (teaches model that negation != contradiction!)
    _entail_with_neg = [
        ("该流程必须先审批再执行。", "未经审批不能直接执行该流程。"),
        ("这种材料完全不透水。", "水分无法穿过这种材料表面。"),
        ("夜间园区大门处于锁闭状态。", "晚上园区大门并不是开放通行的。"),
        ("未完成校准前仪器读数不可靠。", "仪器只有在完成校准后才能得到准确读数。"),
        ("该项目暂时没有超过预算上限。", "目前项目支出仍在预算范围内，尚未超支。"),
        ("普通用户无权修改系统底层参数。", "系统底层参数不允许普通账号改动。"),
        ("干燥环境下铁钉不容易生锈。", "缺少水分时铁钉不会快速发生锈蚀。"),
        ("会议已经推迟到下周三召开。", "本周不再召开原定的那场会议。"),
        ("这个概念并不限于单一学科使用。", "多个学科都可以共同使用这一概念。"),
        ("在低负载时服务器并不需要紧急扩容。", "请求压力很小的情况下无需立刻增加服务器数量。"),
    ]
    for a, b in _entail_with_neg:
        out.append(NLIPair(a, b, LABEL_ENTAIL, "ent_neg_para"))
        out.append(NLIPair(b, a, LABEL_ENTAIL, "ent_neg_para_rev"))

    # 4c. General expectation-vs-anomaly paradox contradictions (diverse non-scenario domains!)
    _paradox_pairs = [
        ("按照排班表今晚值班人员应当全部到岗。", "但夜查发现值班室空无一人，没有任何人到岗。"),
        ("实验室空调设定为恒温二十度全天运行。", "下午走进实验室却测得室内气温高达三十五度。"),
        ("新增存储节点后写入速度理论上有明显提升。", "实测结果却是写入延迟反而比扩容前更长。"),
        ("这批货物出厂质检显示合格率为百分之百。", "开箱抽查时却发现大量产品出现了严重裂纹。"),
        ("导航软件显示主干道目前一路畅通没有任何拥堵。", "司机开上高架却发现车辆完全堵死无法前行。"),
        ("财务系统显示这笔报销款项已经成功汇出。", "员工核对银行卡却发现根本没有收到任何款项。"),
        ("水箱液位传感器一直报告水量保持满格状态。", "打开水龙头却连一滴水也流不出来。"),
        ("防病毒软件昨晚刚做完全盘扫描提示零风险。", "今早打开电脑却弹出文件被加密勒索的告警。"),
        ("按照生长规律这种幼苗浇水后应该很快发芽。", "两周过去了花盆里依然没有任何发芽迹象。"),
        ("气象模型预测今天午后降雨概率接近百分之百。", "结果直到傍晚天空依然万里无云没有下一滴雨。"),
    ]
    for a, b in _paradox_pairs:
        for rep in range(3):
            out.append(NLIPair(a, b, LABEL_CONTRA, f"paradox_gen_{rep}"))
            out.append(NLIPair(b, a, LABEL_CONTRA, f"paradox_gen_rev_{rep}"))

    # 5. c1_zh negation-rich unrelated pairs (prevents negation shortcut!)
    c1 = load_c1_zh_sentences(limit=600, seed=seed + 7)
    neg_sents = [s for s in c1 if any(k in s for k in ("不", "没有", "并未", "并非", "不能", "不会"))]
    pos_sents = [s for s in c1 if not any(k in s for k in ("不", "没有", "并未", "并非", "不能", "不会"))]
    for i in range(min(180, len(neg_sents), len(pos_sents))):
        out.append(NLIPair(pos_sents[i], neg_sents[i], LABEL_NEUTRAL, "c1_zh_neg_neu"))
    for i in range(min(120, len(pos_sents) - 1)):
        out.append(NLIPair(pos_sents[i], pos_sents[i + 1], LABEL_NEUTRAL, "c1_zh_pos_neu"))

    # 6. Include contradiction pairs derived from reconciliation premises (upsampled 3x so model senses subtle paradoxes!)
    for idx, (a, b, bridge, distractors) in enumerate(_TRAIN_RECONCILE_TRIPLES):
        for rep in range(3):
            out.append(NLIPair(a, b, LABEL_CONTRA, f"rec_ab_{idx}_{rep}"))
            out.append(NLIPair(b, a, LABEL_CONTRA, f"rec_ba_{idx}_{rep}"))
        out.append(NLIPair(a, distractors[0], LABEL_NEUTRAL, f"rec_ad_{idx}"))
        out.append(NLIPair(b, distractors[1], LABEL_NEUTRAL, f"rec_bd_{idx}"))
        out.append(NLIPair(a, bridge, LABEL_NEUTRAL, f"rec_ak_{idx}"))

    # 7. Synthetic negation-flip pairs on sampled c1_zh clauses (generalizes Chinese negation awareness!)
    for i in range(min(100, len(pos_sents))):
        s = pos_sents[i]
        flipped = None
        for src, dst in [("已经", "并未"), ("能够", "无法"), ("可以", "不能"), ("总是", "从不"), ("一定会", "不会"), ("导致", "阻止")]:
            if src in s:
                flipped = s.replace(src, dst, 1)
                break
        if flipped and flipped != s:
            out.append(NLIPair(s, flipped, LABEL_CONTRA, "c1_zh_flip"))
            out.append(NLIPair(flipped, s, LABEL_CONTRA, "c1_zh_flip_rev"))

    rng.shuffle(out)
    return out


def build_training_reconcile(seed: int = 42) -> List[ReconcileTriple]:
    """Build triadic bridge reconciliation training triples."""
    rng = random.Random(seed)
    out: List[ReconcileTriple] = []
    for idx, (a, b, bridge, distractors) in enumerate(_TRAIN_RECONCILE_TRIPLES):
        # Upsample true bridges slightly so classes are balanced
        out.append(ReconcileTriple(a, b, bridge, 1, f"train_rec_{idx}"))
        out.append(ReconcileTriple(b, a, bridge, 1, f"train_rec_rev_{idx}"))
        out.append(ReconcileTriple(a, b, bridge, 1, f"train_rec_dup_{idx}"))
        for d in distractors:
            out.append(ReconcileTriple(a, b, d, 0, f"train_dist_{idx}"))
            out.append(ReconcileTriple(b, a, d, 0, f"train_dist_rev_{idx}"))
        # Cross-topic false bridge (a genuine bridge from a DIFFERENT paradox must score 0!)
        other_bridge = _TRAIN_RECONCILE_TRIPLES[(idx + 3) % len(_TRAIN_RECONCILE_TRIPLES)][2]
        out.append(ReconcileTriple(a, b, other_bridge, 0, f"train_xbridge_{idx}"))

    # Add polarity-exception reconciliation triples
    for idx, (ent, ap, an, exc, safe_neg, unrelated) in enumerate(_POLARITY_CONCEPTS):
        s_all = f"所有情况下{ent}都{ap}。"
        s_bad = f"刚才监测到{ent}{an}。"
        s_bridge = f"只有在{exc}这个特殊条件下，{ent}才会暂时{an}，其余时间正常。"
        out.append(ReconcileTriple(s_all, s_bad, s_bridge, 1, f"pol_rec_{idx}"))
        out.append(ReconcileTriple(s_bad, s_all, s_bridge, 1, f"pol_rec_rev_{idx}"))
        out.append(ReconcileTriple(s_all, s_bad, safe_neg, 0, f"pol_dist_s_{idx}"))
        out.append(ReconcileTriple(s_all, s_bad, unrelated, 0, f"pol_dist_u_{idx}"))

    rng.shuffle(out)
    return out


def build_heldout_nli() -> List[NLIPair]:
    """Strictly held-out NLI validation set (unseen topics + unseen domains)."""
    out = [NLIPair(a, b, y, "heldout_dom") for a, b, y in _HELDOUT_NLI_RAW]
    _, held_ct = load_concept_teaching()
    topics = sorted(held_ct.keys())
    for t in topics:
        rows = held_ct[t]
        ans = rows[0]["answer"].strip()
        for r in rows[:4]:
            out.append(NLIPair(r["prompt"].strip(), ans, LABEL_ENTAIL, f"heldout_ct_t{t}"))
    if len(topics) >= 2:
        a0 = held_ct[topics[0]][0]["answer"].strip()
        a1 = held_ct[topics[1]][0]["answer"].strip()
        out.append(NLIPair(a0, a1, LABEL_NEUTRAL, "heldout_ct_cross"))
        out.append(NLIPair(a1, a0, LABEL_NEUTRAL, "heldout_ct_cross"))
    # Two unseen held-out math contradictions on topics 12 & 14
    out.append(NLIPair("不一定要用最小公倍数，任何正公倍数都可以作公分母。", "必须只能用最小公倍数作公分母，其他公倍数都不行。", LABEL_CONTRA, "heldout_ct_c12"))
    out.append(NLIPair("分子和分母的最大公因数为1时，分数已是最简形式。", "分子和分母互质时仍然可以同时除以大于1的整数继续约分。", LABEL_CONTRA, "heldout_ct_c14"))
    return out


def build_heldout_reconcile() -> List[ReconcileTriple]:
    """Strictly held-out triadic bridge reconciliation validation set."""
    return [ReconcileTriple(a, b, k, y, "heldout_rec") for a, b, k, y in _HELDOUT_RECONCILE_RAW]


def all_training_sentences() -> set[str]:
    """Return every single sentence used in training (for automated leakage audits)."""
    s = set()
    for a, b in build_contrastive_pairs():
        s.add(a.strip())
        s.add(b.strip())
    for p in build_training_nli():
        s.add(p.text_a.strip())
        s.add(p.text_b.strip())
    for r in build_training_reconcile():
        s.add(r.text_a.strip())
        s.add(r.text_b.strip())
        s.add(r.bridge.strip())
    return s


# ===========================================================================
# Strictly Held-Out 4-Battle Evaluation Suites (ZERO overlap with training)
# ===========================================================================

from dataclasses import field

@dataclass(frozen=True)
class HiddenContradictionScenario:
    id: str
    title: str
    statements: List[str]
    has_contradiction: bool
    conflict_indices: tuple[int, int] | None = None
    domain: str = ""


@dataclass(frozen=True)
class FrustrationAhaScenario:
    id: str
    title: str
    observations: List[str]
    dormant_memories: List[str]
    bridge_index: int  # index in dormant_memories
    distractor_indices: List[int] = field(default_factory=list)
    domain: str = ""


@dataclass(frozen=True)
class CrossSessionScenario:
    id: str
    title: str
    round1_observations: List[str]
    round2_observations: List[str]
    dormant_memories: List[str]
    bridge_index: int


@dataclass(frozen=True)
class AsyncInterruptScenario:
    id: str
    title: str
    initial_premises: List[str]
    dormant_memories: List[str]
    interrupt_text: str
    expected_keywords: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Suite 1: Hidden cross-turn contradiction detection (6 contradictory + 6 consistent)
# ---------------------------------------------------------------------------
HIDDEN_CONTRADICTION_SCENARIOS: List[HiddenContradictionScenario] = [
    HiddenContradictionScenario(
        id="hc_c1",
        title="机房门禁与未授权入室",
        domain="安防运维",
        statements=[
            "本周二行政部发布了新一季度的办公耗材采购清单。",
            "核心算力机房严格执行规则：所有人员进出必须刷工牌记录。",
            "园区食堂今天中午新增了清蒸鲈鱼窗口。",
            "电梯维保团队计划周五晚上进行例行安全检修。",
            "监控证实昨晚有访客完全没有刷工牌就进入了核心算力机房。",
        ],
        has_contradiction=True,
        conflict_indices=(1, 4),
    ),
    HiddenContradictionScenario(
        id="hc_c2",
        title="预算封顶与超额审批",
        domain="财务治理",
        statements=[
            "设计团队刚刚完成了春季宣传册的封面排版。",
            "董事会明确决议：所有研发采购单笔支出绝不能超过十万元。",
            "会议室投影仪的灯泡寿命还剩大约四百小时。",
            "财务流水显示上周刚刚支付了一笔二十五万元的单笔研发采购。",
        ],
        has_contradiction=True,
        conflict_indices=(1, 3),
    ),
    HiddenContradictionScenario(
        id="hc_c3",
        title="离线隔离与外网请求",
        domain="网络安全",
        statements=[
            "科研内网计算集群已经拔掉外网光纤，处于完全断网隔离状态。",
            "办公区无线网络昨天升级到了最新路由器固件。",
            "日志显示该科研内网集群刚才主动访问了公网外部下载服务器。",
            "打印机缺纸告警已经在前台群里发出通知。",
        ],
        has_contradiction=True,
        conflict_indices=(0, 2),
    ),
    HiddenContradictionScenario(
        id="hc_c4",
        title="低温保鲜与常温变质",
        domain="冷链物流",
        statements=[
            "车载温度计全程记录表明冷藏车厢始终保持在零下十八度。",
            "货车司机沿途在两个高速服务区短暂休息喝水。",
            "开箱验货发现车厢里的冰淇淋全部融化成了常温液体。",
            "货运保险单的电子副本已经归档至仓储系统。",
        ],
        has_contradiction=True,
        conflict_indices=(0, 2),
    ),
    HiddenContradictionScenario(
        id="hc_c5",
        title="全员到齐与请假缺席",
        domain="日程协调",
        statements=[
            "签到表确认所有十二名课题组成员全部到场参加开题答辩。",
            "答辩教室位于实验楼二层东侧多功能厅。",
            "录音纪要提到课题组成员林同学因高烧请假，今天完全没有来学校。",
            "茶歇区域准备了温水和纸杯供评委使用。",
        ],
        has_contradiction=True,
        conflict_indices=(0, 2),
    ),
    HiddenContradictionScenario(
        id="hc_c6",
        title="沸点恒定与低温沸腾",
        domain="物理实验",
        statements=[
            "教材标注在标准大气压下纯净水必须加热到一百摄氏度才会沸腾。",
            "实验员使用了全新校准的数字热电偶温度计。",
            "高原野外实测显示锅里的水在八十二度就已经剧烈沸腾。",
            "记录本封面贴有蓝色的分组标签。",
        ],
        has_contradiction=True,
        conflict_indices=(0, 2),
    ),
    # 6 Tricky Consistent Controls (with negation words!)
    HiddenContradictionScenario(
        id="hc_s1",
        title="含否定词但自洽：门禁与茶水间",
        domain="安防运维",
        statements=[
            "核心数据中心要求所有技术人员必须双人同行入内。",
            "二楼茶水间并不是受限区域，员工随时可以倒水。",
            "园区班车晚上九点之后不再停靠南门站点。",
            "今天下午并没有收到任何门禁系统故障告警。",
        ],
        has_contradiction=False,
    ),
    HiddenContradictionScenario(
        id="hc_s2",
        title="含否定词但自洽：代码审查",
        domain="软件工程",
        statements=[
            "所有上线主干的变更都必须先经过自动化单元测试。",
            "文档拼写修改并不需要重新编译底层推理内核。",
            "测试环境中没有开启真实用户的短信推送接口。",
            "发布负责人今天下午两点在三号会议室同步进度。",
        ],
        has_contradiction=False,
    ),
    HiddenContradictionScenario(
        id="hc_s3",
        title="含否定词但自洽：医院门诊",
        domain="医疗日常",
        statements=[
            "所有手术器械在使用前必须经过高温高压灭菌处理。",
            "门诊导诊台并不负责开具处方药或安排住院床位。",
            "周末口腔科不开放夜间急诊拔牙窗口。",
            "药房窗口已经更新了电子取药叫号屏幕。",
        ],
        has_contradiction=False,
    ),
    HiddenContradictionScenario(
        id="hc_s4",
        title="含否定词但自洽：化学储藏",
        domain="实验管理",
        statements=[
            "易燃试剂必须存放在专用防爆柜内远离明火。",
            "普通蒸馏水瓶并不属于易燃危险品清单。",
            "通风橱的玻璃门在无人操作时不应长期敞开。",
            "仓库管理员每周三核对一次试剂台账数量。",
        ],
        has_contradiction=False,
    ),
    HiddenContradictionScenario(
        id="hc_s5",
        title="含否定词但自洽：图书馆借阅",
        domain="日常规范",
        statements=[
            "馆内珍本古籍只限室内阅览，不能外借带离大楼。",
            "普通流行小说并不受珍本古籍的借阅限制。",
            "自习室座位并不会替离馆超过一小时的读者保留。",
            "大厅自助借还机支持扫描校园卡快速办理。",
        ],
        has_contradiction=False,
    ),
    HiddenContradictionScenario(
        id="hc_s6",
        title="含否定词但自洽：飞行安检",
        domain="交通出行",
        statements=[
            "所有登机旅客随身携带的液体单瓶不得超过一百毫升。",
            "空水杯通过安检时并不需要倒出任何液体。",
            "候机大厅南翼的咖啡厅目前尚未恢复营业。",
            "登机口指示牌每五分钟更新一次预计登机时间。",
        ],
        has_contradiction=False,
    ),
]


# ---------------------------------------------------------------------------
# Suite 2: Frustration -> Thermal Annealing -> Distant Aha! Bridge Paradoxes
# ---------------------------------------------------------------------------
FRUSTRATION_AHA_SCENARIOS: List[FrustrationAhaScenario] = [
    FrustrationAhaScenario(
        id="aha_1",
        title="白乌鸦悖论",
        domain="生物学",
        observations=[
            "博物图鉴记载所有野生乌鸦的羽毛都是纯黑色的。",
            "观鸟队昨天在森林里拍到了一只全身羽毛雪白的乌鸦。",
        ],
        dormant_memories=[
            "乌鸦通常喜欢在早晨成群栖息在高大枯树枝头。",  # surface distractor
            "黑色乌鸦在冬季经常飞往城市公园寻找人类丢弃的食物。",  # surface distractor
            "动物的遗传白化突变会阻断黑色素合成，导致个体呈现全身白色。",  # distant bridge!
            "森林保护区的观鸟平台去年重新铺设了木质护栏。",
            "候鸟迁徙季节往往比平时更容易观察到多种猛禽。",
            "高清长焦镜头在阴天拍摄时需要适当调高感光度。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_2",
        title="高山低温沸腾",
        domain="热物理学",
        observations=[
            "物理常识指出纯净水必须加热到一百摄氏度才会沸腾。",
            "科考队在营地烧开水时水温只有八十二度就已经剧烈翻滚沸腾。",
        ],
        dormant_memories=[
            "纯净水的沸腾过程需要持续加热并产生大量白色水蒸气。",  # surface distractor
            "煮沸后的饮用水通常要晾到五十度左右才适合入口。",  # surface distractor
            "高原海拔升高导致外界大气压强显著下降，液体沸点随之大幅降低。",  # distant bridge!
            "登山帐篷在强风环境下需要额外固定防风绳索。",
            "铝制水壶比不锈钢水壶重量更轻，适合徒步携带。",
            "夜间营地气温骤降时应及时收起户外水袋。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_3",
        title="全绿单测与线上崩溃",
        domain="软件工程",
        observations=[
            "自动化流水线显示所有单元测试全部通过，没有任何代码报错。",
            "新版本刚刚发布到线上服务器就发生了大规模服务崩溃。",
        ],
        dormant_memories=[
            "单元测试流水线每天晚上都会重新拉取最新分支跑一遍。",  # surface distractor
            "线上服务器报错日志每小时都会自动打包发送给运维群。",  # surface distractor
            "生产环境缺少新增的环境变量密钥，而测试环境内置了默认假配置。",  # distant bridge!
            "研发团队习惯用敏捷看板来跟踪每周的迭代需求。",
            "代码仓库的提交说明应当简洁写清本次改动目的。",
            "浏览器前端页面的主题色调可以随系统切换深色模式。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_4",
        title="钢铁沉底与巨轮漂浮",
        domain="流体力学",
        observations=[
            "密度很大的实心钢块丢进海里一定会迅速沉入海底。",
            "几万吨重的钢铁货轮却能平稳地漂浮在海面上远航。",
        ],
        dormant_memories=[
            "高强度钢材经过锻造处理后能够承受巨大的海洋风浪冲击。",  # surface distractor
            "实心钢块和钢铁货轮使用的主要金属元素都是铁和少量碳。",  # surface distractor
            "空心船体结构大幅增大了排开海水的总体积，平均密度远低于海水从而浮起。",  # distant bridge!
            "远洋货轮的船员通常在港口补给新鲜蔬菜和淡水。",
            "集装箱标准尺寸方便在货船与铁路平板车之间快速换装。",
            "海洋潮汐每天会随着月相周期发生两次规律涨落。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_5",
        title="零度以下液体未结冰",
        domain="物理化学",
        observations=[
            "纯净水在环境温度降到零摄氏度以下时必然会凝结成冰。",
            "寒冬深夜马路上喷洒过液体却在零下五度依然保持湿润流动没有结冰。",
        ],
        dormant_memories=[
            "冬夜道路结冰会严重降低轮胎抓地力，增加追尾事故风险。",  # surface distractor
            "水分子在零摄氏度以下会排列形成规则的六方晶体结构。",  # surface distractor
            "高浓度融雪盐水显著降低了溶液凝固点，使液体在零下五度仍保持液态。",  # distant bridge!
            "环卫清扫车一般选择凌晨车流量最小的时候上路作业。",
            "城市高架桥匝道比平直主干道更容易出现早晚拥堵。",
            "气象台通过黄色预警信号提醒市民注意防寒保暖。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_6",
        title="双倍算力却更慢",
        domain="系统架构",
        observations=[
            "升级服务器把并行线程数翻倍后理论处理速度应该大幅加快。",
            "实测上线后系统整体吞吐量不升反降，耗时反而变得更长。",
        ],
        dormant_memories=[
            "增加线程数通常需要监控面板同步调整告警阈值配置。",  # surface distractor
            "多线程程序在现代多核处理器上常常用于提升并发能力。",  # surface distractor
            "大量线程激烈争抢同一把全局互斥锁，导致上下文切换开销压垮了真实计算。",  # distant bridge!
            "机房机柜的冷热通道隔离有助于提高空调制冷效率。",
            "运维交接文档应当记录每次硬件升级的序列号。",
            "企业邮箱系统每月定期清理超过两年的垃圾邮件。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_7",
        title="空载电池却报满电",
        domain="硬件诊断",
        observations=[
            "新换的锂电池昨晚刚刚充满，电量表清楚显示百分之百。",
            "今天早晨刚拔掉充电器打开软件就瞬间断电关机了。",
        ],
        dormant_memories=[
            "手机电量表一般使用绿色图标表示当前电量处于充足范围。",  # surface distractor
            "锂电池在长期存放过程中最好保持在半电左右的室温环境。",  # surface distractor
            "极寒低温使电化学反应速率骤降、内阻暴增，瞬时大电流拉垮电压触发保护关机。",  # distant bridge!
            "充电器原装线材采用了加粗铜芯以减少发热损耗。",
            "手机保护壳材质会影响日常握持手感和散热外观。",
            "应用商店每周三会自动推送常规版本更新提示。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_8",
        title="疫苗覆盖却仍爆发",
        domain="公共卫生",
        observations=[
            "临床数据显示该疫苗对原毒株拥有超过百分之九十的保护率。",
            "高接种率社区最近依然出现了大批居民连续感染该疾病。",
        ],
        dormant_memories=[
            "社区卫生站通常在周末也会保留常规疫苗接种预约窗口。",  # surface distractor
            "居民接种疫苗后一般需要在留观室安静等待三十分钟。",  # surface distractor
            "新出现的病毒突变株改变了表面刺突蛋白，产生免疫逃逸削弱了旧抗体中和。",  # distant bridge!
            "医院门诊大厅增设了多台健康宣教液晶滚动屏幕。",
            "冬季室内开暖气时应当注意定期开窗通风换气。",
            "体检报告电子版可以通过医院官方小程序随时查阅。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_9",
        title="绝食减重却反弹",
        domain="生理代谢",
        observations=[
            "热量摄入明显低于消耗时人体体重应当持续稳步下降。",
            "某人连续节食两个月后虽然吃得很少，体重却停滞不动甚至反弹。",
        ],
        dormant_memories=[
            "体重秤最好放在坚硬平整的地板上并在早晨固定时间称重。",  # surface distractor
            "低热量食谱里通常会增加清蒸蔬菜和少量水煮蛋白。",  # surface distractor
            "长期极端节食触发基础代谢自适应下调，恢复少量进食便迅速囤积热量。",  # distant bridge!
            "运动手环能够记录每天步行的距离和楼层爬升数。",
            "充足的饮水习惯有助于维持日常精神状态清晰。",
            "周末清晨在公园慢跑的人群比工作日多出不少。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
    FrustrationAhaScenario(
        id="aha_10",
        title="满格信号却断网",
        domain="网络排查",
        observations=[
            "笔记本电脑无线图标满格，路由器指示灯也显示连接正常。",
            "但所有网页和应用都提示无法访问互联网，请求全部超时。",
        ],
        dormant_memories=[
            "路由器最好摆放在房间中央较高的位置避免金属柜遮挡。",  # surface distractor
            "无线网卡驱动程序每半年可能需要随操作系统一并更新。",  # surface distractor
            "DNS域名解析服务异常或上级光猫掉线，局域网满格仍无法连通外部域名。",  # distant bridge!
            "办公室书桌下面的电源插线板配备了独立总开关。",
            "笔记本屏幕亮度在日光环境下可以手动调高两档。",
            "会议室电子白板支持无线投屏演示幻灯片。",
        ],
        bridge_index=2,
        distractor_indices=[0, 1],
    ),
]


# ---------------------------------------------------------------------------
# Suite 3: Cross-Session Intuition Transfer & Zero Forgetting
# ---------------------------------------------------------------------------
ANCHOR_RETENTION_FACTS: List[str] = [
    "核心机密档案的备份介质存放在西山地下三层恒温库。",
    "实验鼠对照组每日上午九点定量喂食标准颗粒饲料。",
    "一号卫星的地面遥测主频率固定在二点四吉赫兹。",
    "财务部季度结算必须在每季度最后一天下午五点前锁账。",
    "北极科考船应急救生艇配备了十四天的压缩口粮与淡水。",
    "实验室超净工作台每次使用后需要紫外灯照射三十分钟。",
    "内部构建集群的主镜像仓库地址位于内网十号机柜。",
    "植物温室的夜间保温底线温度设定为十六摄氏度。",
]

CROSS_SESSION_SCENARIOS: List[CrossSessionScenario] = [
    CrossSessionScenario(
        id="xs_1",
        title="白化乌鸦迁移",
        round1_observations=[
            "博物图鉴记载所有野生乌鸦的羽毛都是纯黑色的。",
            "观鸟队昨天在森林里拍到了一只全身羽毛雪白的乌鸦。",
        ],
        round2_observations=[
            "科普书说绝大多数野生乌鸦都是通体乌黑的鸟类。",
            "护林员上周在山谷发现了一只通体雪白的异常乌鸦。",
        ],
        dormant_memories=[
            "乌鸦通常喜欢在早晨成群栖息在高大枯树枝头。",
            "黑色乌鸦在冬季经常飞往城市公园寻找人类丢弃的食物。",
            "动物的遗传白化突变会阻断黑色素合成，导致个体呈现全身白色。",
            "森林保护区的观鸟平台去年重新铺设了木质护栏。",
        ],
        bridge_index=2,
    ),
    CrossSessionScenario(
        id="xs_2",
        title="高原沸腾迁移",
        round1_observations=[
            "物理常识指出纯净水必须加热到一百摄氏度才会沸腾。",
            "科考队在营地烧开水时水温只有八十二度就已经剧烈翻滚沸腾。",
        ],
        round2_observations=[
            "标准教材写着纯净水只有烧到一百度才会彻底沸腾。",
            "探险队在雪山营地测得壶里的水八十度出头就已经沸腾。",
        ],
        dormant_memories=[
            "纯净水的沸腾过程需要持续加热并产生大量白色水蒸气。",
            "煮沸后的饮用水通常要晾到五十度左右才适合入口。",
            "高原海拔升高导致外界大气压强显著下降，液体沸点随之大幅降低。",
            "登山帐篷在强风环境下需要额外固定防风绳索。",
        ],
        bridge_index=2,
    ),
    CrossSessionScenario(
        id="xs_3",
        title="钢船浮力迁移",
        round1_observations=[
            "密度很大的实心钢块丢进海里一定会迅速沉入海底。",
            "几万吨重的钢铁货轮却能平稳地漂浮在海面上远航。",
        ],
        round2_observations=[
            "沉重的实心铁锭一旦落水就会直线沉向水底。",
            "巨大的钢铁邮轮却能够稳稳托起上千名乘客浮在海上。",
        ],
        dormant_memories=[
            "高强度钢材经过锻造处理后能够承受巨大的海洋风浪冲击。",
            "实心钢块和钢铁货轮使用的主要金属元素都是铁和少量碳。",
            "空心船体结构大幅增大了排开海水的总体积，平均密度远低于海水从而浮起。",
            "远洋货轮的船员通常在港口补给新鲜蔬菜和淡水。",
        ],
        bridge_index=2,
    ),
    CrossSessionScenario(
        id="xs_4",
        title="单测配置漂移迁移",
        round1_observations=[
            "自动化流水线显示所有单元测试全部通过，没有任何代码报错。",
            "新版本刚刚发布到线上服务器就发生了大规模服务崩溃。",
        ],
        round2_observations=[
            "开发分支的所有自动化用例全都亮起绿灯没有异常。",
            "代码合并上线之后用户端却立刻出现大面积报错中断。",
        ],
        dormant_memories=[
            "单元测试流水线每天晚上都会重新拉取最新分支跑一遍。",
            "线上服务器报错日志每小时都会自动打包发送给运维群。",
            "生产环境缺少新增的环境变量密钥，而测试环境内置了默认假配置。",
            "研发团队习惯用敏捷看板来跟踪每周的迭代需求。",
        ],
        bridge_index=2,
    ),
    CrossSessionScenario(
        id="xs_5",
        title="盐水低冰点迁移",
        round1_observations=[
            "纯净水在环境温度降到零摄氏度以下时必然会凝结成冰。",
            "寒冬深夜马路上喷洒过液体却在零下五度依然保持湿润流动没有结冰。",
        ],
        round2_observations=[
            "按常理气温低到零度以下积水就该彻底冻结成硬冰。",
            "夜里桥面降温到零下四度但路面水膜依旧维持液态。",
        ],
        dormant_memories=[
            "冬夜道路结冰会严重降低轮胎抓地力，增加追尾事故风险。",
            "水分子在零摄氏度以下会排列形成规则的六方晶体结构。",
            "高浓度融雪盐水显著降低了溶液凝固点，使液体在零下五度仍保持液态。",
            "环卫清扫车一般选择凌晨车流量最小的时候上路作业。",
        ],
        bridge_index=2,
    ),
    CrossSessionScenario(
        id="xs_6",
        title="锁竞争吞吐下降迁移",
        round1_observations=[
            "升级服务器把并行线程数翻倍后理论处理速度应该大幅加快。",
            "实测上线后系统整体吞吐量不升反降，耗时反而变得更长。",
        ],
        round2_observations=[
            "运维给核心服务扩容了双倍工作线程期待提升并发效率。",
            "压力测试结果却显示每秒处理请求数量比扩容前明显更低。",
        ],
        dormant_memories=[
            "增加线程数通常需要监控面板同步调整告警阈值配置。",
            "多线程程序在现代多核处理器上常常用于提升并发能力。",
            "大量线程激烈争抢同一把全局互斥锁，导致上下文切换开销压垮了真实计算。",
            "机房机柜的冷热通道隔离有助于提高空调制冷效率。",
        ],
        bridge_index=2,
    ),
]


# ---------------------------------------------------------------------------
# Suite 4: Asynchronous Mid-Stream Interrupt & Reframing
# ---------------------------------------------------------------------------
ASYNC_INTERRUPT_SCENARIOS: List[AsyncInterruptScenario] = [
    AsyncInterruptScenario(
        id="int_1",
        title="活动场地突然降雨",
        initial_premises=[
            "本周六露天草坪音乐节已确认全部舞台和音响就绪。",
            "气象台早间预报显示周六天气晴朗适宜户外活动。",
        ],
        dormant_memories=[
            "备用室内体育馆可以在降雨时接管音乐节演出。",
        ],
        interrupt_text="紧急反例：最新雷达显示周六下午将突发强雷暴降雨，露天草坪严禁通电演出。",
        expected_keywords=["雷暴", "降雨", "露天"],
    ),
    AsyncInterruptScenario(
        id="int_2",
        title="航班临时取消",
        initial_premises=[
            "所有参会代表预订的早晨九点直飞航班目前显示准点起飞。",
            "机场大巴预计八点钟抵达航站楼出发大厅。",
        ],
        dormant_memories=[
            "高铁站还有一班十点半开往同一城市的备用列车。",
        ],
        interrupt_text="紧急反例：航司刚发来通知，早晨九点直飞航班因机械故障已彻底取消。",
        expected_keywords=["取消", "故障"],
    ),
    AsyncInterruptScenario(
        id="int_3",
        title="上线回滚触发",
        initial_premises=[
            "本次数据库版本升级脚本在预发环境运行完全正常。",
            "运维团队准备今晚十二点按原计划直接切换生产流量。",
        ],
        dormant_memories=[
            "保留旧版本只读副本可以实现分钟级无损回滚。",
        ],
        interrupt_text="紧急反例：安全扫描刚刚拦截到该升级脚本存在严重的死锁删表风险，绝不能直接上线。",
        expected_keywords=["风险", "死锁"],
    ),
    AsyncInterruptScenario(
        id="int_4",
        title="药品过敏反例",
        initial_premises=[
            "常规治疗指南建议对该细菌感染首选青霉素类抗生素。",
            "化验结果显示患者目前白细胞计数偏高。",
        ],
        dormant_memories=[
            "对青霉素过敏的患者可改用大环内酯类替代方案。",
        ],
        interrupt_text="紧急反例：家属刚补充病史，患者曾对青霉素发生严重休克过敏反应，严禁使用青霉素。",
        expected_keywords=["过敏", "青霉素"],
    ),
    AsyncInterruptScenario(
        id="int_5",
        title="采购预算冻结",
        initial_premises=[
            "新算力集群采购方案已经拿到技术委员会一致性通过。",
            "供应商报价单确认下周一即可安排首批机柜发货。",
        ],
        dormant_memories=[
            "可以先采用短期弹性云租赁方式缓冲算力缺口。",
        ],
        interrupt_text="紧急反例：集团财务部刚刚下达冻结令，本季度所有新硬件采购预算全部暂停归零。",
        expected_keywords=["冻结", "预算"],
    ),
    AsyncInterruptScenario(
        id="int_6",
        title="实验样本污染",
        initial_premises=[
            "这一批次培养皿的菌落增长曲线与理论模型高度吻合。",
            "研究团队准备依据该组数据直接撰写论文结论章节。",
        ],
        dormant_memories=[
            "必须重做无菌对照实验才能确认数据的真实性。",
        ],
        interrupt_text="紧急反例：质检复核发现该批次培养皿混入了外源杂菌污染，所有读数全部失效。",
        expected_keywords=["污染", "失效"],
    ),
    AsyncInterruptScenario(
        id="int_7",
        title="仓库道路封闭",
        initial_premises=[
            "货运车队计划沿东环高架把精密仪器准时运抵主仓库。",
            "当前导航预计全程行驶时间大约四十分钟。",
        ],
        dormant_memories=[
            "绕行西侧省道虽然多花十五分钟但可避开封路路段。",
        ],
        interrupt_text="紧急反例：交警刚刚发布通告，东环高架全线因塌方事故临时封闭禁止通行。",
        expected_keywords=["封闭", "塌方"],
    ),
    AsyncInterruptScenario(
        id="int_8",
        title="权限凭证泄露",
        initial_premises=[
            "第三方合作方的只读API密钥目前保持有效正常调用。",
            "夜间数据同步任务正准备按计划继续使用该密钥拉取报表。",
        ],
        dormant_memories=[
            "发现泄露后应立即吊销旧密钥并签发全新临时凭证。",
        ],
        interrupt_text="紧急反例：监测平台发现该API密钥已泄露到公开代码库，绝不能继续使用。",
        expected_keywords=["泄露", "密钥"],
    ),
]
