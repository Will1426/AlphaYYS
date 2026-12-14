"""Public duel builds. Speed bands are recommendations for six-star legal rolls.

Sources for archetypes and candidate sets (checked 2026-12-11):
https://yys-guide.online/mindmap
https://news.17173.com/content/06022026/173837626.shtml
https://www.bilibili.com/video/BV1Px98BxEKV/
https://www.233leyuan.com/post-detail/1979264146058799745
https://www.sina.cn/news/detail/5303481424152523.html
The catalogue describes what a set does; it does not publish server usage rates.
"""
from dataclasses import dataclass

MAIN_CODES = dict(速="speed", 命="effect_hit", 抵="effect_resist", 生="hp_rate",
                  攻="attack_rate", 防="defense_rate", 暴="crit_rate", 伤="crit_damage")


@dataclass(frozen=True)
class Profile:
    role: str
    sets: tuple
    mains: tuple
    speed: tuple
    counters: tuple

    def definition(self, name, rng):
        return dict(name=name,soul=rng.choice(self.sets),mains=self.mains,speed=self.speed,
                    full_crit=self.mains[-1]=="crit_rate", ladder=True)


# Each row has its own build. Ranges persist without a local database or a user's equipment.
_ROWS = """
鬼王酒吞童子 fast 火灵/招财猫 速抵生 245-273 群攻/控制
禅心云外镜 support 油赤子/共潜 速抵生 240-263 控制/推条
神无月 support 轮入道/共潜/招财猫 速生防 231-264 群攻/驱散
封阳君 control 魅妖/钟灵/返魂香 速命生 229-259 拉条/爆发
神启荒 damage 伤魂鸟/地藏像 攻攻暴 125-158 缺火/反打
天剑韧心鬼切 damage 薙魂/返魂香 速攻暴 203-234 拉条/单体
荒骷髅 support 青女房/薙魂/地藏像 速生防 201-241 爆发/单体
龙珏 damage 轮入道 速攻暴 211-235 肉队/复活
阎魔 fast 招财猫/火灵 速命生 271-289 爆发/拉条
雪御前 damage 隐念/针女 攻攻暴 143-164 肉队/召唤
帝释天 control 招财猫/魅妖/青女房 速命生 220-253 单体/反打
须佐之男 damage 针女/破势 攻攻暴 144-176 单体/复活
葛叶 fast 招财猫/火灵 速抵生 261-281 爆发/封印
寻森小鹿男 control 钟灵/招财猫 速命生 224-250 拉条/控制
卑弥呼 fast 招财猫/火灵 速生生 252-278 拉条/反打
不知火 support 地藏像/蚌精/火灵 生生暴 130-152 单体/协战
彼岸花 control 魅妖/钟灵 速命生 180-220 爆发/拉条
因幡辉夜姬 support 蚌精/火灵 速生伤 202-240 爆发/缺火
白藏主 support 薙魂/地藏像 速生生 216-247 单体/爆发
梦山白藏主 support 蚌精/地藏像 速抵生 202-236 爆发/群攻
泷 support 蚌精/薙魂/地藏像 速防防 185-219 爆发/暴击
祸津神 support 地藏像/蚌精 生生生 145-179 群攻/多段
入内雀 support 薙魂/共潜 速防防 207-244 爆发/单体
渺念萤草 damage 地藏像/伤魂鸟 攻攻暴 139-170 群攻/续航
流光追月神 support 火灵/招财猫 速抵生 223-255 缺火/控制
骁浪荒川之主 damage 薙魂/伤魂鸟 攻攻暴 140-170 爆发/反打
蝉冰雪女 support 青女房/蚌精 速防暴 188-222 单体/复活
云间不见岳 support 共潜/蚌精 速防暴 206-236 群攻/暴击
鲸汐千姬 support 招财猫/共潜 速抵生 208-239 控制/缺火
空相面灵气 fast 招财猫/火灵 速生生 267-284 爆发/拉条
大夜摩天阎魔 fast 招财猫/返魂香 速命生 256-279 爆发/拉条
镰鼬 fast 招财猫/轮入道 速抵生 253-278 拉条/控制
心狩鬼女红叶 damage 应声虫/破势 攻攻暴 138-167 协战/反打
言灵 control 钟灵/魅妖 速命生 218-246 缺火/拉条
天照 damage 海月火玉/隐念/针女 攻攻暴 144-172 群攻/肉队
石长姬 damage 隐念/伤魂鸟 攻攻暴 139-172 爆发/复活
晨晖惠比寿 support 骰子鬼/木魅 速抵生 223-251 控制/缺火
思金神 control 钟灵/魅妖 速命生 220-252 反打/缺火
不见岳 support 蚌精/薙魂 防防防 130-154 群攻/暴击
伊邪那美 control 魅妖/钟灵 速命生 215-244 控制/肉队
刻世命 damage 隐念/海月火玉 攻攻暴 143-168 肉队/反打
千姬 support 招财猫/木魅 速攻生 207-243 缺火/续航
夜溟彼岸花 damage 伤魂鸟/针女 攻攻暴 136-165 群攻/反打
妖琴师 fast 招财猫/火灵 速抵生 258-282 拉条/爆发
小鹿男 control 轮入道/招财猫 速抵生 223-251 拉条/控制
山风 damage 伤魂鸟/破势 速攻伤 205-233 控制/续航
平将门 damage 伤魂鸟/薙魂/隐念 攻防暴 136-163 群攻/肉队
心友犬神 damage 薙魂/针女 速攻暴 178-214 反打/单体
时曜泷夜叉姬 damage 隐念/海月火玉 攻攻暴 124-152 群攻/爆发
梦引蝴蝶精 support 共潜/蚌精 速抵生 210-245 控制/续航
灶门祢豆子 fast 招财猫/轮入道 速抵生 246-275 拉条/控制
独眼小僧 support 薙魂/地藏像 生生生 138-167 群攻/多段
猫川 damage 狂骨/应声虫 速攻暴 194-226 协战/反打
神堕八岐大蛇 damage 破势/海月火玉 攻攻暴 144-183 爆发/肉队
稻荷神御馔津 control 返魂香/魅妖 速命生 208-242 控制/拉条
纺愿缘结神 support 蚌精/招财猫 速生暴 203-238 续航/缺火
绘世花鸟卷 support 薙魂/共潜 速生生 190-226 群攻/肉队
般若 control 魅妖/日女巳时 速命生 224-252 封印/反打
食灵 support 蚌精/火灵 速攻生 193-223 协战/爆发
麓铭大岳丸 damage 伤魂鸟/地藏像 攻攻暴 142-173 复活/反打
寻香行 damage 隐念/狂骨 攻攻暴 142-167 间伤
三尾狐 damage 针女/破势 攻攻暴 145-170 练习
铁鼠 control 招财猫/火灵 速命生 183-214 练习
笼梦祸津神 support 蚌精/地藏像 速生生 188-221 爆发/反打
天火命铃彦姬 damage 地藏像/伤魂鸟 攻攻暴 136-161 群攻/控制
市加美 support 薙魂/青女房 速生暴 196-222 协战/反打
瑶音紧那罗 damage 针女/海月火玉 攻攻暴 151-185 多段/控制
季 damage 狂骨/海月火玉 攻攻伤 139-166 肉队/反打
缚骨清姬 control 招财猫/日女巳时 速攻生 216-245 单体/续航
御怨般若 control 日女巳时/招财猫 速生生 211-245 封印/反打
修罗鬼童丸 control 钟灵/魅妖 速命生 214-245 拉条/控制
本真三尾狐 damage 隐念/伤魂鸟 攻攻暴 140-170 肉队/单体
龙吟铃鹿御前 damage 针女/海月火玉 攻攻暴 145-174 护盾/群攻
神酿星熊童子 control 返魂香/木魅 速命生 207-240 协战/控制
鬼金羊 control 钟灵/返魂香 速命生 218-248 缺火/拉条
浮世青行灯 support 木魅/招财猫 速生生 196-228 缺火/续航
百羽凤凰火 damage 伤魂鸟/地藏像 攻攻暴 142-174 群攻/反打
毗沙门天 damage 薙魂/伤魂鸟 速攻暴 181-215 单体/反打
月读 control 日女巳时/木魅 速攻生 197-232 单体/控制
云外镜 support 招财猫/共潜 速防防 217-252 控制/拉条
灼华桃花妖 support 蚌精/地藏像 生生暴 138-166 复活/爆发
晴思日和坊 support 蚌精/薙魂 速攻生 184-215 爆发/续航
初翎山风 damage 青女房/针女 速攻暴 190-222 暴击/单体
歌留多 damage 伤魂鸟/共潜 攻攻暴 151-185 间伤/续航
福悦座敷童子 support 火灵/木魅 速抵生 197-232 缺火/群攻
"""


def _profiles():
    profiles = {}
    for line in _ROWS.strip().splitlines():
        name,role,sets,mains,band,tags = line.split()
        if name in profiles:
            raise ValueError(f"重复的式神配装档案 {name}")
        profiles[name] = Profile(role,tuple(sets.split("/")),tuple(MAIN_CODES[k] for k in mains),
                                 tuple(map(int,band.split("-"))),tuple(tags.split("/")))
    return profiles


PROFILES = _profiles()
