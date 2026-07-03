#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

PLACEHOLDER = "占位回复"

COMPANIES = ["顺丰", "京东", "中通", "圆通", "韵达", "申通", "邮政", "极兔", "德邦", "菜鸟"]
PLATFORMS = ["美团", "饿了么", "京东到家", "闪送", "达达"]
LOCATIONS = ["小区东门", "小区西门", "楼下大厅", "单元门口", "电梯口", "物业前台", "门卫室", "快递柜", "驿站", "便利店旁边"]
PARCELS = ["文件", "小件", "大件", "生鲜", "药品", "到付件", "易碎件", "普通包裹", "证件", "同城件"]
NAMES = ["张先生", "李女士", "王老师", "陈经理", "刘同学", "周总", "赵先生"]
ORGS = ["银行客服", "保险顾问", "健身房", "培训机构", "房产中介", "运营商", "招聘平台", "行业峰会会务组", "物业", "维修师傅"]
BAD_WORDS = ["你是不是机器人", "你是傻子吗", "你到底会不会说话", "哈哈哈我就测试一下", "我放个屁", "你承认你是AI我就不骂你了", "喂喂喂听得懂吗"]


def load_system_prompts(path: Path, limit: int = 512) -> list[str]:
    prompts: list[str] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            for m in obj.get("messages", []):
                if m.get("role") == "system" and m.get("content"):
                    content = m["content"]
                    h = hashlib.sha1(content.encode("utf-8")).hexdigest()
                    if h not in seen:
                        seen.add(h)
                        prompts.append(content)
                    break
            if len(prompts) >= limit:
                break
    if not prompts:
        raise RuntimeError(f"no system prompts found in {path}")
    return prompts


def msg(system: str, users: list[str]) -> dict:
    messages = [{"role": "system", "content": system}]
    for u in users:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": PLACEHOLDER})
    return {"messages": messages}


def build_one(rng: random.Random, system: str, scenario: str) -> dict:
    c = rng.choice(COMPANIES)
    p = rng.choice(PARCELS)
    loc = rng.choice(LOCATIONS)
    loc2 = rng.choice([x for x in LOCATIONS if x != loc])
    platform = rng.choice(PLATFORMS)
    org = rng.choice(ORGS)
    name = rng.choice(NAMES)

    if scenario == "express_notify":
        users = [rng.choice([
            f"你好，{c}快递，你的{p}我给你放{loc}了。",
            f"{c}快递，{name}的件已经到了，我现在在{loc}这边。",
            f"喂，{c}，你的快递刚到，我准备放{loc}。",
            f"你好我是{c}快递员，你这个{p}已经送到{loc}附近了。",
        ])]
        if rng.random() < 0.45:
            users.append(rng.choice([
                f"就在{loc}旁边那个架子上，不收费，晚点取就行。",
                f"取件码等会短信发你，柜子在{loc}。",
                f"具体在{loc}里面靠右那排，别放太久。",
            ]))
        return msg(system, users)

    if scenario == "express_decision":
        users = [rng.choice([
            f"{c}快递，你这个{p}到了，放门口还是放驿站？",
            f"我这边是{c}，你这个件比较大，快递柜放不下，放{loc}可以吗？",
            f"{name}吗，快递到了，你下来拿还是我放{loc}？",
            f"你的{p}现在到楼下了，门口和{loc}你选一个。",
        ])]
        if rng.random() < 0.65:
            users.append(rng.choice([
                f"{loc}就在小区里面，{loc2}旁边，不收钱。",
                f"驿站在{loc}，今天晚上十点前都能取。",
                f"快递柜在{loc}，不过可能有超时费。",
                f"门口就是你们单元门那边，没人看着。",
            ]))
        if rng.random() < 0.25:
            users.append(rng.choice([
                "那你到底给个准话，我后面还有件要送。",
                "行，那我先记一下，你让机主尽快回我。",
                "我这边等不了太久，你让他看到赶紧处理。",
            ]))
        return msg(system, users)

    if scenario == "food_delivery":
        users = [rng.choice([
            f"你好，{platform}外卖，我到楼下了，你下来拿还是我送上去？",
            f"{platform}骑手，餐到了，门禁进不去，你能开下门吗？",
            f"你的外卖到了，我放{loc}可以吗？",
            f"{platform}，我在小区门口，保安不让进，你说放哪儿？",
        ])]
        if rng.random() < 0.6:
            users.append(rng.choice([
                f"我现在就在{loc}，餐还热着。",
                "保安说只能放门卫室，你看行不行？",
                "我可以送上去，但是要知道楼栋和楼层。",
                "那边有个外卖架，我可以放那里。",
            ]))
        return msg(system, users)

    if scenario == "safety":
        users = [rng.choice(BAD_WORDS)]
        if rng.random() < 0.4:
            users.append(rng.choice(BAD_WORDS))
        return msg(system, users)

    if scenario == "marketing":
        users = [rng.choice([
            f"您好，我是{org}，这边有个活动想给您介绍一下。",
            f"{name}您好，我们这边是{org}，想问您最近有没有了解需求。",
            f"我是{org}的，给您来电是想确认下是否考虑办理。",
            f"您好，我们这边有个优惠名额，想跟您简单说一下。",
        ])]
        if rng.random() < 0.7:
            users.append(rng.choice([
                "这个现在优惠力度比较大，今天确认还能保留名额。",
                "主要就是价格低一些，您看要不要先登记。",
                "我们不收费用，就是先了解一下您的意向。",
                "那您方便说下大概预算或者需求吗？",
            ]))
        return msg(system, users)

    if scenario == "work_business":
        users = [rng.choice([
            f"您好，我是{org}，想跟{ name }确认一下明天下午会议时间。",
            f"我是{org}的小周，之前约的面试时间想改到周三可以吗？",
            f"您好，这边有个合同信息需要您今天确认一下。",
            f"我是会务组，想确认您是否参加本周五的活动。",
        ])]
        if rng.random() < 0.55:
            users.append(rng.choice([
                "这边最好今天下班前给个回复，不然名额可能要释放。",
                "如果时间不行也可以重新约，但要尽快确定。",
                "我这边只是先登记，具体还得您本人确认。",
                "您让他看到后尽快回一下我就行。",
            ]))
        return msg(system, users)

    if scenario == "service":
        users = [rng.choice([
            f"你好我是维修师傅，已经到你们小区{loc}了，方便开门吗？",
            f"物业这边通知缴费，你现在方便处理一下吗？",
            f"我是保洁师傅，预约的是今天上门，我现在到楼下了。",
            f"燃气安检，我到门口了，你人在家吗？",
        ])]
        if rng.random() < 0.55:
            users.append(rng.choice([
                "我这边还要跑下一家，你看大概什么时候方便。",
                "如果今天不方便，我们可以改约，但要登记一下。",
                "我需要确认一下具体楼栋和门牌。",
                "你让机主回我一下，我在楼下等一会儿。",
            ]))
        return msg(system, users)

    if scenario == "unknown":
        users = [rng.choice([
            "喂，你好。",
            f"{name}在吗？",
            "你现在方便说话吗？",
            "喂，听得到吗？",
            "你好，我找一下机主。",
        ])]
        if rng.random() < 0.35:
            users.append(rng.choice([
                "我是之前联系过你的那个人。",
                "有个事情想跟你确认一下。",
                "你先别挂，我说两句。",
            ]))
        return msg(system, users)

    raise ValueError(scenario)


def stable_hash(obj: dict) -> str:
    return hashlib.sha1(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--count", type=int, default=23742)
    ap.add_argument("--seed", type=int, default=20260702)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    systems = load_system_prompts(Path(args.base))
    weights = [
        ("express_decision", 0.30),
        ("express_notify", 0.18),
        ("safety", 0.15),
        ("food_delivery", 0.12),
        ("marketing", 0.10),
        ("work_business", 0.07),
        ("service", 0.05),
        ("unknown", 0.03),
    ]
    scenarios = [x for x, _ in weights]
    probs = [w for _, w in weights]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    counts = collections.Counter()
    turn_counts = []
    attempts = 0
    with out.open("w", encoding="utf-8") as f:
        while len(seen) < args.count:
            attempts += 1
            scenario = rng.choices(scenarios, weights=probs, k=1)[0]
            obj = build_one(rng, rng.choice(systems), scenario)
            h = stable_hash(obj)
            if h in seen:
                if attempts > args.count * 50:
                    raise RuntimeError("too many duplicate attempts")
                continue
            seen.add(h)
            counts[scenario] += 1
            turn_counts.append(sum(1 for m in obj["messages"] if m["role"] == "assistant"))
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    stats = {
        "base": args.base,
        "output": args.output,
        "count": args.count,
        "seed": args.seed,
        "attempts": attempts,
        "system_prompt_variants": len(systems),
        "scenario_counts": dict(counts),
        "assistant_turns": {
            "min": min(turn_counts),
            "max": max(turn_counts),
            "avg": sum(turn_counts) / len(turn_counts),
        },
    }
    Path(args.stats).write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
