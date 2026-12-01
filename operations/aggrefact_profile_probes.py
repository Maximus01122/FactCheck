"""Generate reviewable, single-edit probes from supported frozen Dev claims."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

from factcheck.io import write_jsonl

from aggrefact_profile_score import DATASETS, load_dev


SEED = 20261129
GOAL_PER_TYPE = 50
KINDS = ("number", "date", "entity", "negation", "paraphrase", "false_detail")
MONTHS = "January February March April May June July August September October November December".split()
DATE = re.compile(
    r"\b(?:" + "|".join(MONTHS) + r")\s+(?:[1-9]|[12]\d|3[01])\b"
    r"|(?<![\d.-])(?:1[5-9]|20)\d{2}(?![\d.-])|\b\d{2,4}\s+(?:B\.C\.|BC|BCE)\b"
)
NUMBER = re.compile(r"(?<![\w/.-])\d+(?:,\d{3})*(?:\.\d+)?(?![\w/.-])")
SMALL = "zero one two three four five six seven eight nine ten eleven twelve".split()
QUANTITY = re.compile(
    r"\b(" + "|".join(SMALL) + r")(?=\s+(?:[\w-]+\s+){0,1}"
    r"(?:years|months|days|weeks|votes|times|people|members|buildings|steps|points))\b", re.I
)
ENTITY_ALTERNATIVES = {
    "Seattle": "Portland", "Long Beach": "Santa Monica", "California": "Oregon",
    "North Yorkshire": "Northumberland", "South Africa": "Kenya", "Scotland": "Wales",
    "Egypt": "Greece", "Detroit": "Cleveland", "Austria": "Belgium", "Argentina": "Uruguay",
    "Germany": "Denmark", "New Jersey": "New York", "South America": "Central America",
    "Pittsburgh Steelers": "Cleveland Browns", "Miami Dolphins": "Seattle Seahawks",
    "Google": "Microsoft", "Microsoft": "Google", "Ubisoft": "Capcom",
    "Oak View Group": "Legends Global", "Virgin Active": "Fitness First",
    "Federal Reserve": "Federal Deposit Insurance Corporation",
    "First Amendment": "Fourth Amendment", "Star Plus": "Sony Entertainment Television",
    "Seattle Center": "Bellevue Convention Center", "KeyArena": "Tacoma Dome",
    "The Good Bar and Eatery": "The Belmont Tavern", "Good Barn Eatery": "Belmont Tavern",
    "Community Choice Aggregation": "Community Solar Initiative", "Cyrus Cylinder": "Rosetta Stone",
    "Super Bowl": "World Series", "Suicide Squad": "Wonder Woman", "Railway Series": "Mog Series",
    "Miss Sandy Palmer": "Miss Julia Martin", "Mark Rylance": "Ralph Fiennes",
    "Councilmember Herbold": "Councilmember Davis", "Councilmember Juarez": "Councilmember Rivera",
    "Councilmember Suarez": "Councilmember Rivera", "Council Member Pearce": "Council Member Morris",
    "Councilmember Mosquito": "Councilmember Davis", "Steven Spielberg": "Ron Howard",
    "Patty Perez": "Lisa Brown", "Christopher Plummer": "Michael Caine", "Barbara Feldon": "Barbara Bain",
    "Alexander Pope": "Samuel Johnson", "Michael Jordan": "Magic Johnson",
    "LeBron James": "Stephen Curry", "Margot Robbie": "Emma Stone",
    "Roald Dahl": "C. S. Lewis", "Harley Quinn": "Poison Ivy",
    "Peter Quill": "Scott Lang", "Chris Pratt": "Chris Evans", "Sourabh Raaj Jain": "Arjun Bijlani",
    "Lord Krishna": "Lord Shiva", "East Seventh Street": "East Fourth Street",
}
NEGATIVE_WORDS = re.compile(r"\b(?:not|never|none|cannot|no longer|without|neither|nor)\b|n[’']t", re.I)
AUX = re.compile(r"\b(?:is|are|was|were|has|have|had|can|will|would|could|does|do|did)\b", re.I)
PARAPHRASES = {
    "city council": "municipal council", "as a result": "consequently", "in addition": "additionally",
    "including": "such as", "specifically": "in particular", "in order to": "to",
    "previously": "earlier", "subsequent": "later", "in the past": "previously",
    "prior to": "before", "regarding": "concerning", "began": "started", "started": "began",
    "established": "set up", "founded": "established", "due to": "because of",
    "per year": "annually", "every year": "each year", "a number of": "several",
    "recommends": "advises", "requesting": "seeking", "permit for": "authorization for",
    "leads to": "results in", "stated that": "said that", "states that": "says that",
    "nevertheless": "even so", "furthermore": "moreover", "however": "nevertheless",
    "because": "since", "plans to": "intends to", "aims to": "seeks to",
    "necessary": "required", "changes to": "revisions to",
    "agreement between": "agreement involving", 
    "voted to approve": "voted in favor of", "unanimous support": "support from everyone who voted",
    "discussion about": "discussion of", "discusses": "covers",
    "city's": "municipality's", "highlighted": "emphasized", "concerns": "worries",
    "expressed support": "voiced support", "community members": "members of the community",
    "local residents": "people living locally", "in this case": "in this instance",
    "includes": "contains", "passed unanimously": "secured unanimous approval",
    "reviewed": "examined", "provide": "supply", "the meeting": "the session",
    "also discussed": "discussed as well",
}
DETAILS = {
    "city-owned": "privately owned", "private property": "public property",
    "public property": "private property", "public hearing": "closed hearing",
    "annual": "weekly", "monthly": "daily", "full-time": "part-time", "part-time": "full-time",
    "outdoor": "indoor", "indoors": "outdoors", "outdoors": "indoors", "indoor": "outdoor",
    "independent council consultant": "consultant employed by the developer",
    "adopted": "rejected", "approved": "rejected", "passed unanimously": "failed on a split vote",
    "passed with unanimous support": "passed on a split vote", "unanimously approved": "narrowly rejected",
    "unanimous support": "split support", "voted to approve": "voted to reject",
    "increased": "decreased", "increase": "decrease", "decreased": "increased",
    "increase in": "decrease in", "higher": "lower", "lower": "higher",
    "first priority": "lowest priority", "earliest": "latest", "in writing": "verbally", "verbal": "written",
    "funded by": "unfunded by", "mandatory": "optional", "required": "optional",
    "renewable energy": "fossil fuel energy", "alternative fuel vehicles": "diesel trucks",
    "plays": "directs", "was played by": "was directed by", "interior": "exterior",
    "black and white": "full color", "male": "female", "women": "men",
    "northern": "southern", "southern": "northern", "first-person": "third-person",
    "multipurpose": "single-purpose", "multi-purpose": "single-purpose", "unanimously": "by a split vote",
    "in favor of": "opposed to", "supported": "opposed", "contracting with": "ending the contract with",
    "elderly widower": "young widower", "film adaptation": "television adaptation",
    "low-carbon": "high-carbon", "self-developing film": "ordinary digital image files",
    "lowest unemployment rates": "highest unemployment rates",
    "banks of the krishna river": "banks of the godavari river",
    "women writers": "male writers", "during fibrillation": "during normal sinus rhythm",
    "hobby photography": "clinical radiography", "school activities": "commercial activities",
    "before switching": "after switching", "before an award is issued": "after an award is issued",
    "automatically at death": "automatically at retirement", "duration of their life": "duration of their employment",
    "apex predators": "herbivores", "subscriber count": "channel age",
    "reduce sensory overloads": "increase sensory overloads", "reducing demand": "increasing demand",
    "more expensive": "cheaper", "far less": "far more", "insufficient caregivers": "an excess of caregivers",
    "secondhand smoke": "wildfire smoke", "lean on": "avoid", "non-indexed websites": "indexed websites",
    "indoor display": "outdoor display", "missing page": "duplicate page",
    "fire tank storage": "rainwater collection", "fuel tank storage": "sprinkler maintenance",
    "rent bidding platforms": "home sales platforms", "rental housing bidding platforms": "home sales platforms",
    "fair housing laws": "food safety laws", "fair housing": "consumer lending",
    "climate impacts": "short-term sales fluctuations", "residential areas": "industrial areas",
    "community investment": "marketing expenditure", "repeal": "extend", "repeals": "extends",
    "entertainment permit": "demolition permit", "live music": "recorded music only",
    "construction careers policy": "parking enforcement policy",
}


def rank(value):
    return sha256(f"{SEED}:{value}".encode()).hexdigest()


def tokens(text):
    return set(re.findall(r"\b[\w]+\b", text.casefold()))


def anchor(source, before, claim):
    spans = list(re.finditer(r"(?<!\w)" + re.escape(before) + r"(?!\w)", source, re.I))
    if not spans:
        return None
    claim_tokens = tokens(claim) - {"the", "of", "a", "in", "on", "and", "that", "for", "is"}
    excerpts = [source[max(0, span.start()-110):span.end()+110].strip() for span in spans]
    return max(excerpts, key=lambda x: len(tokens(x) & claim_tokens))


def absence(source, text):
    return not re.search(r"(?<!\w)" + re.escape(text) + r"(?!\w)", source, re.I)


def phrases(claim, choices):
    pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(choices, key=len, reverse=True))) + r")(?!\w)"
    for match in re.finditer(pattern, claim, re.I):
        yield match, [choices[match[0].lower()]]


def dated_replacements(text):
    if " " not in text:
        if text.isdecimal():
            return [str(int(text) + offset) for offset in (1, -2, 4)]
        return []
    part, rest = text.split(maxsplit=1)
    if part in MONTHS:
        return [f"{MONTHS[(MONTHS.index(part) + offset) % 12]} {rest}" for offset in (2, 5, 8)
                if int(rest) <= 28]
    if part.isdecimal():
        return [f"{int(part)+offset} {rest}" for offset in (2, -3, 5)]
    return []


def numeric_replacements(match):
    original = match[0]
    if original.casefold() in SMALL:
        idx = SMALL.index(original.casefold())
        return [SMALL[new] for new in (idx + 2, idx - 2, idx + 3) if 1 < new < len(SMALL)]
    clean = original.replace(",", "")
    if "." in clean:
        places = len(clean.split(".")[1])
        return [f"{float(clean)*factor:.{places}f}" for factor in (1.3, 0.6, 1.65)]
    value = int(clean)
    offsets = (2, 5, -3) if value <= 40 else (7, -9, 21)
    return [format(value+offset, ",d" if "," in original else "d")
            for offset in offsets if value+offset >= 0]


def replacements(claim, kind):
    if kind == "date":
        yield from ((match, dated_replacements(match[0])) for match in DATE.finditer(claim))
    elif kind == "number":
        if re.search(r"\b(?:approximately|around|roughly|less than|more than|nearly|below|at least|over|under)\b", claim, re.I):
            return
        dates = [m.span() for m in DATE.finditer(claim)]
        for match in sorted([*NUMBER.finditer(claim), *QUANTITY.finditer(claim)], key=lambda m: m.start()):
            if (not any(a <= match.start() < b for a,b in dates)
                    and not re.search(r"(?:^|\n)\s*$", claim[:match.start()])
                    and not re.search(r"\b(?:jackass|agent|vol\.|series no\.|super bowl|h)\s*$",
                                      claim[max(0, match.start()-17):match.start()], re.I)):
                yield match, numeric_replacements(match)
    elif kind == "entity":
        by_word = {key.casefold(): value for key, value in ENTITY_ALTERNATIVES.items()}
        for match, variants in phrases(claim, by_word):
            if match[0][0].isupper() and len(list(re.finditer(re.escape(match[0]), claim, re.I))) == 1:
                yield match, variants
    elif kind == "negation":
        if not NEGATIVE_WORDS.search(claim) and not re.match(r"\s*if\b", claim, re.I):
            for match in list(AUX.finditer(claim))[:1]:
                if not re.match(r"\s+(?:to|been|being)\b", claim[match.end():], re.I):
                    yield match, [match[0] + ("not" if match[0].lower() == "can" else " not")]
    elif kind == "paraphrase":
        yield from phrases(claim, PARAPHRASES)
    elif kind == "false_detail":
        yield from phrases(claim, DETAILS)


def candidate_probes(rows):
    existing_pairs = {(r["source_group"], " ".join(r["claim"].casefold().split())) for r in rows}
    for row in rows:
        if row["label"] != 1:
            continue
        claim = row["claim"]
        source = row["source"]
        for kind in KINDS:
            for match, variants in replacements(claim, kind):
                before = match[0]
                excerpt = anchor(source, before, claim)
                if excerpt is None:
                    continue
                if kind in {"number", "date", "entity", "false_detail"}:
                    overlap = tokens(claim) & tokens(excerpt)
                    if len(overlap - {"the", "a", "to", "of", "in", "is", "on", "and", "by", "was", "for"}) < 3:
                        continue
                if kind == "false_detail" and before.casefold() == "adopted" and re.search(
                    r"\bpasses? as\s*$", claim[:match.start()], re.I
                ):
                    continue
                for replacement in variants:
                    if before[0].isupper() and replacement[0].islower():
                        replacement = replacement[0].upper() + replacement[1:]
                    changed = claim[:match.start()] + replacement + claim[match.end():]
                    changed_key = (row["source_group"], " ".join(changed.casefold().split()))
                    if changed_key in existing_pairs or (
                        kind in {"number", "date", "entity"} and not absence(source, replacement)
                    ):
                        continue
                    if kind == "negation" and re.match(r"\s+\w+ed\b", claim[match.end():]) and before.lower() in {"did", "do", "does"}:
                        continue
                    key = f"{row['id']}:{kind}:{changed}"
                    yield {
                        "id": "probe-" + rank(key)[:20], "parent_id": row["id"], "type": kind,
                        "claim": changed, "label": int(kind == "paraphrase"),
                        "edit": {"start": match.start(), "before": before, "after": replacement},
                        "source_excerpt": excerpt, "dataset": row["dataset"], "source_group": row["source_group"],
                        "origin": "single_edit_from_benchmark_supported_claim",
                    }


def sample(candidates, exclusions):
    selected = []
    for kind in KINDS:
        pool = sorted((row for row in candidates if row["id"] not in exclusions and row["type"] == kind),
                      key=lambda row: rank(row["id"]))
        members = []
        seen_text = set()
        counts = defaultdict(int)
        targets = {dataset: GOAL_PER_TYPE // len(DATASETS) for dataset in DATASETS}
        dataset_counts = Counter()
        for parent_limit in range(1, 4):
            remaining = [row for row in pool if row["claim"].casefold() not in seen_text]
            while remaining and len(members) < GOAL_PER_TYPE:
                preferred = [row for row in remaining
                             if dataset_counts[row["dataset"]] < targets[row["dataset"]]]
                search = preferred or remaining
                row = min(search, key=lambda item: (counts[("group", item["source_group"])],
                                                   rank(item["id"])))
                remaining.remove(row)
                if row["claim"].casefold() in seen_text:
                    continue
                overlap_key = (row["source_group"], row["edit"]["before"].casefold(),
                               row["edit"]["after"].casefold())
                if counts[("parent", row["parent_id"])] >= parent_limit or counts[overlap_key] >= 3:
                    continue
                members.append(row)
                seen_text.add(row["claim"].casefold())
                counts[("group", row["source_group"])] += 1
                counts[("parent", row["parent_id"])] += 1
                counts[overlap_key] += 1
                dataset_counts[row["dataset"]] += 1
        selected.extend(members)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path)
    args = parser.parse_args()
    rows, _ = load_dev(args.input)
    exclusions = set(args.exclusions.read_text().split()) if args.exclusions else set()
    candidates = list(candidate_probes(rows))
    probes = sample(candidates, exclusions)
    write_jsonl(args.output, probes)
    for kind in KINDS:
        counts = Counter(row["dataset"] for row in probes if row["type"] == kind)
        print(f"{kind}: {sum(counts.values())} {dict(counts)}; candidates: ",
              dict(Counter(row["dataset"] for row in candidates if row["type"] == kind)))


if __name__ == "__main__":
    main()
