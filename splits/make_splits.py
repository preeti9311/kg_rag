
import json, collections
from sklearn.model_selection import train_test_split

def merge_small(strata, min_n=3):
    cnt = collections.Counter(strata)
    return [s if cnt[s] >= min_n else "other" for s in strata]

def three_way(ids, strata, seed=42):
    """70/10/20, stratified. Use for Head2Tail and CRAG."""
    strata = merge_small(strata, 4)
    tr, rest, _, s_rest = train_test_split(ids, strata, test_size=0.30, stratify=strata, random_state=seed)
    s_rest = merge_small(s_rest, 2)
    va, te = train_test_split(rest, test_size=2/3, stratify=s_rest, random_state=seed)
    return {"train": sorted(tr), "val": sorted(va), "test": sorted(te)}

def check_split(sp, all_ids):
    tr, va, te = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (tr & va) and not (tr & te) and not (va & te), "LEAKAGE: splits overlap"
    assert tr | va | te == set(all_ids), "splits do not cover all ids"
    print({k: len(v) for k, v in sp.items()}, "OK")

def save(sp, path):
    json.dump(sp, open(path, "w"), indent=0)
