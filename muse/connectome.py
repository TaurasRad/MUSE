"""Convert MaleCNS synapse counts into a signed sparse flight subgraph."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from .sensors import save_sensor_wiring

ROOT = Path(__file__).resolve().parents[1]
MCNS_DIR = ROOT / "data" / "malecns"
FLIGHT_DIR = ROOT / "data" / "flight"

ANN_PATH = MCNS_DIR / "body-annotations-male-cns-v1.0-minconf-0.5.feather"
NT_PATH = MCNS_DIR / "body-neurotransmitters-male-cns-v1.0.feather"
WEIGHTS_PATH = MCNS_DIR / "connectome-weights-male-cns-v1.0-minconf-0.5.feather"

# Shiu et al. 2024: adult fly glutamate is treated as inhibitory.
INHIBITORY_NT = frozenset({"gaba", "glutamate", "glutamate (inhibitory)"})
EXCITATORY_NT = frozenset(
    {
        "acetylcholine",
        "dopamine",
        "octopamine",
        "serotonin",
        "histamine",
        "tyramine",
    }
)
W_SYN = 0.275  # mV per synapse, Shiu et al.

WING_NERVE = r"ADMN|PDMN"
WING_MN_TYPE = r"(?i)(?:DLMn|DVMn|TTMn|STTMm|hg[0-9]|b[123] MN|i[12] MN|tp[n12]|PSI|tergopleural)"
FLIGHT_DN_MANC = r"(?i)^(?:DNht|DNut|DNwt|DNnt)"
FLIGHT_DN_TYPE = r"(?i)^(?:DNp01|DNp03|DNp06|DNp07|DNp11|DNa03|DNg0[0-9]|DNg1[0-2]|DNg106)"
VISUAL_TYPE = r"(?i)^(?:HSN|HSE|HSS|HST|H2|VS|VST[12]|VSm|LC4|LC6|LC10|LC16|LC23|LPLC1|LPLC2|OCG01|vCal|Nod5)(?:$|[^A-Za-z])"
# Central complex, mushroom body, and the named loom / steering descending types.
DECISION_TYPE = (
    r"(?i)(?:^EPG|^FC2|^PFL|^PFN|^PEG|^PEN|^EL|^Delta7|^hDelta|"
    r"Kenyon|^KCab|^KCg|^MBON|^PAM|^PPL1|^DAN|^FB\d)"
)
PRIORITY_DN_TYPE = r"(?i)^(?:DNp03|DNp06|DNp07|DNp11|DNa03|DNg02)"
NT_CLASSES = (
    "acetylcholine",
    "gaba",
    "glutamate",
    "dopamine",
    "octopamine",
    "serotonin",
    "histamine",
    "tyramine",
    "other",
)


def nt_sign(name: object) -> int:
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return 1
    key = str(name).strip().lower()
    if key in INHIBITORY_NT:
        return -1
    return 1


def load_annotations() -> pd.DataFrame:
    cols = [
        "bodyId",
        "superclass",
        "subclass",
        "class",
        "type",
        "instance",
        "mancType",
        "exitNerve",
        "somaSide",
        "rootSide",
    ]
    ann = pd.read_feather(ANN_PATH, columns=cols)
    ann["bodyId"] = ann["bodyId"].astype(np.int64)
    return ann.drop_duplicates("bodyId")


def load_neurotransmitters() -> pd.DataFrame:
    table = feather.read_table(
        NT_PATH,
        columns=["body", "consensus_nt", "predicted_nt_confidence"],
        memory_map=True,
    )
    nt = table.to_pandas()
    nt = nt.rename(columns={"body": "bodyId"})
    nt["bodyId"] = nt["bodyId"].astype(np.int64)
    nt = nt.sort_values("predicted_nt_confidence", ascending=False)
    return nt.drop_duplicates("bodyId")[["bodyId", "consensus_nt", "predicted_nt_confidence"]]


def transmitter_class_ids(neurons: pd.DataFrame, pre_idx: np.ndarray) -> np.ndarray:
    """Class id of the presynaptic cell on each edge. Unknown transmitters share one class."""
    other = len(NT_CLASSES) - 1
    lookup = {name: i for i, name in enumerate(NT_CLASSES)}
    if "consensus_nt" not in neurons.columns:
        sign = neurons["sign"].to_numpy() if "sign" in neurons.columns else np.ones(len(neurons))
        return np.where(sign[np.asarray(pre_idx)] < 0, lookup["gaba"], lookup["acetylcholine"]).astype(np.int64)
    raw = neurons["consensus_nt"].fillna("other").astype(str).str.lower()
    raw = raw.where(~raw.str.contains("glutamate"), "glutamate")
    codes = raw.map(lambda name: lookup.get(str(name), other)).to_numpy(dtype=np.int64)
    return codes[np.asarray(pre_idx, dtype=np.int64)]


def select_seed_neurons(ann: pd.DataFrame) -> pd.DataFrame:
    """Wing MNs, flight DNs, visual HS/VS, wing/haltere sensors, and CX/MB cells."""
    type_s = ann["type"].fillna("").astype(str)
    manc = ann["mancType"].fillna("").astype(str)
    nerve = ann["exitNerve"].fillna("").astype(str)
    subclass = ann["subclass"].fillna("").astype(str)
    super_c = ann["superclass"].fillna("").astype(str)

    motor = nerve.str.contains(WING_NERVE, regex=True) | type_s.str.contains(
        WING_MN_TYPE, regex=True
    )
    motor &= super_c.isin(["vnc_motor", "vnc_efferent", "efferent_ascending"])

    descending = (subclass == "ut") | manc.str.contains(FLIGHT_DN_MANC, regex=True) | type_s.str.contains(
        FLIGHT_DN_TYPE, regex=True
    )
    descending &= super_c.str.contains("descending")

    visual = type_s.str.contains(VISUAL_TYPE, regex=True) & super_c.isin(
        ["visual_projection", "cb_intrinsic", "ol_intrinsic"]
    )
    sensory = subclass.isin(["haltere", "wing"]) | (
        (super_c == "vnc_sensory") & subclass.isin(["haltere", "wing", "campaniform sensilla"])
    )
    decision = type_s.str.contains(DECISION_TYPE, regex=True)

    roles = pd.Series(index=ann.index, dtype=object)
    roles.loc[sensory | visual] = "sensory"
    roles.loc[descending] = "descending"
    roles.loc[decision] = "decision"
    roles.loc[motor] = "motor"
    seeds = ann.loc[roles.notna()].copy()
    seeds["role"] = roles.loc[seeds.index]
    # Motor wins if a cell matched more than one pattern.
    seeds.loc[motor.loc[seeds.index], "role"] = "motor"
    return seeds.drop_duplicates("bodyId")


def _filter_edges_touching(table: pa.Table, body_ids: np.ndarray) -> pa.Table:
    value_set = pa.array(np.unique(body_ids.astype(np.int64)))
    touching = pc.or_(
        pc.is_in(table["body_pre"], value_set=value_set),
        pc.is_in(table["body_post"], value_set=value_set),
    )
    return table.filter(touching)


def expand_one_hop(
    edges: pd.DataFrame,
    seed_ids: set[int],
    min_weight: int,
    max_extra: int,
    priority_ids: set[int] | None = None,
    priority_fraction: float = 0.35,
) -> set[int]:
    strong = edges.loc[edges["weight"] >= min_weight]
    partners = pd.concat(
        [strong["body_pre"], strong["body_post"]], ignore_index=True
    ).astype(np.int64)
    extra = pd.Index(partners[~partners.isin(list(seed_ids))].unique())
    if extra.empty:
        return set()
    # Rank extras by total synaptic contact with the seed set.
    pre_in = strong["body_pre"].isin(seed_ids)
    post_in = strong["body_post"].isin(seed_ids)
    contact = pd.concat(
        [
            strong.loc[pre_in, ["body_post", "weight"]].rename(columns={"body_post": "body"}),
            strong.loc[post_in, ["body_pre", "weight"]].rename(columns={"body_pre": "body"}),
        ],
        ignore_index=True,
    )
    ranked = (
        contact.groupby("body")["weight"]
        .sum()
        .sort_values(ascending=False)
        .index.astype(np.int64)
    )
    ranked = [int(b) for b in ranked if b not in seed_ids]
    if not priority_ids or max_extra <= 0:
        return set(ranked[:max_extra])

    reserve = min(max_extra, max(1, int(round(max_extra * priority_fraction))))
    pri = set(int(b) for b in priority_ids)
    pre_p = strong["body_pre"].isin(pri)
    post_p = strong["body_post"].isin(pri)
    contact_p = pd.concat(
        [
            strong.loc[pre_p, ["body_post", "weight"]].rename(columns={"body_post": "body"}),
            strong.loc[post_p, ["body_pre", "weight"]].rename(columns={"body_pre": "body"}),
        ],
        ignore_index=True,
    )
    if contact_p.empty:
        pri_ranked: list[int] = []
    else:
        pri_order = (
            contact_p.groupby("body")["weight"].sum().sort_values(ascending=False).index.astype(np.int64)
        )
        pri_ranked = [int(b) for b in pri_order if int(b) not in seed_ids]
    chosen: list[int] = []
    seen: set[int] = set()
    for body in pri_ranked:
        if len(chosen) >= reserve:
            break
        chosen.append(body)
        seen.add(body)
    for body in ranked:
        if len(chosen) >= max_extra:
            break
        if body not in seen:
            chosen.append(body)
            seen.add(body)
    return set(chosen)


def build_flight_weights(
    min_weight: int = 5,
    max_extra: int = 2500,
    out_dir: Path | None = None,
) -> dict:
    out_dir = Path(out_dir) if out_dir else FLIGHT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading annotations + transmitters...")
    ann = load_annotations()
    nt = load_neurotransmitters()
    seeds = select_seed_neurons(ann)
    seed_ids = set(seeds["bodyId"].astype(np.int64))
    print(
        f"seeds: {len(seed_ids)}  "
        f"(motor {int((seeds.role=='motor').sum())}, "
        f"DN {int((seeds.role=='descending').sum())}, "
        f"sensory {int((seeds.role=='sensory').sum())}, "
        f"decision {int((seeds.role=='decision').sum())})"
    )

    print("memory-mapping connectome edges...")
    table = feather.read_table(WEIGHTS_PATH, memory_map=True)
    hop_table = _filter_edges_touching(table, np.fromiter(seed_ids, dtype=np.int64))
    hop = hop_table.to_pandas()
    print(f"edges touching seeds: {len(hop):,}")

    priority = set(seeds.loc[seeds["role"] == "decision", "bodyId"].astype(np.int64))
    named = seeds["type"].fillna("").astype(str).str.contains(PRIORITY_DN_TYPE, regex=True)
    priority.update(int(b) for b in seeds.loc[named, "bodyId"].astype(np.int64))
    extra = expand_one_hop(
        hop,
        seed_ids,
        min_weight=min_weight,
        max_extra=max_extra,
        priority_ids=priority,
    )
    keep = seed_ids | extra
    print(f"subgraph neurons: {len(keep)} (including {len(extra)} one-hop partners)")

    keep_arr = np.fromiter(keep, dtype=np.int64)
    both = _filter_edges_touching(table, keep_arr)
    value_set = pa.array(keep_arr)
    both = both.filter(
        pc.and_(
            pc.is_in(both["body_pre"], value_set=value_set),
            pc.is_in(both["body_post"], value_set=value_set),
        )
    )
    both = both.filter(pc.greater_equal(both["weight"], min_weight))
    edges = both.to_pandas()
    print(f"subgraph edges (weight >= {min_weight}): {len(edges):,}")

    neurons = ann[ann["bodyId"].isin(keep)].copy()
    neurons = neurons.merge(nt, on="bodyId", how="left")
    role_map = seeds.set_index("bodyId")["role"]
    neurons["role"] = neurons["bodyId"].map(role_map).fillna("intrinsic")
    neurons["sign"] = neurons["consensus_nt"].map(nt_sign).astype(np.int8)
    neurons = neurons.sort_values(["role", "bodyId"]).reset_index(drop=True)
    neurons["index"] = np.arange(len(neurons), dtype=np.int32)

    idx = neurons.set_index("bodyId")["index"]
    sign_pre = neurons.set_index("bodyId")["sign"]
    edges = edges[edges["body_pre"].isin(idx.index) & edges["body_post"].isin(idx.index)].copy()
    pre_i = edges["body_pre"].map(idx).to_numpy(np.int32)
    post_i = edges["body_post"].map(idx).to_numpy(np.int32)
    signed = (
        edges["weight"].to_numpy(np.float32)
        * edges["body_pre"].map(sign_pre).to_numpy(np.float32)
        * np.float32(W_SYN)
    )

    n = len(neurons)
    # CSR over postsynaptic rows: h_post = W @ h_pre
    order = np.argsort(post_i, kind="mergesort")
    post_i = post_i[order]
    pre_i = pre_i[order]
    signed = signed[order]
    counts = np.bincount(post_i, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])

    sensory_idx = neurons.index[neurons["role"] == "sensory"].to_numpy(np.int32)
    motor_idx = neurons.index[neurons["role"] == "motor"].to_numpy(np.int32)
    dn_idx = neurons.index[neurons["role"] == "descending"].to_numpy(np.int32)

    side = neurons["somaSide"].fillna(neurons["rootSide"]).fillna("")
    instance = neurons["instance"].fillna("").astype(str)
    left = instance.str.endswith("_L") | side.isin(["L", "left"])
    right = instance.str.endswith("_R") | side.isin(["R", "right"])
    motor_left = neurons.index[(neurons["role"] == "motor") & left].to_numpy(np.int32)
    motor_right = neurons.index[(neurons["role"] == "motor") & right].to_numpy(np.int32)

    npz_path = out_dir / "male_cns_flight_weights.npz"
    meta_path = out_dir / "meta.json"
    neuron_path = out_dir / "neurons.parquet"
    neurons.to_parquet(neuron_path, index=False)

    np.savez_compressed(
        npz_path,
        data=signed,
        indices=pre_i,
        indptr=indptr,
        sensory_idx=sensory_idx,
        motor_idx=motor_idx,
        dn_idx=dn_idx,
        motor_left_idx=motor_left,
        motor_right_idx=motor_right,
        body_ids=neurons["bodyId"].to_numpy(np.int64),
    )
    wiring = save_sensor_wiring(neurons, sensory_idx, out_dir)
    meta = {
        "n_neurons": int(n),
        "n_edges": int(len(signed)),
        "min_weight": int(min_weight),
        "w_syn_mV": W_SYN,
        "roles": neurons["role"].value_counts().to_dict(),
        "files": {
            "weights": str(npz_path.name),
            "neurons": str(neuron_path.name),
            "sensor_wiring": "sensor_wiring.npz",
        },
        "sensor_groups": wiring["groups"],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {npz_path}")
    print(f"wrote {neuron_path}")
    print(json.dumps(meta, indent=2))
    return meta


def load_flight_graph(out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else FLIGHT_DIR
    npz = np.load(out_dir / "male_cns_flight_weights.npz")
    neurons = pd.read_parquet(out_dir / "neurons.parquet")
    return {"npz": npz, "neurons": neurons, "meta": json.loads((out_dir / "meta.json").read_text())}
