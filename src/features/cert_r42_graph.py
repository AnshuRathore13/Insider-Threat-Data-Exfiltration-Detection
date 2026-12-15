"""Past-Only NetworkX Graph Feature Extraction for CMU-CERT r4.2 User-Day Telemetry.

Builds strictly chronological, past-only bipartite graph state across four entity relations:
1. User <-> PC (`G_user_pc` via NetworkX)
2. User <-> Removable-Device PC (`G_user_usb_pc` via NetworkX)
3. User <-> External Email Domain (`G_user_ext_email` via NetworkX)
4. User <-> HTTP Domain (`user_http_domains` bipartite history)

Invariant:
    For every user-day `(u, d)`, all graph degree and unseen-edge novelty metrics are
    evaluated strictly BEFORE day `d`'s edges are inserted into the graph state.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


GRAPH_FEATURE_COLUMNS: list[str] = [
    "graph_user_pc_degree",
    "graph_new_pc_today_count",
    "graph_accessed_pc_user_degree_max",
    "graph_user_usb_pc_degree",
    "graph_new_usb_pc_today_count",
    "graph_user_ext_domain_degree",
    "graph_new_ext_domain_today_count",
    "graph_user_http_domain_degree",
    "graph_new_http_domain_today_count",
    "graph_new_http_domain_ratio",
]


def _split_pipe(val: object) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    return [tok for tok in s.split("|") if tok]


def compute_cert_past_only_graph_features(graph_entities_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only NetworkX graph features aligned row-by-row with input.

    Args:
        graph_entities_df: DataFrame with columns `user_id`, `date`, `logon_pcs`,
            `device_pcs`, `email_ext_domains`, `http_domains`, sorted chronologically
            by `date` (all events on the same calendar date share the pre-day graph state
            from strictly earlier dates `< date` to avoid same-day ordering leakage).

    Returns:
        DataFrame containing the 10 GRAPH_FEATURE_COLUMNS aligned with input index.
    """
    if len(graph_entities_df) == 0:
        return pd.DataFrame(columns=GRAPH_FEATURE_COLUMNS)

    df = graph_entities_df.sort_values(["date", "user_id"], kind="mergesort")

    g_user_pc = nx.Graph()
    g_user_usb_pc = nx.Graph()
    g_user_ext_email = nx.Graph()
    user_http_domains: dict[str, set[str]] = {}

    n = len(df)
    out_user_pc_deg = np.zeros(n, dtype=np.int32)
    out_new_pc = np.zeros(n, dtype=np.int32)
    out_pc_max_user_deg = np.zeros(n, dtype=np.int32)
    out_usb_pc_deg = np.zeros(n, dtype=np.int32)
    out_new_usb_pc = np.zeros(n, dtype=np.int32)
    out_ext_dom_deg = np.zeros(n, dtype=np.int32)
    out_new_ext_dom = np.zeros(n, dtype=np.int32)
    out_http_dom_deg = np.zeros(n, dtype=np.int32)
    out_new_http_dom = np.zeros(n, dtype=np.int32)
    out_new_http_ratio = np.zeros(n, dtype=np.float32)

    dates_list = df["date"].tolist()
    users_list = df["user_id"].tolist()
    logon_pcs_col = df["logon_pcs"].tolist()
    device_pcs_col = df["device_pcs"].tolist()
    email_doms_col = df["email_ext_domains"].tolist()
    http_doms_col = df["http_domains"].tolist()

    # Batch updates by calendar date so same-day events across users never leak into each other
    pending_updates: list[tuple[str, list[str], list[str], list[str], list[str]]] = []
    current_date: str | None = None

    def _flush_day_updates() -> None:
        for u_id, pcs, usb_pcs, ext_doms, http_doms in pending_updates:
            u_node = f"U:{u_id}"
            for pc in pcs:
                g_user_pc.add_edge(u_node, f"PC:{pc}")
            for upc in usb_pcs:
                g_user_usb_pc.add_edge(u_node, f"UPC:{upc}")
            for edom in ext_doms:
                g_user_ext_email.add_edge(u_node, f"ED:{edom}")
            if http_doms:
                s = user_http_domains.setdefault(u_id, set())
                s.update(http_doms)
        pending_updates.clear()

    for idx in range(n):
        d = str(dates_list[idx])
        if current_date is not None and d != current_date:
            _flush_day_updates()
        current_date = d

        u = str(users_list[idx])
        u_node = f"U:{u}"
        pcs = _split_pipe(logon_pcs_col[idx])
        usb_pcs = _split_pipe(device_pcs_col[idx])
        ext_doms = _split_pipe(email_doms_col[idx])
        http_doms = _split_pipe(http_doms_col[idx])

        # 1. Evaluate strictly prior (< current_date) graph state
        if g_user_pc.has_node(u_node):
            out_user_pc_deg[idx] = g_user_pc.degree(u_node)
            known_pcs = set(g_user_pc.neighbors(u_node))
        else:
            known_pcs = set()

        new_pc_cnt = 0
        max_pc_u_deg = 0
        for pc in pcs:
            pc_node = f"PC:{pc}"
            if pc_node not in known_pcs:
                new_pc_cnt += 1
            if g_user_pc.has_node(pc_node):
                d_pc = g_user_pc.degree(pc_node)
                if d_pc > max_pc_u_deg:
                    max_pc_u_deg = d_pc
        out_new_pc[idx] = new_pc_cnt
        out_pc_max_user_deg[idx] = max_pc_u_deg

        if g_user_usb_pc.has_node(u_node):
            out_usb_pc_deg[idx] = g_user_usb_pc.degree(u_node)
            known_usb_pcs = set(g_user_usb_pc.neighbors(u_node))
        else:
            known_usb_pcs = set()
        out_new_usb_pc[idx] = sum(1 for upc in usb_pcs if f"UPC:{upc}" not in known_usb_pcs)

        if g_user_ext_email.has_node(u_node):
            out_ext_dom_deg[idx] = g_user_ext_email.degree(u_node)
            known_ext = set(g_user_ext_email.neighbors(u_node))
        else:
            known_ext = set()
        out_new_ext_dom[idx] = sum(1 for ed in ext_doms if f"ED:{ed}" not in known_ext)

        known_http = user_http_domains.get(u, set())
        out_http_dom_deg[idx] = len(known_http)
        new_http_cnt = sum(1 for hd in http_doms if hd not in known_http)
        out_new_http_dom[idx] = new_http_cnt
        out_new_http_ratio[idx] = (new_http_cnt / len(http_doms)) if http_doms else 0.0

        pending_updates.append((u, pcs, usb_pcs, ext_doms, http_doms))

    _flush_day_updates()

    result = pd.DataFrame(
        {
            "graph_user_pc_degree": out_user_pc_deg,
            "graph_new_pc_today_count": out_new_pc,
            "graph_accessed_pc_user_degree_max": out_pc_max_user_deg,
            "graph_user_usb_pc_degree": out_usb_pc_deg,
            "graph_new_usb_pc_today_count": out_new_usb_pc,
            "graph_user_ext_domain_degree": out_ext_dom_deg,
            "graph_new_ext_domain_today_count": out_new_ext_dom,
            "graph_user_http_domain_degree": out_http_dom_deg,
            "graph_new_http_domain_today_count": out_new_http_dom,
            "graph_new_http_domain_ratio": out_new_http_ratio,
        },
        index=df.index,
    )
    return result.loc[graph_entities_df.index]
