"""Calculates the Kill, Assist, Survival, Trade %."""

import polars as pl

import awpy.constants
import awpy.demo


def _build_trade_pairs(kills: pl.DataFrame, trade_ticks: float) -> pl.DataFrame:
    """Pair each kill with earlier kills that could be the trade target.

    For every ``current`` kill we self-join the kills table on ``round_num`` to
    find ``earlier`` kills that sit inside the trade window and whose attacker
    matches the current kill's victim. The round boundary is enforced by the
    inner join on ``round_num``, so trade pairs can never cross rounds.

    Args:
        kills: The ``demo.kills`` DataFrame. Must include an ``event_id``
            column (supplied by :func:`awpy.parsers.utils.assign_event_id`).
        trade_ticks: Trade window in ticks.

    Returns:
        pl.DataFrame with one row per candidate trade pair and the columns
        ``current_event_id``, ``current_tick``, ``earlier_event_id``,
        ``earlier_tick``.
    """
    current_side = kills.select(
        pl.col("event_id").alias("current_event_id"),
        pl.col("round_num"),
        pl.col("tick").alias("current_tick"),
        pl.col("victim_name").alias("current_victim"),
    )
    earlier_side = kills.select(
        pl.col("event_id").alias("earlier_event_id"),
        pl.col("round_num"),
        pl.col("tick").alias("earlier_tick"),
        pl.col("attacker_name").alias("earlier_attacker"),
    )
    return current_side.join(earlier_side, on="round_num", how="inner").filter(
        (pl.col("earlier_attacker") == pl.col("current_victim"))
        & (pl.col("earlier_tick") <= pl.col("current_tick"))
        & (pl.col("earlier_tick") >= pl.col("current_tick") - trade_ticks)
    )


def _select_traded_event_ids(pairs: pl.DataFrame) -> pl.Series:
    """Collapse trade-pair candidates to the set of traded ``event_id``s.

    For each ``current`` kill we keep only the most recent ``earlier`` kill in
    its window — matching the behaviour of the previous row-iterated
    implementation, where ``last_trade_row`` was overwritten until the final
    match remained. "Most recent" is defined as the highest ``earlier_tick``,
    broken by the highest ``earlier_event_id``.

    Args:
        pairs: Output of :func:`_build_trade_pairs`.

    Returns:
        A Polars Series of ``event_id`` values that should be flagged as
        traded. The series may contain duplicates when several current kills
        reach back to the same earlier kill; downstream ``is_in`` handles
        duplicates natively.
    """
    if pairs.is_empty():
        return pl.Series("earlier_event_id", [], dtype=pl.UInt32)
    return (
        pairs.sort(
            ["current_event_id", "earlier_tick", "earlier_event_id"],
            descending=[False, True, True],
        )
        .group_by("current_event_id", maintain_order=True)
        .agg(pl.col("earlier_event_id").first())["earlier_event_id"]
    )


def calculate_trades(demo: awpy.demo.Demo, trade_length_in_seconds: float = 5.0) -> pl.DataFrame:
    """Flag kills that were traded within a fixed time window.

    A kill ``W`` (attacker ``V`` → victim ``X``) is labelled as traded when
    the attacker of ``W`` (i.e. ``V``) is themselves killed in the same round
    within ``trade_length_in_seconds``. When ``V`` has several kills inside
    the window, only the latest one is flagged — mirroring the previous
    implementation's ``last_trade_row`` overwrite semantics.

    The trade window uses ``demo.tickrate * trade_length_in_seconds`` as its
    boundary and is inclusive on both ends. Round boundaries are enforced
    strictly: a trade pair can only exist when both kills share the same
    ``round_num``.

    Implementation notes:
        * This is a vectorized Polars implementation. It does not iterate
          rows in Python (no ``to_dicts()`` / ``iter_rows()`` loops).
        * Rows are linked by ``kills.event_id`` so the final ``was_traded``
          flag is attached deterministically, independent of hashmap / set
          ordering. See :func:`awpy.parsers.utils.assign_event_id`.
        * The flag carries the same semantic the previous implementation used
          — specifically, it does **not** require the "trader" to be a
          teammate of the traded player's victim. Team-aware trade detection
          is intentionally left for a follow-up phase.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`. Requires ``demo.kills`` with
            an ``event_id`` column.
        trade_length_in_seconds: Trade window size in seconds. Defaults to
            ``5.0``.

    Returns:
        pl.DataFrame: The ``demo.kills`` DataFrame augmented with a boolean
        ``was_traded`` column.
    """
    trade_ticks = demo.tickrate * trade_length_in_seconds
    kills = demo.kills

    pairs = _build_trade_pairs(kills, trade_ticks)
    traded_event_ids = _select_traded_event_ids(pairs).to_list()

    return kills.with_columns(pl.col("event_id").is_in(traded_event_ids).alias("was_traded"))


def kast(demo: awpy.demo.Demo, trade_length_in_seconds: float = 3.0) -> pl.DataFrame:
    """Calculates Kill-Assist-Survival-Trade % (KAST) using Polars.

    Args:
        demo (awpy.demo.Demo): A parsed Awpy demo with kills and ticks as Polars DataFrames.
        trade_length_in_seconds (float, optional): Length of trade time in seconds. Defaults to 3.0.

    Returns:
        pl.DataFrame: A DataFrame of player info with KAST statistics. The returned DataFrame
                      contains the following columns:
                        - name: The player's name.
                        - steamid: The player's Steam ID.
                        - side: The team ("all", "ct", or "t").
                        - kast_rounds: Number of rounds contributing to KAST.
                        - n_rounds: Total rounds played.
                        - kast: The KAST percentage.

    Raises:
        ValueError: If kills or ticks are missing in the parsed demo.
    """
    # Mark trade kills
    kills_with_trades = calculate_trades(demo, trade_length_in_seconds)

    # --- Kills & Assists ---

    # Total kills
    kills_total = (
        kills_with_trades.select(["attacker_name", "attacker_steamid", "round_num"])
        .unique()
        .rename({"attacker_name": "name", "attacker_steamid": "steamid"})
    )
    kills_ct = (
        kills_with_trades.filter(pl.col("attacker_side") == awpy.constants.CT_SIDE)
        .select(["attacker_name", "attacker_steamid", "round_num"])
        .unique()
        .rename({"attacker_name": "name", "attacker_steamid": "steamid"})
    )
    kills_t = (
        kills_with_trades.filter(pl.col("attacker_side") == awpy.constants.T_SIDE)
        .select(["attacker_name", "attacker_steamid", "round_num"])
        .unique()
        .rename({"attacker_name": "name", "attacker_steamid": "steamid"})
    )

    # Total assists
    assists_total = (
        kills_with_trades.select(["assister_name", "assister_steamid", "round_num"])
        .unique()
        .rename({"assister_name": "name", "assister_steamid": "steamid"})
    )
    assists_ct = (
        kills_with_trades.filter(pl.col("assister_side") == awpy.constants.CT_SIDE)
        .select(["assister_name", "assister_steamid", "round_num"])
        .unique()
        .rename({"assister_name": "name", "assister_steamid": "steamid"})
    )
    assists_t = (
        kills_with_trades.filter(pl.col("assister_side") == awpy.constants.T_SIDE)
        .select(["assister_name", "assister_steamid", "round_num"])
        .unique()
        .rename({"assister_name": "name", "assister_steamid": "steamid"})
    )

    # --- Trades ---

    trades_total = (
        kills_with_trades.filter(pl.col("was_traded"))
        .select(["victim_name", "victim_steamid", "round_num"])
        .unique()
        .rename({"victim_name": "name", "victim_steamid": "steamid"})
    )
    trades_ct = (
        kills_with_trades.filter((pl.col("victim_side") == awpy.constants.CT_SIDE) & (pl.col("was_traded")))
        .select(["victim_name", "victim_steamid", "round_num"])
        .unique()
        .rename({"victim_name": "name", "victim_steamid": "steamid"})
    )
    trades_t = (
        kills_with_trades.filter((pl.col("victim_side") == awpy.constants.T_SIDE) & (pl.col("was_traded")))
        .select(["victim_name", "victim_steamid", "round_num"])
        .unique()
        .rename({"victim_name": "name", "victim_steamid": "steamid"})
    )

    # --- Survivals ---
    # Get the last tick of each round per player, then only keep those with health > 0.
    survivals = demo.ticks.sort("tick").group_by(["name", "steamid", "round_num"]).tail(1).filter(pl.col("health") > 0)
    survivals_total = survivals.select(["name", "steamid", "round_num"]).unique()
    # Depending on your data, team names might be lowercase; adjust as needed.
    survivals_ct = (
        survivals.filter(pl.col("side") == awpy.constants.CT_SIDE).select(["name", "steamid", "round_num"]).unique()
    )
    survivals_t = (
        survivals.filter(pl.col("side") == awpy.constants.T_SIDE).select(["name", "steamid", "round_num"]).unique()
    )

    # --- Tabulate KAST ---
    # Overall ("all"): combine kills, assists, trades, and survivals.
    total_kast = (
        pl.concat([kills_total, assists_total, trades_total, survivals_total])
        .unique()
        .drop_nulls()
        .group_by(["name", "steamid"])
        .agg(pl.count("round_num").alias("kast_rounds"))
        .join(demo.player_round_totals.filter(pl.col("side") == "all"), on=["name", "steamid"], how="left")
        .with_columns((pl.col("kast_rounds") * 100 / pl.col("n_rounds")).alias("kast"))
    )

    # ct side
    ct_kast = (
        pl.concat([kills_ct, assists_ct, trades_ct, survivals_ct])
        .unique()
        .drop_nulls()
        .group_by(["name", "steamid"])
        .agg(pl.count("round_num").alias("kast_rounds"))
        .join(
            demo.player_round_totals.filter(pl.col("side") == awpy.constants.CT_SIDE),
            on=["name", "steamid"],
            how="left",
        )
        .with_columns((pl.col("kast_rounds") * 100 / pl.col("n_rounds")).alias("kast"))
        .with_columns(pl.lit(awpy.constants.CT_SIDE).alias("side"))
    )

    # t side
    t_kast = (
        pl.concat([kills_t, assists_t, trades_t, survivals_t])
        .unique()
        .drop_nulls()
        .group_by(["name", "steamid"])
        .agg(pl.count("round_num").alias("kast_rounds"))
        .join(
            demo.player_round_totals.filter(pl.col("side") == awpy.constants.T_SIDE), on=["name", "steamid"], how="left"
        )
        .with_columns((pl.col("kast_rounds") * 100 / pl.col("n_rounds")).alias("kast"))
        .with_columns(pl.lit(awpy.constants.T_SIDE).alias("side"))
    )

    # Combine all KAST stats
    kast_df = pl.concat([total_kast, ct_kast, t_kast])
    return kast_df.select(["name", "steamid", "side", "kast_rounds", "n_rounds", "kast"])
