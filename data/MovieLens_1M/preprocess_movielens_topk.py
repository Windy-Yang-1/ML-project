import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


SEED = 0
NEG_ITEMS = 99
DATASET = "ml-1m"
RAW_PATH = os.path.join(os.path.dirname(__file__), DATASET, DATASET)
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "ML_1MTOPK")


def load_ratings():
    ratings_path = os.path.join(RAW_PATH, "ratings.dat")
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        names=["original_user_id", "original_item_id", "rating", "time"],
        engine="python",
        encoding="latin-1",
    )
    ratings["label"] = (ratings["rating"] >= 4).astype(int)
    return ratings


def apply_positive_5core(ratings):
    interactions = ratings.copy()
    while True:
        positives = interactions.loc[interactions["label"] == 1]
        user_counts = positives["original_user_id"].value_counts()
        item_counts = positives["original_item_id"].value_counts()
        selected_users = set(user_counts[user_counts >= 5].index)
        selected_items = set(item_counts[item_counts >= 5].index)
        filtered = interactions.loc[
            interactions["original_user_id"].isin(selected_users)
            & interactions["original_item_id"].isin(selected_items)
        ].copy()
        if len(filtered) == len(interactions):
            return filtered
        interactions = filtered


def generate_negative_items(data, all_items, clicked_items, seed):
    rng = np.random.default_rng(seed)
    all_items = np.asarray(all_items)
    negative_items = np.empty((len(data), NEG_ITEMS), dtype=int)
    for row, user_id in enumerate(data["user_id"].values):
        excluded = clicked_items[user_id]
        candidates = []
        while len(candidates) < NEG_ITEMS:
            sampled = int(rng.choice(all_items))
            if sampled not in excluded and sampled not in candidates:
                candidates.append(sampled)
        negative_items[row] = candidates
    return negative_items.tolist()


def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    ratings = load_ratings()
    ratings = apply_positive_5core(ratings)

    positives = ratings.loc[ratings["label"] == 1].copy()
    timestamps = pd.to_datetime(positives["time"], unit="s")
    positives["hour"] = timestamps.dt.hour
    positives["weekday"] = timestamps.dt.weekday
    positives["period"] = positives["hour"].apply(
        lambda hour: 0 if 5 <= hour <= 8 else
                     1 if 8 < hour < 11 else
                     2 if 11 <= hour <= 12 else
                     3 if 12 < hour <= 15 else
                     4 if 15 < hour <= 17 else
                     5 if 18 <= hour <= 19 else
                     6 if 19 < hour <= 21 else
                     7 if hour > 21 else
                     8
    )
    min_date = timestamps.dt.date.min()
    positives["day"] = (timestamps.dt.date - min_date).apply(lambda value: value.days)

    split_time_1 = int(positives["day"].max() * 0.8)
    split_time_2 = int(positives["day"].max() * 0.9)
    train = positives.loc[positives["day"] <= split_time_1].copy()
    val_test = positives.loc[positives["day"] > split_time_1].copy()
    val_test = val_test.sort_values("time")
    val = val_test.loc[val_test["day"] <= split_time_2].copy()
    test = val_test.loc[val_test["day"] > split_time_2].copy()

    train_users = set(train["original_user_id"].unique())
    train_items = set(train["original_item_id"].unique())
    val = val.loc[
        val["original_user_id"].isin(train_users)
        & val["original_item_id"].isin(train_items)
    ].copy()
    test = test.loc[
        test["original_user_id"].isin(train_users)
        & test["original_item_id"].isin(train_items)
    ].copy()

    all_frames = pd.concat([train, val, test], axis=0)
    user_ids = {
        original_id: new_id
        for new_id, original_id in enumerate(sorted(all_frames["original_user_id"].unique()), start=1)
    }
    item_ids = {
        original_id: new_id
        for new_id, original_id in enumerate(sorted(all_frames["original_item_id"].unique()), start=1)
    }

    for frame in (train, val, test):
        frame["user_id"] = frame["original_user_id"].map(user_ids)
        frame["item_id"] = frame["original_item_id"].map(item_ids)

    all_items = np.asarray(sorted(item_ids.values()))
    clicked_items = {}
    for user_id, frame in all_frames.assign(
        user_id=all_frames["original_user_id"].map(user_ids),
        item_id=all_frames["original_item_id"].map(item_ids),
    ).groupby("user_id"):
        clicked_items[user_id] = set(frame["item_id"].values)

    val["neg_items"] = generate_negative_items(val.assign(
        user_id=val["original_user_id"].map(user_ids)
    ), all_items, clicked_items, 1)
    test["neg_items"] = generate_negative_items(test.assign(
        user_id=test["original_user_id"].map(user_ids)
    ), all_items, clicked_items, 2)

    train_columns = [
        "user_id", "item_id", "time",
        "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f",
    ]
    for frame in (train, val, test):
        frame["c_hour_c"] = frame["hour"]
        frame["c_weekday_c"] = frame["weekday"]
        frame["c_period_c"] = frame["period"]
        frame["c_day_f"] = frame["day"].astype(float)

    train[train_columns].to_csv(os.path.join(OUTPUT_PATH, "train.csv"), sep="\t", index=False)
    val[train_columns + ["neg_items"]].to_csv(
        os.path.join(OUTPUT_PATH, "dev.csv"), sep="\t", index=False
    )
    test[train_columns + ["neg_items"]].to_csv(
        os.path.join(OUTPUT_PATH, "test.csv"), sep="\t", index=False
    )

    movies = pd.read_csv(
        os.path.join(RAW_PATH, "movies.dat"),
        sep="::",
        names=["original_item_id", "title", "genres"],
        engine="python",
        encoding="latin-1",
    )
    item_meta = movies.loc[movies["original_item_id"].isin(item_ids)].copy()
    item_meta["item_id"] = item_meta["original_item_id"].map(item_ids)
    genres = sorted(item_meta["genres"].unique())
    genre_ids = {value: index for index, value in enumerate(genres, start=1)}
    titles = sorted(item_meta["title"].unique())
    title_ids = {value: index for index, value in enumerate(titles, start=1)}
    item_meta["i_genre_c"] = item_meta["genres"].map(genre_ids)
    item_meta["i_title_c"] = item_meta["title"].map(title_ids)
    item_meta[["item_id", "i_genre_c", "i_title_c"]].to_csv(
        os.path.join(OUTPUT_PATH, "item_meta.csv"), sep="\t", index=False
    )

    with open(os.path.join(OUTPUT_PATH, "user2newid.json"), "w", encoding="utf-8") as file:
        json.dump({str(k): v for k, v in user_ids.items()}, file)
    with open(os.path.join(OUTPUT_PATH, "item2newid.json"), "w", encoding="utf-8") as file:
        json.dump({str(k): v for k, v in item_ids.items()}, file)

    print(
        "MovieLens-1M prepared:",
        f"users={len(user_ids)}, items={len(item_ids)},",
        f"train={len(train)}, dev={len(val)}, test={len(test)}",
    )


if __name__ == "__main__":
    main()
