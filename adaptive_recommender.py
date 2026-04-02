import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

np.random.seed(42)


@dataclass
class Item:
    item_id: int
    title: str
    category: str
    embedding: np.ndarray


@dataclass
class UserProfile:
    user_id: int
    embedding: np.ndarray
    history: List[Tuple[int, str]] = field(default_factory=list)


class AdaptiveRecommender:
    def __init__(self, embedding_dim: int = 8):
        self.embedding_dim = embedding_dim
        self.items: Dict[int, Item] = {}
        self.users: Dict[int, UserProfile] = {}
        self.metrics_history = {
            "avg_positive_score": [],
            "avg_negative_score": [],
            "ctr_proxy": [],
        }
        self.round_logs = []

    def add_item(self, item_id: int, title: str, category: str, embedding: np.ndarray):
        self.items[item_id] = Item(item_id, title, category, embedding)

    def add_user(self, user_id: int, initial_embedding: np.ndarray = None):
        if initial_embedding is None:
            initial_embedding = np.random.normal(0, 1, self.embedding_dim)
        self.users[user_id] = UserProfile(user_id, initial_embedding.astype(float))

    def recommend(self, user_id: int, top_k: int = 5, seen_penalty: float = 0.15, exploration_prob: float = 0.1):
        user = self.users[user_id]

        seen_counts = {}
        for item_id, _ in user.history:
            seen_counts[item_id] = seen_counts.get(item_id, 0) + 1

        rows = []
        for item in self.items.values():
            score = cosine_similarity(
                user.embedding.reshape(1, -1),
                item.embedding.reshape(1, -1)
            )[0][0]

            penalty = seen_penalty * seen_counts.get(item.item_id, 0)
            adjusted_score = score - penalty

            rows.append({
                "item_id": item.item_id,
                "title": item.title,
                "category": item.category,
                "score": float(score),
                "adjusted_score": float(adjusted_score),
                "times_seen": seen_counts.get(item.item_id, 0),
            })

        df = pd.DataFrame(rows).sort_values("adjusted_score", ascending=False)

        if np.random.rand() < exploration_prob:
            df = df.sample(frac=1, random_state=np.random.randint(0, 100000))

        return df.head(top_k).reset_index(drop=True)

    def sample_feedback(self, adjusted_score: float) -> str:
        """
        Probabilistic feedback based on recommendation quality.
        This makes the simulation more realistic than always liking high scores.
        """
        if adjusted_score >= 0.75:
            probs = [0.70, 0.20, 0.10]   # like, click, skip
        elif adjusted_score >= 0.45:
            probs = [0.40, 0.40, 0.20]
        elif adjusted_score >= 0.15:
            probs = [0.15, 0.45, 0.40]
        else:
            probs = [0.05, 0.20, 0.75]

        return np.random.choice(["like", "click", "skip"], p=probs)

    def update_user_profile(self, user_id: int, item_id: int, feedback: str, learning_rate: float = 0.2):
        user = self.users[user_id]
        item = self.items[item_id]

        if feedback == "like":
            user.embedding = (1 - learning_rate) * user.embedding + learning_rate * item.embedding
        elif feedback == "click":
            user.embedding = (1 - learning_rate) * user.embedding + (learning_rate * 0.5) * item.embedding
        elif feedback == "skip":
            user.embedding = user.embedding - (learning_rate * 0.15) * item.embedding
        else:
            raise ValueError("feedback must be one of: like, click, skip")

        user.history.append((item_id, feedback))

    def simulate_feedback_loop(self, user_id: int, rounds: int = 15, top_k: int = 5):
        positive_scores = []
        negative_scores = []
        clicks = 0
        impressions = 0

        for round_num in range(1, rounds + 1):
            recs = self.recommend(user_id=user_id, top_k=top_k)

            top_item_id = int(recs.iloc[0]["item_id"])
            top_title = recs.iloc[0]["title"]
            top_category = recs.iloc[0]["category"]
            top_score = float(recs.iloc[0]["adjusted_score"])

            feedback = self.sample_feedback(top_score)

            if feedback in {"like", "click"}:
                clicks += 1
                positive_scores.append(top_score)
            else:
                negative_scores.append(top_score)

            impressions += 1
            self.update_user_profile(user_id, top_item_id, feedback)

            avg_pos = np.mean(positive_scores) if positive_scores else 0.0
            avg_neg = np.mean(negative_scores) if negative_scores else 0.0
            ctr_proxy = clicks / impressions if impressions else 0.0

            self.metrics_history["avg_positive_score"].append(avg_pos)
            self.metrics_history["avg_negative_score"].append(avg_neg)
            self.metrics_history["ctr_proxy"].append(ctr_proxy)

            self.round_logs.append({
                "round": round_num,
                "item_id": top_item_id,
                "title": top_title,
                "category": top_category,
                "adjusted_score": top_score,
                "feedback": feedback,
                "ctr_proxy": ctr_proxy,
            })

    def save_metrics_plots(self, output_dir: str = "adaptive_outputs"):
        os.makedirs(output_dir, exist_ok=True)

        plt.figure(figsize=(8, 4))
        plt.plot(self.metrics_history["avg_positive_score"], marker="o")
        plt.title("Average Positive Recommendation Score Over Time")
        plt.xlabel("Round")
        plt.ylabel("Score")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/positive_score_trend.png")
        plt.close()

        plt.figure(figsize=(8, 4))
        plt.plot(self.metrics_history["ctr_proxy"], marker="o")
        plt.title("CTR Proxy Over Time")
        plt.xlabel("Round")
        plt.ylabel("CTR Proxy")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/ctr_proxy_trend.png")
        plt.close()

        if self.round_logs:
            round_df = pd.DataFrame(self.round_logs)
            category_counts = (
                round_df.groupby(["round", "category"])
                .size()
                .unstack(fill_value=0)
            )

            category_counts.plot(figsize=(9, 5), marker="o")
            plt.title("Recommended Category Shift Over Time")
            plt.xlabel("Round")
            plt.ylabel("Count of Selected Top Item")
            plt.tight_layout()
            plt.savefig(f"{output_dir}/category_shift_trend.png")
            plt.close()

    def export_user_history(self, user_id: int, output_dir: str = "adaptive_outputs"):
        os.makedirs(output_dir, exist_ok=True)
        user = self.users[user_id]

        rows = []
        for item_id, feedback in user.history:
            item = self.items[item_id]
            rows.append({
                "item_id": item_id,
                "title": item.title,
                "category": item.category,
                "feedback": feedback,
            })

        df = pd.DataFrame(rows)
        df.to_csv(f"{output_dir}/user_{user_id}_history.csv", index=False)
        return df

    def export_round_logs(self, output_dir: str = "adaptive_outputs"):
        os.makedirs(output_dir, exist_ok=True)
        df = pd.DataFrame(self.round_logs)
        df.to_csv(f"{output_dir}/round_logs.csv", index=False)
        return df


def create_demo_items(embedding_dim: int = 8):
    categories = {
        "AI": np.array([1.2, 1.0, 0.9, 0.8, 0.1, 0.0, 0.1, 0.2]),
        "Health": np.array([0.2, 0.3, 0.2, 0.1, 1.1, 1.2, 0.9, 0.8]),
        "Finance": np.array([0.8, 0.4, 0.3, 0.7, 0.2, 0.1, 1.1, 1.0]),
        "Education": np.array([0.7, 1.1, 1.0, 0.6, 0.5, 0.3, 0.2, 0.4]),
    }

    items = []
    item_id = 1
    for category, base_vec in categories.items():
        for i in range(5):
            emb = base_vec + np.random.normal(0, 0.15, embedding_dim)
            items.append((item_id, f"{category} Item {i+1}", category, emb))
            item_id += 1

    return items


def main():
    recommender = AdaptiveRecommender()

    for item_id, title, category, embedding in create_demo_items():
        recommender.add_item(item_id, title, category, embedding)

    recommender.add_user(101)

    print("Initial recommendations:\n")
    print(recommender.recommend(101).to_string(index=False))

    recommender.simulate_feedback_loop(101, rounds=15, top_k=5)

    print("\nFinal recommendations:\n")
    print(recommender.recommend(101).to_string(index=False))

    history_df = recommender.export_user_history(101)
    round_df = recommender.export_round_logs()
    recommender.save_metrics_plots()

    print("\nUser feedback history:\n")
    print(history_df.to_string(index=False))

    print("\nRound-by-round logs:\n")
    print(round_df.to_string(index=False))

    print("\nSaved files:")
    print("- adaptive_outputs/user_101_history.csv")
    print("- adaptive_outputs/round_logs.csv")
    print("- adaptive_outputs/positive_score_trend.png")
    print("- adaptive_outputs/ctr_proxy_trend.png")
    print("- adaptive_outputs/category_shift_trend.png")


if __name__ == "__main__":
    main()
