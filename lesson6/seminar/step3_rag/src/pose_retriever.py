import json
from typing import List, Dict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PoseRetriever:
    """
    Класс для поиска наиболее подходящих поз.
    """

    def __init__(self, database_path: str):
        with open(database_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        self.descriptions = [p["description"] for p in self.data]

        self.vectorizer = TfidfVectorizer(stop_words=None)
        self.vectors = self.vectorizer.fit_transform(self.descriptions)

    def retrieve(self, query: str, top_k: int = 5):
        """
        Возвращает k подходящих поз.

        Args:
            query (str): текст пользователя. 
            top_k (int, optional): Количество поз для возврата. По умолчанию 5.

        Returns:
            List[Dict]: Список словарей с ифнормацией о подходящих позах. 
        """
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.vectors)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_poses = [self.data[i] for i in top_indices]

        return top_poses


if __name__ == "__main__":
    retriever = PoseRetriever(
        database_path="/Users/alexanderkostromin/Desktop/mlops2025/lesson6/seminar/step3_rag/poses_database.json"
    )
    poses = retriever.retrieve("танец макарена", top_k=5)
    for p in poses:
        print(p["description"])
