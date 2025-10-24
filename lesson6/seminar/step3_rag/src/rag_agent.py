import json
import base64
import logging
from typing import Any, Dict
from pose_agent import PoseAgent
from pose_retriever import PoseRetriever

# from step2_function_calling.src.pose_agent import PoseAgent
# from step3_rag.src.pose_retriever import PoseRetriever


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("RAG_Agent")


class RagAgent:
    """
    Rag-агент для генерации GIF-изображений танцующего человечка.
    """
    def __init__(self, retriever: PoseRetriever, pose_agent: PoseAgent):
        self.retriever = retriever
        self.pose_agent = pose_agent

    def chat(self, query: str, top_k=None) -> Dict[str, Any]:
        logger.info(f"Получен запрос: '{query}'")

        logger.info(f"Извлекаем топ-{top_k} релевантных поз")
        retrieved_poses = self.retriever.retrieve(query, top_k=top_k)

        if not retrieved_poses:
            logger.warning("Не найдено релевантных поз")
            return {"error": "Не удалось найти подходящие позы."}

        logger.info(f"Найдено поз: {len(retrieved_poses)}")

        context = "\n".join([
            f"Описание позы: {pose['description']}\nКоординаты: {pose['pose']}\n"
            for pose in retrieved_poses
        ])
        logger.debug(f"📘 Контекст:\n{context}")

        system_prompt = (
            "Ты — помощник-аниматор, который создает анимации на основе описаний поз."
            "Отвечай на русском языке."
            "Используй найденные позы, чтобы сгенерировать анимацию, отражающую суть запроса пользователя."
        )

        user_prompt = f"""
        Вот несколько поз, которые можно использовать:
        {context}

        Создай анимацию для запроса: "{query}".
        """

        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        logger.info("Отправка промпта в PoseAgent")

        result = self.pose_agent.chat(full_prompt)
        logger.info("Ответ получен от PoseAgent.")

        animation_data = result.get("animation") or result.get("image")
        gif_path = None
        if animation_data:
            try:
                gif_path = f"{query.replace(' ', '_')}.gif"
                with open(gif_path, "wb") as f:
                    f.write(base64.b64decode(animation_data))
                logger.info(f"Анимация сохранена как {gif_path}")
            except Exception as e:
                logger.error(f"Ошибка при сохранении анимации: {e}")

        actions_sequence = []
        for pose in retrieved_poses:
            actions_sequence.append(pose["description"])

        final_result = {
            "query": query,
            "retrieved_poses": retrieved_poses,
            "actions_sequence": actions_sequence,
            "gif_path": gif_path,
        }

        return final_result


if __name__ == "__main__":
    retriever = PoseRetriever(
        "/Users/alexanderkostromin/Desktop/mlops2025/lesson6/seminar/step3_rag/poses_database.json"
    )
    pose_agent = PoseAgent()
    rag_agent = RagAgent(retriever, pose_agent)

    logger.info("Запуск RAG-агента")
    response = rag_agent.chat("танец макарена", top_k=10)
    logger.info("RAG-агент завершил свою работу")
