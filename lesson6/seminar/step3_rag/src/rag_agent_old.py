import json
import base64
import logging
from typing import Any, Dict
from step2_function_calling.src.pose_agent import PoseAgent
from step3_rag.src.pose_retriever import PoseRetriever

# === Настройка логирования ===
logging.basicConfig(
    level=logging.INFO,  # уровень: INFO → видно важные шаги
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("RAG_Agent")


class RagAgent:
    """
    🧠 RAG Agent = Retrieval + Generation

    Агент объединяет:
    1️⃣ PoseRetriever — ищет подходящие позы в базе (по смыслу).
    2️⃣ PoseAgent — создаёт анимацию (через LLM + Pose API).

    Итог: принимает запрос (например, "танец макарена"), извлекает позы и
    создаёт GIF-анимацию, визуализирующую движение.
    """

    def __init__(self, retriever: PoseRetriever, pose_agent: PoseAgent):
        self.retriever = retriever
        self.pose_agent = pose_agent

    def chat(self, query: str, top_k=None) -> Dict[str, Any]:
        """Основной метод работы RAG-агента"""
        logger.info(f"🔍 Получен запрос: '{query}'")

        # 1️⃣ Извлекаем позы из базы
        logger.info(f"📂 Извлекаем топ-{top_k} релевантных поз...")
        retrieved_poses = self.retriever.retrieve(query, top_k=top_k)

        if not retrieved_poses:
            logger.warning("⚠️ Не найдено релевантных поз!")
            return {"error": "Не удалось найти подходящие позы."}

        logger.info(f"✅ Найдено поз: {len(retrieved_poses)}")

        # 2️⃣ Формируем контекст для LLM
        context = "\n".join([
            f"Описание позы: {pose['description']}\nКоординаты: {pose['pose']}\n"
            for pose in retrieved_poses
        ])
        logger.debug(f"📘 Контекст:\n{context}")

        # 3️⃣ Системное сообщение (на русском)
        system_prompt = (
            "Ты — помощник-аниматор, который создает анимации на основе описаний поз. "
            "Отвечай на русском языке. "
            "Используй найденные позы, чтобы сгенерировать анимацию, отражающую суть запроса пользователя."
        )

        # 4️⃣ Промпт пользователя
        user_prompt = f"""
Вот несколько поз, которые можно использовать:
{context}

Создай анимацию для запроса: "{query}".
"""

        # 🧩 Объединяем system + user в один текст
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        logger.info("🧠 Отправляем промпт в PoseAgent...")

        # 5️⃣ Передаём в PoseAgent как обычную строку
        result = self.pose_agent.chat(full_prompt)
        logger.info("✅ Ответ получен от PoseAgent.")

        # 6️⃣ Проверяем, есть ли анимация
        animation_data = result.get("animation") or result.get("image")
        if animation_data:
            try:
                gif_path = f"{query.replace(' ', '_')}.gif"
                with open(gif_path, "wb") as f:
                    f.write(base64.b64decode(animation_data))
                logger.info(f"💃 Анимация сохранена как {gif_path}")
            except Exception as e:
                logger.error(f"⚠️ Ошибка при сохранении GIF: {e}")
        else:
            logger.warning("⚠️ Анимация не была сгенерирована моделью.")

        # 7️⃣ Возвращаем итоговый результат
        return {
            "query": query,
            "retrieved_poses": retrieved_poses,
            "result": result,
        }


# 🚀 Пример ручного запуска
if __name__ == "__main__":
    retriever = PoseRetriever(
        "/Users/alexanderkostromin/Desktop/mlops2025/lesson6/seminar/step3_rag/poses_database.json"
    )
    pose_agent = PoseAgent()
    rag_agent = RagAgent(retriever, pose_agent)

    logger.info("🚀 Запуск RAG-агента...")
    response = rag_agent.chat("танец макарена", top_k=5)
    logger.info("🎬 Работа завершена.")

    print(json.dumps(response, ensure_ascii=False, indent=2))