"""
Telegram-бот для автопостинга в канал о мебельной индустрии.
Стек: aiogram 3.x | APScheduler | Anthropic Claude | OpenAI DALL-E 3
"""

import asyncio
import logging
import os
import re
from io import BytesIO

import httpx
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BufferedInputFile, InputMediaPhoto
from anthropic import AsyncAnthropic
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from dotenv import load_dotenv
from openai import AsyncOpenAI

# ─── Загрузка переменных окружения ───────────────────────────────────────────
load_dotenv()

TELEGRAM_BOT_TOKEN: str = os.environ["TELEGRAM_BOT_TOKEN"]
CHANNEL_ID: str = os.environ["CHANNEL_ID"]           # например: @my_furniture_channel
ANTHROPIC_API_KEY: str = os.environ["ANTHROPIC_API_KEY"]
OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]

# Время публикации (МСК или серверное время — зависит от настроек сервера)
POST_HOUR: int = int(os.getenv("POST_HOUR", "10"))
POST_MINUTE: int = int(os.getenv("POST_MINUTE", "0"))

# ─── Логирование ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Клиенты API ─────────────────────────────────────────────────────────────
claude = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)


# ─── 1. Генерация текста поста через Claude ───────────────────────────────────

async def generate_post_text() -> str:
    """
    Запрашивает у Claude экспертный пост про мебельную индустрию.
    Возвращает готовый текст с источниками.
    """
    logger.info("Генерация текста поста через Claude...")

    prompt = """Напиши объёмный, экспертный пост для Telegram-канала о мебельной индустрии.

Требования:
- Длина: 800–1200 символов (оптимально для Telegram)
- Тема: выбери одну из: тренды дизайна, новые материалы и технологии, история известного мебельного бренда, устойчивое производство, эргономика
- Стиль: профессиональный, но живой и интересный; можно использовать эмодзи
- Структура: заголовок → основной текст → вывод/совет
- Источники: в конце поста добавь раздел «📚 Источники:» с 2–3 реальными ссылками на авторитетные ресурсы (Dezeen, Architectural Digest, IKEA Research, Furniture Today, Design Week и т.п.)

Пиши на русском языке. Не используй Markdown разметку — только чистый текст и эмодзи."""

    response = await claude.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1500,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text.strip()
    logger.info("Текст поста сгенерирован (%d символов)", len(text))
    return text


# ─── 2. Генерация промтов для изображений ────────────────────────────────────

async def generate_image_prompts(post_text: str) -> list[str]:
    """
    На основе текста поста создаёт 5 разных промтов для DALL-E 3.
    Каждый промт описывает отдельный визуальный аспект темы.
    """
    logger.info("Генерация промтов для изображений...")

    prompt = f"""На основе текста ниже придумай 5 разных промтов для генерации фотореалистичных изображений в DALL-E 3.

Текст поста:
{post_text}

Требования к промтам:
- Каждый промт на английском языке
- Каждый промт описывает РАЗНЫЙ визуальный аспект (разные ракурсы, детали, атмосфера)
- Стиль: "photorealistic, professional interior photography, high quality, 4K"
- Промты должны быть конкретными и детальными (минимум 20 слов каждый)
- НЕ включай текст, логотипы или людей на изображениях

Выдай ТОЛЬКО 5 промтов, каждый с новой строки, пронумерованных: 1. 2. 3. 4. 5."""

    response = await claude.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip()

    # Парсим пронумерованные строки
    prompts = []
    for line in raw.splitlines():
        line = line.strip()
        # Убираем нумерацию вида "1.", "1)", "1 -" и т.п.
        cleaned = re.sub(r"^\d+[\.\)\-]\s*", "", line)
        if cleaned:
            prompts.append(cleaned)

    # Берём ровно 5 промтов
    prompts = prompts[:5]

    # Если Claude вернул меньше — дополняем запасным промтом
    fallback = (
        "Elegant modern furniture showroom, luxury interior design, "
        "natural light, photorealistic, professional photography, 4K"
    )
    while len(prompts) < 5:
        prompts.append(fallback)

    logger.info("Сгенерировано %d промтов для изображений", len(prompts))
    return prompts


# ─── 3. Генерация одного изображения через DALL-E 3 ─────────────────────────

async def generate_single_image(prompt: str, index: int) -> bytes | None:
    """
    Генерирует одно изображение через DALL-E 3 и возвращает его байты.
    При ошибке возвращает None (бот не упадёт).
    """
    try:
        logger.info("Генерация изображения %d...", index + 1)
        response = await openai_client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1024x1024",
            quality="standard",
            n=1,
        )
        image_url = response.data[0].url

        # Скачиваем изображение
        async with httpx.AsyncClient(timeout=30) as client:
            img_response = await client.get(image_url)
            img_response.raise_for_status()
            image_bytes = img_response.content

        logger.info("Изображение %d успешно получено (%d байт)", index + 1, len(image_bytes))
        return image_bytes

    except Exception as e:
        logger.error("Ошибка генерации изображения %d: %s", index + 1, e)
        return None


# ─── 4. Генерация всех 5 изображений параллельно ─────────────────────────────

async def generate_images(prompts: list[str]) -> list[bytes]:
    """
    Генерирует все изображения параллельно.
    Пропускает упавшие — бот продолжит работу с оставшимися.
    """
    tasks = [generate_single_image(prompt, i) for i, prompt in enumerate(prompts)]
    results = await asyncio.gather(*tasks, return_exceptions=False)

    # Фильтруем None (неудачные генерации)
    images = [img for img in results if img is not None]
    logger.info("Успешно сгенерировано %d из %d изображений", len(images), len(prompts))
    return images


# ─── 5. Публикация поста в канал ─────────────────────────────────────────────

async def publish_post(bot: Bot) -> None:
    """
    Главная функция: генерирует контент и публикует пост в канал.
    Запускается по расписанию каждый день в POST_HOUR:POST_MINUTE.
    """
    logger.info("=== Начало генерации ежедневного поста ===")

    try:
        # Шаг 1: текст
        post_text = await generate_post_text()

        # Шаг 2: промты для картинок
        image_prompts = await generate_image_prompts(post_text)

        # Шаг 3: картинки
        images = await generate_images(image_prompts)

        if not images:
            # Если ни одно изображение не сгенерировалось — публикуем только текст
            logger.warning("Изображения недоступны. Публикуем только текст.")
            await bot.send_message(
                chat_id=CHANNEL_ID,
                text=post_text,
            )
            logger.info("Пост (только текст) опубликован.")
            return

        # Шаг 4: формируем медиагруппу
        # Caption (подпись) прикрепляем к ПЕРВОМУ фото — Telegram так работает
        # Ограничение Telegram: caption до 1024 символов
        caption = post_text[:1024]

        media_group: list[InputMediaPhoto] = []
        for idx, img_bytes in enumerate(images):
            file = BufferedInputFile(
                file=img_bytes,
                filename=f"furniture_{idx + 1}.png",
            )
            if idx == 0:
                media_group.append(InputMediaPhoto(media=file, caption=caption))
            else:
                media_group.append(InputMediaPhoto(media=file))

        # Шаг 5: отправляем медиагруппу
        await bot.send_media_group(
            chat_id=CHANNEL_ID,
            media=media_group,
        )

        logger.info(
            "=== Пост успешно опубликован: %d фото, %d символов ===",
            len(images),
            len(post_text),
        )

    except Exception as e:
        logger.error("Критическая ошибка при публикации поста: %s", e, exc_info=True)


# ─── 6. Точка входа ───────────────────────────────────────────────────────────

async def main() -> None:
    """Инициализация бота, планировщика и запуск polling."""

    bot = Bot(
        token=TELEGRAM_BOT_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()

    # Планировщик задач
    scheduler = AsyncIOScheduler(timezone="Europe/Moscow")
    scheduler.add_job(
        publish_post,
        trigger="cron",
        hour=POST_HOUR,
        minute=POST_MINUTE,
        kwargs={"bot": bot},
    )
    scheduler.start()
    logger.info(
        "Планировщик запущен. Публикация каждый день в %02d:%02d МСК",
        POST_HOUR,
        POST_MINUTE,
    )

    # Тестовая публикация при старте (опционально — закомментируй если не нужно)
    # logger.info("Запуск тестовой публикации...")
    # await publish_post(bot)

    logger.info("Бот запущен. Ожидание расписания...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
