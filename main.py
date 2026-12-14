"""
main.py — основа самообучающегося Discord-бота.

Возможности:
  1. Загрузка конфигурации из .env (DISCORD_TOKEN, GITHUB_TOKEN, GITHUB_REPO).
  2. discord.ext.commands.Bot с intents.all() и динамической загрузкой когов
     из папки cogs/ (бот может сам создавать там файлы и подгружать их
     без перезапуска через команды load/reload/unload или hot_reload).
  3. Логирование каждого сообщения (не от ботов) в memory/chat_history.txt
     в формате: [Дата Время] [Канал] Автор: Текст
  4. Каждые 10 новых сообщений файл memory/chat_history.txt коммитится
     и пушится в приватный репозиторий GitHub через PyGithub (API, без git CLI).
  5. Тестовая команда !ping.

Запуск:
    python main.py
"""

import asyncio
import datetime
import importlib
import logging
import pathlib
import traceback

import discord
from discord.ext import commands
from dotenv import load_dotenv
import os

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

load_dotenv()  # читает переменные из файла .env

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_REPO = os.getenv("GITHUB_REPO")  # формат: "owner/repo_name"

BASE_DIR = pathlib.Path(__file__).parent.resolve()
COGS_DIR = BASE_DIR / "cogs"
MEMORY_DIR = BASE_DIR / "memory"
CHAT_LOG_PATH = MEMORY_DIR / "chat_history.txt"

MESSAGES_PER_COMMIT = 10  # каждые N сообщений — коммит в GitHub

if not DISCORD_TOKEN:
    raise RuntimeError(
        "DISCORD_TOKEN не найден. Создайте файл .env с переменной DISCORD_TOKEN."
    )

# Готовим рабочие папки, если их ещё нет
COGS_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_DIR.mkdir(parents=True, exist_ok=True)
if not CHAT_LOG_PATH.exists():
    CHAT_LOG_PATH.touch()

# ---------------------------------------------------------------------------
# Логирование
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("bot")

# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------

intents = discord.Intents.all()

bot = commands.Bot(
    command_prefix="!",
    intents=intents,
    help_command=commands.DefaultHelpCommand(),
)

# Счётчик сообщений с момента последнего коммита в GitHub
_message_counter = 0


# ---------------------------------------------------------------------------
# Динамическая загрузка когов (cogs/)
# ---------------------------------------------------------------------------

def get_cog_modules() -> list[str]:
    """Список модулей вида 'cogs.<имя_файла>' из папки cogs/."""
    modules = []
    for file in COGS_DIR.glob("*.py"):
        if file.name.startswith("_"):
            continue  # служебные файлы пропускаем
        modules.append(f"cogs.{file.stem}")
    return modules


async def load_all_cogs() -> None:
    """Загружаем все коги при старте (или перезагружаем уже загруженные)."""
    for extension in get_cog_modules():
        try:
            await bot.load_extension(extension)
            log.info("Загружен cog: %s", extension)
        except commands.ExtensionAlreadyLoaded:
            try:
                await bot.reload_extension(extension)
                log.info("Перезагружен cog: %s", extension)
            except Exception:
                log.exception("Не удалось перезагрузить cog: %s", extension)
        except Exception:
            log.error("Ошибка загрузки cog %s:\n%s", extension, traceback.format_exc())


@bot.tree.command(name="cogs", description="Показать список загруженных когов (только владелец).")
async def slash_cogs(interaction: discord.Interaction):
    if not await bot.is_owner(interaction.user):
        await interaction.response.send_message("⛔ Только для владельца бота.", ephemeral=True)
        return
    exts = "\n".join(f"• `{name}`" for name in bot.extensions) or "нет"
    await interaction.response.send_message(f"Загруженные коги:\n{exts}")


# ---------------------------------------------------------------------------
# GitHub-синхронизация (PyGithub, commit+push через API, без локального git)
# ---------------------------------------------------------------------------

_github_lock = asyncio.Lock()


def _github_commit_sync() -> bool:
    """
    Синхронно (в отдельном потоке) отправляет chat_history.txt в GitHub.
    Возвращает True при успехе.
    """
    from github import Github, InputGitAuthor  # импорт здесь, чтобы бот жил без PyGithub

    g = Github(GITHUB_TOKEN)
    repo = g.get_repo(GITHUB_REPO)

    content_bytes = CHAT_LOG_PATH.read_bytes()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"Auto-sync chat history ({timestamp})"
    author = InputGitAuthor("chat-bot", "chat-bot@users.noreply.github.com")

    try:
        # Файл уже существует — берём его sha для обновления
        existing = repo.get_contents("memory/chat_history.txt")
        repo.update_file(
            path="memory/chat_history.txt",
            message=message,
            content=content_bytes,
            sha=existing.sha,
            author=author,
        )
    except Exception:
        # Файла нет — создаём новый
        repo.create_file(
            path="memory/chat_history.txt",
            message=message,
            content=content_bytes,
            author=author,
        )
    return True


async def sync_to_github() -> None:
    """Обёртка: гоняем блокирующий вызов PyGithub в executor, под локом."""
    global _message_counter
    _message_counter = 0  # сбрасываем счётчик сразу, чтобы не задублировать push

    if not GITHUB_TOKEN or not GITHUB_REPO:
        log.warning("GITHUB_TOKEN / GITHUB_REPO не заданы — пропуск синхронизации.")
        return

    async with _github_lock:
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _github_commit_sync)
            log.info("chat_history.txt успешно отправлен в GitHub (%s).", GITHUB_REPO)
        except Exception:
            log.exception("Ошибка синхронизации с GitHub:")


# ---------------------------------------------------------------------------
# События
# ---------------------------------------------------------------------------

@bot.event
async def on_ready():
    log.info("Бот запущен как %s (id=%s)", bot.user, bot.user.id)
    await load_all_cogs()
    await bot.change_presence(
        activity=discord.Game(name="!ping | самообучаюсь...")
    )


@bot.event
async def on_message(message: discord.Message):
    # Сначала обрабатываем команды (иначе !ping не сработает)
    if message.author.bot:
        return  # игнорируем ботов полностью

    # --- Логирование сообщения ---
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    channel_name = getattr(message.channel, "name", str(message.channel))
    line = f"[{timestamp}] [{channel_name}] {message.author}: {message.content}\n"
    try:
        with open(CHAT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        log.exception("Не удалось записать в chat_history.txt")

    # --- Счётчик для GitHub ---
    global _message_counter
    _message_counter += 1
    if _message_counter >= MESSAGES_PER_COMMIT:
        await sync_to_github()

    await bot.process_commands(message)


# ---------------------------------------------------------------------------
# Команды управления когами (динамическая загрузка без перезапуска)
# ---------------------------------------------------------------------------

@bot.command(name="load")
@commands.is_owner()
async def cmd_load(ctx, cog_name: str):
    """Загрузить новый cog: !load cogs.my_new_cog (или просто !load my_new_cog)."""
    if not cog_name.startswith("cogs."):
        cog_name = f"cogs.{cog_name}"
    try:
        await bot.load_extension(cog_name)
        await ctx.send(f"✅ Cog `{cog_name}` загружен.")
    except Exception as e:
        await ctx.send(f"❌ Ошибка: `{e}`")


@bot.command(name="unload")
@commands.is_owner()
async def cmd_unload(ctx, cog_name: str):
    """Выгрузить cog: !unload cogs.my_cog."""
    if not cog_name.startswith("cogs."):
        cog_name = f"cogs.{cog_name}"
    try:
        await bot.unload_extension(cog_name)
        await ctx.send(f"✅ Cog `{cog_name}` выгружен.")
    except Exception as e:
        await ctx.send(f"❌ Ошибка: `{e}`")


@bot.command(name="reload")
@commands.is_owner()
async def cmd_reload(ctx, cog_name: str):
    """Перезагрузить cog: !reload cogs.my_cog."""
    if not cog_name.startswith("cogs."):
        cog_name = f"cogs.{cog_name}"
    try:
        # Если ещё не загружен — загружаем, иначе перезагружаем
        if cog_name in bot.extensions:
            importlib.invalidate_caches()
            await bot.reload_extension(cog_name)
        else:
            await bot.load_extension(cog_name)
        await ctx.send(f"✅ Cog `{cog_name}` перезагружен.")
    except Exception as e:
        await ctx.send(f"❌ Ошибка: `{e}`")


@bot.command(name="hot_reload")
@commands.is_owner()
async def cmd_hot_reload(ctx):
    """Пересканировать папку cogs/ и подгрузить все новые/изменённые коги."""
    importlib.invalidate_caches()
    before = set(bot.extensions.keys())
    await load_all_cogs()
    after = set(bot.extensions.keys())
    new = after - before
    await ctx.send(
        f"✅ Hot-reload выполнен. Новые коги: {', '.join(new) if new else 'нет'}"
    )


# ---------------------------------------------------------------------------
# Тестовая команда
# ---------------------------------------------------------------------------

@bot.command(name="ping")
async def cmd_ping(ctx):
    """Проверка, что бот жив."""
    latency_ms = round(bot.latency * 1000)
    await ctx.send(f"🏓 Pong! Латентность: **{latency_ms} ms**. Бот жив и здоров.")


# ---------------------------------------------------------------------------
# Запуск
# ---------------------------------------------------------------------------

def main():
    bot.run(DISCORD_TOKEN, log_handler=None)  # log_handler=None — используем свой logging


if __name__ == "__main__":
    main()
