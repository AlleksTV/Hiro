"""
cogs/reader.py — ког «Reader» для Discord-бота Hiro.

Умеет по команде !read прочитать историю ЛЮБОГО текстового канала сервера
и сразу же на ней научиться:

    !read <channel_query> <limit>
    Примеры:
        !read основной 100
        !read #флуд 50
        !read <#123456789012345678> 200

Что происходит:
  1. Канал ищется среди ctx.guild.text_channels по упоминанию (<#id>), id,
     точному совпадению имени или частичному вхождению без учёта регистра.
  2. limit ограничивается сверху MAX_LIMIT (500) сообщений соображениями безопасности.
  3. История собирается channel.history(limit=...), переворачивается в
     хронологический порядок (от старых к новым) и форматируется строками
     [Дата Время] [Канал] Автор: Текст (сообщения самого бота пропускаются).
  4. Собранные сообщения дописываются в memory/chat_history.txt.
  5. Диалог отправляется в AsyncOpenAI (base_url="https://chutes.ai",
     модель "Qwen/Qwen4-35B-A3B-TEE", ключ CHUTES_API_KEY) — модель анализирует
     переписку и дополняет memory/user_profiles.json (факты о людях) и
     memory/server_slang.json (мемы, клички, игры, стиль общения).
  6. Бот отвечает в стиле Hiro: коротко, с маленькой буквы, без точки в конце.

Загрузка: main.py подхватывает ког автоматически (динамический загрузчик когов)
либо вручную: !load reader

.env должен содержать:
    CHUTES_API_KEY=ваш_ключ_chutes
"""

import asyncio
import datetime
import json
import logging
import os
import pathlib
import re

import discord
from discord.ext import commands
from openai import AsyncOpenAI

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

log = logging.getLogger("bot.reader")

BASE_DIR = pathlib.Path(__file__).parent.parent.resolve()
MEMORY_DIR = BASE_DIR / "memory"
CHAT_LOG_PATH = MEMORY_DIR / "chat_history.txt"
PROFILES_PATH = MEMORY_DIR / "user_profiles.json"
SLANG_PATH = MEMORY_DIR / "server_slang.json"

MAX_LIMIT = 500                 # жёсткий потолок количества читаемых сообщений
DEFAULT_LIMIT = 50              # если лимит не указан / не распознан
ANALYSIS_CHUNK_CHARS = 12000    # сколько символов диалога максимум отдаём модели
MAX_MEMORY_JSON_CHARS = 4000    # сколько символов текущей памяти показываем модели (не всё сразу)
MAX_RESPONSE_LEN = 1800         # Discord-лимит 2000, берём с запасом
LEARN_MAX_TOKENS = 3500         # чтобы JSON не обрезался посреди массива
LEARN_TIMEOUT = 120             # секунд на один запрос к Chutes
LEARN_ATTEMPTS = 2              # попытки, если модель вернула мусор/обрезанный JSON

CHUTES_BASE_URL = "https://llm.chutes.ai/v1"
CHUTES_MODEL = "dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-TEE"

EMPTY_SLANG = {"memes": [], "nicknames": {}, "topics": [], "games": [], "problems": []}

# Локи разделяем с brain-когом, чтобы не писать в файлы одновременно с ним.
try:
    from cogs.brain import _profiles_lock, _slang_lock
except Exception:  # pragma: no cover — brain может быть ещё не загружен
    _profiles_lock = asyncio.Lock()
    _slang_lock = asyncio.Lock()

MENTION_CHANNEL_RE = re.compile(r"^<#(\d+)>$")


# ---------------------------------------------------------------------------
# Работа с памятью (дублируем минимум логики, чтобы ког был самодостаточным)
# ---------------------------------------------------------------------------

def _ensure_memory_files() -> None:
    """Гарантирует существование папки memory/, chat_history.txt и JSON-файлов."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    if not CHAT_LOG_PATH.exists():
        CHAT_LOG_PATH.touch()
    if not PROFILES_PATH.exists():
        PROFILES_PATH.write_text("{}", encoding="utf-8")
    if not SLANG_PATH.exists():
        SLANG_PATH.write_text(
            json.dumps(EMPTY_SLANG, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _load_json_dict(path: pathlib.Path, default: dict) -> dict:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw else default
        return data if isinstance(data, dict) else default
    except (OSError, json.JSONDecodeError):
        log.exception("Не удалось прочитать %s, начинаю с пустого", path.name)
        return default


def load_profiles() -> dict:
    return _load_json_dict(PROFILES_PATH, {})


def save_profiles(profiles: dict) -> None:
    """Атомарно сохраняет профили людей на диск."""
    _ensure_memory_files()
    tmp = PROFILES_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(PROFILES_PATH)
    log.info("Профили пользователей сохранены в %s (%d записей)", PROFILES_PATH.name, len(profiles))


def load_slang() -> dict:
    return _load_json_dict(SLANG_PATH, dict(EMPTY_SLANG))


def save_slang(slang: dict) -> None:
    """Атомарно сохраняет сленг/мемы сервера на диск."""
    _ensure_memory_files()
    tmp = SLANG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(slang, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SLANG_PATH)
    log.info("Сленг и мемы сервера сохранены в %s", SLANG_PATH.name)


def append_to_chat_log(lines: list[str]) -> None:
    """Дописывает собранные строки истории в конец memory/chat_history.txt."""
    _ensure_memory_files()
    with open(CHAT_LOG_PATH, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    log.info("В chat_history.txt дописано %d строк.", len(lines))


def _github_push_file_sync(rel_path: str) -> bool:
    """
    Блокирующий пуш одного файла в GITHUB_REPO через GitHub API (без git CLI).
    Точно так же, как это делает brain-ког; используется как fallback.
    """
    from github import Github, InputGitAuthor

    token = os.getenv("GITHUB_TOKEN")
    repo_name = os.getenv("GITHUB_REPO")
    if not token or not repo_name:
        raise RuntimeError("GITHUB_TOKEN / GITHUB_REPO не заданы в .env")

    abs_path = BASE_DIR / rel_path
    content_bytes = abs_path.read_bytes()

    g = Github(token)
    repo = g.get_repo(repo_name)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"Auto-sync {rel_path} ({timestamp})"
    author = InputGitAuthor("reader-cog", "reader-cog@users.noreply.github.com")

    try:
        existing = repo.get_contents(rel_path)
        repo.update_file(
            path=rel_path,
            message=message,
            content=content_bytes,
            sha=existing.sha,
            author=author,
        )
    except Exception:
        repo.create_file(
            path=rel_path,
            message=message,
            content=content_bytes,
            author=author,
        )
    return True


def parse_json_object(raw: str) -> dict | None:
    """Вытаскивает JSON-объект из ответа модели (терпимо к ```json ... ``` и мусору)."""
    candidates = [raw]
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    for text in candidates:
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------
# Cog «Reader»
# ---------------------------------------------------------------------------

class Reader(commands.Cog):
    """Читает историю любого текстового канала по !read и сразу учится на ней."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        api_key = os.getenv("CHUTES_API_KEY")
        if not api_key:
            log.warning("CHUTES_API_KEY не найден в .env — обучение на истории работать не будет.")
        self.client = AsyncOpenAI(base_url=CHUTES_BASE_URL, api_key=api_key or "empty")
        self.model = CHUTES_MODEL
        _ensure_memory_files()
        log.info("Cog 'reader' инициализирован (модель: %s, база: %s)", self.model, CHUTES_BASE_URL)

    # ------------------------------------------------------------------
    # Поиск канала
    # ------------------------------------------------------------------

    def find_channel(self, ctx: commands.Context, raw_query: str) -> tuple[discord.TextChannel | None, str]:
        """
        Возвращает (канал, человекочитаемое имя для ответа).
        Порядок поиска: упоминание <#id> → id → точное имя → частичное вхождение.
        """
        guild = ctx.guild
        if guild is None:
            return None, ""

        channels: list[discord.TextChannel] = list(guild.text_channels)
        query = raw_query.strip()

        # 1. Упоминание вида <#123456789>
        m = MENTION_CHANNEL_RE.match(query)
        if m:
            chan = guild.get_channel(int(m.group(1)))
            if isinstance(chan, discord.TextChannel):
                return chan, f"#{chan.name}"

        # 2. Просто числовой id канала
        if query.isdigit():
            chan = guild.get_channel(int(query))
            if isinstance(chan, discord.TextChannel):
                return chan, f"#{chan.name}"

        # 3. Имя (снимаем ведущий # и переводим в нижний регистр)
        name = query.lstrip("#").lower()
        if not name:
            return None, ""

        # точное совпадение имени
        for chan in channels:
            if chan.name.lower() == name:
                return chan, f"#{chan.name}"

        # частичное вхождение без учёта регистра
        contains = [chan for chan in channels if name in chan.name.lower()]
        if len(contains) == 1:
            return contains[0], f"#{contains[0].name}"
        if len(contains) > 1:
            # самый «близкий» — с самым коротким именем (минимум лишних символов)
            best = min(contains, key=lambda c: len(c.name))
            return best, f"#{best.name}"

        return None, ""

    # ------------------------------------------------------------------
    # Сбор истории канала
    # ------------------------------------------------------------------

    async def collect_history(self, channel: discord.TextChannel, limit: int) -> list[str]:
        """
        Собирает историю канала и возвращает список строк лога в хронологическом
        порядке (старые → новые) в формате: [Дата Время] [Канал] Автор: Текст.
        Сообщения самого бота пропускаются.
        """
        messages = [m async for m in channel.history(limit=limit)]
        messages.reverse()  # history отдаёт новые→старые, разворачиваем к старым→новым

        lines: list[str] = []
        for msg in messages:
            if msg.author == self.user_or_bot(channel):
                continue
            if msg.author.bot:
                continue
            ts = (msg.created_at).astimezone().strftime("%Y-%m-%d %H:%M:%S")
            author = msg.author.display_name if hasattr(msg.author, "display_name") else str(msg.author)
            text = (msg.content or "").strip().replace("\n", " ")
            if not text:
                # у сообщений только с вложениями/стикерами текста нет — скипаем
                continue
            lines.append(f"[{ts}] [{channel.name}] {author}: {text}")
        return lines

    def user_or_bot(self, channel: discord.TextChannel) -> discord.abc.User:
        """Аккаунт самого бота (для фильтрации его собственных сообщений)."""
        return self.bot.user or channel.guild.me

    # ------------------------------------------------------------------
    # Обучение через Chutes API
    # ------------------------------------------------------------------

    @staticmethod
    def _memory_snapshot(data: dict, limit: int) -> str:
        """Компактная (не indent) версия памяти для промпта — чтобы не раздувать контекст."""
        text = json.dumps(data, ensure_ascii=False)
        if len(text) > limit:
            text = text[:limit] + "...(обрезано)"
        return text

    @staticmethod
    def _dedup_append(old_list: list, add: list, cap: int) -> list:
        """Добавляет новые строки без дублей (в т.ч. внутри самого add), с потолком."""
        result = [x for x in old_list if isinstance(x, str)]
        for item in add:
            if isinstance(item, str) and item.strip() and item not in result:
                result.append(item)
        return result[-cap:]

    async def learn_from_dialog(self, lines: list[str]) -> bool:
        """
        Отправляет собранный диалог + компактный слепок текущей памяти в Qwen (Chutes),
        получает НОВЫЕ наблюдения (дельту) profiles/slang и объединяет их с существующими
        файлами побуквенно. Возвращает True, если память реально изменилась.

        Ключевой момент: модель возвращает только то, что узнала из этой истории,
        а не пересобирает всю память целиком — так старые записи не теряются,
        а новые гарантированно попадают в файлы даже при пустой старой памяти.
        """
        old_profiles = load_profiles()
        old_slang = load_slang()

        dialog = "\n".join(lines)
        if len(dialog) > ANALYSIS_CHUNK_CHARS:
            dialog = dialog[-ANALYSIS_CHUNK_CHARS:]  # берём более свежий хвост

        authors = sorted({line.split("] ", 2)[-1].split(": ", 1)[0] for line in lines})[:40]

        prompt = (
            "Ты — модуль долговременной памяти Discord-сервера. Тебе дают историю переписки канала, "
            "которую бот видит впервые. Твоя задача — вытащить из неё ВСЁ полезное: имена людей, их "
            "факты, привычки, клички, локальные мемы, игры, темы и стиль общения.\n\n"
            "Формат строк истории: [Дата Время] [Канал] Автор: Текст\n\n"
            f"АВТОРЫ В ЭТОЙ ИСТОРИИ: {', '.join(authors)}\n\n"
            "КРАТКИЙ СПИСОК ТОГО, ЧТО УЖЕ ЗНАЕМ (для дедупликации, НЕ для копирования):\n"
            f"profiles: {self._memory_snapshot(old_profiles, MAX_MEMORY_JSON_CHARS)}\n"
            f"slang: {self._memory_snapshot(old_slang, MAX_MEMORY_JSON_CHARS)}\n\n"
            "ИСТОРИЯ КАНАЛА:\n" + dialog + "\n\n"
            "Верни ТОЛЬКО валидный JSON без markdown и пояснений — только НОВЫЕ сведения "
            "из этой истории (то, чего нет в списке выше). Ровно вида:\n"
            "{\n"
            '  "profiles": {\n'
            '    "Автор": {\n'
            '      "facts": ["новые устойчивые факты о человеке"],\n'
            '      "habits": ["новые привычки, интересы, любимые темы"],\n'
            '      "jokes": ["его коронные шутки, внутренние ссылки"],\n'
            '      "notes": "краткое общее впечатление"\n'
            "    }\n"
            "  },\n"
            '  "slang": {\n'
            '    "memes": ["новые локальные мемы и шутки сервера"],\n'
            '    "nicknames": {"РеальноеИмя": "как его зовут в чате"},\n'
            '    "topics": ["темы, обсуждаемые в этой истории"],\n'
            '    "games": ["во что играют (roblox, нулскапе и т.п.)"],\n'
            '    "style": ["особенности стиля общения на канале"]\n'
            "  }\n"
            "}\n\n"
            "Правила:\n"
            "- Пустые массивы/поля просто опускай; если новых сведений совсем нет — верни {\"profiles\": {}, \"slang\": {}}.\n"
            "- НИЧЕГО ИЗ СТАРОЙ ПАМЯТИ не копируй — только новое из истории.\n"
            "- Ключи профилей — авторы точно как в истории.\n"
            "- Вытаскивай именно ЛОКАЛЬНЫЕ шутки, клички и сленг этого сервера, а не общеизвестные мемы.\n"
            "- В историях много игрового/off-topic мусора — фильтруй, но людей и их темы запоминай охотно.\n"
            "- Массивы не длиннее 8 пунктов, строки краткие."
        )

        log.info("Отправляю %d строк истории в %s для обучения...", len(lines), self.model)
        data = None
        for attempt in range(1, LEARN_ATTEMPTS + 1):
            try:
                response = await asyncio.wait_for(
                    self.client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {
                                "role": "system",
                                "content": "Ты аккуратный модуль памяти. Отвечаешь строго валидным JSON.",
                            },
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=LEARN_MAX_TOKENS,
                        temperature=0.4,
                    ),
                    timeout=LEARN_TIMEOUT,
                )
                raw = (response.choices[0].message.content or "").strip()
            except asyncio.TimeoutError:
                log.warning("Chutes API не ответил за %d с (попытка %d).", LEARN_TIMEOUT, attempt)
                continue
            except Exception:
                log.exception("Chutes API не ответил во время обучения на истории (попытка %d):", attempt)
                continue

            data = parse_json_object(raw)
            if data is not None:
                break
            log.warning("Модель вернула невалидный/обрезанный JSON (попытка %d), повторяю...", attempt)

        if data is None:
            log.warning("Не удалось получить валидный JSON от модели — память не обновлена.")
            return False

        new_profiles = data.get("profiles")
        new_slang = data.get("slang")
        changed = False

        # --- профили: побуквенное объединение дельты со старыми (старое не теряется) ---
        if isinstance(new_profiles, dict) and new_profiles:
            merged_profiles = dict(old_profiles)
            for name, delta in new_profiles.items():
                if not isinstance(delta, dict):
                    continue
                base = dict(merged_profiles.get(name, {}))
                for key in ("facts", "habits", "jokes"):
                    add = delta.get(key)
                    if isinstance(add, list) and add:
                        base[key] = self._dedup_append(base.get(key, []), add, 10)
                notes = delta.get("notes")
                if isinstance(notes, str) and notes.strip():
                    base["notes"] = notes.strip()
                if base:
                    merged_profiles[name] = base
            if merged_profiles != old_profiles:
                async with _profiles_lock:
                    save_profiles(merged_profiles)
                changed = True
                log.info("Профили обновлены дельтой: %d записей всего (+%d затронутых людей).",
                         len(merged_profiles), len(new_profiles))

        # --- сленг: мержим списки/словари без дублей, темы с датой-тегом (TTL в brain) ---
        if isinstance(new_slang, dict) and new_slang:
            merged_slang = dict(old_slang)
            for key in ("memes", "games", "style", "problems"):
                add = new_slang.get(key)
                if isinstance(add, list) and add:
                    merged_slang[key] = self._dedup_append(merged_slang.get(key, []), add, 15)
            nicks = new_slang.get("nicknames")
            if isinstance(nicks, dict) and nicks:
                old_nicks = merged_slang.get("nicknames", {})
                merged_slang["nicknames"] = {**(old_nicks if isinstance(old_nicks, dict) else {}), **nicks}
            topics = new_slang.get("topics")
            if isinstance(topics, list) and topics:
                try:
                    from cogs.brain import tag_new_topics
                    merged_slang["topics"] = tag_new_topics(merged_slang.get("topics", []), topics)
                except Exception:
                    merged_slang["topics"] = self._dedup_append(merged_slang.get("topics", []), topics, 25)
            if merged_slang != old_slang:
                async with _slang_lock:
                    save_slang(merged_slang)
                changed = True
                log.info("Сленг и мемы сервера обновлены дельтой.")

        if changed:
            await self._sync_memory_to_github()
        else:
            log.info("Модель не вернула новых сведений в дельте — память не изменилась.")
        return changed

    async def _sync_memory_to_github(self) -> None:
        """Пуш обновлённой памяти в GitHub: сначала метод бота, иначе PyGithub fallback."""
        sync_method = getattr(self.bot, "sync_to_github", None)
        if callable(sync_method):
            try:
                result = sync_method()
                if asyncio.iscoroutine(result):
                    await result
                log.info("Память синхронизирована через метод основного бота.")
                return
            except Exception:
                log.exception("Метод синхронизации бота не сработал, пробую прямой пуш:")

        if not os.getenv("GITHUB_TOKEN") or not os.getenv("GITHUB_REPO"):
            log.warning("GitHub не настроен — память сохранена только локально.")
            return
        loop = asyncio.get_running_loop()
        for rel_path in ("memory/user_profiles.json", "memory/server_slang.json"):
            try:
                await loop.run_in_executor(None, _github_push_file_sync, rel_path)
                log.info("%s отправлен в GitHub.", rel_path)
            except Exception:
                log.exception("Не удалось запушить %s в GitHub:", rel_path)

    # ------------------------------------------------------------------
    # Команда !read
    # ------------------------------------------------------------------

    @commands.command(name="read")
    async def cmd_read(self, ctx: commands.Context, *, argument: str | None = None):
        """
        Прочитать историю текстового канала и обучиться на ней.

        Использование:
            !read <канал> <limit>
            Примеры: !read основной 100 | !read #флуд 50 | !read <#id> 200
        """
        if ctx.guild is None:
            await ctx.send("это работает только на сервере")
            return

        if not argument or not argument.strip():
            await ctx.send("укажи канал и лимит, например: !read основной 100")
            return

        parts = argument.strip().split()
        # limit — последний токен, если он числовой; всё остальное — запрос канала
        limit_raw = None
        if len(parts) > 1 and parts[-1].isdigit():
            limit_raw = parts.pop()
        elif len(parts) > 1 and parts[-1].lstrip("-").isdigit():
            limit_raw = parts.pop()

        try:
            limit = int(limit_raw) if limit_raw else DEFAULT_LIMIT
        except ValueError:
            limit = DEFAULT_LIMIT
        limit = max(1, min(limit, MAX_LIMIT))  # безопасность: не больше 500

        query = " ".join(parts) if parts else argument.strip()
        channel, display_name = self.find_channel(ctx, query)
        if channel is None:
            await ctx.send(f"не нашёл канал «{query}», проверь название")
            return

        if not channel.permissions_for(ctx.guild.me).read_message_history:
            await ctx.send(f"у меня нет доступа к истории {display_name}")
            return

        loading_msg = await ctx.send("читаю историю...")

        # 1. Сбор истории
        try:
            lines = await self.collect_history(channel, limit)
        except discord.Forbidden:
            await loading_msg.edit(content=f"канал {display_name} закрыт для меня")
            return
        except Exception:
            log.exception("Ошибка при чтении истории %s:", display_name)
            await loading_msg.edit(content="что-то пошло не так с историей, хз")
            return

        if not lines:
            await loading_msg.edit(content=f"в {display_name} нечего читать, пусто почти")
            return

        # 2. Дописываем в chat_history.txt
        try:
            append_to_chat_log(lines)
        except OSError:
            log.exception("Не удалось дописать строки в chat_history.txt:")

        # 3. Обучение через Chutes API
        await loading_msg.edit(content=f"прочитал {len(lines)} сообщений из {display_name}\nучусь на них...")
        learned = await self.learn_from_dialog(lines)

        # 4. Ответ в стиле Hiro: коротко, с маленькой буквы, без точки в конце
        final = f"прочитал {len(lines)} сообщений из {display_name}"
        final += "\nзапомнил пару моментов" if learned else "\nничего нового не выцепил"
        if len(final) > MAX_RESPONSE_LEN:
            final = final[: MAX_RESPONSE_LEN - 1] + "…"

        await loading_msg.edit(content=final)
        log.info("!read завершён: канал=%s, сообщений=%d, память обновлена=%s",
                 display_name, len(lines), learned)


# ---------------------------------------------------------------------------
# Загрузка кога
# ---------------------------------------------------------------------------

async def setup(bot: commands.Bot):
    await bot.add_cog(Reader(bot))
