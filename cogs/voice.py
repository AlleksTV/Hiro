"""
cogs/voice.py — голосовой модуль бота Hiro.

Возможности:
  1. !join  — бот заходит в голосовой канал автора команды через VoiceRecvClient
              (discord.ext.voice_recv) и начинает слушать участников.
  2. !leave — бот отключается, останавливает прослушку и чистит временные файлы.
  3. Кастомный AudioSink собирает PCM-поток по каждому участнику (user.id).
     Когда участник замолкает на SILENCE_TIMEOUT (~1.2 сек), а запись длиннее
     MIN_UTTERANCE_SEC (~0.8 сек, отсекаем клики/кашли), буфер сохраняется во
     временный .wav (48 kHz, 2 канала, 16 bit) и уходит в faster-whisper
     ("small"/"base", compute_type="int8", language="ru") в отдельном потоке
     через asyncio.to_thread — событийный цикл бота не блокируется.
  4. Распознанная фраза ("Имя: текст") отправляется в Chutes API
     (AsyncOpenAI, модель "Qwen/Qwen4-35B-A3B-TEE") с коротким устным
     системным промптом (1–2 предложения, разговорно, без смайликов).
     Пустые строки и типичные галлюцинации Whisper ("Субтитры сделал...")
     отбрасываются.
  5. Ответ синтезируется edge_tts (голос "ru-RU-DmitryNeural", rate "+10%")
     во временный .mp3 и проигрывается FFmpegPCMAudio. Пока Hiro говорит,
     новые реплики копятся в очередь и озвучиваются по порядку.
     Все временные .wav/.mp3 удаляются после использования.

Загрузка (main.py подхватывает коги из cogs/ автоматически):
    python main.py   # либо !load voice

.env должен содержать:
    CHUTES_API_KEY=ваш_ключ_chutes

Требуемые зависимости (добавлены в requirements.txt):
    discord-ext-voice-recv   (ставится из git: vocads/discord-ext-voice-recv)
    faster-whisper>=1.0.0
    edge-tts>=6.1.0
    PyNaCl>=1.5.0        (шифрование голоса для discord.py)
    ffmpeg               (системный пакет; libopus — для кодека Opus)
"""

import array
import asyncio
import io
import logging
import os
import re
import tempfile
import threading
import time
import wave

import discord
from discord.ext import commands
from openai import AsyncOpenAI

try:
    import edge_tts
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Модуль 'voice' требует edge-tts. Установите: pip install edge-tts"
    ) from exc

try:
    import voice_recv
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "Модуль 'voice' требует discord-ext-voice-recv. "
        "Установите: pip install -U discord-ext-voice-recv PyNaCl"
    ) from exc

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------

log = logging.getLogger("bot.voice")

CHUTES_BASE_URL = "https://chutes.ai"
CHUTES_MODEL = "Qwen/Qwen4-35B-A3B-TEE"
BOT_NAME = "Hiro"

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")  # "base" или "small"
TTS_VOICE = "ru-RU-DmitryNeural"
TTS_RATE = "+10%"

SAMPLE_RATE = 48000          # Discord всегда отдаёт 48 kHz
CHANNELS = 2                 # стерео
SAMPLE_WIDTH = 2             # 16-bit PCM

SILENCE_TIMEOUT = 1.2        # сек тишины = конец фразы (VAD по энергии)
MIN_UTTERANCE_SEC = 0.8      # короче — считаем кликом, игнорируем
MAX_UTTERANCE_SEC = 15.0     # принудительно режем длинные монологи
ENERGY_THRESHOLD = 350.0     # RMS-порог тишины (по амплитуде int16)

# Память контекста разговора: последние реплики, чтобы Hiro понимал диалог
VOICE_CONTEXT_TURNS = 8

# Типичные галлюцинации faster-whisper на русском (частая "субтитровка" тишины)
HALLUCINATION_PATTERNS = [
    r"^субтитры",
    r"^спасибо\s+за\s+внимание",
    r"^академик",
    r"^bububu|^бubu",
    r"^[\W_]+$",
]

SYSTEM_PROMPT_VOICE = f"""Ты — {BOT_NAME}, обычный парень, который сидит в голосовом канале "\
с друзьями. Тебя слышат через микрофон, ты отвечаешь голосом.

ПРАВИЛА (ЖЕСТКИЕ):
- Отвечай ОЧЕНЬ коротко: 1–2 разговоровых предложения максимум.
- Пиши разговорно, как живой человек в войсе: просто, по-пацански, без официоза.
- НИКАКИХ смайликов, эмодзи, скобочек, markdown, звёздочек и спецсимволов — \
текст идёт напрямую в синтезатор речи.
- Числа и аббревиатуры пиши словами, если так произносят.
- Не говори, что ты бот или ИИ. Не предлагай помощь. Не задавай по два вопроса подряд.
- Отвечай только по-русски."""

# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------


def rms_energy(pcm_bytes: bytes) -> float:
    """Среднеквадратичная амплитуда 16-bit PCM (по обоим каналам)."""
    if len(pcm_bytes) < 2:
        return 0.0
    # Прореживаем: берём каждый 4-й сэмпл — быстрее и достаточно для VAD
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:: 4 * SAMPLE_WIDTH])
    if not samples:
        return 0.0
    total = sum(v * v for v in samples)
    return (total / len(samples)) ** 0.5


def is_hallucination(text: str) -> bool:
    """True, если распознанный текст похож на пустую фразу / галлюцинацию Whisper."""
    t = text.strip().lower()
    if len(t) < 2:
        return True
    # Одна и та же буква/слово, повторённая много раз — тоже мусор
    if len(set(t.replace(" ", ""))) <= 2 and len(t) > 3:
        return True
    for pat in HALLUCINATION_PATTERNS:
        if re.match(pat, t):
            return True
    return False


def pcm_to_wav_bytes(pcm: bytes) -> bytes:
    """Обёртка сырого 48 kHz / stereo / 16-bit PCM в формат WAV (в памяти)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Кастомный AudioSink: сборка PCM по пользователям + VAD по тишине
# ---------------------------------------------------------------------------


class UtteranceSink(voice_recv.AudioSink):
    """
    Наследник voice_recv.AudioSink.

    Для каждого user.id накапливает PCM-кадры (48 kHz, stereo, int16).
    Как только пользователь замолкает на SILENCE_TIMEOUT секунд (VAD по
    энергии RMS кадров), готовая фраза передаётся в async-callback
    `on_utterance(user_id, pcm_bytes)`. Фразы короче MIN_UTTERANCE_SEC
    отбрасываются (случайные клики/шумы).
    """

    def __init__(self, client: "voice_recv.VoiceRecvClient", on_utterance):
        super().__init__(client)
        self.on_utterance = on_utterance          # async def (user_id, pcm)
        self._lock = asyncio.Lock()               # защита словарей ниже
        self._buffers: dict[int, bytearray] = {}  # user_id -> pcm
        self._last_voice: dict[int, float] = {}   # user_id -> время последней речи
        self._started: dict[int, float] = {}      # user_id -> время начала фразы
        self._silence_run: dict[int, int] = {}    # user_id -> подряд тихих фреймов
        self._checker: asyncio.Task | None = None
        self._closed = False

    # --- интерфейс voice_recv ------------------------------------------------

    async def sink(self, user_id: int, data: voice_recv.AudioData) -> None:
        if self._closed:
            return
        pcm = bytes(data.payload)
        if not pcm:
            return
        energy = rms_energy(pcm)
        now = time.monotonic()
        frame_sec = max(len(pcm) / (SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH), 1e-4)

        async with self._lock:
            started = self._started.get(user_id)
            if started is None and energy >= ENERGY_THRESHOLD:
                # начало новой фразы
                self._started[user_id] = now
                self._buffers[user_id] = bytearray()
                self._silence_run[user_id] = 0

            if user_id in self._started:
                if energy >= ENERGY_THRESHOLD:
                    self._silence_run[user_id] = 0
                    self._last_voice[user_id] = now
                    self._buffers[user_id].extend(pcm)
                else:
                    # тишина: держим ещё ~0.3 сек аудио «хвостом» фразы
                    self._silence_run[user_id] += 1
                    tail_limit = int(0.3 / frame_sec)
                    if self._silence_run[user_id] <= tail_limit:
                        self._buffers[user_id].extend(pcm)

                # принудительная нарезка очень длинных монологов
                dur = self._duration(self._buffers[user_id])
                if dur >= MAX_UTTERANCE_SEC:
                    await self._flush_locked(user_id)

    async def on_connect(self) -> None:
        if self._checker is None or self._checker.done():
            self._checker = asyncio.create_task(self._watch_silence())

    async def cleanup(self) -> None:
        self._closed = True
        if self._checker:
            self._checker.cancel()
            self._checker = None
        async with self._lock:
            self._buffers.clear()
            self._started.clear()
            self._last_voice.clear()
            self._silence_run.clear()

    # --- внутренняя логика ---------------------------------------------------

    @staticmethod
    def _duration(pcm: bytes) -> float:
        return len(pcm) / (SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH)

    async def _flush_locked(self, user_id: int) -> None:
        """Забрать буфер пользователя и отдать на распознавание (под локом)."""
        pcm = bytes(self._buffers.pop(user_id, b""))
        self._started.pop(user_id, None)
        self._last_voice.pop(user_id, None)
        self._silence_run.pop(user_id, None)
        duration = self._duration(pcm)
        if duration < MIN_UTTERANCE_SEC:
            log.debug("Фраза user=%s слишком короткая (%.2fs) — игнор", user_id, duration)
            return
        log.debug("Фраза готова: user=%s, %.2fs", user_id, duration)
        try:
            asyncio.create_task(self.on_utterance(user_id, pcm))
        except Exception:
            log.exception("Не удалось запустить обработку фразы")

    async def _watch_silence(self) -> None:
        """Фоновый watchdog: закрытие фраз по таймауту тишины."""
        while not self._closed:
            await asyncio.sleep(0.2)
            now = time.monotonic()
            async with self._lock:
                for user_id in list(self._started.keys()):
                    last = self._last_voice.get(user_id, now)
                    if now - last >= SILENCE_TIMEOUT:
                        await self._flush_locked(user_id)


# ---------------------------------------------------------------------------
# Cog
# ---------------------------------------------------------------------------


class Voice(commands.Cog):
    """Голос: слушает войс, распознаёт русскую речь, отвечает своим голосом."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot

        api_key = os.getenv("CHUTES_API_KEY")
        if not api_key:
            log.warning("CHUTES_API_KEY не задан — голосовой мозг будет молчать.")
        self.client = AsyncOpenAI(
            base_url=CHUTES_BASE_URL,
            api_key=api_key or "EMPTY",
        )
        self.model = CHUTES_MODEL

        self.sink: UtteranceSink | None = None
        self.vrc: voice_recv.VoiceRecvClient | None = None
        self.connection: discord.VoiceClient | None = None

        # Модель Whisper грузится лениво в первом потоке to_thread
        self._whisper = None
        self._whisper_lock = threading.Lock()

        # Очередь реплик на озвучку + lock последовательного проигрывания
        self._tts_queue: asyncio.Queue[str] = asyncio.Queue()
        self._play_lock = asyncio.Lock()
        self._worker: asyncio.Task | None = None

        # Короткая память голосового диалога [(role, content), ...]
        self._context: list[tuple[str, str]] = []

        self._temp_files: set[str] = set()

        log.info("Cog 'voice' инициализирован (whisper=%s, tts=%s)",
                 WHISPER_MODEL_SIZE, TTS_VOICE)

    # --- жизненный цикл -------------------------------------------------------

    async def cog_unload(self):
        await self._disconnect(cleanup_only=False)
        if self._worker:
            self._worker.cancel()
        self._cleanup_temp_files()

    # --- команды ----------------------------------------------------------------

    @commands.command(name="join", help="Зайти в мой голосовой канал и начать слушать.")
    @commands.guild_only()
    async def cmd_join(self, ctx: commands.Context):
        vc = ctx.author.voice
        if vc is None or vc.channel is None:
            await ctx.reply("ты сам-то в войсе? зайди в канал, а я подтянусь")
            return

        channel: discord.VoiceChannel = vc.channel
        if not channel.permissions_for(ctx.me).connect:
            await ctx.reply("меня туда не пускают, нет права на подключение")
            return

        try:
            if self.connection and self.connection.is_connected():
                if self.connection.channel != channel:
                    await self.connection.move_to(channel)
            else:
                self.connection = await channel.connect()
        except Exception as exc:
            log.exception("Не удалось подключиться к войсу")
            await ctx.reply(f"не смог зайти в войс: {exc}")
            return

        # VoiceRecvClient поверх уже установленного соединения
        try:
            # Переподключаем приёмник, если уже был активен (защита от повторного !join)
            if self.vrc is not None:
                try:
                    await self.vrc.stop_listening()
                except Exception:
                    pass
            self.vrc = voice_recv.VoiceRecvClient(self.connection)
            self.sink = UtteranceSink(self.vrc, self._on_utterance)
            await self.vrc.listen(self.sink)
        except Exception as exc:
            log.exception("Не удалось запустить voice_recv")
            await ctx.reply(f"зашёл, но слушать не могу: {exc}")
            return

        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._playback_worker())

        await ctx.reply(f"залетел в «{channel.name}», слушаю, го базарить")

    @commands.command(name="leave", help="Выйти из голосового канала и всё почистить.")
    @commands.guild_only()
    async def cmd_leave(self, ctx: commands.Context):
        if not self.connection or not self.connection.is_connected():
            await ctx.reply("я и так не в войсе")
            return
        await self._disconnect(cleanup_only=False)
        await ctx.reply("свалил из войса, чистимся")

    # --- внутреннее ------------------------------------------------------------

    async def _disconnect(self, cleanup_only: bool):
        """Остановить прослушку, отключиться от VC, удалить temp-файлы."""
        if self.sink is not None:
            try:
                await self.sink.cleanup()
            except Exception:
                log.exception("Ошибка при cleanup sink")
            self.sink = None

        if self.vrc is not None:
            try:
                await self.vrc.stop_listening()
            except Exception:
                log.debug("stop_listening: уже остановлен или ошибка (ок)", exc_info=True)
            self.vrc = None

        if not cleanup_only and self.connection and self.connection.is_connected():
            try:
                if self.connection.is_playing():
                    self.connection.stop()
                self.connection.disconnect()
            except Exception:
                log.exception("Ошибка при disconnect")
        self.connection = None

        # сбросить очередь озвучки
        try:
            while True:
                self._tts_queue.get_nowait()
                self._tts_queue.task_done()
        except asyncio.QueueEmpty:
            pass

        self._cleanup_temp_files()

    def _cleanup_temp_files(self):
        for path in list(self._temp_files):
            try:
                os.unlink(path)
            except OSError:
                pass
            self._temp_files.discard(path)

    # --- приём фразы от sink ----------------------------------------------------

    async def _on_utterance(self, user_id: int, pcm: bytes):
        """Вызывается из sink, когда участник договорил."""
        member = None
        if self.connection and self.connection.channel:
            member = self.connection.channel.guild.get_member(user_id)
        name = member.display_name if member else f"пользователь {user_id}"

        wav_path = None
        try:
            # 1. Сохраняем .wav (временный файл, потом удалим)
            fd, wav_path = tempfile.mkstemp(prefix="hiro_", suffix=".wav")
            with os.fdopen(fd, "wb") as f:
                f.write(pcm_to_wav_bytes(pcm))
            self._temp_files.add(wav_path)

            # 2. Распознавание в отдельном потоке — не блокируем бота
            text = await asyncio.to_thread(self._transcribe, wav_path)
        except Exception:
            log.exception("Ошибка распознавания")
            text = ""
        finally:
            if wav_path:
                try:
                    os.unlink(wav_path)
                except OSError:
                    pass
                self._temp_files.discard(wav_path)

        if not text or is_hallucination(text):
            log.debug("Пусто/галлюцинация от %s: %r", name, text)
            return

        phrase = f"{name}: {text}"
        log.info("Услышал → %s", phrase)
        self._context.append(("user", phrase))
        self._context = self._context[-VOICE_CONTEXT_TURNS:]

        # 3. Генерация ответа
        try:
            reply = await self._ask_llm(phrase)
        except Exception:
            log.exception("Chutes API не ответил")
            reply = None

        if not reply:
            return

        reply = self._clean_for_tts(reply)
        if not reply:
            return

        self._context.append(("assistant", reply))
        self._context = self._context[-VOICE_CONTEXT_TURNS:]

        # 4. В очередь на озвучку
        await self._tts_queue.put(reply)

    # --- Whisper -----------------------------------------------------------------

    def _get_whisper(self):
        """Ленивая загрузка модели faster-whisper (поток-safe)."""
        if self._whisper is None:
            with self._whisper_lock:
                if self._whisper is None:
                    from faster_whisper import WhisperModel
                    log.info("Загружаю faster-whisper '%s' (int8)…", WHISPER_MODEL_SIZE)
                    self._whisper = WhisperModel(
                        WHISPER_MODEL_SIZE,
                        device="cpu",
                        compute_type="int8",
                    )
                    log.info("faster-whisper загружен")
        return self._whisper

    def _transcribe(self, wav_path: str) -> str:
        """Синхронный вызов внутри asyncio.to_thread."""
        model = self._get_whisper()
        segments, info = model.transcribe(
            wav_path,
            language="ru",
            beam_size=1,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
        )
        parts = [seg.text.strip() for seg in segments if seg.text.strip()]
        return " ".join(parts).strip()

    # --- LLM ----------------------------------------------------------------------

    async def _ask_llm(self, phrase: str) -> str | None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT_VOICE}]
        for role, content in self._context[:-1]:  # текущую реплику добавим ниже
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": phrase})

        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.9,
            max_tokens=120,
        )
        content = (resp.choices[0].message.content or "").strip()
        return content or None

    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """Вычищаем markdown/эмодзи/спецсимволы — всё, что сломает озвучку."""
        text = re.sub(r"[*_`~#>\[\](){}]", "", text)      # markdown
        text = re.sub(r"https?://\S+", "", text)           # ссылки
        text = re.sub(r"@\w+", "", text)                   # пинги текстом
        # эмодзи и прочий небуквенный unicode-мусор
        text = re.sub(
            r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", text
        )
        text = re.sub(r"\s{2,}", " ", text).strip()
        # одна реплика — первая строка, лесенку brain-стиля в войсе не используем
        return text.splitlines()[0].strip() if text else ""

    # --- TTS + проигрывание ---------------------------------------------------------

    async def _playback_worker(self):
        """Бесконечный воркер: достраивает очередь, озвучивает строго по очереди."""
        while True:
            try:
                text = await self._tts_queue.get()
            except asyncio.CancelledError:
                break
            try:
                await self._speak(text)
            except Exception:
                log.exception("Ошибка озвучки")
            finally:
                self._tts_queue.task_done()

    async def _speak(self, text: str):
        conn = self.connection
        if conn is None or not conn.is_connected():
            log.warning("Не в войсе — реплика в озвучку сброшена: %r", text)
            return

        mp3_path = None
        try:
            # Синтез edge-tts во временный .mp3
            fd, mp3_path = tempfile.mkstemp(prefix="hiro_tts_", suffix=".mp3")
            os.close(fd)
            self._temp_files.add(mp3_path)

            communicate = edge_tts.Communicate(text, voice=TTS_VOICE, rate=TTS_RATE)
            await communicate.save(mp3_path)

            if not os.path.getsize(mp3_path):
                log.warning("edge-tts вернул пустой файл озвучки")
                return

            await self._play_mp3(mp3_path)
        finally:
            if mp3_path:
                try:
                    os.unlink(mp3_path)
                except OSError:
                    pass
                self._temp_files.discard(mp3_path)

    async def _play_mp3(self, path: str):
        """Проиграть mp3; если бот уже говорит — дождаться окончания."""
        async with self._play_lock:  # сериализуем проигрывание
            conn = self.connection
            if conn is None or not conn.is_connected():
                return

            # Ждём, пока закончится текущее воспроизведение
            while conn.is_playing():
                await asyncio.sleep(0.1)

            source = discord.FFmpegPCMAudio(
                path,
                sample_rate=SAMPLE_RATE,
                channels=CHANNELS,
            )
            finished = asyncio.Event()

            def _done(exc: Exception | None):
                if exc:
                    log.error("Ошибка воспроизведения: %s", exc)
                self.bot.loop.call_soon_threadsafe(finished.set)

            try:
                conn.play(source, done=_done)
            except Exception:
                log.exception("conn.play() упал")
                return

            try:
                await asyncio.wait_for(finished.wait(), timeout=60)
            except asyncio.TimeoutError:
                log.warning("Воспроизведение зависло (>60с), стоп")
                try:
                    conn.stop()
                except Exception:
                    pass

    # --- реакции на события голосовых каналов -------------------------------------

    @commands.Cog.listener()
    async def on_voice_state_update(self, member: discord.Member,
                                    before: discord.VoiceState,
                                    after: discord.VoiceState):
        """Если бот в канале и все участники разошлись — тихо ждём; если
        бота кикнули/переместили наружу — освобождаем ресурсы."""
        if member == self.bot.user:
            inside = (self.connection is not None
                      and self.connection.is_connected())
            if inside and after.channel is None:
                # нас выкинули из канала — чистимся без лишних ошибок
                log.info("Нас отключили от голосового канала — cleanup")
                await self._disconnect(cleanup_only=True)


async def setup(bot: commands.Bot):
    await bot.add_cog(Voice(bot))
