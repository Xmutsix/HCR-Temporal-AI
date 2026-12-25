# HANDOFF — контекст для следующего агента

## Актуальное обновление от 2026-12-25
Основная ветка `main` содержит исправление задержек управления в RECORD через
отдельный поток `_control_pump` (PR #8). Это исправление уже находится в main.

Текущая дополнительная ветка `stability-fixes` содержит draft PR #9:
https://github.com/Xmutsix/HCR-Temporal-AI/pull/9

В PR #9 добавлены:
- повторная отправка key-down/key-up при неудачном отправлении через контроллер;
- корректное состояние педали, если нажаты обе клавиши-синонима (Right и D / Left и A);
- eval-режим агента в runtime для корректного поведения BatchNorm/Dropout;
- JPEG-сжатие демо по настройке dataset (раньше runtime читал параметр из неверного раздела);
- исправление формата labels для сжатых демо (NumPy → torch.Tensor);
- обучение с загрузкой по одному demo-файлу и сборкой только текущего мини-батча;
- меньший batch size по умолчанию для 12 GB VRAM;
- остановка обучения между батчами и запрет перехода в PLAY, пока trainer не остановился;
- не сохранять случайные веса, если валидных демо ещё нет;
- проверки зависимостей глобального Python и новые regression tests.

PR #9 не смержен в main. Реальное выполнение тестов на Windows/Android и измерение
производительности RTX 3060 ещё требуется. Не считать скорость или успешность
scrcpy-транспорта подтверждёнными только по статическому просмотру кода.

---


> Этот файл передаёт всю историю проекта, что уже работает, что сломано и что
> нужно делать дальше. Проект: **HCR-Temporal AI** — агент, который учится играть
> в Hill Climb Racing 2 (HCR2) на телефоне Android, управляемый с ПК-клавиатуры.
>
- **Репозиторий:** `Xmutsix/HCR-Temporal-AI`
- **Рабочая ветка:** `arena/11e5a8c6-hcr-temporal-ai`
- **Основная ветка:** `main`
- **Язык общения с пользователем:** русский.

---

## 1. Что это за проект (замысел)

Игрок запускает программу на своём ПК. Телефон (Samsung S21 FE, Android 13)
подключён по USB с включённой отладкой (ADB). На телефоне открыта игра **HCR2**
(Hill Climb Racing 2) — гонка, где две педали: **газ** и **тормоз**.

Идея:
1. **RECORD (F5)** — человек играет на ПК-клавиатуре (стрелки/A/D). Его нажатия
   пересылаются на телефон (управляют машинкой в реальном времени) И одновременно
   записываются как пары `(кадр экрана, состояние педалей)` — это «демо».
2. **TRAIN (F6)** — на записанных демо обучается нейросеть (behavioral cloning,
   клонирование поведения) на GPU.
3. **PLAY (F9)** — обученная модель сама управляет машинкой (автономная игра).

Горячие клавиши: `F5` запись, `F6` обучение, `F9` автоигра, `F8` сброс, `F10` стоп.
Клавиши-педали: **газ = Right/D**, **тормоз = Left/A**.

Запуск: пользователь запускает `run.bat` (→ `START_HCR.bat`) на Windows.

---

## 2. Архитектура / карта кода

| Файл | Роль |
|------|------|
| `main.py` | Точка входа, аргументы CLI, `--test-control` для проверки инъекции клавиш. |
| `hcr_ai/runtime.py` | **Ядро.** Конечный автомат режимов (IDLE/RECORD/TRAIN/PLAY), главный цикл, захват кадров, прогон управления на телефон. |
| `hcr_ai/control.py` | Отправка нажатий на телефон: scrcpy-сокет (основной), ADB taps (фолбэк), «резилентный» контроллер с переподключением. |
| `hcr_ai/listener.py` | Слушает ПК-клавиатуру (pynput): состояние педалей + горячие клавиши. |
| `hcr_ai/android.py` | Обёртка над ADB: `screenshot()` (`adb exec-out screencap -p` — **МЕДЛЕННЫЙ**, ~100–500 мс), `keyevent()`, `forward()`, `push()`, `shell()`. |
| `hcr_ai/agent.py` | Нейросеть `HCRTemporalAgent` (зрение + трансформер + диффузионная политика). |
| `hcr_ai/vision.py`, `temporal.py`, `policy.py` | Части агента. |
| `hcr_ai/dataset.py` | `DemoRecorder` — копит кадры+клавиши, сохраняет `.pt`. |
| `hcr_ai/training.py` | `BehavioralCloningTrainer`, `build_clips`. |
| `config/default.yaml` | ВСЕ настройки (клавиши, keycode'ы, scrcpy, размеры, hotkeys). |
| `tests/` | pytest (без телефона и GPU). Сейчас **36 проходят**. |

### Как клавиша доходит до телефона

```
ПК-клавиша → listener.py (pynput, потоки) → listener.gas / listener.brake (bool)
   → runtime._control_pump (~50 Гц) → controller.apply(KeyState)
   → ScrcpyKeyboardController → TCP 127.0.0.1:27183 → adb forward → scrcpy-server
   → телефон (INJECT_KEYCODE, keycode 22 = газ, 21 = тормоз)
```

- **scrcpy** — это утилита, которая позволяет ПК управлять телефоном. Мы используем
  только её **control-сервер без видео** (`video=false control=true`). Сервер
  запускается автоматически (`control.launch_scrcpy: true`). Пользователю НЕ нужно
  открывать окно scrcpy (двум серверам нельзя делить один сокет).
- Сообщение клавиши в scrcpy: 14 байт, big-endian, формат `>bbiii`:
  `[type=0 (INJECT_KEYCODE), action(0=down,1=up), keycode(4B), repeat(4B)=0, meta(4B)=0]`.
- keycode'ы: **газ = KEYCODE_DPAD_RIGHT = 22**, **тормоз = KEYCODE_DPAD_LEFT = 21**.

---

## 3. Что УЖЕ работает (проверено пользователем на реальном телефоне)

✅ **Клавиатура управляет игрой.** Пользователь подтвердил: подключил телефон,
запустил `run.bat`, управление подхватилось, **машинка реагирует на нажатия с ПК**.
То есть транспорт scrcpy + маппинг клавиш (22/21) **работают**. Раньше (до PR #7)
было «нажатия logged `sent to phone`, но телефон не реагирует» — это починено.

✅ **Инъекция в реальном времени в IDLE** — нажатия пересылаются на телефон ДАЖЕ
до начала записи. Пользователь сказал: «после записи такое пропадает» — т.е. вне
режима RECORD управление нормальное.

✅ 36 юнит-тестов проходят (`pytest`).

---

## 4. Что СЛОМАНО / в работе (главная задача)

### 🐞 Баг: «при RECORD управление тормозит, запаздывает, клавиши залипают»

**Жалоба пользователя (дословно, суть):**
> «заработала клавиатура… управление подхватилось, но при записи команды с
> клавиатуры стали тормознутыми, почти не выполнялись, а если выполнялись — то
> через время и не отлипали, всё глючно. После записи такое пропадает. Скорее всего
> какие-то задержки или нагрузки, хотя компьютер мощный — что-то не так с кодом.»

**Причина (найдена, подтверждена):** в режиме RECORD вызов управления стоял
**после** `adb.screenshot()`, а `adb exec-out screencap -p` — **медленный**
(сотни мс). То есть состояние клавиш применялось к телефону только **один раз за
кадр захвата**. Из-за этого нажатия запаздывали, короткие нажатия терялись, а
отпускание задерживалось → «залипание». В IDLE управление работало в быстром цикле
(20 мс) — потому там было нормально, а «после записи» (снова IDLE) тоже нормально.

### ✅ Исправление (СДЕЛАНО в этой сессии, в НЕЗАКОММИЧЕННЫХ правках)

Управление **отвязано от захвата кадров**:
- Добавлен отдельный поток `_control_pump` в `runtime.py`, который с частотой
  **~50 Гц (каждые 20 мс)** применяет текущее состояние ПК-клавиатуры (или, в PLAY,
  решение политики) к телефону — независимо от медленного цикла скриншотов.
- `step()` теперь больше НЕ вызывает `controller.apply()`; он только: скриншот →
  препроцесс → инференс агента → запись демо. В PLAY он кладёт решение политики в
  `self._latest_policy_state`, а насос его применяет.
- В `run()` насос стартует отдельным потоком и корректно останавливается в `finally`.
- В IDLE ветка цикла больше не дублирует логику пересылки (её делает насос), оставлен
  только `sleep(0.02)`. Лог `-> sent to phone` / `-> NOT delivered` теперь печатает
  насос в IDLE.
- Добавлен регресс-тест `tests/test_runtime.py::test_control_pump_applies_keys_without_capture`:
  запускает реальный `_control_pump` с фейковым listener/контроллером (без телефона
  и GPU) и доказывает, что нажатие применяется быстро и отпускание доставляется.

**Статус тестов:** `36 passed` (35 старых + 1 новый). Запускать:
`.venv/bin/python -m pytest -q` (в песочнице нужно поставить зависимости, см. §6).

**⚠️ ВАЖНО — НЕ проверено на реальном телефоне.** Исправление логичное и
покрыто тестом, но пользователь ещё НЕ запускал новую сборку. Нужно, чтобы
пользователь проверил: при F5 (RECORD) нажатия должны стать отзывчивыми и не
залипать.

---

## 5. Что нужно сделать дальше (приоритеты)

1. **(P0) Дать пользователю проверить фикс на телефоне.** Попросить: подключить
   телефон, запустить `run.bat`, нажать F5, попереключать газ/тормоз — сказать,
   пропали ли тормоза и залипание. Если остались — копать дальше (см. §7 «открытые
   вопросы»).
2. **(P1) Закоммитить и запушить незакоммиченные правки** (см. §6) в текущую ветку
   и, если пользователь просит смержить, — в `main`. Сейчас в рабочем дереве
   изменены только `hcr_ai/runtime.py` и `tests/test_runtime.py` (поверх коммита
   `28dc333`).
3. **(P1) Проверить качество записи демо.** Когда управление отзывчиво, убедиться,
   что в RECORD кадры и состояние клавиш синхронизированы (метка = состояние в
   момент кадра). Сейчас `step()` берёт `listener.gas/brake` в момент кадра — ок.
4. **(P2) Режим UHID** — запасной вариант инъекции клавиш, ЕСЛИ игра когда-нибудь
   перестанет принимать SDK-инъекцию. Сейчас НЕ нужен (sdk работает, §3). Подробности
   в `config/default.yaml` (`control.keyboard_mode: sdk`) и в истории ниже.
5. **(P2) Известные нюансы** — см. §7.

---

## 6. Состояние git и как запускать тесты

### Git-состояние (на момент передачи)
- Ветка `arena/11e5a8c6-hcr-temporal-ai`, `origin/main` = `c0cdb6b` (смержен PR #7),
  вершина ветки = `28dc333`.
- **Незакоммиченные правки** (мой фикс насоса):
  - `hcr_ai/runtime.py` — модифицирован (добавлен `_control_pump`, изменены
    `step()` и `run()`).
  - `tests/test_runtime.py` — модифицирован (добавлен регресс-тест).
- Раньше git-индекс был «замусорен» (файлы выглядели как deleted+untracked);
  я это починил (`git reset`), теперь статус чистый, как выше. **Не делайте
  `git reset --soft` без нужды.**

### Запуск тестов в песочнице (Linux)
В песочнице по умолчанию нет torch/cv2. Один раз:
```bash
python -m venv .venv
.venv/bin/pip install pytest pyyaml numpy opencv-python-headless torch
```
(`torch` ставить с PyPI — индекс `download.pytorch.org` в этой среде заблокирован.)
Затем:
```bash
.venv/bin/python -m pytest -q      # ожидается 36 passed
```
`.venv/` уже в `.gitignore`, в git не попадает.

### Запуск у пользователя (Windows)
`run.bat` → `START_HCR.bat` → `python main.py --config config\default.yaml --no-dry-run`.
Нужны: Python 3.10+, torch, opencv, numpy, pyyaml, pynput; `adb` в PATH; телефон с
USB-отладкой. Проверка окружения: `CHECK_ENV.bat`.

---

## 7. Открытые вопросы / известные нюансы (не потерять!)

- **`adb.screenshot()` медленный и синхронный.** Это главный источник задержек
  в RECORD/PLAY. Насос управления от него отвязан (главный фикс). Но сам **захват
  кадров** всё ещё медленный → частота записи демо низкая (единицы FPS). Возможные
  улучшения на будущее: `scrcpy`-видеопоток вместо `adb screencap`; захват в
  отдельном потоке; уменьшение разрешения.
- **Будущее развитие захвата:** сейчас `screenshot()` блокирует цикл RECORD, но это
  больше НЕ влияет на отзывчивость управления (насос отдельный). В PLAY задержка
  захвата = задержка реакции политики — можно оптимизировать позже.
- **scrcpy-handshake:** при подключении контрол-сокета читается handshake
  (имя устройства + размер экрана) с коротким таймаутом; это уже учтено в
  `ScrcpyKeyboardController._read_handshake`. Исторически неправильное чтение
  handshake «убивало» сокет (сервер рвёт соединение при сбое протокола).
- **ResilientKeyboardController:** при обрыве сокета СНАЧАЛА переподключается к уже
  запущенному серверу (дёшево), перезапускает сервер только если не вышло, и лишь
  потом падает на ADB-taps. Это убрало «шторм перезапусков» (фикс из PR #7).
- **Лог scrcpy-сервера:** `SCRCPY_LOG_PATH` = `%TEMP%/hcr_scrcpy_server.log` на
  Windows (в коде `tempfile.gettempdir()`). Печатается при сбое/фолбэке.
- **Двойной scrcpy нельзя:** не советовать пользователю открывать окно приложения
  scrcpy — два сервера не делят один abstract-сокет, и управление сломается.
- **Маппинг клавиш подтверждён:** HCR2 реагирует на D-pad (Right=газ=22,
  Left=тормоз=21) — подтверждено офиц. вики и реальным запуском пользователя.

---

## 8. Краткая история (что уже пройдено, чтобы не повторять)

1. Старт: сделан каркас агента, hotkeys, listener, запись демо, BC-обучение.
2. Управление с ПК через scrcpy (вместо тачей). Автозапуск scrcpy-сервера.
3. **Была проблема:** ключи логировались «sent to phone», но телефон не реагировал;
   сервер перезапускался после каждого отпускания клавиши. Причина: обрыв сокета
   (`ConnectionAbortedError`) + агрессивный перезапуск.
4. **PR #6** (смержен, `c9aa13b`): «резилентный» контроллер, ADB-фолбэк, убийство
   «зависшего» сервера. Поймал обрыв, но перезапускал сервер каждый раз.
5. **PR #7** (смержен, `c0cdb6b`; коммит `28dc333`): reconnect-first (без шторма
   перезапусков), честное логирование (`sent to phone` только при реальной отправке,
   иначе `NOT delivered`), форс `keyboard=sdk`, лог сервера по фиксированному пути.
   **После PR #7 пользователь подтвердил — клавиатура заработала.**
6. **Текущая сессия (незакоммичено):** найден и исправлен баг тормозов/залипания
   в RECORD — управление вынесено в отдельный насос ~50 Гц (`_control_pump`).
   + регресс-тест. `36 passed`. Ждёт проверки пользователем на телефоне.

---

## 9. Как общаться с пользователем

- Пользователь пишет по-русски, общайтесь по-русски, просто и по делу.
- Пользователь тестирует на **реальном телефоне** и даёт живую обратную связь
  («машинка реагирует», «тормозит», «залипает») — это главный источник правды,
  важнее догадок.
- После каждого изменения в управлении просите пользователя перезапустить
  `run.bat` и описать поведение. Для проверки инъекки есть `python main.py --test-control`.
- Не предлагайте открывать окно scrcpy. Не просите пароли/токены.
- Пользователь просил **передать проект другому агенту** — этот файл и есть мост.


## 2026-12-25 — Temporal Transformer v2 development branch

A separate branch `temporal-transformer-v2` was created from `stability-fixes`.
It preserves the stability work and introduces a new experimental model:

- 512-dimensional visual features;
- 6 Transformer layers, 8 attention heads, 32-frame memory;
- deterministic action head predicting the next 12 gas/brake labels;
- BCE-with-logits training with per-pedal positive weighting;
- training targets are now the actions *after* the input frame window, not a
  repeated copy of the final input label;
- new checkpoint `checkpoints/agent_temporal_v2.pt`; old BC checkpoints are
  intentionally not loaded because their tensor shapes and objective differ.

The target size is approximately 20M parameters. This is not yet locally tested:
run `python -m pytest -q`, verify the exact parameter count, and profile VRAM and
latency on the user's RTX 3060 before merging. The new model is not yet proven to
play well.

**Important unchanged bottleneck:** frame capture still uses synchronous ADB
screenshots (historically 100–500 ms each). Manual key forwarding is decoupled
from capture, but autonomous reaction speed and temporal data quality remain
limited. Persistent scrcpy video capture with timestamps is the next P0 task.

## 2026-12-25 — persistent scrcpy video stream branch

New branch: `realtime-scrcpy-stream`, based on `temporal-transformer-v2`.

Implemented in code (not yet run on the user's Windows/Android device):

- New `hcr_ai/video.py`: dedicated scrcpy H.264 video-only session with SCID
  `7e57a11c`, TCP forward port 27184, persistent socket, 12-byte packet parsing,
  session-size updates, PyAV decoding, bounded frame queue, drop counter and
  latest-frame access for low-latency PLAY.
- Existing control-only scrcpy remains separate on port 27183; video session uses
  its own abstract socket name so the two transports do not consume each other's
  connections.
- Runtime starts the video stream on real-device runs. RECORD drains queued
  frames and does not run model inference on every human frame. PLAY takes the
  latest frame and drops stale queued observations to avoid accumulating lag.
- Keyboard listener keeps a monotonic timestamped state history; RECORD labels
  each decoded frame using the latest keyboard state at or before its receive time.
- Added PyAV dependency and CHECK_ENV check. Install only if missing:
  `python -m pip install av`.
- Default capture config: max_size 1280, max_fps 30, bitrate 8 Mbps, queue 180.

Critical validation still required:

1. Run `python -m pytest -q` on Windows; protocol parser tests are added.
2. Confirm scrcpy-server version accepts SCID + video-only args and that the
   forward handshake is dummy byte + 64-byte device name + 12-byte H.264 metadata.
3. Verify both scrcpy sessions coexist and keyboard control remains responsive.
4. Measure decoded FPS, dropped frames, queue depth, inference FPS and real
   frame-to-key latency on the Android phone.
5. Check recorded demo timestamps/actions manually before using them for training.

This branch is experimental. Do not merge it or claim "instant" response until
these device-level checks pass. Even a healthy 30 FPS stream has frame cadence,
USB/decoder latency and inference latency; it is low-latency streaming, not zero
latency. A control-server reconnect may still require special handling if it
causes the legacy launcher to restart the other scrcpy session.


## 2026-12-25 — scrcpy 4.1 metadata parser correction
The user's first real-device run exposed 2147483648x1280 followed by packet
size 0. The cause was treating the 4.1 session metadata as the legacy 12-byte
(codec + width + height) stream metadata. In scrcpy 4.x, the video stream sends
a 4-byte codec id followed by a 12-byte SESSION packet; its first 32-bit word
contains the session flag in bit 31 and width in the lower 31 bits, followed by
height and an extra field. The launch argument must be send_stream_meta=true: this option enables the
codec/session metadata. Passing false disables it, so the client then mistakes
the beginning of the framed video stream for a session packet. The parser reads
the codec id and initial session packet separately and uses the same session
parser for subsequent resolution changes. Default bitrate changed from 8 to
10 Mbps. Added protocol tests for session dimensions and missing session flag.
The user's next run with send_stream_meta=false failed the session-flag check;
the argument was corrected back to true. Still requires python -m pytest -q and
a real Samsung SM-G990B / scrcpy 4.1 run; do not claim device validation until
the user supplies the new log.


## Follow-up correction: scrcpy session packet byte offsets
The user's next run failed because parse_session_packet checked the MSB of the
first u32 correctly in concept, but incorrectly unpacked the first 8 bytes as
(flag+width). Actual scrcpy layout is: bytes 0..3 flags/reserved (MSB is session
flag), bytes 4..7 width, bytes 8..11 height. Parser now reads flags separately
and dimensions from bytes 4..11. Protocol test fixture corrected to match the
wire layout. User must download the latest branch ZIP and retest; no device run
or test suite execution has yet been performed here.
