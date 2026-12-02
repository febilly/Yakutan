// API基础URL
const API_BASE = '/api';

// 自动保存定时器
let autoSaveTimer = null;

/** PyAudio 解析到的系统默认输入设备 identity，用于检测默认设备是否变化 */

// 配置键名
const CONFIG_STORAGE_KEY = 'vrchat_translator_config';
const VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY = 'vrcx_bridge_button_visible';

// ===================== 大面板 ↔ 后端 同步基础设施 =====================
//
// 规则：
//   1. 后端在内存里维护 backend_boot_ms（进程启动时固定）和 config_applied_at_ms（每次配置变更刷新）
//   2. 大面板在 localStorage 维护 touch_main_ms（用户在大面板做了任何更改就写 Date.now()）
//      以及 last_seen_boot_ms（上次见到的后端 boot 时刻）
//   3. 小面板不维护时间戳；只推后端、拉后端
//
// 打开大面板时（reconcile）：
//   - boot_ms ≠ last_seen_boot_ms → 后端重启过 → 大面板本地配置推到后端
//   - boot_ms = last_seen_boot_ms → 同一运行期 → config_applied_at_ms vs touch_main_ms 谁大听谁
//
// 运行中轮询（updateStatus）：
//   - config_applied_at_ms > touch_main_ms → 拉服务器的（小面板改了语言等）

const CONFIG_TOUCH_MAIN_MS_KEY = 'vrchat_translator_touch_main_ms';
const LAST_SEEN_BOOT_MS_KEY = 'vrchat_translator_last_seen_boot_ms';

function _readLocalStorageInt(key) {
    const v = parseInt(localStorage.getItem(key) || '0', 10);
    return Number.isFinite(v) ? v : 0;
}

function getMainConfigTouchMs() {
    return _readLocalStorageInt(CONFIG_TOUCH_MAIN_MS_KEY);
}

function setMainConfigTouchMs(ms) {
    const n = Math.floor(Number(ms));
    if (Number.isFinite(n) && n > 0) {
        localStorage.setItem(CONFIG_TOUCH_MAIN_MS_KEY, String(n));
    }
}

function getLastSeenBootMs() {
    return _readLocalStorageInt(LAST_SEEN_BOOT_MS_KEY);
}

function setLastSeenBootMs(ms) {
    const n = Math.floor(Number(ms));
    if (Number.isFinite(n) && n > 0) {
        localStorage.setItem(LAST_SEEN_BOOT_MS_KEY, String(n));
    }
}

function touchMainPanelUserEditedAt() {
    setMainConfigTouchMs(Date.now());
}

// ===================== 同步基础设施结束 =====================

const PANEL_FLOATING_MODE_STORAGE_KEY = 'panel_floating_mode';
const PANEL_FLOATING_MODE_DEFAULT = true;
const LLM_SELECTED_TEMPLATE_STORAGE_KEY = 'llm_selected_template';
const LLM_TEMPLATE_KEY_STORAGE_PREFIX = 'llm_template_key_';
const LLM_TEMPLATE_BASEURL_STORAGE_PREFIX = 'llm_template_baseurl_';
const LLM_TEMPLATE_MODEL_STORAGE_PREFIX = 'llm_template_model_';
const LLM_TEMPLATE_EXTRABODY_STORAGE_PREFIX = 'llm_template_extrabody_';
const LLM_TEMPLATE_PARALLEL_STORAGE_PREFIX = 'llm_template_parallel_';

// 待显示的警告消息（用于自动切换翻译API）
let pendingWarningMessage = null;

// 后端进程内凭据状态
let runtimeCredentialStatus = {
    llm: {
        api_key_set: false,
    },
};

let featureFlags = {
    local_inference_build_enabled: false,
    local_inference_ui_enabled: false,
    engines: {},
};

let localInferenceStatus = {
    running: false,
    engine: null,
    status: '',
    error: null,
    stage: null,
    downloaded_bytes: 0,
    total_bytes: null,
    percent: null,
};

function updateLocalInferenceEngineHint() {
    const el = document.getElementById('local-inference-engine-hint');
    const nameEl = document.getElementById('local-inference-engine-name');
    const engine = document.getElementById('local-inference-engine')?.value || 'sensevoice';
    if (!el) return;
    if (!isLocalInferenceUiEnabled()) {
        el.textContent = '';
        return;
    }
    const t = window.i18n ? window.i18n.t : (key) => key;
    const suffix = engine === 'qwen3-asr' ? 'qwen3' : 'sensevoice';
    el.textContent = t(`localInference.engine.${suffix}Hint`);
    el.setAttribute('data-i18n', `localInference.engine.${suffix}Hint`);
    if (nameEl) {
        nameEl.textContent = t(`localInference.engine.${suffix}Name`);
        nameEl.setAttribute('data-i18n', `localInference.engine.${suffix}Name`);
    }
}

function isLocalInferenceUiEnabled() {
    return !!featureFlags.local_inference_ui_enabled;
}

// Qwen3-ASR 由两个独立模型组成，可以分别放在 CPU 或显卡上，所以显存要分项显示，
// 而不是笼统给一个总数。数值随 /api/features 下发（实测值）——它是模型的固有属性而非
// 用户设置，走 config 会在 localStorage 存取那一趟里被丢掉。
function getQwen3VramMb() {
    const v = featureFlags?.qwen3_vram_mb || {};
    return { decoder: Number(v.decoder) || 0, encoder: Number(v.encoder) || 0 };
}

function formatVramMb(mb) {
    const value = Number(mb) || 0;
    return `${Math.round(value)} MiB`;
}

function updateQwen3ModelPlacement() {
    const box = document.getElementById('local-qwen3-vram');
    const vramGroup = document.getElementById('local-qwen3-vram-group');
    const encoderGroup = document.getElementById('local-encoder-device-group');
    const isQwen3 = (document.getElementById('local-inference-engine')?.value || '') === 'qwen3-asr';
    const remote = (document.getElementById('local-inference-backend')?.value || 'local') === 'remote';
    const show = isQwen3 && isLocalInferenceUiEnabled() && !remote;

    if (encoderGroup) encoderGroup.style.display = show ? '' : 'none';
    if (vramGroup) vramGroup.style.display = show ? '' : 'none';
    if (!box || !show) return;

    const t = window.i18n ? window.i18n.t : (key) => key;
    const decoderOnGpu = getDeviceSelectValue('local-inference-device') !== 'cpu';
    const encoderChoice = document.getElementById('local-encoder-device')?.value || 'auto';
    const encoderOnGpu = encoderChoice === 'gpu'
        || (encoderChoice === 'auto' && decoderOnGpu);

    const onGpu = t('localInference.placement.gpu');
    const onCpu = t('localInference.placement.cpu');
    const vram = getQwen3VramMb();
    const rows = [
        {
            name: t('localInference.part.decoder'),
            where: decoderOnGpu ? onGpu : onCpu,
            vram: decoderOnGpu ? formatVramMb(vram.decoder) : '—',
        },
        {
            name: t('localInference.part.encoder'),
            where: encoderOnGpu ? onGpu : onCpu,
            vram: encoderOnGpu ? formatVramMb(vram.encoder) : '—',
        },
    ];
    const totalMb = (decoderOnGpu ? vram.decoder : 0) + (encoderOnGpu ? vram.encoder : 0);

    box.innerHTML = rows
        .map((r) => `<div>${r.name} — ${r.where}，${t('localInference.vramLabel')} ${r.vram}</div>`)
        .join('')
        + `<div style="margin-top:4px;"><strong>${t('localInference.vramTotal')} ${
            totalMb > 0 ? formatVramMb(totalMb) : '—'}</strong></div>`;
}

// ===================== 本地推理设备（GPU/CPU） =====================
//
// 设备值是扁平字符串：'auto' | 'cpu' | 'vulkan:N'，与后端 / .env 共用。
// 列表由 /api/local-models/devices 枚举得到（后端跑在子进程里）。

const DEVICE_SELECT_IDS = ['local-inference-device', 'hymt2-local-device'];
let localModelDevices = [];
let localModelAutoDeviceIndex = null;

function sanitizeDeviceValue(value) {
    const normalized = String(value ?? '').trim().toLowerCase();
    if (normalized === 'cpu') return 'cpu';
    if (/^vulkan:\d+$/.test(normalized)) return normalized;
    return 'auto';  // 含旧值 'gpu'
}

/** 该设备值当前是否可用（'vulkan:N' 需要 N 真的存在）。 */
function isDeviceAvailable(value) {
    const normalized = sanitizeDeviceValue(value);
    if (normalized === 'auto' || normalized === 'cpu') return true;
    const index = parseInt(normalized.split(':')[1], 10);
    return localModelDevices.some((d) => Number(d.index) === index);
}

/** 保存的设备已经不在了就退回「自动」，避免一直指向一张拔掉的卡。 */
function resolveStoredDevice(value) {
    const normalized = sanitizeDeviceValue(value);
    if (isDeviceAvailable(normalized)) return normalized;
    console.warn(`保存的推理设备 ${normalized} 当前不可用，已回退到自动选择`);
    return 'auto';
}

/**
 * 设置下拉框的设备值。
 *
 * 设备选项是异步枚举出来的，配置加载往往早于枚举完成，这时直接赋值会因为没有
 * 对应 <option> 而被浏览器丢成空值。因此先记在 dataset.pendingDevice 上，等
 * renderDeviceOptions() 建好选项后再落到 value。
 */
function setDeviceSelectValue(select, value) {
    if (!select) return;
    const normalized = sanitizeDeviceValue(value);
    const hasOption = Array.from(select.options).some((opt) => opt.value === normalized);
    if (hasOption) {
        select.value = normalized;
        delete select.dataset.pendingDevice;
    } else {
        select.dataset.pendingDevice = normalized;
    }
}

/** 读取下拉框的设备值（选项还没枚举出来时读待定值，避免把用户的选择存丢）。 */
function getDeviceSelectValue(id) {
    const select = document.getElementById(id);
    if (!select) return 'auto';
    return sanitizeDeviceValue(select.dataset.pendingDevice ?? select.value);
}

/** 「载入默认设置」时优先选中自动挑出的独显，枚举不可用时退回 'auto'。 */
function getDefaultDeviceValue() {
    if (localModelAutoDeviceIndex === null || localModelAutoDeviceIndex === undefined) {
        return 'auto';
    }
    return `vulkan:${localModelAutoDeviceIndex}`;
}

function formatDeviceLabel(device) {
    const t = window.i18n ? window.i18n.t : (key) => key;
    const gb = Number(device.total_bytes || 0) / (1024 ** 3);
    const size = gb >= 0.1 ? ` · ${gb.toFixed(1)} GB` : '';
    const tag = device.discrete ? '' : ` · ${t('label.deviceIntegrated')}`;
    return `GPU ${device.index} — ${device.description}${size}${tag}`;
}

/** 把枚举到的 GPU 选项塞进两个下拉框（保持当前选中值）。 */
function renderDeviceOptions() {
    const t = window.i18n ? window.i18n.t : (key) => key;
    for (const id of DEVICE_SELECT_IDS) {
        const select = document.getElementById(id);
        if (!select) continue;
        const previous = select.dataset.pendingDevice ?? select.value;
        select.innerHTML = '';

        const autoOpt = document.createElement('option');
        autoOpt.value = 'auto';
        autoOpt.setAttribute('data-i18n', 'option.deviceAuto');
        autoOpt.textContent = t('option.deviceAuto');
        select.appendChild(autoOpt);

        for (const device of localModelDevices) {
            const opt = document.createElement('option');
            opt.value = `vulkan:${device.index}`;
            opt.textContent = formatDeviceLabel(device);
            select.appendChild(opt);
        }

        const cpuOpt = document.createElement('option');
        cpuOpt.value = 'cpu';
        cpuOpt.setAttribute('data-i18n', 'option.deviceCpu');
        cpuOpt.textContent = t('option.deviceCpu');
        select.appendChild(cpuOpt);

        setDeviceSelectValue(select, resolveStoredDevice(previous));
    }
    updateLocalInferenceDeviceState();
}

/** SenseVoice 固定 CPU，选它时禁用 ASR 的设备下拉框。 */
function updateLocalInferenceDeviceState() {
    const select = document.getElementById('local-inference-device');
    if (!select) return;
    const engine = document.getElementById('local-inference-engine')?.value || 'sensevoice';
    select.disabled = engine !== 'qwen3-asr';
}

async function loadLocalModelDevices() {
    if (!isLocalInferenceUiEnabled()) return;
    try {
        const response = await fetch(`${API_BASE}/local-models/devices`);
        if (!response.ok) return;
        const payload = await response.json();
        localModelDevices = Array.isArray(payload.devices) ? payload.devices : [];
        localModelAutoDeviceIndex = payload.auto_index ?? null;
    } catch (error) {
        console.warn('获取本地推理设备列表失败:', error);
        localModelDevices = [];
        localModelAutoDeviceIndex = null;
    }
    renderDeviceOptions();
}

function getLocalInferenceConfigFromForm() {
    return {
        engine: document.getElementById('local-inference-engine')?.value || 'sensevoice',
        backend: document.getElementById('local-inference-backend')?.value || 'local',
        server_url: (document.getElementById('local-inference-server-url')?.value || '').trim(),
        device: getDeviceSelectValue('local-inference-device'),
        encoder_device: document.getElementById('local-encoder-device')?.value || 'auto',
        incremental_asr: document.getElementById('local-incremental-asr')?.checked ?? true,
        incremental_trigger_silence:
            parseInt(document.getElementById('local-incremental-trigger-silence')?.value || '10', 10) / 1000,
        // 表单以毫秒为单位；对外配置接口沿用秒，在此换算
        incremental_min_interval:
            parseFloat(document.getElementById('local-incremental-min-interval')?.value || '300') / 1000,
        incremental_fallback_interval:
            parseFloat(document.getElementById('local-incremental-fallback-interval')?.value || '4000') / 1000,
    };
}

function applyLocalInferenceConfig(config) {
    if (!config) return;
    if (document.getElementById('local-inference-engine')) {
        document.getElementById('local-inference-engine').value = config.engine || 'sensevoice';
    }
    if (document.getElementById('local-inference-backend')) {
        document.getElementById('local-inference-backend').value = config.backend || 'local';
    }
    if (document.getElementById('local-inference-server-url')) {
        document.getElementById('local-inference-server-url').value = config.server_url || '';
    }
    setDeviceSelectValue(document.getElementById('local-inference-device'), config.device);
    const encoderSelect = document.getElementById('local-encoder-device');
    if (encoderSelect) {
        const encDev = String(config.encoder_device || 'auto');
        encoderSelect.value = ['auto', 'cpu', 'gpu'].includes(encDev) ? encDev : 'auto';
    }
    updateQwen3ModelPlacement();
    if (document.getElementById('local-incremental-asr')) {
        document.getElementById('local-incremental-asr').checked = config.incremental_asr ?? true;
    }
    if (document.getElementById('local-incremental-trigger-silence')) {
        // 新接口为秒；旧保存值 incremental_trigger_silence_ms 为毫秒，兼容迁移
        const triggerMs = config.incremental_trigger_silence != null
            ? config.incremental_trigger_silence * 1000
            : (config.incremental_trigger_silence_ms ?? 10);
        document.getElementById('local-incremental-trigger-silence').value = triggerMs;
    }
    // 表单以毫秒为单位展示；配置接口沿用秒
    if (document.getElementById('local-incremental-min-interval')) {
        document.getElementById('local-incremental-min-interval').value =
            (config.incremental_min_interval ?? 0.3) * 1000;
    }
    if (document.getElementById('local-incremental-fallback-interval')) {
        document.getElementById('local-incremental-fallback-interval').value =
            (config.incremental_fallback_interval ?? 4.0) * 1000;
    }
    updateLocalInferenceEngineHint();
    updateLocalInferenceDeviceState();
    updateLocalInferenceExecutionMode();
}

function updateLocalInferenceExecutionMode() {
    const remote = (document.getElementById('local-inference-backend')?.value || 'local') === 'remote';
    const serverGroup = document.getElementById('local-inference-server-group');
    if (serverGroup) serverGroup.style.display = remote ? '' : 'none';
    for (const id of ['local-inference-device', 'local-encoder-device', 'hymt2-local-device']) {
        const element = document.getElementById(id);
        if (!element) continue;
        element.disabled = remote || (id === 'local-inference-device'
            && (document.getElementById('local-inference-engine')?.value || '') !== 'qwen3-asr');
    }
    for (const id of ['local-inference-download-btn', 'local-hymt2-download-btn']) {
        const button = document.getElementById(id);
        if (button) button.style.display = remote ? 'none' : '';
    }
}

function getVadConfigFromForm() {
    // 表单以毫秒为单位；对外配置接口沿用秒，在此换算
    const secondsFromMs = (id, defaultMs) =>
        parseFloat(document.getElementById(id)?.value || String(defaultMs)) / 1000;
    return {
        enabled: document.getElementById('vad-enabled')?.checked ?? true,
        mode: document.getElementById('vad-mode')?.value || 'silero',
        threshold: parseFloat(document.getElementById('vad-threshold')?.value || '0.5'),
        min_speech_duration: secondsFromMs('vad-min-speech-duration', 1000),
        max_speech_duration: secondsFromMs('vad-max-speech-duration', 30000),
        silence_duration: secondsFromMs('vad-silence-duration', 800),
        pre_speech_duration: secondsFromMs('vad-pre-speech-duration', 500),
    };
}

function resolveVadConfig(config = {}) {
    const legacyAsr = config.asr || {};
    const legacyLocalInference = config.local_asr || {};
    const legacyMic = config.mic_control || {};
    const vad = config.vad || {};
    const hasUnifiedVadEnabled = Object.prototype.hasOwnProperty.call(vad, 'enabled');
    return {
        enabled:
            (hasUnifiedVadEnabled ? vad.enabled : undefined) ??
            (legacyMic.enable_vad_gating === true ? true : undefined) ??
            true,
        mode: vad.mode || legacyLocalInference.vad_mode || 'silero',
        threshold:
            vad.threshold ??
            legacyLocalInference.vad_threshold ??
            legacyAsr.vad_threshold ??
            0.5,
        min_speech_duration:
            vad.min_speech_duration ??
            legacyLocalInference.min_speech_duration ??
            1.0,
        max_speech_duration:
            vad.max_speech_duration ??
            legacyLocalInference.max_speech_duration ??
            30.0,
        silence_duration:
            vad.silence_duration ??
            legacyLocalInference.silence_duration ??
            ((legacyAsr.vad_silence_duration_ms ?? 800) / 1000),
        pre_speech_duration:
            vad.pre_speech_duration ??
            legacyLocalInference.pre_speech_duration ??
            0.5,
    };
}

function applyVadConfig(config) {
    const vad = resolveVadConfig({ vad: config || {} });
    if (document.getElementById('vad-enabled')) {
        document.getElementById('vad-enabled').checked = vad.enabled ?? true;
    }
    if (document.getElementById('vad-mode')) {
        document.getElementById('vad-mode').value = vad.mode || 'silero';
    }
    if (document.getElementById('vad-threshold')) {
        document.getElementById('vad-threshold').value = vad.threshold ?? 0.5;
    }
    // 表单以毫秒为单位展示；配置接口沿用秒
    if (document.getElementById('vad-min-speech-duration')) {
        document.getElementById('vad-min-speech-duration').value = (vad.min_speech_duration ?? 1.0) * 1000;
    }
    if (document.getElementById('vad-max-speech-duration')) {
        document.getElementById('vad-max-speech-duration').value = (vad.max_speech_duration ?? 30.0) * 1000;
    }
    if (document.getElementById('vad-silence-duration')) {
        document.getElementById('vad-silence-duration').value = (vad.silence_duration ?? 0.8) * 1000;
    }
    if (document.getElementById('vad-pre-speech-duration')) {
        document.getElementById('vad-pre-speech-duration').value = (vad.pre_speech_duration ?? 0.5) * 1000;
    }
}

function ensureLocalInferenceBackendOption() {
    const select = document.getElementById('asr-backend');
    if (!select) return;
    const t = window.i18n ? window.i18n.t : (key) => key;
    let option = select.querySelector('option[value="local"]');
    if (!option) {
        option = document.createElement('option');
        option.value = 'local';
        select.appendChild(option);
    }
    if (isLocalInferenceUiEnabled()) {
        option.disabled = false;
        option.setAttribute('data-i18n', 'asr.local');
        option.textContent = t('asr.local');
    } else {
        if (select.value === 'local') {
            select.value = 'qwen';
        }
        option.disabled = true;
        // 去掉 data-i18n，避免切语言时被覆盖成不带「需要 Local 版本」的原始文案
        option.removeAttribute('data-i18n');
        option.textContent = t('asr.local') + ' ' + t('local.needsLocalVersion');
    }
}

function ensureHymt2LocalBackendOption() {
    const select = document.getElementById('hymt2-backend-mode');
    if (!select) return;
    const t = window.i18n ? window.i18n.t : (key) => key;
    const option = select.querySelector('option[value="local"]');
    if (!option) return;
    if (isLocalInferenceUiEnabled()) {
        option.disabled = false;
        option.setAttribute('data-i18n', 'option.hymt2BackendLocal');
        option.textContent = t('option.hymt2BackendLocal');
        return;
    }
    if (select.value === 'local') {
        select.value = 'api';
        onHymt2BackendModeChange(false);
    }
    option.disabled = true;
    option.removeAttribute('data-i18n');
    option.textContent = t('option.hymt2BackendLocal') + ' ' + t('local.needsLocalVersion');
}

function sanitizeAsrBackendValue(value) {
    const normalized = value || 'qwen';
    if (normalized === 'local' && !isLocalInferenceUiEnabled()) {
        return 'qwen';
    }
    return normalized;
}

function setLocalModelBadge(badge, state) {
    if (!badge) return;
    const t = window.i18n ? window.i18n.t : (key) => key;
    const key = {
        ready: 'status.localModelReady',
        missing: 'status.localModelMissing',
        downloading: 'status.localModelDownloading',
        unknown: 'status.localModelChecking',
    }[state] || 'status.localModelChecking';
    badge.textContent = t(key);
    badge.setAttribute('data-i18n', key);
    badge.classList.toggle('is-ready', state === 'ready');
    badge.classList.toggle('is-missing', state === 'missing');
}

/**
 * 下载期间把 3 秒的常规轮询提到 1 秒，下载一结束立刻再查一次。
 *
 * 常规轮询用来看「模型在不在」，3 秒足够；但下载时它同时也是进度来源，而且下载完成那一刻
 * 若不马上复查，界面会在「已经下完了」和「显示未就绪」之间干等好几秒。
 */
const LOCAL_DOWNLOAD_POLL_MS = 1000;
let localDownloadPollTimer = null;

function syncDownloadPolling(wasRunning, isRunning) {
    if (isRunning && !localDownloadPollTimer) {
        localDownloadPollTimer = setInterval(() => {
            void refreshLocalInferenceStatus();
        }, LOCAL_DOWNLOAD_POLL_MS);
    } else if (!isRunning && localDownloadPollTimer) {
        clearInterval(localDownloadPollTimer);
        localDownloadPollTimer = null;
    }
    if (wasRunning && !isRunning) {
        // 刚下完：本次响应里的模型状态是下载结束前扫的，立刻重扫一次拿到「已就绪」
        void refreshLocalInferenceStatus();
    }
}

/**
 * 把下载进度画进某个状态框：一行文字 + 一条进度条。
 *
 * 后端拿不到 Content-Length 时 percent 为 null，此时画不确定态（来回滑动），
 * 而不是让进度条停在 0% 上，看起来像卡住了。
 */
function renderDownloadProgress(box, state) {
    const t = window.i18n ? window.i18n.t : (key) => key;
    box.textContent = '';
    // 内容是动态拼的，留着 data-i18n 会在切换语言时被静态译文覆盖掉
    box.removeAttribute('data-i18n');

    const line = document.createElement('div');
    line.className = 'local-download-line';
    line.textContent = state.stage === 'source-probe'
        ? t('status.downloadSourceProbe')
        : state.stage
        ? `${state.stage}${state.percent === null || state.percent === undefined ? '' : ` · ${state.percent}%`}`
        : (state.status || t('status.downloading'));
    box.appendChild(line);

    if (state.total_bytes) {
        const size = document.createElement('div');
        size.className = 'local-download-size';
        const mb = (value) => `${Math.round((value || 0) / (1024 * 1024))} MB`;
        size.textContent = `${mb(state.downloaded_bytes)} / ${mb(state.total_bytes)}`;
        box.appendChild(size);
    }

    const track = document.createElement('div');
    track.className = 'local-download-bar';
    const fill = document.createElement('span');
    if (typeof state.percent === 'number') {
        fill.style.width = `${Math.max(0, Math.min(100, state.percent))}%`;
    } else {
        track.classList.add('is-indeterminate');
    }
    track.appendChild(fill);
    box.appendChild(track);
}

function renderLocalInferenceStatus(payload) {
    renderLegacyLocalModels(payload);
    const box = document.getElementById('local-inference-status');
    const button = document.getElementById('local-inference-download-btn');
    const badge = document.getElementById('local-inference-badge');
    const t = window.i18n ? window.i18n.t : (key) => key;
    const engine = document.getElementById('local-inference-engine')?.value || 'sensevoice';
    const engineStatus = payload?.engines?.[engine] || payload?.models?.asr?.[engine];
    const wasRunning = localInferenceStatus.running;
    localInferenceStatus = payload?.download || localInferenceStatus;
    syncDownloadPolling(wasRunning, localInferenceStatus.running);

    // 下载状态只画在正在下载的那张卡片上：ASR 卡片认当前选中的引擎，Hy-MT2 卡片认 'hymt2'
    const downloadingThisEngine = localInferenceStatus.running
        && localInferenceStatus.engine === engine;

    if (box && button) {
        if (!payload || !engineStatus) {
            box.textContent = t('hint.localInferenceNotChecked');
            setLocalModelBadge(badge, 'unknown');
            button.disabled = false;
        } else if (downloadingThisEngine) {
            renderDownloadProgress(box, localInferenceStatus);
            setLocalModelBadge(badge, 'downloading');
            button.disabled = true;
        } else if (engineStatus.ready) {
            box.textContent = t('status.localInferenceReady', { engine: engineStatus.display_name || engine });
            setLocalModelBadge(badge, 'ready');
            button.disabled = false;
        } else {
            const issues = [];
            if (Array.isArray(engineStatus.runtime_issues) && engineStatus.runtime_issues.length) {
                issues.push(`${t('label.dependencies')}: ${engineStatus.runtime_issues.join(', ')}`);
            }
            if (engineStatus.error) {
                issues.push(engineStatus.error);
            }
            if (Array.isArray(engineStatus.missing) && engineStatus.missing.length) {
                issues.push(t('hint.localInferenceNeedsDownload'));
            }
            box.textContent = issues.length
                ? issues.join(' | ')
                : t('hint.localInferenceNeedsDownload');
            setLocalModelBadge(badge, 'missing');
            button.disabled = false;
        }
        // 后端一次只跑一个下载任务，别的模型在下时这个按钮点了也只会拿到 409
        if (localInferenceStatus.running) {
            button.disabled = true;
        }
    }

    // 渲染 Hy-MT2 本地模型状态：完整管理在「本地模型」卡片，翻译API设置里只显示一行简要状态
    const hymt2Status = payload?.hymt2 || payload?.models?.translation?.hymt2;
    const hymt2Badge = document.getElementById('local-hymt2-badge');
    const hymt2CardStatusBox = document.getElementById('local-hymt2-status-box');
    const hymt2SettingsStatusBox = document.getElementById('hymt2-local-status');

    if (hymt2Status) {
        const isReady = !!hymt2Status.ready;
        const modelName = hymt2Status.model_file || '';
        const engine = hymt2Status.engine || null;
        const engineKey = engine
            ? (engine.loading ? 'status.hymt2EngineLoading'
              : engine.loaded ? 'status.hymt2EngineLoaded' : null)
            : null;
        const engineText = engineKey ? t(engineKey) : '';

        const hymt2Downloading = localInferenceStatus.running
            && localInferenceStatus.engine === 'hymt2';

        setLocalModelBadge(hymt2Badge, hymt2Downloading ? 'downloading' : (isReady ? 'ready' : 'missing'));
        if (hymt2CardStatusBox) {
            if (hymt2Downloading) {
                renderDownloadProgress(hymt2CardStatusBox, localInferenceStatus);
            } else {
                hymt2CardStatusBox.textContent = isReady
                    ? (engineText || t('status.localModelReady')) + (modelName ? ` (${modelName})` : '')
                    : t('status.hymt2Missing');
            }
        }
        const hymt2Button = document.getElementById('local-hymt2-download-btn');
        if (hymt2Button) {
            hymt2Button.disabled = localInferenceStatus.running;
        }
        if (hymt2SettingsStatusBox) {
            const key = isReady
                ? (engineKey || 'status.hymt2LocalReady')
                : 'status.hymt2LocalMissing';
            hymt2SettingsStatusBox.textContent = t(key);
            hymt2SettingsStatusBox.setAttribute('data-i18n', key);
        }
    }
}

function focusLocalModelsCard() {
    const card = document.getElementById('local-inference-card');
    const content = document.getElementById('local-inference-settings');
    if (!card) return;
    if (content && content.classList.contains('collapsed')) {
        toggleCollapsible('local-inference-settings');
    }
    card.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function downloadHymt2Model() {
    const t = window.i18n ? window.i18n.t : (key) => key;
    const button = document.getElementById('local-hymt2-download-btn');
    if (button) button.disabled = true;
    try {
        const response = await fetch(`${API_BASE}/local-models/download`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                engine: 'hymt2',
            }),
        });
        const result = await response.json();
        if (!response.ok || !result.success) {
            throw new Error(result.message || 'download failed');
        }
        showMessage(t('msg.localInferenceDownloadStarted'), 'success');
        await refreshLocalInferenceStatus();
    } catch (error) {
        console.error('下载本地 Hy-MT2 失败:', error);
        showMessage(t('msg.localInferenceDownloadFailed') + ': ' + error.message, 'error');
    } finally {
        if (button) button.disabled = false;
    }
}

/**
 * 同步 Hy-MT2 接入方式对应的子分组显示。
 *
 * persist 仅在用户手动改动下拉框时为 true；配置加载/回填阶段必须传 false，否则一次
 * 页面刷新就会被记成「用户编辑」，让本地配置在与后端对账时无条件覆盖服务器。
 */
function onHymt2BackendModeChange(persist = true) {
    const mode = document.getElementById('hymt2-backend-mode')?.value || 'api';
    const apiSubgroup = document.getElementById('hymt2-api-subgroup');
    const localSubgroup = document.getElementById('hymt2-local-subgroup');
    if (apiSubgroup) apiSubgroup.style.display = mode === 'api' ? 'block' : 'none';
    if (localSubgroup) localSubgroup.style.display = mode === 'local' ? 'block' : 'none';
    if (mode === 'local') {
        void refreshLocalInferenceStatus();
    }
    if (persist) {
        onSettingChange();
    }
}

async function refreshLocalInferenceStatus() {
    try {
        const response = await fetch(`${API_BASE}/local-models/status`);
        if (!response.ok) return;
        const payload = await response.json();
        renderLocalInferenceStatus(payload);
    } catch (error) {
        console.warn('获取本地模型状态失败:', error);
    }
}

let legacyLocalModels = null;

function renderLegacyLocalModels(payload) {
    legacyLocalModels = payload?.models?.legacy || null;
    const button = document.getElementById('local-legacy-cleanup-btn');
    const size = document.getElementById('local-legacy-cleanup-size');
    if (!button) return;
    button.hidden = !legacyLocalModels?.count;
    button.disabled = !!payload?.download?.running || !legacyLocalModels?.can_cleanup;
    if (size) size.textContent = legacyLocalModels?.count
        ? `${(legacyLocalModels.bytes / 1024 / 1024).toFixed(1)} MiB` : '';
}

async function cleanupLegacyLocalModels() {
    const t = window.i18n ? window.i18n.t : (key) => key;
    if (!legacyLocalModels?.count || !legacyLocalModels.can_cleanup) return;
    if (!confirm(t('msg.localLegacyCleanupConfirm', {
        path: legacyLocalModels.models_dir,
        size: (legacyLocalModels.bytes / 1024 / 1024).toFixed(1),
    }))) return;
    const button = document.getElementById('local-legacy-cleanup-btn');
    if (button) button.disabled = true;
    try {
        const response = await fetch(`${API_BASE}/local-inference/legacy-cleanup`, { method: 'POST' });
        const result = await response.json();
        if (!response.ok || !result.success) throw new Error(result.message || t('msg.localLegacyCleanupFailed'));
        if (result.failed?.length) alert(t('msg.localLegacyCleanupPartial', { count: result.failed.length }));
    } catch (error) {
        alert(`${t('msg.localLegacyCleanupFailed')}: ${error.message}`);
    } finally {
        await refreshLocalInferenceStatus();
    }
}

async function downloadLocalInferenceModels() {
    const t = window.i18n ? window.i18n.t : (key) => key;
    if (!isLocalInferenceUiEnabled()) return;
    const localConfig = getLocalInferenceConfigFromForm();
    const button = document.getElementById('local-inference-download-btn');
    if (button) {
        button.disabled = true;
    }
    try {
        const response = await fetch(`${API_BASE}/local-inference/download`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                engine: localConfig.engine,
            }),
        });
        const result = await response.json();
        if (!response.ok || !result.success) {
            throw new Error(result.message || 'download failed');
        }
        showMessage(t('msg.localInferenceDownloadStarted'), 'success');
        await refreshLocalInferenceStatus();
    } catch (error) {
        console.error('下载本地 ASR 失败:', error);
        showMessage(t('msg.localInferenceDownloadFailed') + ': ' + error.message, 'error');
        if (button) {
            button.disabled = false;
        }
    }
}

function updateLocalInferenceUiVisibility() {
    const card = document.getElementById('local-inference-card');
    if (!card) return;
    ensureLocalInferenceBackendOption();
    ensureHymt2LocalBackendOption();
    if (isLocalInferenceUiEnabled()) {
        card.style.display = 'block';
        updateLocalInferenceEngineHint();
        updateQwen3ModelPlacement();
        void loadLocalModelDevices();
        void refreshLocalInferenceStatus();
        updateLocalInferenceExecutionMode();
    } else {
        card.style.display = 'none';
    }
}

function onLocalInferenceSettingChange(changedElement = null) {
    if (!isLocalInferenceUiEnabled()) return;
    if (changedElement && changedElement.id === 'local-inference-engine') {
        updateLocalInferenceEngineHint();
        updateLocalInferenceDeviceState();
        void refreshLocalInferenceStatus();
    }
    // 引擎/运行位置/编码器位置任一变化都会改变显存分布，重画那张分项表
    if (changedElement && ['local-inference-engine', 'local-inference-device',
        'local-encoder-device', 'local-inference-backend'].includes(changedElement.id)) {
        updateQwen3ModelPlacement();
    }
    if (changedElement && ['local-inference-backend', 'local-inference-server-url'].includes(changedElement.id)) {
        updateLocalInferenceExecutionMode();
        void refreshLocalInferenceStatus();
    }
    updateLocalInferenceExecutionMode();
    onSettingChange(changedElement);
}

async function loadServerFeatures() {
    try {
        const response = await fetch(`${API_BASE}/features`);
        if (!response.ok) return;
        featureFlags = await response.json();
        updateLocalInferenceUiVisibility();
    } catch (error) {
        console.warn('加载功能开关失败:', error);
    }
}

function isVrcxBridgeButtonVisible() {
    return localStorage.getItem(VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY) === 'true';
}

function setVrcxBridgeStatusText(messageId, params = {}) {
    const statusEl = document.getElementById('vrcx-bridge-status');
    if (!statusEl) return;
    const t = window.i18n ? window.i18n.t : (key) => key;
    statusEl.textContent = t(messageId, params);
    statusEl.setAttribute('data-i18n', messageId);
}

function updateVrcxBridgeControlsVisibility() {
    const visible = isVrcxBridgeButtonVisible();
    const toggle = document.getElementById('show-vrcx-bridge-button');
    const controls = document.getElementById('vrcx-bridge-controls');
    if (toggle) {
        toggle.checked = visible;
    }
    if (controls) {
        controls.style.display = visible ? 'flex' : 'none';
    }
    if (visible) {
        void refreshVrcxBridgeStatus();
    }
}

function onVrcxBridgeVisibilityChange() {
    const toggle = document.getElementById('show-vrcx-bridge-button');
    localStorage.setItem(
        VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY,
        toggle && toggle.checked ? 'true' : 'false',
    );
    updateVrcxBridgeControlsVisibility();
}

function loadVrcxBridgeUiPreference() {
    if (!localStorage.getItem(VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY)) {
        localStorage.setItem(VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY, 'false');
    }
    updateVrcxBridgeControlsVisibility();
}

async function writeTextToClipboard(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
        try {
            await navigator.clipboard.writeText(text);
            return true;
        } catch (error) {
            console.warn('Clipboard API failed, using fallback:', error);
        }
    }

    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.left = '-9999px';
    textarea.style.top = '0';
    document.body.appendChild(textarea);
    textarea.focus();
    textarea.select();
    let ok = false;
    try {
        ok = document.execCommand('copy');
    } finally {
        document.body.removeChild(textarea);
    }
    return ok;
}

async function copyVrcxBridgeScript() {
    const button = document.getElementById('copy-vrcx-bridge-btn');
    const t = window.i18n ? window.i18n.t : (key) => key;
    if (button) {
        button.disabled = true;
        button.textContent = t('btn.copying');
    }

    try {
        const response = await fetch(`${API_BASE}/vrcx-bridge/script`, { cache: 'no-store' });
        const payload = await response.json();
        if (!response.ok || !payload.success || !payload.script) {
            throw new Error(payload.message || 'script unavailable');
        }

        const copied = await writeTextToClipboard(payload.script);
        if (!copied) {
            throw new Error('clipboard unavailable');
        }
        setVrcxBridgeStatusText('status.vrcxBridgeWaiting');
        showLocalizedMessage('msg.vrcxBridgeScriptCopied', 'success');
        void refreshVrcxBridgeStatus();
    } catch (error) {
        console.error('复制 VRCX 上下文脚本失败:', error);
        showLocalizedMessage('msg.vrcxBridgeScriptCopyFailed', 'error');
    } finally {
        if (button) {
            button.disabled = false;
            button.textContent = t('btn.copyVrcxBridgeScript');
        }
    }
}

async function refreshVrcxBridgeStatus() {
    if (!isVrcxBridgeButtonVisible()) return;
    try {
        const response = await fetch(`${API_BASE}/vrcx-bridge/status`, { cache: 'no-store' });
        if (!response.ok) return;
        const status = await response.json();
        if (status.connected) {
            const ageSeconds = Math.max(0, Math.round((status.ageMs || 0) / 1000));
            setVrcxBridgeStatusText('status.vrcxBridgeConnected', { seconds: ageSeconds });
        } else if (status.ageMs != null) {
            setVrcxBridgeStatusText('status.vrcxBridgeStale');
        } else {
            setVrcxBridgeStatusText('status.vrcxBridgeIdle');
        }
    } catch (error) {
        console.warn('获取 VRCX 上下文桥接状态失败:', error);
    }
}

const LANGUAGE_OPTIONS = [
    { code: 'zh-CN', labelKey: 'lang.zhCN' },
    { code: 'zh-TW', labelKey: 'lang.zhTW' },
    { code: 'en', labelKey: 'lang.en' },
    { code: 'en-GB', labelKey: 'lang.enGB' },
    { code: 'ja', labelKey: 'lang.ja' },
    { code: 'ko', labelKey: 'lang.ko' },
    { code: 'ar', labelKey: 'lang.ar' },
    { code: 'de', labelKey: 'lang.de' },
    { code: 'es', labelKey: 'lang.es' },
    { code: 'fr', labelKey: 'lang.fr' },
    { code: 'id', labelKey: 'lang.id' },
    { code: 'it', labelKey: 'lang.it' },
    { code: 'pt', labelKey: 'lang.pt' },
    { code: 'ru', labelKey: 'lang.ru' },
    { code: 'th', labelKey: 'lang.th' },
    { code: 'tl', labelKey: 'lang.tl' },
    { code: 'tr', labelKey: 'lang.tr' },
];

/** 语音识别源语言下拉：中文/英文不展示地区变体（仅 zh、en） */
const SOURCE_LANGUAGE_COMBO_OPTIONS = [
    { code: 'zh', labelKey: 'lang.asrZh' },
    { code: 'en', labelKey: 'lang.en' },
    { code: 'ja', labelKey: 'lang.ja' },
    { code: 'ko', labelKey: 'lang.ko' },
    { code: 'ar', labelKey: 'lang.ar' },
    { code: 'de', labelKey: 'lang.de' },
    { code: 'es', labelKey: 'lang.es' },
    { code: 'fr', labelKey: 'lang.fr' },
    { code: 'id', labelKey: 'lang.id' },
    { code: 'it', labelKey: 'lang.it' },
    { code: 'pt', labelKey: 'lang.pt' },
    { code: 'ru', labelKey: 'lang.ru' },
    { code: 'th', labelKey: 'lang.th' },
    { code: 'tl', labelKey: 'lang.tl' },
    { code: 'tr', labelKey: 'lang.tr' },
];

function normalizeSourceLanguageInputValue(stored) {
    const s = stored == null ? '' : String(stored).trim();
    const lower = s.toLowerCase();
    if (!s || lower === 'auto' || lower === 'auto-detect') {
        return '';
    }
    if (lower === 'zh' || lower === 'zh-cn' || lower === 'zh-tw' || lower === 'zh-hans' || lower === 'zh-hant') {
        return 'zh';
    }
    if (lower === 'en' || lower === 'en-gb' || lower === 'en-us') {
        return 'en';
    }
    return s;
}

function getSourceLanguageEffective() {
    const el = document.getElementById('source-language');
    if (!el) return 'auto';
    const raw = el.value.trim();
    const lower = raw.toLowerCase();
    if (!raw || lower === 'auto' || lower === 'auto-detect') {
        return 'auto';
    }
    if (lower === 'zh' || lower === 'zh-cn' || lower === 'zh-tw' || lower === 'zh-hans' || lower === 'zh-hant') {
        return 'zh';
    }
    if (lower === 'en' || lower === 'en-gb' || lower === 'en-us') {
        return 'en';
    }
    return raw;
}

function normalizeSourceLanguageInputOnBlur(input) {
    const v = input.value.trim().toLowerCase();
    if (!v || v === 'auto' || v === 'auto-detect') {
        input.value = '';
    } else if (v === 'zh-cn' || v === 'zh-tw' || v === 'zh-hans' || v === 'zh-hant') {
        input.value = 'zh';
    } else if (v === 'en-gb' || v === 'en-us') {
        input.value = 'en';
    }
}

function applySourceLanguageInputFromStored(stored) {
    const el = document.getElementById('source-language');
    if (!el) return;
    el.value = normalizeSourceLanguageInputValue(stored);
}

/** 手动指定的源语言是否为 zh / en / ja / ko（不含 auto） */
function sourceLanguageIsCjkeFamily(effective) {
    if (effective === 'auto' || !effective) {
        return false;
    }
    const norm = String(effective).trim().toLowerCase();
    return norm === 'zh' || norm === 'en' || norm === 'ja' || norm === 'ko';
}

/** 浏览器首选界面语言是否为中英日韩；无法读取时返回 undefined */
function isBrowserPrimaryLanguageCjke() {
    if (typeof navigator === 'undefined') {
        return undefined;
    }
    const list = Array.isArray(navigator.languages) && navigator.languages.length
        ? navigator.languages
        : [navigator.language || navigator.userLanguage || ''].filter(Boolean);
    if (!list.length) {
        return undefined;
    }
    const raw = String(list[0]).trim();
    if (!raw) {
        return undefined;
    }
    const s = raw.toLowerCase().replace(/_/g, '-');
    if (s === 'zh' || s.startsWith('zh-')) return true;
    if (s === 'en' || s.startsWith('en-')) return true;
    if (s === 'ja' || s.startsWith('ja-')) return true;
    if (s === 'ko' || s.startsWith('ko-')) return true;
    return false;
}

function shouldAutoUseGenericLanguageDetector() {
    const primCjke = isBrowserPrimaryLanguageCjke();
    if (primCjke === false) {
        return true;
    }
    const effective = getSourceLanguageEffective();
    if (effective !== 'auto' && !sourceLanguageIsCjkeFamily(effective)) {
        return true;
    }
    return false;
}

/** 与中日韩英检测器匹配：手动选了中英日韩，或自动检测且浏览器首选为中英日韩 */
function shouldAutoUseCjkeLanguageDetector() {
    if (shouldAutoUseGenericLanguageDetector()) {
        return false;
    }
    const effective = getSourceLanguageEffective();
    if (sourceLanguageIsCjkeFamily(effective)) {
        return true;
    }
    if (effective === 'auto' && isBrowserPrimaryLanguageCjke() === true) {
        return true;
    }
    return false;
}

/** 按源语言 / 浏览器语言自动在 fasttext 与 cjke 之间切换；其它类型（如 enzh）在命中规则时也会被覆盖 */
function applyAutoLanguageDetectorIfNeeded() {
    const sel = document.getElementById('language-detector');
    if (!sel) return false;
    if (shouldAutoUseGenericLanguageDetector()) {
        if (sel.value === 'fasttext') return false;
        sel.value = 'fasttext';
        return true;
    }
    if (shouldAutoUseCjkeLanguageDetector()) {
        if (sel.value === 'cjke') return false;
        sel.value = 'cjke';
        return true;
    }
    return false;
}

const LLM_PARALLEL_FASTEST_MODES = ['off', 'final_only', 'all'];
const DEFAULT_LLM_TEMPLATE_NAME = 'deepseek-v4-flash';
const SIMPLE_MODE_LLM_TEMPLATE_NAME = 'deepseek-v4-flash';
const SIMPLE_MODE_LLM_BASE_URL = 'https://api.deepseek.com';
const SIMPLE_MODE_LLM_EXTRA_BODY_JSON = '{"thinking": {"type": "disabled"}}';

const LLM_TEMPLATE_CONFIGS = {
    'dashscope-qwen35-flash': {
        baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        model: 'qwen3.5-flash',
        extraBody: '{"enable_thinking": false}',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateDashscopeQwenFlash',
        copyDashscopeKey: true,
    },
    'dashscope-qwen35-plus': {
        baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        model: 'qwen3.5-plus',
        extraBody: '{"enable_thinking": false}',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateDashscopeQwenPlus',
        copyDashscopeKey: true,
    },
    'deepseek-v4-flash': {
        baseUrl: 'https://api.deepseek.com',
        model: 'deepseek-v4-flash',
        extraBody: '{"thinking": {"type": "disabled"}}',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateDeepSeekV4Flash',
    },
    openrouter: {
        baseUrl: 'https://openrouter.ai/api/v1',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateOpenRouter',
    },
    mercury2: {
        baseUrl: 'https://api.inceptionlabs.ai/v1',
        model: 'mercury-2',
        extraBody: '',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateMercury2',
    },
    custom1: {
        baseUrl: '',
        model: '',
        extraBody: '',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateCustom1',
        isCustom: true,
    },
    custom2: {
        baseUrl: '',
        model: '',
        extraBody: '',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateCustom2',
        isCustom: true,
    },
    custom3: {
        baseUrl: '',
        model: '',
        extraBody: '',
        parallelFastestMode: 'off',
        providerLabelKey: 'btn.llmTemplateCustom3',
        isCustom: true,
    },
};

function resolveLLMParallelFastestModeFromStoredTranslation(trans) {
    if (!trans) return 'off';
    const raw = trans.llm_parallel_fastest_mode;
    if (LLM_PARALLEL_FASTEST_MODES.includes(raw)) {
        return raw;
    }
    if (typeof trans.enable_llm_parallel_fastest === 'boolean') {
        return trans.enable_llm_parallel_fastest ? 'final_only' : 'off';
    }
    return 'off';
}

function setLLMParallelFastestModeSelect(value) {
    const el = document.getElementById('llm-parallel-fastest-mode');
    if (!el) return;
    el.value = LLM_PARALLEL_FASTEST_MODES.includes(value) ? value : 'off';
}

function getLLMParallelFastestModeSelect() {
    const el = document.getElementById('llm-parallel-fastest-mode');
    if (!el) return 'off';
    return LLM_PARALLEL_FASTEST_MODES.includes(el.value) ? el.value : 'off';
}

let activeLLMTemplate = null;
// Key 输入框是否已从 localStorage 槽位回填完成。
// 回填完成前禁止持久化/上报 Key：此时输入框为空，写槽位等于删除已存 Key，
// 发给后端等于清空进程内凭据。
let llmSecretInputsHydrated = false;

function isValidLLMTemplateName(templateName) {
    return !!(templateName && Object.prototype.hasOwnProperty.call(LLM_TEMPLATE_CONFIGS, templateName));
}

function normalizeLLMTemplateName(templateName) {
    return isValidLLMTemplateName(templateName) ? templateName : '';
}

function isCustomLLMTemplate(templateName) {
    return !!(templateName && LLM_TEMPLATE_CONFIGS[templateName]?.isCustom);
}

function inferLLMTemplateFromCurrentFields() {
    const baseUrl = (document.getElementById('llm-base-url')?.value || '').trim();
    const model = (document.getElementById('llm-model')?.value || '').trim();

    for (const [templateName, templateConfig] of Object.entries(LLM_TEMPLATE_CONFIGS)) {
        if (templateConfig.isCustom) {
            const storedBaseUrl = getStoredLLMTemplateBaseUrl(templateName);
            const storedModel = getStoredLLMTemplateModel(templateName);
            if (!(storedBaseUrl || storedModel)) {
                continue;
            }
            if (baseUrl === storedBaseUrl && model === storedModel) {
                return templateName;
            }
            continue;
        }
        if (baseUrl !== templateConfig.baseUrl) {
            continue;
        }
        if (Object.prototype.hasOwnProperty.call(templateConfig, 'model')) {
            if (model === templateConfig.model) {
                return templateName;
            }
            continue;
        }
        if (baseUrl === templateConfig.baseUrl) {
            return templateName;
        }
    }

    return null;
}

function updateLLMTemplateButtonStates() {
    const selectedTemplate = getSelectedLLMTemplateName();
    document.querySelectorAll('[data-llm-template]').forEach((button) => {
        const isSelected = button.getAttribute('data-llm-template') === selectedTemplate;
        button.classList.toggle('active', isSelected);
        button.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
    });
}

function updateLLMTemplateFieldLocks() {
    const baseUrlInput = document.getElementById('llm-base-url');
    if (!baseUrlInput) return;

    const selectedTemplate = getSelectedLLMTemplateName();
    const isEditable = isCustomLLMTemplate(selectedTemplate);
    baseUrlInput.readOnly = !isEditable;
    baseUrlInput.classList.toggle('readonly-field', !isEditable);
}

function setSelectedLLMTemplateName(templateName, persist = true) {
    const isSimpleMode = document.body.classList.contains('mode-simple');
    const targetTemplateName = isSimpleMode ? SIMPLE_MODE_LLM_TEMPLATE_NAME : templateName;
    const normalized = normalizeLLMTemplateName(targetTemplateName) || DEFAULT_LLM_TEMPLATE_NAME;
    activeLLMTemplate = normalized;
    if (persist) {
        localStorage.setItem(LLM_SELECTED_TEMPLATE_STORAGE_KEY, normalized);
    }
    updateLLMTemplateButtonStates();
    updateLLMTemplateFieldLocks();
    return normalized;
}

function getSelectedLLMTemplateName() {
    if (document.body.classList.contains('mode-simple')) {
        return SIMPLE_MODE_LLM_TEMPLATE_NAME;
    }
    const normalizedActive = normalizeLLMTemplateName(activeLLMTemplate);
    if (normalizedActive) {
        return normalizedActive;
    }
    const storedTemplate = normalizeLLMTemplateName(localStorage.getItem(LLM_SELECTED_TEMPLATE_STORAGE_KEY));
    return storedTemplate || DEFAULT_LLM_TEMPLATE_NAME;
}

function hasAnyLLMConnectionFieldValue() {
    return !!(
        (document.getElementById('llm-base-url')?.value || '').trim()
        || (document.getElementById('llm-model')?.value || '').trim()
        || (document.getElementById('llm-api-key')?.value || '').trim()
        || (document.getElementById('openai-compat-extra-body-json')?.value || '').trim()
        || getLLMParallelFastestModeSelect() !== 'off'
    );
}

function ensureSelectedLLMTemplate(configTranslation = null) {
    if (document.body.classList.contains('mode-simple')) {
        setSelectedLLMTemplateName(SIMPLE_MODE_LLM_TEMPLATE_NAME);
        return SIMPLE_MODE_LLM_TEMPLATE_NAME;
    }
    // Check if the template saved in backend config or localStorage is non-existent/invalid.
    // If it was non-empty and is now invalid, we default to deepseek-v4-flash.
    let invalidTemplateDetected = false;
    let originalTemplateName = '';

    if (configTranslation && configTranslation.llm_template) {
        originalTemplateName = configTranslation.llm_template;
        if (!isValidLLMTemplateName(originalTemplateName)) {
            invalidTemplateDetected = true;
        }
    } else {
        const storedTemplate = localStorage.getItem(LLM_SELECTED_TEMPLATE_STORAGE_KEY);
        if (storedTemplate) {
            originalTemplateName = storedTemplate;
            if (!isValidLLMTemplateName(originalTemplateName)) {
                invalidTemplateDetected = true;
            }
        }
    }

    if (invalidTemplateDetected) {
        console.warn(`Detected non-existent/removed LLM template '${originalTemplateName}'. Defaulting to deepseek-v4-flash.`);
        // Default to deepseek-v4-flash and apply its configurations
        applyLLMTemplate(SIMPLE_MODE_LLM_TEMPLATE_NAME);
        return SIMPLE_MODE_LLM_TEMPLATE_NAME;
    }

    const configTemplate = normalizeLLMTemplateName(configTranslation?.llm_template);
    if (configTemplate) {
        return setSelectedLLMTemplateName(configTemplate);
    }

    const storedTemplate = normalizeLLMTemplateName(localStorage.getItem(LLM_SELECTED_TEMPLATE_STORAGE_KEY));
    if (storedTemplate) {
        activeLLMTemplate = storedTemplate;
        updateLLMTemplateButtonStates();
        updateLLMTemplateFieldLocks();
        return storedTemplate;
    }

    const inferredTemplate = inferLLMTemplateFromCurrentFields();
    if (inferredTemplate) {
        setSelectedLLMTemplateName(inferredTemplate);
        persistCurrentLLMTemplateState();
        return inferredTemplate;
    }

    setSelectedLLMTemplateName(DEFAULT_LLM_TEMPLATE_NAME);
    if (hasAnyLLMConnectionFieldValue()) {
        persistCurrentLLMTemplateState();
    }
    return DEFAULT_LLM_TEMPLATE_NAME;
}

function getLLMTemplateKeyStorageKey(templateName) {
    return templateName ? `${LLM_TEMPLATE_KEY_STORAGE_PREFIX}${templateName}` : null;
}

function getLLMTemplateBaseUrlStorageKey(templateName) {
    return templateName ? `${LLM_TEMPLATE_BASEURL_STORAGE_PREFIX}${templateName}` : null;
}

function getLLMTemplateModelStorageKey(templateName) {
    return templateName ? `${LLM_TEMPLATE_MODEL_STORAGE_PREFIX}${templateName}` : null;
}

function getLLMTemplateExtraBodyStorageKey(templateName) {
    return templateName ? `${LLM_TEMPLATE_EXTRABODY_STORAGE_PREFIX}${templateName}` : null;
}

function getLLMTemplateParallelStorageKey(templateName) {
    return templateName ? `${LLM_TEMPLATE_PARALLEL_STORAGE_PREFIX}${templateName}` : null;
}

function getCurrentLLMTemplateName() {
    return getSelectedLLMTemplateName();
}

function getStoredLLMTemplateKey(templateName) {
    const storageKey = getLLMTemplateKeyStorageKey(templateName);
    if (!storageKey) return '';
    return localStorage.getItem(storageKey) || '';
}

function setStoredLLMTemplateKey(templateName, value) {
    const storageKey = getLLMTemplateKeyStorageKey(templateName);
    if (!storageKey) return;

    const normalized = (value || '').trim();
    if (normalized) {
        localStorage.setItem(storageKey, normalized);
    } else if (llmSecretInputsHydrated) {
        // 只有在输入框完成回填之后，才允许"清空输入 = 删除已存 Key"。
        // 启动窗口期的空值写入多半来自模板回退分支，会把用户保存的 Key 误删。
        localStorage.removeItem(storageKey);
    }
}

function getStoredLLMTemplateBaseUrl(templateName) {
    const storageKey = getLLMTemplateBaseUrlStorageKey(templateName);
    if (!storageKey) return '';
    return localStorage.getItem(storageKey) || '';
}

function setStoredLLMTemplateBaseUrl(templateName, value) {
    const storageKey = getLLMTemplateBaseUrlStorageKey(templateName);
    if (!storageKey) return;

    const normalized = (value || '').trim();
    if (normalized) {
        localStorage.setItem(storageKey, normalized);
    } else {
        localStorage.removeItem(storageKey);
    }
}

function getStoredLLMTemplateModel(templateName) {
    const storageKey = getLLMTemplateModelStorageKey(templateName);
    if (!storageKey) return '';
    return localStorage.getItem(storageKey) || '';
}

function setStoredLLMTemplateModel(templateName, value) {
    const storageKey = getLLMTemplateModelStorageKey(templateName);
    if (!storageKey) return;

    const normalized = (value || '').trim();
    if (normalized) {
        localStorage.setItem(storageKey, normalized);
    } else {
        localStorage.removeItem(storageKey);
    }
}

/** @returns {string | null} 有记录则为字符串（可为 "" 表示用户明确留空）；从未保存过则为 null */
function getStoredLLMTemplateExtraBody(templateName) {
    const storageKey = getLLMTemplateExtraBodyStorageKey(templateName);
    if (!storageKey) return null;
    return localStorage.getItem(storageKey);
}

function setStoredLLMTemplateExtraBody(templateName, value) {
    const storageKey = getLLMTemplateExtraBodyStorageKey(templateName);
    if (!storageKey) return;
    const normalized = value == null ? '' : String(value).trim();
    localStorage.setItem(storageKey, normalized);
}

function getStoredLLMTemplateParallelMode(templateName) {
    const storageKey = getLLMTemplateParallelStorageKey(templateName);
    if (!storageKey) return '';
    const value = localStorage.getItem(storageKey) || '';
    return LLM_PARALLEL_FASTEST_MODES.includes(value) ? value : '';
}

function setStoredLLMTemplateParallelMode(templateName, value) {
    const storageKey = getLLMTemplateParallelStorageKey(templateName);
    if (!storageKey) return;

    const normalized = LLM_PARALLEL_FASTEST_MODES.includes(value) ? value : 'off';
    localStorage.setItem(storageKey, normalized);
}

function persistCurrentLLMTemplateBaseUrl() {
    persistLLMTemplateBaseUrl(getCurrentLLMTemplateName());
}

function persistLLMTemplateBaseUrl(templateName) {
    const baseUrlInput = document.getElementById('llm-base-url');
    if (!templateName || !baseUrlInput || !isCustomLLMTemplate(templateName)) return;

    setStoredLLMTemplateBaseUrl(templateName, baseUrlInput.value);
}

function persistCurrentLLMTemplateKey() {
    persistLLMTemplateKey(getCurrentLLMTemplateName());
}

function persistLLMTemplateKey(templateName) {
    const keyInput = document.getElementById('llm-api-key');
    if (!templateName || !keyInput) return;

    setStoredLLMTemplateKey(templateName, keyInput.value);
}

function persistCurrentLLMTemplateModel() {
    persistLLMTemplateModel(getCurrentLLMTemplateName());
}

function persistLLMTemplateModel(templateName) {
    const modelInput = document.getElementById('llm-model');
    if (!templateName || !modelInput) return;

    if (templateName === 'openrouter' || isCustomLLMTemplate(templateName)) {
        setStoredLLMTemplateModel(templateName, modelInput.value);
    }
}

function persistCurrentLLMTemplateExtraBody() {
    persistLLMTemplateExtraBody(getCurrentLLMTemplateName());
}

function persistLLMTemplateExtraBody(templateName) {
    const extraInput = document.getElementById('openai-compat-extra-body-json');
    if (!templateName || !extraInput) return;

    setStoredLLMTemplateExtraBody(templateName, extraInput.value);
}

function persistCurrentLLMTemplateParallelMode() {
    persistLLMTemplateParallelMode(getCurrentLLMTemplateName());
}

function persistLLMTemplateParallelMode(templateName) {
    if (!templateName || !isCustomLLMTemplate(templateName)) return;

    setStoredLLMTemplateParallelMode(templateName, getLLMParallelFastestModeSelect());
}

function persistCurrentLLMTemplateState() {
    persistLLMTemplateState(getCurrentLLMTemplateName());
}

function persistLLMTemplateState(templateName) {
    persistLLMTemplateBaseUrl(templateName);
    persistLLMTemplateKey(templateName);
    persistLLMTemplateModel(templateName);
    persistLLMTemplateExtraBody(templateName);
    persistLLMTemplateParallelMode(templateName);
}

function syncSimpleModeLLMTemplateFields() {
    const baseUrlInput = document.getElementById('llm-base-url');
    const modelInput = document.getElementById('llm-model');
    const keyInput = document.getElementById('llm-api-key');
    const extraInput = document.getElementById('openai-compat-extra-body-json');
    const storedKey = getStoredLLMTemplateKey(SIMPLE_MODE_LLM_TEMPLATE_NAME);

    setSelectedLLMTemplateName(SIMPLE_MODE_LLM_TEMPLATE_NAME);
    if (baseUrlInput) baseUrlInput.value = SIMPLE_MODE_LLM_BASE_URL;
    if (modelInput) modelInput.value = SIMPLE_MODE_LLM_TEMPLATE_NAME;
    if (extraInput) extraInput.value = SIMPLE_MODE_LLM_EXTRA_BODY_JSON;
    if (keyInput && keyInput.value.trim() !== storedKey) {
        keyInput.value = storedKey;
        persistSecretInputValue('llm-api-key');
    }

    return {
        template: SIMPLE_MODE_LLM_TEMPLATE_NAME,
        baseUrl: SIMPLE_MODE_LLM_BASE_URL,
        model: SIMPLE_MODE_LLM_TEMPLATE_NAME,
        extraBodyJson: SIMPLE_MODE_LLM_EXTRA_BODY_JSON,
        apiKey: storedKey,
    };
}

function getEffectiveLLMApiKeyForCurrentMode() {
    // 启动对账可能发生在 loadAPIKeys 回填输入框之前；此时输入框为空，
    // 直接读它会把空 Key 推给后端。改为从存储槽位取值（旧版数据回退到全局槽）。
    if (!llmSecretInputsHydrated) {
        const templateName = getSelectedLLMTemplateName();
        return getStoredLLMTemplateKey(templateName)
            || localStorage.getItem('llm_api_key')
            || '';
    }
    if (document.body.classList.contains('mode-simple')) {
        return syncSimpleModeLLMTemplateFields().apiKey;
    }
    return (document.getElementById('llm-api-key')?.value || '').trim();
}

// 重置时按模板类型保留用户数据，其余参数回退到 LLM_TEMPLATE_CONFIGS 中的默认值：
//   - custom1~3：完整保留（不清除任何参数）
//   - openrouter：保留 API Key 和模型名，清除其余参数
//   - 其他预设：仅保留 API Key，清除其余参数
// 注：各模板的 API Key 存储在独立的键名下，此处不会被清除，因此始终保留。
function resetStoredLLMTemplateParametersToDefaults() {
    Object.entries(LLM_TEMPLATE_CONFIGS).forEach(([templateName, templateConfig]) => {
        if (templateConfig.isCustom) {
            return;
        }

        const storageKeys = [
            getLLMTemplateBaseUrlStorageKey(templateName),
            getLLMTemplateExtraBodyStorageKey(templateName),
            getLLMTemplateParallelStorageKey(templateName),
        ];
        // openrouter 额外保留模型名；其余预设连模型一起清除
        if (templateName !== 'openrouter') {
            storageKeys.push(getLLMTemplateModelStorageKey(templateName));
        }

        storageKeys.forEach((storageKey) => {
            if (storageKey) {
                localStorage.removeItem(storageKey);
            }
        });
    });
}

/** 若当前 Base URL 命中某一 LLM 预设且该预设下曾保存过 extra_body，则覆盖输入框（优先于配置里的全局值） */
function applyStoredExtraBodyForActiveLLMTemplate() {
    const templateName = getCurrentLLMTemplateName();
    const extraBodyInput = document.getElementById('openai-compat-extra-body-json');
    if (!templateName || !extraBodyInput) return;

    const storedExtra = getStoredLLMTemplateExtraBody(templateName);
    if (storedExtra !== null) {
        extraBodyInput.value = storedExtra;
    }
}

function resolveLLMTemplateKeySource(templateName) {
    const t = window.i18n ? window.i18n.t : (key) => key;
    const useInternationalEndpoint = document.getElementById('use-international-endpoint')?.checked ?? false;
    const templateConfig = LLM_TEMPLATE_CONFIGS[templateName];
    if (!templateConfig) return null;
    if (templateConfig.isCustom) return null;

    let url = '';
    if (templateName === 'dashscope-qwen35-flash' || templateName === 'dashscope-qwen35-plus') {
        url = useInternationalEndpoint
            ? 'https://modelstudio.console.aliyun.com/ap-southeast-1?tab=doc#/api-key'
            : 'https://bailian.console.aliyun.com/cn-beijing/?tab=model#/api-key';
    } else if (templateName === 'openrouter') {
        url = 'https://openrouter.ai/settings/keys';
    } else if (templateName === SIMPLE_MODE_LLM_TEMPLATE_NAME) {
        url = 'https://platform.deepseek.com/api_keys';
    } else if (templateName === 'mercury2') {
        url = 'https://platform.inceptionlabs.ai/dashboard/api-keys';
    }

    if (!url) return null;

    return {
        providerName: t(templateConfig.providerLabelKey),
        url,
    };
}

function updateLLMTemplateKeySourceHint(templateName = activeLLMTemplate) {
    const container = document.getElementById('llm-template-key-source-hint');
    const label = document.getElementById('llm-template-key-source-label');
    const link = document.getElementById('llm-template-key-source-link');
    const t = window.i18n ? window.i18n.t : (key) => key;

    if (!container || !label || !link) return;

    const source = resolveLLMTemplateKeySource(templateName);
    if (!source) {
        container.style.display = 'none';
        label.textContent = '';
        link.textContent = '';
        link.removeAttribute('href');
        activeLLMTemplate = templateName || null;
        return;
    }

    activeLLMTemplate = templateName;
    label.textContent = t('hint.llmTemplateKeySource', { provider: source.providerName });
    link.href = source.url;
    link.textContent = source.url;
    link.title = source.url;
    container.style.display = 'block';
}

function syncLLMTemplateKeySourceHintFromInputs() {
    updateLLMTemplateKeySourceHint(getCurrentLLMTemplateName());
    updateLLMTemplateButtonStates();
    updateLLMTemplateFieldLocks();
}

function shouldShowLLMSettings(apiType) {
    return apiType === 'openrouter' || apiType === 'openrouter_streaming_deepl_hybrid';
}

const VALID_LLM_TRANSLATION_FORMALITY = ['low', 'medium', 'high'];
const VALID_LLM_TRANSLATION_STYLE = ['standard', 'light'];
const DEFAULT_LLM_TRANSLATION_FORMALITY = 'medium';
const DEFAULT_LLM_TRANSLATION_STYLE = 'standard';

function sanitizeLLMTranslationFormality(value) {
    const normalized = (value || DEFAULT_LLM_TRANSLATION_FORMALITY).trim().toLowerCase();
    return VALID_LLM_TRANSLATION_FORMALITY.includes(normalized)
        ? normalized
        : DEFAULT_LLM_TRANSLATION_FORMALITY;
}

function sanitizeLLMTranslationStyle(value) {
    const normalized = (value || DEFAULT_LLM_TRANSLATION_STYLE).trim().toLowerCase();
    return VALID_LLM_TRANSLATION_STYLE.includes(normalized)
        ? normalized
        : DEFAULT_LLM_TRANSLATION_STYLE;
}

/** LLM 地址、模型、Key 是否已就绪（与启动校验一致：Key 可为环境/后端已设置而输入框为空）。 */
function isLLMConnectionFieldsComplete() {
    const simpleLLMFields = document.body.classList.contains('mode-simple')
        ? syncSimpleModeLLMTemplateFields()
        : null;
    const base = simpleLLMFields?.baseUrl || (document.getElementById('llm-base-url')?.value || '').trim();
    const model = simpleLLMFields?.model || (document.getElementById('llm-model')?.value || '').trim();
    const llmKey = simpleLLMFields?.apiKey || (document.getElementById('llm-api-key')?.value || '').trim();
    const hasKey = runtimeCredentialStatus.llm.api_key_set || !!llmKey;
    return !!(base && model && hasKey);
}

/** 记录不同翻译模型各自的流式偏好（默认初始化时均为 true） */
const modelStreamingPreferences = {
    openrouter: true,
    hymt2: true,
};

/** 同步「流式翻译模式」分组：普通 LLM 及 Hy-MT2 显示开关；混合模式固定流式，不显示开关。切换时恢复各自保存的流式偏好。 */
function updateOpenRouterStreamingUi() {
    const apiSelect = document.getElementById('translation-api-type');
    const streamingModeGroup = document.getElementById('openrouter-streaming-mode-group');
    const streamingMode = document.getElementById('openrouter-streaming-mode');
    const streamingHint = document.getElementById('streaming-mode-hint');
    if (!apiSelect || !streamingModeGroup || !streamingMode) return;

    const v = apiSelect.value;
    const t = window.i18n ? window.i18n.t : (k) => k;
    if (v === 'openrouter_streaming_deepl_hybrid') {
        streamingModeGroup.style.display = 'none';
        streamingMode.disabled = false;
        updateLLMStreamingPromoState();
        return;
    }
    if (v === 'hymt2') {
        streamingModeGroup.style.display = 'block';
        streamingMode.disabled = false;
        streamingMode.checked = modelStreamingPreferences.hymt2 ?? true;
        if (streamingHint) {
            streamingHint.setAttribute('data-i18n', 'hint.streamingModeHymt');
            streamingHint.textContent = t('hint.streamingModeHymt');
        }
        updateLLMStreamingPromoState();
        return;
    }
    if (v === 'openrouter') {
        streamingModeGroup.style.display = 'block';
        streamingMode.disabled = false;
        streamingMode.checked = modelStreamingPreferences.openrouter ?? true;
        if (streamingHint) {
            streamingHint.setAttribute('data-i18n', 'hint.streamingMode');
            streamingHint.textContent = t('hint.streamingMode');
        }
        updateLLMStreamingPromoState();
        return;
    }
    streamingModeGroup.style.display = 'none';
    streamingMode.disabled = false;
    updateLLMStreamingPromoState();
}

/** 同步「Hy-MT2」设置分组（WebSocket 地址与本地推理切换）的显示。 */
function updateHymt2SettingsVisibility(apiType = null) {
    const actualApiType = apiType || (document.getElementById('translation-api-type')
        ? document.getElementById('translation-api-type').value
        : '');
    const group = document.getElementById('hymt2-settings');
    if (group) {
        group.style.display = actualApiType === 'hymt2' ? 'block' : 'none';
        if (actualApiType === 'hymt2') {
            onHymt2BackendModeChange(false);
        }
    }
}

function isUsingLLMStreamingTranslation() {
    const apiType = document.getElementById('translation-api-type')?.value ?? '';
    const streamingMode = document.getElementById('openrouter-streaming-mode');
    return apiType === 'openrouter_streaming_deepl_hybrid'
        || (apiType === 'hymt2' && !!streamingMode?.checked)
        || (apiType === 'openrouter' && !!streamingMode?.checked);
}

function updateLLMStreamingPromoState() {
    const switchBtn = document.getElementById('switch-to-llm-streaming-btn');
    if (!switchBtn) return;
    const t = window.i18n ? window.i18n.t : (key) => key;
    const active = isUsingLLMStreamingTranslation();
    switchBtn.disabled = active;
    switchBtn.classList.toggle('feature-hint-status', active);
    switchBtn.setAttribute('aria-disabled', active ? 'true' : 'false');
    if (active) {
        switchBtn.setAttribute('data-i18n', 'feature.alreadyUsingLlmStreaming');
        switchBtn.textContent = t('feature.alreadyUsingLlmStreaming');
    } else {
        switchBtn.setAttribute('data-i18n', 'feature.switchToLlmStreaming');
        switchBtn.textContent = t('feature.switchToLlmStreaming');
    }
}

function updateLLMSettingsVisibility(apiType = null, expandPanel = false) {
    const actualApiType = apiType || (document.getElementById('translation-api-type')
        ? document.getElementById('translation-api-type').value
        : 'openrouter');
    const wrapper = document.getElementById('llm-settings-wrapper');
    const formalityGroup = document.getElementById('llm-translation-formality-group');
    const styleGroup = document.getElementById('llm-translation-style-group');
    const toneGrid = document.getElementById('llm-tone-grid');
    if (!wrapper || !formalityGroup || !styleGroup || !toneGrid) return;

    const shouldShow = shouldShowLLMSettings(actualApiType);
    wrapper.style.display = shouldShow ? 'block' : 'none';
    toneGrid.style.display = shouldShow ? 'grid' : 'none';
    formalityGroup.style.display = shouldShow ? 'block' : 'none';
    styleGroup.style.display = shouldShow ? 'block' : 'none';
    const sceneGroup = document.getElementById('vrchat-scene-context-group');
    if (sceneGroup) sceneGroup.style.display = shouldShow ? 'block' : 'none';

    if (shouldShow && expandPanel) {
        ensureCollapsibleExpanded('llm-settings');
    }
}

function updateSensitiveWordsHint(apiType = null) {
    const actualApiType = apiType || (document.getElementById('translation-api-type')
        ? document.getElementById('translation-api-type').value
        : 'openrouter');
    const hint = document.getElementById('qwen-mt-sensitive-words-hint');
    if (!hint) return;

    hint.style.display = actualApiType === 'qwen_mt' ? 'block' : 'none';
}

/** Qwen ASR / Qwen-Audio-3.1 / Fun-ASR / Qwen-MT 依赖 DashScope Key，其余场景不校验 */
function currentConfigRequiresDashscopeKey() {
    const asrBackend = document.getElementById('asr-backend')?.value;
    const enableTranslation = document.getElementById('enable-translation')?.checked ?? false;
    const translationApiType = document.getElementById('translation-api-type')?.value ?? '';
    const byAsr = asrBackend === 'qwen' || asrBackend === 'qwen_audio3' || asrBackend === 'dashscope';
    const byTranslation = enableTranslation && translationApiType === 'qwen_mt';
    return byAsr || byTranslation;
}

function updateDashscopeKeyFieldState() {
    const badge = document.getElementById('dashscope-key-required-badge');
    const input = document.getElementById('dashscope-api-key');
    if (!input) return;
    const need = currentConfigRequiresDashscopeKey();
    if (badge) {
        const isAdvancedMode = !document.body.classList.contains('mode-simple');
        if (need && !isAdvancedMode) {
            badge.hidden = false;
            badge.setAttribute('data-i18n', 'label.required');
            badge.textContent = window.i18n ? window.i18n.t('label.required') : '*必需';
        } else {
            badge.hidden = true;
            badge.textContent = '';
            badge.removeAttribute('data-i18n');
        }
    }
    input.required = !!need;
}

function ensureCollapsibleExpanded(id) {
    const content = document.getElementById(id);
    if (content && content.classList.contains('collapsed')) {
        toggleCollapsible(id);
    }
}

function highlightInput(inputId) {
    const input = document.getElementById(inputId);
    if (!input) return;
    input.classList.add('error-highlight');
    input.focus();
    setTimeout(() => {
        input.classList.remove('error-highlight');
    }, 3000);
}

function expandLLMSettingsPanel(inputIds = []) {
    const wrapper = document.getElementById('llm-settings-wrapper');
    ensureCollapsibleExpanded('translation-api');
    if (wrapper) {
        wrapper.style.display = 'block';
        wrapper.classList.add('error-highlight');
        setTimeout(() => wrapper.classList.remove('error-highlight'), 3000);
    }
    ensureCollapsibleExpanded('llm-settings');
    inputIds.forEach(highlightInput);
}

function persistSecretInputValue(inputId) {
    const input = document.getElementById(inputId);
    if (!input) return;
    const keyName = inputId.replace(/-/g, '_');
    const value = input.value;
    if (value) {
        localStorage.setItem(keyName, value);
    } else if (llmSecretInputsHydrated) {
        // 同 setStoredLLMTemplateKey：回填前的空值写入不删除已存 Key。
        localStorage.removeItem(keyName);
    }
}

function updateSecretVisibilityToggleState(toggleButton, targetInput) {
    if (!toggleButton || !targetInput) return;

    const isVisible = targetInput.type === 'text';
    toggleButton.classList.toggle('visible', isVisible);
    toggleButton.setAttribute('aria-pressed', isVisible ? 'true' : 'false');
    toggleButton.setAttribute('aria-label', isVisible ? 'Hide key' : 'Show key');
    toggleButton.title = isVisible ? 'Hide key' : 'Show key';
}

function setupSecretVisibilityToggles() {
    document.querySelectorAll('.secret-visibility-toggle[data-target-input]').forEach((toggleButton) => {
        const targetInputId = toggleButton.getAttribute('data-target-input');
        const targetInput = targetInputId ? document.getElementById(targetInputId) : null;
        if (!targetInput) return;

        updateSecretVisibilityToggleState(toggleButton, targetInput);

        if (toggleButton.dataset.bound === 'true') {
            return;
        }

        toggleButton.addEventListener('click', () => {
            targetInput.type = targetInput.type === 'password' ? 'text' : 'password';
            updateSecretVisibilityToggleState(toggleButton, targetInput);
        });

        toggleButton.dataset.bound = 'true';
    });
}

function loadPanelFloatingModeSetting() {
    const toggle = document.getElementById('panel-floating-mode');
    if (!toggle) return;

    const storedValue = localStorage.getItem(PANEL_FLOATING_MODE_STORAGE_KEY);
    toggle.checked = storedValue === null ? PANEL_FLOATING_MODE_DEFAULT : storedValue === 'true';
}

function savePanelFloatingModeSetting() {
    const toggle = document.getElementById('panel-floating-mode');
    if (!toggle) return;

    localStorage.setItem(PANEL_FLOATING_MODE_STORAGE_KEY, toggle.checked.toString());
}

function onPanelFloatingModeChange() {
    savePanelFloatingModeSetting();
}

function resetPanelFloatingModeSetting() {
    const toggle = document.getElementById('panel-floating-mode');
    if (toggle) {
        toggle.checked = PANEL_FLOATING_MODE_DEFAULT;
    }

    localStorage.removeItem(PANEL_FLOATING_MODE_STORAGE_KEY);
}

function getNormalizedPanelWidth() {
    const input = document.getElementById('panel-width');
    if (!input) return 600;

    const rawValue = parseInt(input.value, 10);
    const normalizedValue = Math.min(2000, Math.max(300, Number.isFinite(rawValue) ? rawValue : 600));
    input.value = normalizedValue;
    return normalizedValue;
}

function getPanelSpeechIdleSettingsFromForm() {
    const enabled = document.getElementById('panel-speech-idle-enabled');
    const warningInput = document.getElementById('panel-speech-idle-warning');
    const criticalInput = document.getElementById('panel-speech-idle-critical');
    const readMinutes = (input, fallback, min, max) => {
        const value = input?.value.trim() ? Number(input.value) : fallback;
        return Number.isInteger(value) ? Math.min(max, Math.max(min, value)) : fallback;
    };
    const warning = readMinutes(warningInput, 3, 1, 998);
    const critical = readMinutes(criticalInput, 6, warning + 1, 999);
    if (warningInput) warningInput.value = String(warning);
    if (criticalInput) {
        criticalInput.min = String(warning + 1);
        criticalInput.value = String(critical);
    }
    return {
        speech_idle_enabled: enabled?.checked ?? true,
        speech_idle_warning_minutes: warning,
        speech_idle_critical_minutes: critical,
    };
}

function applyPanelSpeechIdleSettings(panel = {}) {
    const enabled = document.getElementById('panel-speech-idle-enabled');
    const warning = document.getElementById('panel-speech-idle-warning');
    const critical = document.getElementById('panel-speech-idle-critical');
    if (enabled) enabled.checked = panel.speech_idle_enabled !== false;
    if (warning) warning.value = panel.speech_idle_warning_minutes ?? 3;
    if (critical) critical.value = panel.speech_idle_critical_minutes ?? 6;
    getPanelSpeechIdleSettingsFromForm();
}

function onPanelSpeechIdleSettingsChange() {
    getPanelSpeechIdleSettingsFromForm();
    onSettingChange();
}

function getOscSendTargetPortFromForm() {
    const input = document.getElementById('osc-send-target-port');
    if (!input) return 9000;
    const raw = parseInt(input.value, 10);
    const p = Math.max(1, Math.min(65535, Number.isFinite(raw) ? raw : 9000));
    input.value = p;
    return p;
}

function isOscCompatModeEnabled() {
    return document.getElementById('osc-compat-mode')?.checked === true;
}

function getOscCompatListenPortFromForm() {
    const input = document.getElementById('osc-compat-listen-port');
    if (!input) return 9001;
    const raw = parseInt(input.value, 10);
    const p = Math.max(1, Math.min(65535, Number.isFinite(raw) ? raw : 9001));
    input.value = p;
    return p;
}

function updateOscCompatModeUi() {
    const compatEnabled = isOscCompatModeEnabled();
    const compatPortGroup = document.getElementById('osc-compat-listen-port-group');
    if (compatPortGroup) {
        compatPortGroup.style.display = compatEnabled ? 'block' : 'none';
    }

    const compatPortInput = document.getElementById('osc-compat-listen-port');
    if (compatPortInput) {
        compatPortInput.disabled = !compatEnabled;
        getOscCompatListenPortFromForm();
    }

    const bypassOscEl = document.getElementById('bypass-osc-udp-port-check');
    const bypassOscGroup = document.getElementById('bypass-osc-udp-port-check-group');
    if (bypassOscEl) {
        bypassOscEl.disabled = compatEnabled;
    }
    if (bypassOscGroup) {
        bypassOscGroup.classList.toggle('disabled-option', compatEnabled);
    }
}

function shouldSkipOscUdpPortCheck() {
    return isOscCompatModeEnabled()
        || document.getElementById('bypass-osc-udp-port-check')?.checked === true;
}

// 把指定模板的已存/默认参数填入表单（不会持久化当前表单，供重置后刷新界面使用）
function populateLLMTemplateForm(templateName) {
    const isSimpleMode = document.body.classList.contains('mode-simple');
    const targetTemplate = isSimpleMode ? SIMPLE_MODE_LLM_TEMPLATE_NAME : templateName;

    const baseUrlInput = document.getElementById('llm-base-url');
    const modelInput = document.getElementById('llm-model');
    const keyInput = document.getElementById('llm-api-key');
    const extraBodyInput = document.getElementById('openai-compat-extra-body-json');
    const parallelFastestSelect = document.getElementById('llm-parallel-fastest-mode');
    const dashscopeKeyInput = document.getElementById('dashscope-api-key');
    const t = window.i18n ? window.i18n.t : (key) => key;
    const templateConfig = LLM_TEMPLATE_CONFIGS[targetTemplate];

    if (!baseUrlInput || !modelInput || !keyInput || !extraBodyInput || !parallelFastestSelect || !templateConfig) {
        return false;
    }

    setSelectedLLMTemplateName(targetTemplate);

    if (templateConfig.isCustom) {
        baseUrlInput.value = getStoredLLMTemplateBaseUrl(targetTemplate);
        modelInput.value = getStoredLLMTemplateModel(targetTemplate);
    } else {
        baseUrlInput.value = templateConfig.baseUrl;
    }
    if (!templateConfig.isCustom && Object.prototype.hasOwnProperty.call(templateConfig, 'model')) {
        modelInput.value = templateConfig.model;
    } else if (targetTemplate === 'openrouter') {
        modelInput.value = getStoredLLMTemplateModel(targetTemplate);
    }
    const storedExtra = getStoredLLMTemplateExtraBody(targetTemplate);
    if (isSimpleMode) {
        extraBodyInput.value = SIMPLE_MODE_LLM_EXTRA_BODY_JSON;
    } else if (storedExtra !== null) {
        extraBodyInput.value = storedExtra;
    } else if (Object.prototype.hasOwnProperty.call(templateConfig, 'extraBody')) {
        extraBodyInput.value = templateConfig.extraBody;
    } else {
        extraBodyInput.value = '';
    }
    if (templateConfig.isCustom) {
        parallelFastestSelect.value = getStoredLLMTemplateParallelMode(targetTemplate) || 'off';
    } else {
        parallelFastestSelect.value = templateConfig.parallelFastestMode || 'off';
    }

    const storedKey = getStoredLLMTemplateKey(targetTemplate);
    if (storedKey) {
        keyInput.value = storedKey;
        persistSecretInputValue('llm-api-key');
        runtimeCredentialStatus.llm.api_key_set = true;
    } else if (templateConfig.isCustom) {
        keyInput.value = '';
        persistSecretInputValue('llm-api-key');
        runtimeCredentialStatus.llm.api_key_set = false;
    } else if (templateConfig.copyDashscopeKey) {
        const dashscopeKey = dashscopeKeyInput ? dashscopeKeyInput.value.trim() : '';
        if (dashscopeKey) {
            keyInput.value = dashscopeKey;
            setStoredLLMTemplateKey(targetTemplate, dashscopeKey);
            persistSecretInputValue('llm-api-key');
            runtimeCredentialStatus.llm.api_key_set = true;
            showMessage('✅ ' + t('msg.llmTemplateDashscopeCopied'), 'success');
        } else {
            keyInput.value = '';
            persistSecretInputValue('llm-api-key');
            runtimeCredentialStatus.llm.api_key_set = false;
            showMessage('⚠️ ' + t('msg.llmTemplateDashscopeKeyMissing'), 'warning');
        }
    } else {
        keyInput.value = '';
        persistSecretInputValue('llm-api-key');
        runtimeCredentialStatus.llm.api_key_set = false;
    }

    updateLLMTemplateKeySourceHint(targetTemplate);
    return true;
}

function applyLLMTemplate(templateName) {
    const previousTemplateName = normalizeLLMTemplateName(activeLLMTemplate) || getCurrentLLMTemplateName();
    const baseUrlInput = document.getElementById('llm-base-url');

    if (previousTemplateName) {
        persistLLMTemplateState(previousTemplateName);
    }

    if (!populateLLMTemplateForm(templateName)) {
        return;
    }

    onSettingChange(baseUrlInput);
}

function closeLanguageMenus(exceptCombo = null) {
    document.querySelectorAll('.language-combo.open').forEach((combo) => {
        if (combo !== exceptCombo) {
            combo.classList.remove('open');
        }
    });
}

function refreshLanguageComboClearLabels() {
    const t = window.i18n ? window.i18n.t : (key) => key;
    const label = t('btn.clearLanguageInput');
    document.querySelectorAll('.language-combo-clear').forEach((btn) => {
        btn.setAttribute('aria-label', label);
        btn.title = label;
    });
}

function syncLanguageComboClearVisibility(combo) {
    if (!combo) return;
    const input = combo.querySelector('.language-combo-input');
    const clearBtn = combo.querySelector('.language-combo-clear');
    if (!input || !clearBtn) return;
    clearBtn.hidden = input.value.trim() === '';
}

function syncAllLanguageComboClearButtons() {
    document.querySelectorAll('.language-combo').forEach(syncLanguageComboClearVisibility);
}

function renderLanguageComboMenu(combo) {
    if (!combo) return;

    const input = combo.querySelector('.language-combo-input');
    const menu = combo.querySelector('.language-combo-menu');
    const t = window.i18n ? window.i18n.t : (key) => key;

    if (!input || !menu) return;

    const currentValue = input.value.trim().toLowerCase();
    menu.innerHTML = '';

    if (input.id === 'secondary-target-language' || input.id === 'fallback-language') {
        const noneButton = document.createElement('button');
        noneButton.type = 'button';
        noneButton.className = 'language-combo-option';
        if (!currentValue) {
            noneButton.classList.add('active');
        }

        const noneCode = document.createElement('span');
        noneCode.className = 'language-combo-option-plain';
        noneCode.textContent = t('select.none');
        noneButton.appendChild(noneCode);

        noneButton.addEventListener('mousedown', (event) => {
            event.preventDefault();
        });

        noneButton.addEventListener('click', () => {
            input.value = '';
            syncLanguageComboClearVisibility(combo);
            renderLanguageComboMenu(combo);
            closeLanguageMenus();
            onSettingChange(input);
            input.focus();
        });

        menu.appendChild(noneButton);
    }

    if (input.id === 'source-language') {
        const autoButton = document.createElement('button');
        autoButton.type = 'button';
        autoButton.className = 'language-combo-option';
        const isAuto = !currentValue || currentValue === 'auto' || currentValue === 'auto-detect';
        if (isAuto) {
            autoButton.classList.add('active');
        }

        const autoCode = document.createElement('span');
        autoCode.className = 'language-combo-option-code';
        autoCode.textContent = 'auto';

        const autoLabel = document.createElement('span');
        autoLabel.className = 'language-combo-option-label';
        autoLabel.textContent = t('sourceLang.auto');

        autoButton.appendChild(autoCode);
        autoButton.appendChild(autoLabel);

        autoButton.addEventListener('mousedown', (event) => {
            event.preventDefault();
        });

        autoButton.addEventListener('click', () => {
            input.value = '';
            syncLanguageComboClearVisibility(combo);
            renderLanguageComboMenu(combo);
            closeLanguageMenus();
            onSettingChange(input);
            input.focus();
        });

        menu.appendChild(autoButton);
    }

    const comboLanguageOptions = input.id === 'source-language' ? SOURCE_LANGUAGE_COMBO_OPTIONS : LANGUAGE_OPTIONS;

    comboLanguageOptions.forEach((option) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'language-combo-option';
        let isActive = option.code.toLowerCase() === currentValue;
        if (input.id === 'source-language') {
            const oc = option.code.toLowerCase();
            if (oc === 'zh') {
                isActive = ['zh', 'zh-cn', 'zh-tw', 'zh-hans', 'zh-hant'].includes(currentValue);
            } else if (oc === 'en') {
                isActive = currentValue === 'en' || currentValue === 'en-gb' || currentValue === 'en-us';
            }
        }
        if (isActive) {
            button.classList.add('active');
        }

        const code = document.createElement('span');
        code.className = 'language-combo-option-code';
        code.textContent = option.code;

        const label = document.createElement('span');
        label.className = 'language-combo-option-label';
        label.textContent = t(option.labelKey);

        button.appendChild(code);
        button.appendChild(label);

        button.addEventListener('mousedown', (event) => {
            event.preventDefault();
        });

        button.addEventListener('click', () => {
            input.value = option.code;
            syncLanguageComboClearVisibility(combo);
            renderLanguageComboMenu(combo);
            closeLanguageMenus();
            if (input.id === 'target-language') {
                updateFuriganaVisibility();
            }
            if (input.id.startsWith('quick-lang-')) {
                onQuickLangChange();
            } else {
                onSettingChange(input);
            }
            input.focus();
        });

        menu.appendChild(button);
    });
}

function renderLanguageComboMenus() {
    document.querySelectorAll('.language-combo').forEach((combo) => {
        renderLanguageComboMenu(combo);
    });
}

function setupLanguageComboboxes() {
    document.querySelectorAll('.language-combo').forEach((combo) => {
        if (combo.dataset.initialized === 'true') {
            return;
        }

        const input = combo.querySelector('.language-combo-input');
        const toggle = combo.querySelector('.language-combo-toggle');

        if (!input || !toggle) {
            return;
        }

        const openMenu = () => {
            closeLanguageMenus(combo);
            renderLanguageComboMenu(combo);
            combo.classList.add('open');
        };

        toggle.addEventListener('click', (event) => {
            event.preventDefault();
            event.stopPropagation();
            if (combo.classList.contains('open')) {
                combo.classList.remove('open');
            } else {
                openMenu();
            }
            input.focus();
        });

        input.addEventListener('input', () => {
            syncLanguageComboClearVisibility(combo);
            if (combo.classList.contains('open')) {
                renderLanguageComboMenu(combo);
            }
        });

        input.addEventListener('keydown', (event) => {
            if (event.key === 'ArrowDown') {
                event.preventDefault();
                openMenu();
            } else if (event.key === 'Escape') {
                combo.classList.remove('open');
            }
        });

        const clearBtn = combo.querySelector('.language-combo-clear');
        if (clearBtn) {
            clearBtn.addEventListener('click', (event) => {
                event.preventDefault();
                event.stopPropagation();
                input.value = '';
                syncLanguageComboClearVisibility(combo);
                closeLanguageMenus(combo);
                renderLanguageComboMenu(combo);
                onSettingChange(input);
                input.focus();
            });
        }

        if (input.id === 'source-language') {
            input.addEventListener('blur', () => {
                normalizeSourceLanguageInputOnBlur(input);
                syncLanguageComboClearVisibility(combo);
                onSettingChange(input);
            });
        }

        syncLanguageComboClearVisibility(combo);

        combo.dataset.initialized = 'true';
    });

    refreshLanguageComboClearLabels();
    renderLanguageComboMenus();
}

const QUICK_LANG_STORAGE_KEY = 'panel_quick_languages';
const QUICK_LANG_BAR_ENABLED_KEY = 'panel_quick_lang_bar_enabled';
const QUICK_LANG_DEFAULTS = ['en', 'zh-CN', 'ja', 'ko'];

function loadQuickLanguageSettings() {
    try {
        const toggle = document.getElementById('enable-quick-lang-bar');
        if (toggle) {
            const storedEnabled = localStorage.getItem(QUICK_LANG_BAR_ENABLED_KEY);
            toggle.checked = storedEnabled === null ? true : storedEnabled === 'true';
        }

        const stored = localStorage.getItem(QUICK_LANG_STORAGE_KEY);
        let langs = QUICK_LANG_DEFAULTS;
        if (stored) {
            const parsed = JSON.parse(stored);
            if (Array.isArray(parsed) && parsed.length === 4) {
                langs = parsed;
            }
        }
        for (let i = 0; i < 4; i++) {
            const input = document.getElementById(`quick-lang-${i + 1}`);
            if (input) {
                input.value = langs[i] || QUICK_LANG_DEFAULTS[i];
            }
        }
    } catch (e) {
        console.warn('Failed to load quick language settings:', e);
    }
}

function saveQuickLanguageSettings() {
    const langs = [];
    for (let i = 0; i < 4; i++) {
        const input = document.getElementById(`quick-lang-${i + 1}`);
        langs.push(input ? input.value.trim() || QUICK_LANG_DEFAULTS[i] : QUICK_LANG_DEFAULTS[i]);
    }
    localStorage.setItem(QUICK_LANG_STORAGE_KEY, JSON.stringify(langs));
}

function resetQuickLanguageSettings() {
    for (let i = 0; i < 4; i++) {
        const input = document.getElementById(`quick-lang-${i + 1}`);
        if (input) {
            input.value = QUICK_LANG_DEFAULTS[i];
        }
    }

    const toggle = document.getElementById('enable-quick-lang-bar');
    if (toggle) {
        toggle.checked = true;
    }

    localStorage.setItem(QUICK_LANG_STORAGE_KEY, JSON.stringify(QUICK_LANG_DEFAULTS));
    localStorage.removeItem(QUICK_LANG_BAR_ENABLED_KEY);
}

function onQuickLangChange() {
    saveQuickLanguageSettings();
}

function onEnableQuickLangBarChange() {
    const toggle = document.getElementById('enable-quick-lang-bar');
    if (!toggle) return;
    localStorage.setItem(QUICK_LANG_BAR_ENABLED_KEY, toggle.checked.toString());
}

function getQuickLanguageSettingsForPanel() {
    const languages = [];
    for (let i = 0; i < 4; i++) {
        const input = document.getElementById(`quick-lang-${i + 1}`);
        languages.push(input ? input.value.trim() || QUICK_LANG_DEFAULTS[i] : QUICK_LANG_DEFAULTS[i]);
    }

    const toggle = document.getElementById('enable-quick-lang-bar');
    return {
        enabled: toggle ? toggle.checked : true,
        languages,
    };
}
// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', async function () {
    // 先初始化 i18n 系统
    if (window.i18n) {
        window.i18n.initI18n();
    }

    const toastArea = document.getElementById('toast-area');
    if (toastArea) {
        toastArea.addEventListener('click', (event) => {
            const closeBtn = event.target.closest('.message-close');
            if (!closeBtn) return;
            const messageEl = closeBtn.closest('.message');
            if (messageEl) {
                dismissToastMessage(messageEl);
            }
        });
    }

    setupLanguageComboboxes();
    await loadServerFeatures();

    document.addEventListener('click', function (event) {
        if (!event.target.closest('.language-combo')) {
            closeLanguageMenus();
        }
    });

    const targetLangInput = document.getElementById('target-language');
    if (targetLangInput) {
        targetLangInput.addEventListener('input', updateFuriganaVisibility);
    }

    const hadSavedConfig = !!localStorage.getItem(CONFIG_STORAGE_KEY);
    loadConfigFromLocalStorage();
    if (hadSavedConfig) {
        await reconcileMainConfigWithServerAtStartup();
    } else {
        await loadConfigFromServer();
    }

    loadPanelFloatingModeSetting();
    loadQuickLanguageSettings();
    loadVrcxBridgeUiPreference();
    loadAPIKeys();
    initializeCollapsibleStates();
    applyStoredExtraBodyForActiveLLMTemplate();
    setupSecretVisibilityToggles();
    applyAsrBackendLocks();
    updateOscCompatModeUi();
    loadEnvStatus();
    refreshMicDevices(true);
    setupMicDeviceAutoRefresh();
    setupMicLevelMeter();
    updateDashscopeKeyFieldState();
    const statusLoaded = await updateStatus();
    if (!statusLoaded) {
        const startBtn = document.getElementById('start-btn');
        const t = window.i18n ? window.i18n.t : (key) => key;
        if (startBtn) {
            setElementI18nText(startBtn, 'btn.startService', t);
            startBtn.disabled = false;
        }
    }
    updateIpcStatus();
    // 每2秒更新一次状态
    setInterval(updateStatus, 2000);
    setInterval(updateIpcStatus, 2500);
    setInterval(refreshVrcxBridgeStatus, 5000);
    setInterval(() => {
        if (isLocalInferenceUiEnabled()) {
            void refreshLocalInferenceStatus();
        }
    }, 3000);

    // 显示配置保存提示
    showConfigStorageInfo();

    const switchLlmStreamingBtn = document.getElementById('switch-to-llm-streaming-btn');
    if (switchLlmStreamingBtn) {
        switchLlmStreamingBtn.addEventListener('click', switchToLLMStreamingTranslation);
    }
});

document.addEventListener('i18n:languageChanged', function () {
    const useInternational = document.getElementById('use-international-endpoint')?.checked ?? false;
    updateAsrOptionsForInternational(useInternational);
    updateLocalInferenceEngineHint();
    updateQwen3ModelPlacement();
    renderDeviceOptions();
    updateLocalInferenceUiVisibility();
    renderLanguageComboMenus();
    refreshLanguageComboClearLabels();
    refreshMicDevices(true);
    updateDashscopeKeyFieldState();
    updateStatus();
    refreshVrcxBridgeStatus();
    updateLLMTemplateKeySourceHint();
});

// 从服务器加载进程内凭据状态
async function loadEnvStatus() {
    try {
        const response = await fetch(`${API_BASE}/credentials/status`);
        if (!response.ok) return;
        const data = await response.json();
        if (data && data.llm) {
            runtimeCredentialStatus.llm.api_key_set = !!data.llm.api_key_set;
        }
    } catch (e) {
        // 静默失败：不影响其它功能
        console.warn('获取运行凭据状态失败:', e);
    }
}

/**
 * Windows/PortAudio 下 get_default_input_device_info 的设备名常被截断（约 32 字符），
 * 而枚举列表里的名称是完整的；且默认设备 index 可能因 Host API 过滤与列表不一致。
 * 用列表项解析「系统默认」应展示的完整名称。
 */
function resolveDefaultMicDisplayName(devices, defaultIndex, defaultNameApi) {
    const api = (defaultNameApi || '').trim();
    const fromIndex = devices.find((ad) => ad.index === defaultIndex);
    if (fromIndex && fromIndex.name) {
        return String(fromIndex.name).trim();
    }
    if (!api) return '';
    const exact = devices.find((d) => d.name && String(d.name).trim() === api);
    if (exact && exact.name) {
        return String(exact.name).trim();
    }
    let best = '';
    for (const d of devices) {
        const n = d.name ? String(d.name).trim() : '';
        if (!n || !n.startsWith(api)) continue;
        if (n.length > best.length) best = n;
    }
    return best || api;
}

// Keep stale selections explicit; assigning a missing <option> would silently
// turn a saved device into the system-default choice on the next autosave.
function setMicDeviceValue(value) {
    const select = document.getElementById('mic-device');
    if (!select) return;
    const id = value == null ? '' : String(value);
    if (id && !Array.from(select.options).some(option => option.value === id)) {
        const option = document.createElement('option');
        option.value = id;
        const key = id.startsWith('wasapi:') ? 'option.micDisconnected' : 'option.micReselect';
        option.textContent = window.i18n ? window.i18n.t(key) : (id.startsWith('wasapi:') ? '所选麦克风未连接，等待恢复' : '麦克风选择已失效，请重新选择');
        select.appendChild(option);
    }
    select.value = id;
}

function savedMicDeviceValue(mic) {
    if (mic.mic_device_id) return mic.mic_device_id;
    return mic.mic_device_index == null ? '' : `legacy:${mic.mic_device_index}`;
}

// 刷新后端输入设备列表；Windows 使用稳定的 WASAPI 端点 ID。
let micDeviceRefreshSerial = 0;
async function refreshMicDevices(preserveSelection = true, rescan = false) {
    const micSelect = document.getElementById('mic-device');
    if (!micSelect) return;

    const refreshSerial = ++micDeviceRefreshSerial;

    try {
        const response = await fetch(`${API_BASE}/audio/input-devices${rescan ? "?refresh=1" : ""}`);
        const data = await response.json();
        if (refreshSerial !== micDeviceRefreshSerial) return;
        if (!response.ok || data.error) throw new Error(data.error || 'Cannot list microphones');
        const devices = Array.isArray(data.devices) ? data.devices : [];
        const previousValue = micSelect.value;

        // 重建选项
        micSelect.innerHTML = '';
        const defaultOpt = document.createElement('option');
        defaultOpt.value = '';
        const t = window.i18n ? window.i18n.t : (key) => key;
        const defaultIndex = data.default_index;
        const defaultNameApi = data.default_name ? String(data.default_name).trim() : '';
        const displayDefaultName = data.supports_hotplug
            ? (devices.find(d => d.id === data.default_id)?.name || defaultNameApi)
            : resolveDefaultMicDisplayName(devices, defaultIndex, defaultNameApi);
        micSelect.setAttribute('data-restart-required', data.supports_hotplug ? 'false' : 'true');
        defaultOpt.textContent = displayDefaultName
            ? (window.i18n
                ? window.i18n.t('option.systemDefaultWithDevice', { name: displayDefaultName })
                : `系统默认（${displayDefaultName}）`)
            : (window.i18n ? window.i18n.t('option.systemDefault') : '系统默认');
        micSelect.appendChild(defaultOpt);

        devices.forEach((d) => {
            if (!d.id) return;
            const opt = document.createElement('option');
            opt.value = d.id;
            const name = d.name ? String(d.name) : t('label.device');
            const suffix = d.label_suffix || String(d.index ?? '');
            opt.textContent = suffix ? `${name} (${suffix})` : name;
            micSelect.appendChild(opt);
        });

        const serverSelected = savedMicDeviceValue({
            mic_device_id: data.selected_id, mic_device_index: data.selected_index,
        });
        setMicDeviceValue(preserveSelection ? previousValue : serverSelected);

    } catch (e) {
        // 静默失败：不影响其它功能
        console.warn('获取麦克风列表失败:', e);
        if (rescan) showMessage(e.message, 'error');
    }
}

function setupMicDeviceAutoRefresh() {
    // 尽量监听浏览器设备变化事件（不保证每个环境都触发）
    try {
        if (navigator.mediaDevices) {
            if (typeof navigator.mediaDevices.addEventListener === 'function') {
                navigator.mediaDevices.addEventListener('devicechange', () => refreshMicDevices(true));
            } else if ('ondevicechange' in navigator.mediaDevices) {
                navigator.mediaDevices.ondevicechange = () => refreshMicDevices(true);
            }
        }
    } catch (_) {
        // ignore
    }

    // 后端设备列表变化更可靠：做一个低频轮询刷新
    setInterval(() => refreshMicDevices(true), 5000);
}

function renderMicLevel(rms) {
    const meter = document.getElementById('mic-level');
    const fill = document.getElementById('mic-level-fill');
    if (!meter || !fill) return;
    // Map -60..0 dBFS to the bar so normal speech remains easy to see.
    const amplitude = Number(rms);
    const value = Number.isFinite(amplitude) && amplitude > 0
        ? Math.max(0, Math.min(1, (20 * Math.log10(amplitude) + 60) / 60)) : 0;
    fill.style.transform = `scaleX(${value})`;
    fill.style.background = value >= 0.95 ? 'var(--danger-color)'
        : value >= 0.8 ? 'var(--warning-color)' : 'var(--success-color)';
    meter.setAttribute('aria-valuenow', String(Math.round(value * 100)));
    const label = window.i18n ? window.i18n.t('label.micLevel') : '麦克风音量';
    meter.setAttribute('aria-label', label);
    meter.title = label;
}

function setupMicLevelMeter() {
    const select = document.getElementById('mic-device');
    if (!select || !document.getElementById('mic-level')) return;
    let source = null;
    let selectedId = null;
    let timer = null;
    const connect = () => {
        if (source && selectedId === select.value) return;
        if (source) source.close();
        renderMicLevel(0);
        selectedId = select.value;
        const connection = new EventSource(`${API_BASE}/audio/level/stream?device_id=${encodeURIComponent(selectedId)}`);
        source = connection;
        connection.onmessage = (event) => {
            if (source !== connection) return;
            if (select.value !== selectedId) {
                connect();
                return;
            }
            try {
                renderMicLevel(JSON.parse(event.data).level);
            } catch (_) {
                renderMicLevel(0);
            }
        };
        connection.onerror = () => {
            if (source === connection) renderMicLevel(0);
        };
    };
    const start = () => {
        connect();
        // Also catch selections applied by configuration hydration or device-list refresh.
        if (timer === null) timer = setInterval(connect, 250);
    };
    select.addEventListener('change', connect);
    window.addEventListener('pagehide', () => {
        if (source) source.close();
        source = null;
        clearInterval(timer);
        timer = null;
        renderMicLevel(0);
    });
    window.addEventListener('pageshow', start);
    start();
}

// 显示配置保存信息
function showConfigStorageInfo() {
    const lastSaved = localStorage.getItem(CONFIG_STORAGE_KEY + '_timestamp');

    if (lastSaved) {
        const date = new Date(parseInt(lastSaved));
        console.log(`配置已加载 (${date.toLocaleString('zh-CN')})`);
    }
}

// 从localStorage加载API Keys
function loadAPIKeys() {
    const dashscopeKey = localStorage.getItem('dashscope_api_key');
    const deeplKey = localStorage.getItem('deepl_api_key');
    const llmKey = localStorage.getItem('llm_api_key');
    const doubaoKey = localStorage.getItem('doubao_api_key');
    const useInternational = localStorage.getItem('use_international_endpoint') === 'true';

    if (dashscopeKey) document.getElementById('dashscope-api-key').value = dashscopeKey;
    if (deeplKey) document.getElementById('deepl-api-key').value = deeplKey;
    if (doubaoKey) document.getElementById('doubao-api-key').value = doubaoKey;

    const sonioxKey = localStorage.getItem('soniox_api_key');
    if (sonioxKey) document.getElementById('soniox-api-key').value = sonioxKey;

    const activeTemplate = ensureSelectedLLMTemplate();
    const storedTemplateKey = getStoredLLMTemplateKey(activeTemplate);
    if (storedTemplateKey) {
        document.getElementById('llm-api-key').value = storedTemplateKey;
    } else if (llmKey && !document.body.classList.contains('mode-simple')) {
        // 旧版数据迁移：全局槽的值只用于显示和启动时上报，
        // 不回写进模板槽位——避免陈旧的旧 Key 永久顶掉当前模板的 Key。
        // 用户确认无误后一旦编辑， saveAPIKey 会正常写入两个槽位。
        document.getElementById('llm-api-key').value = llmKey;
    } else if (document.body.classList.contains('mode-simple')) {
        document.getElementById('llm-api-key').value = '';
    }

    if (activeTemplate === 'openrouter') {
        const storedOpenRouterModel = getStoredLLMTemplateModel(activeTemplate);
        if (storedOpenRouterModel) {
            document.getElementById('llm-model').value = storedOpenRouterModel;
        }
    }

    document.getElementById('use-international-endpoint').checked = useInternational;

    // 应用国际版设置对 ASR 选项的影响
    updateAsrOptionsForInternational(useInternational);

    // 如果已有DashScope API Key，自动折叠API Keys区域
    if (dashscopeKey) {
        const apiKeysSection = document.getElementById('api-keys');
        const apiKeysIcon = document.getElementById('api-keys-icon');
        if (apiKeysSection && !apiKeysSection.classList.contains('collapsed')) {
            apiKeysSection.classList.add('collapsed');
            updateCollapsibleIcon(apiKeysIcon, true);
            syncCollapsibleContainerState(apiKeysSection);
            syncCollapsibleAccessibility(apiKeysSection);
        }
    }

    // 添加API Key change事件监听
    document.getElementById('dashscope-api-key').addEventListener('input', saveAPIKey);
    document.getElementById('deepl-api-key').addEventListener('input', saveAPIKey);
    document.getElementById('llm-api-key').addEventListener('input', saveAPIKey);
    document.getElementById('doubao-api-key').addEventListener('input', saveAPIKey);
    document.getElementById('soniox-api-key').addEventListener('input', saveAPIKey);

    ['llm-base-url', 'llm-model', 'openai-compat-extra-body-json'].forEach((inputId) => {
        const input = document.getElementById(inputId);
        if (!input) return;
        input.addEventListener('input', (event) => {
            if (event.target.id === 'llm-base-url') {
                persistCurrentLLMTemplateBaseUrl();
            }
            if (event.target.id === 'llm-model') {
                persistCurrentLLMTemplateModel();
            }
            if (event.target.id === 'openai-compat-extra-body-json') {
                persistCurrentLLMTemplateExtraBody();
            }
            syncLLMTemplateKeySourceHintFromInputs();
            onSettingChange(event.target);
        });
    });

    const llmBaseUrlInput = document.getElementById('llm-base-url');
    if (llmBaseUrlInput && llmBaseUrlInput.dataset.llmExtrabodySyncBound !== 'true') {
        llmBaseUrlInput.dataset.llmExtrabodySyncBound = 'true';
        llmBaseUrlInput.addEventListener('blur', () => {
            applyStoredExtraBodyForActiveLLMTemplate();
        });
    }

    const extraBodyEl = document.getElementById('openai-compat-extra-body-json');
    if (extraBodyEl && extraBodyEl.dataset.llmExtrabodyBlurPersistBound !== 'true') {
        extraBodyEl.dataset.llmExtrabodyBlurPersistBound = 'true';
        extraBodyEl.addEventListener('blur', () => {
            persistCurrentLLMTemplateExtraBody();
        });
    }

    const parallelModeEl = document.getElementById('llm-parallel-fastest-mode');
    if (parallelModeEl && parallelModeEl.dataset.llmParallelPersistBound !== 'true') {
        parallelModeEl.dataset.llmParallelPersistBound = 'true';
        parallelModeEl.addEventListener('change', () => {
            persistCurrentLLMTemplateParallelMode();
            syncLLMTemplateKeySourceHintFromInputs();
            onSettingChange(parallelModeEl);
        });
    }

    // Key 输入框已按当前模板回填完毕；此后空值写入才代表用户真的清空了 Key。
    llmSecretInputsHydrated = true;
}

// 处理国际版端点开关变化
function handleInternationalEndpointChange(event) {
    const useInternational = event.target.checked;

    // 保存到 localStorage
    localStorage.setItem('use_international_endpoint', useInternational.toString());

    // 更新 ASR 选项
    updateAsrOptionsForInternational(useInternational);
    updateLLMTemplateKeySourceHint();

    // 触发配置保存
    onSettingChange(event.target);
}

// 根据国际版设置更新 ASR 选项
function updateAsrOptionsForInternational(useInternational) {
    const asrBackendSelect = document.getElementById('asr-backend');
    const dashscopeOption = asrBackendSelect.querySelector('option[value="dashscope"]');
    const t = window.i18n ? window.i18n.t : (key) => key;

    if (useInternational) {
        // 国际版：禁用 Fun-ASR 选项
        if (dashscopeOption) {
            dashscopeOption.disabled = true;
            dashscopeOption.textContent = t('asr.dashscopeDisabled');
        }

        // 如果当前选中的是 dashscope，自动切换到 qwen
        if (asrBackendSelect.value === 'dashscope') {
            asrBackendSelect.value = 'qwen';
            onSettingChange();
        }
    } else {
        // 中国大陆版：启用 Fun-ASR 选项
        if (dashscopeOption) {
            dashscopeOption.disabled = false;
            dashscopeOption.textContent = t('asr.dashscope');
        }
    }
}

function applyAsrBackendLocks() {
    const asrBackendSelect = document.getElementById('asr-backend');
    const micControlToggle = document.getElementById('enable-mic-control');
    const partialResultsToggle = document.getElementById('show-partial-results');
    const enableTranslationToggle = document.getElementById('enable-translation');
    const translationApiSelect = document.getElementById('translation-api-type');
    const streamingModeToggle = document.getElementById('openrouter-streaming-mode');
    if (!asrBackendSelect || !micControlToggle || !partialResultsToggle || !enableTranslationToggle || !translationApiSelect || !streamingModeToggle) {
        return;
    }

    const isDoubaoFile = asrBackendSelect.value === 'doubao_file';
    const apiTypeVal = translationApiSelect.value;
    const isStreamingTranslation = enableTranslationToggle.checked
        && (
            (apiTypeVal === 'openrouter' && streamingModeToggle.checked)
            || apiTypeVal === 'openrouter_streaming_deepl_hybrid'
            || (apiTypeVal === 'hymt2' && streamingModeToggle.checked)
        );

    if (isDoubaoFile) {
        micControlToggle.disabled = true;
    } else {
        micControlToggle.disabled = false;
    }

    if (isDoubaoFile || isStreamingTranslation) {
        partialResultsToggle.checked = false;
        partialResultsToggle.disabled = true;
    } else {
        partialResultsToggle.disabled = false;
    }
}

// 保存API Key到localStorage
function saveAPIKey(event) {
    persistSecretInputValue(event.target.id);

    if (event.target.id === 'llm-api-key') {
        persistCurrentLLMTemplateKey();
        runtimeCredentialStatus.llm.api_key_set = !!event.target.value.trim();
    }

    // 触发配置自动保存
    onSettingChange(event.target);
}

// 从 localStorage 加载配置
function loadConfigFromLocalStorage() {
    try {
        const savedConfig = localStorage.getItem(CONFIG_STORAGE_KEY);

        if (savedConfig) {
            const config = JSON.parse(savedConfig);

            // 填充表单
            if (config.translation) {
                document.getElementById('enable-translation').checked = config.translation.enable_translation ?? true;
                document.getElementById('target-language').value = config.translation.target_language || 'ja';
                document.getElementById('secondary-target-language').value = config.translation.secondary_target_language || '';
                document.getElementById('fallback-language').value = config.translation.fallback_language || '';
                const apiType = config.translation.api_type || 'openrouter_streaming';
                // 加载各模型的流式翻译偏好
                if (typeof config.translation.llm_streaming === 'boolean') {
                    modelStreamingPreferences.openrouter = config.translation.llm_streaming;
                } else if (apiType === 'openrouter_streaming') {
                    modelStreamingPreferences.openrouter = true;
                } else if (apiType === 'openrouter') {
                    modelStreamingPreferences.openrouter = false;
                }

                if (typeof config.translation.hymt2_streaming === 'boolean') {
                    modelStreamingPreferences.hymt2 = config.translation.hymt2_streaming;
                } else if (apiType === 'hymt2') {
                    modelStreamingPreferences.hymt2 = config.translation.translate_partial_results ?? true;
                }

                // 处理 LLM 流式模式及 Hy-MT2
                if (apiType === 'openrouter_streaming') {
                    document.getElementById('translation-api-type').value = 'openrouter';
                    document.getElementById('openrouter-streaming-mode').checked = true;
                    document.getElementById('openrouter-streaming-mode').disabled = false;
                } else if (apiType === 'openrouter_streaming_deepl_hybrid') {
                    document.getElementById('translation-api-type').value = 'openrouter_streaming_deepl_hybrid';
                } else if (apiType === 'hymt2') {
                    document.getElementById('translation-api-type').value = 'hymt2';
                    document.getElementById('openrouter-streaming-mode').checked = modelStreamingPreferences.hymt2 ?? true;
                    document.getElementById('openrouter-streaming-mode').disabled = false;
                } else {
                    document.getElementById('translation-api-type').value = apiType;
                    document.getElementById('openrouter-streaming-mode').checked = modelStreamingPreferences.openrouter ?? true;
                    document.getElementById('openrouter-streaming-mode').disabled = false;
                }
                const hymt2BackendEl = document.getElementById('hymt2-backend-mode');
                if (hymt2BackendEl) {
                    const hymt2BackendValue = config.translation.hymt2_backend || 'api';
                    // 标准版无本地推理运行时：后端配置里的 'local' 回退到 'api'
                    hymt2BackendEl.value = (hymt2BackendValue === 'local' && !isLocalInferenceUiEnabled())
                        ? 'api'
                        : hymt2BackendValue;
                }
                const hymt2WsUrlEl = document.getElementById('hymt2-ws-url');
                if (hymt2WsUrlEl) {
                    hymt2WsUrlEl.value = config.translation.hymt2_websocket_url || '';
                }
                setDeviceSelectValue(
                    document.getElementById('hymt2-local-device'),
                    config.translation.hymt2_local_device,
                );
                onHymt2BackendModeChange(false);
                if (document.body.classList.contains('mode-simple')) {
                    document.getElementById('llm-base-url').value = SIMPLE_MODE_LLM_BASE_URL;
                    document.getElementById('llm-model').value = SIMPLE_MODE_LLM_TEMPLATE_NAME;
                    document.getElementById('openai-compat-extra-body-json').value = SIMPLE_MODE_LLM_EXTRA_BODY_JSON;
                } else {
                    document.getElementById('llm-base-url').value = config.translation.llm_base_url || '';
                    document.getElementById('llm-model').value = config.translation.llm_model || '';
                    document.getElementById('openai-compat-extra-body-json').value = config.translation.openai_compat_extra_body_json || '';
                }
                document.getElementById('llm-translation-formality').value =
                    sanitizeLLMTranslationFormality(config.translation.llm_translation_formality);
                document.getElementById('llm-translation-style').value =
                    sanitizeLLMTranslationStyle(config.translation.llm_translation_style);
                document.getElementById('vrchat-scene-context').checked = config.translation.vrchat_scene_context !== false;
                setLLMParallelFastestModeSelect(
                    resolveLLMParallelFastestModeFromStoredTranslation(config.translation)
                );
                ensureSelectedLLMTemplate(config.translation);
                applySourceLanguageInputFromStored(config.translation.source_language ?? 'auto');
                document.getElementById('show-partial-results').checked = config.translation.show_partial_results ?? false;
                document.getElementById('enable-furigana').checked = config.translation.enable_furigana ?? false;
                document.getElementById('enable-pinyin').checked = config.translation.enable_pinyin ?? false;
                document.getElementById('enable-arabic-reshaper').checked = config.translation.enable_arabic_reshaper ?? true;
                document.getElementById('remove-trailing-period').checked = config.translation.remove_trailing_period ?? false;
                document.getElementById('text-fancy-style').value = config.translation.text_fancy_style || 'none';
                document.getElementById('enable-reverse-translation').checked = config.translation.enable_reverse_translation ?? false;

                const showTag = document.getElementById('show-original-and-lang-tag');
                if (showTag) {
                    showTag.checked = config.translation.show_original_and_lang_tag ?? true;
                }
            }

            if (config.osc) {
                const oscCompatEl = document.getElementById('osc-compat-mode');
                if (oscCompatEl) {
                    oscCompatEl.checked = config.osc.compat_mode ?? false;
                }
                const oscCompatPortEl = document.getElementById('osc-compat-listen-port');
                if (oscCompatPortEl) {
                    oscCompatPortEl.value = config.osc.compat_listen_port ?? 9001;
                }
                const bypassOscEl = document.getElementById('bypass-osc-udp-port-check');
                if (bypassOscEl) {
                    bypassOscEl.checked = config.osc.bypass_udp_port_check ?? false;
                }
                const oscPortEl = document.getElementById('osc-send-target-port');
                if (oscPortEl) {
                    oscPortEl.value = config.osc.send_target_port ?? 9000;
                }
                const oscSendErrorsEl = document.getElementById('osc-send-error-messages');
                if (oscSendErrorsEl) {
                    oscSendErrorsEl.checked = config.osc.send_error_messages ?? false;
                }
            }

            if (config.mic_control) {
                document.getElementById('enable-mic-control').checked = config.mic_control.enable_mic_control ?? false;
                document.getElementById('mute-delay').value = (config.mic_control.mute_delay_seconds || 0.2) * 1000;
                document.getElementById('enable-double-mute-clear').checked = config.mic_control.enable_double_mute_clear ?? true;

                const micSelect = document.getElementById('mic-device');
                if (micSelect) {
                    setMicDeviceValue(savedMicDeviceValue(config.mic_control));
                }
            }

            if (config.asr) {
                document.getElementById('asr-backend').value = sanitizeAsrBackendValue(config.asr.preferred_backend || 'qwen');
                document.getElementById('enable-hot-words').checked = config.asr.enable_hot_words ?? true;

                // 加载国际版设置
                const useInternational = config.asr.use_international_endpoint ?? false;
                document.getElementById('use-international-endpoint').checked = useInternational;
                localStorage.setItem('use_international_endpoint', useInternational.toString());
                updateAsrOptionsForInternational(useInternational);
            }

            applyVadConfig(resolveVadConfig(config));

            if (isLocalInferenceUiEnabled()) {
                applyLocalInferenceConfig(config.local_inference || {});
            }

            if (config.language_detector) {
                document.getElementById('language-detector').value = config.language_detector.type || 'cjke';
            }

            applyAutoLanguageDetectorIfNeeded();

            if (config.panel) {
                document.getElementById('panel-width').value = config.panel.width || 600;
                getNormalizedPanelWidth();
            }
            applyPanelSpeechIdleSettings(config.panel || {});

            const bypassOscEl = document.getElementById('bypass-osc-udp-port-check');
            if (bypassOscEl && config.osc) {
                bypassOscEl.checked = config.osc.bypass_udp_port_check ?? false;
            }
            const oscCompatEl = document.getElementById('osc-compat-mode');
            if (oscCompatEl && config.osc) {
                oscCompatEl.checked = config.osc.compat_mode ?? false;
            }
            const oscCompatPortEl = document.getElementById('osc-compat-listen-port');
            if (oscCompatPortEl && config.osc) {
                const clp = config.osc.compat_listen_port;
                const p =
                    clp == null || clp === ''
                        ? 9001
                        : Math.max(1, Math.min(65535, parseInt(clp, 10) || 9001));
                oscCompatPortEl.value = String(p);
            }
            const oscPortEl = document.getElementById('osc-send-target-port');
            if (oscPortEl && config.osc) {
                const stp = config.osc.send_target_port;
                const p =
                    stp == null || stp === ''
                        ? 9000
                        : Math.max(1, Math.min(65535, parseInt(stp, 10) || 9000));
                oscPortEl.value = String(p);
            }

            if (config.smart_target_language) {
                const stl = config.smart_target_language;
                if (document.getElementById('smart-target-primary-enabled')) {
                    document.getElementById('smart-target-primary-enabled').checked = stl.primary_enabled ?? true;
                }
                if (document.getElementById('smart-target-secondary-enabled')) {
                    document.getElementById('smart-target-secondary-enabled').checked = stl.secondary_enabled ?? false;
                }
                if (document.getElementById('smart-target-strategy')) {
                    document.getElementById('smart-target-strategy').value = stl.strategy || 'auto';
                }
                if (document.getElementById('smart-target-window-size')) {
                    document.getElementById('smart-target-window-size').value = stl.window_size ?? 5;
                }
                if (document.getElementById('smart-target-exclude-self')) {
                    document.getElementById('smart-target-exclude-self').checked = stl.exclude_self_language ?? true;
                }
                if (document.getElementById('smart-target-min-samples')) {
                    document.getElementById('smart-target-min-samples').value = stl.min_samples ?? 3;
                }
                updateSmartTargetVisibility();
            }

            console.log('✓ 已从浏览器加载配置');
        } else {
            // 如果没有保存的配置，使用前端默认值（由页面初始化处再拉取服务器并 / 或对账）
            loadDefaultConfig();
        }

        // 根据翻译开关显示/隐藏翻译选项
        updateOpenRouterStreamingUi();
        toggleTranslationOptions();
        updateFuriganaVisibility();
        updateLLMSettingsVisibility();
        updateSensitiveWordsHint();
        updateHymt2SettingsVisibility();
        applyAsrBackendLocks();
        updateOscCompatModeUi();
        ensureSelectedLLMTemplate();
        syncLLMTemplateKeySourceHintFromInputs();
        syncAllLanguageComboClearButtons();
        updateDashscopeKeyFieldState();
        applyStoredExtraBodyForActiveLLMTemplate();
        updateLocalInferenceUiVisibility();

    } catch (error) {
        console.error('加载本地配置失败:', error);
        // 出错时使用前端默认值
        loadDefaultConfig();
        toggleTranslationOptions();
        updateFuriganaVisibility();
        updateLLMSettingsVisibility();
        updateSensitiveWordsHint();
        updateHymt2SettingsVisibility();
        applyAsrBackendLocks();
        updateOscCompatModeUi();
        ensureSelectedLLMTemplate();
        syncLLMTemplateKeySourceHintFromInputs();
        syncAllLanguageComboClearButtons();
        updateDashscopeKeyFieldState();
        applyStoredExtraBodyForActiveLLMTemplate();
        updateLocalInferenceUiVisibility();
    }
}

// 加载前端默认配置（不依赖服务器）
function loadDefaultConfig() {
    // 翻译配置
    document.getElementById('enable-translation').checked = true;
    document.getElementById('target-language').value = 'ja';
    document.getElementById('secondary-target-language').value = '';
    document.getElementById('fallback-language').value = 'en';
    document.getElementById('translation-api-type').value = 'openrouter';
    applySourceLanguageInputFromStored('auto');
    document.getElementById('show-partial-results').checked = false;
    document.getElementById('enable-furigana').checked = false;
    document.getElementById('enable-pinyin').checked = false;
    document.getElementById('enable-arabic-reshaper').checked = true;
    document.getElementById('remove-trailing-period').checked = false;
    document.getElementById('text-fancy-style').value = 'none';
    document.getElementById('enable-reverse-translation').checked = false;
    modelStreamingPreferences.openrouter = true;
    modelStreamingPreferences.hymt2 = true;
    const streamingModeEl = document.getElementById('openrouter-streaming-mode');
    if (streamingModeEl) {
        streamingModeEl.checked = true;
        streamingModeEl.disabled = false;
    }
    const localBackendDefault = document.getElementById('local-inference-backend');
    if (localBackendDefault) localBackendDefault.value = 'local';
    const localServerDefault = document.getElementById('local-inference-server-url');
    if (localServerDefault) localServerDefault.value = '';
    for (const deviceSelectId of DEVICE_SELECT_IDS) {
        // 默认尽量选中自动挑出的独显；枚举不可用时退回「自动」
        setDeviceSelectValue(document.getElementById(deviceSelectId), getDefaultDeviceValue());
    }
    setLLMParallelFastestModeSelect('off');
    document.getElementById('llm-base-url').value = SIMPLE_MODE_LLM_BASE_URL;
    document.getElementById('llm-model').value = SIMPLE_MODE_LLM_TEMPLATE_NAME;
    document.getElementById('llm-translation-formality').value = DEFAULT_LLM_TRANSLATION_FORMALITY;
    document.getElementById('llm-translation-style').value = DEFAULT_LLM_TRANSLATION_STYLE;
    document.getElementById('vrchat-scene-context').checked = true;
    document.getElementById('openai-compat-extra-body-json').value = SIMPLE_MODE_LLM_EXTRA_BODY_JSON;

    const showTag = document.getElementById('show-original-and-lang-tag');
    if (showTag) showTag.checked = true;

    // 麦克风控制
    document.getElementById('enable-mic-control').checked = false;
    document.getElementById('mute-delay').value = 200;
    document.getElementById('enable-double-mute-clear').checked = true;

    // 麦克风设备
    const micSelect = document.getElementById('mic-device');
    if (micSelect) micSelect.value = '';

    // ASR 配置
    document.getElementById('asr-backend').value = 'qwen';
    document.getElementById('enable-hot-words').checked = true;
    document.getElementById('use-international-endpoint').checked = false;

    applyVadConfig({
        enabled: true,
        mode: 'silero',
        threshold: 0.50,
        min_speech_duration: 1.0,
        max_speech_duration: 30.0,
        silence_duration: 0.8,
        pre_speech_duration: 0.5,
    });

    if (isLocalInferenceUiEnabled()) {
        applyLocalInferenceConfig({
            engine: 'sensevoice',
            device: getDefaultDeviceValue(),
            incremental_asr: true,
            incremental_trigger_silence: 0.01,
            incremental_min_interval: 0.3,
            incremental_fallback_interval: 4.0,
        });
    }

    // 语言检测器
    document.getElementById('language-detector').value = 'cjke';
    applyAutoLanguageDetectorIfNeeded();

    // 小面板
    document.getElementById('panel-width').value = 600;
    applyPanelSpeechIdleSettings();

    const bypassOscDefault = document.getElementById('bypass-osc-udp-port-check');
    if (bypassOscDefault) {
        bypassOscDefault.checked = false;
    }
    const oscCompatDefault = document.getElementById('osc-compat-mode');
    if (oscCompatDefault) {
        oscCompatDefault.checked = false;
    }
    const oscCompatPortDefault = document.getElementById('osc-compat-listen-port');
    if (oscCompatPortDefault) {
        oscCompatPortDefault.value = '9001';
    }
    const oscSendErrorsDefault = document.getElementById('osc-send-error-messages');
    if (oscSendErrorsDefault) {
        oscSendErrorsDefault.checked = false;
    }
    const oscPortDefault = document.getElementById('osc-send-target-port');
    if (oscPortDefault) {
        oscPortDefault.value = '9000';
    }

    console.log('✓ 已加载前端默认配置');
    ensureSelectedLLMTemplate({ llm_template: DEFAULT_LLM_TEMPLATE_NAME });
    updateOpenRouterStreamingUi();
    updateFuriganaVisibility();
    updateLLMSettingsVisibility();
    updateSensitiveWordsHint();
    updateHymt2SettingsVisibility();
    applyAsrBackendLocks();
    updateOscCompatModeUi();
    syncLLMTemplateKeySourceHintFromInputs();
    syncAllLanguageComboClearButtons();
    updateDashscopeKeyFieldState();
    updateLocalInferenceUiVisibility();
}

function refreshUiAfterServerConfigApply() {
    updateOpenRouterStreamingUi();
    toggleTranslationOptions();
    updateFuriganaVisibility();
    updateLLMSettingsVisibility();
    updateSensitiveWordsHint();
    updateHymt2SettingsVisibility();
    applyAsrBackendLocks();
    updateOscCompatModeUi();
    syncLLMTemplateKeySourceHintFromInputs();
    syncAllLanguageComboClearButtons();
    updateDashscopeKeyFieldState();
    applyStoredExtraBodyForActiveLLMTemplate();
    updateLocalInferenceUiVisibility();
    renderLanguageComboMenus();
}

/** 将 GET /api/config 的 JSON 填回表单（不写入 localStorage、不改 touch） */
function applyServerConfigPayload(config) {
    if (config.features) {
        featureFlags = config.features;
    }
    updateLocalInferenceUiVisibility();

    document.getElementById('enable-translation').checked = config.translation.enable_translation;
    document.getElementById('target-language').value = config.translation.target_language;
    document.getElementById('secondary-target-language').value = config.translation.secondary_target_language || '';
    document.getElementById('fallback-language').value = config.translation.fallback_language || '';
    const serverApiType = config.translation.api_type;
    // 加载各模型的流式翻译偏好
    if (typeof config.translation.llm_streaming === 'boolean') {
        modelStreamingPreferences.openrouter = config.translation.llm_streaming;
    } else if (serverApiType === 'openrouter_streaming') {
        modelStreamingPreferences.openrouter = true;
    } else if (serverApiType === 'openrouter') {
        modelStreamingPreferences.openrouter = false;
    }

    if (typeof config.translation.hymt2_streaming === 'boolean') {
        modelStreamingPreferences.hymt2 = config.translation.hymt2_streaming;
    } else if (serverApiType === 'hymt2') {
        modelStreamingPreferences.hymt2 = config.translation.translate_partial_results ?? true;
    }

    if (serverApiType === 'openrouter_streaming') {
        document.getElementById('translation-api-type').value = 'openrouter';
        document.getElementById('openrouter-streaming-mode').checked = true;
        document.getElementById('openrouter-streaming-mode').disabled = false;
    } else if (serverApiType === 'openrouter_streaming_deepl_hybrid') {
        document.getElementById('translation-api-type').value = 'openrouter_streaming_deepl_hybrid';
    } else if (serverApiType === 'hymt2') {
        document.getElementById('translation-api-type').value = 'hymt2';
        document.getElementById('openrouter-streaming-mode').checked = modelStreamingPreferences.hymt2 ?? true;
        document.getElementById('openrouter-streaming-mode').disabled = false;
    } else {
        document.getElementById('translation-api-type').value = serverApiType;
        document.getElementById('openrouter-streaming-mode').checked = modelStreamingPreferences.openrouter ?? true;
        document.getElementById('openrouter-streaming-mode').disabled = false;
    }
    const hymt2BackendApply = document.getElementById('hymt2-backend-mode');
    if (hymt2BackendApply) {
        hymt2BackendApply.value = config.translation.hymt2_backend || 'api';
    }
    const hymt2WsUrlApply = document.getElementById('hymt2-ws-url');
    if (hymt2WsUrlApply) {
        hymt2WsUrlApply.value = config.translation.hymt2_websocket_url || '';
    }
    setDeviceSelectValue(
        document.getElementById('hymt2-local-device'),
        config.translation.hymt2_local_device,
    );
    onHymt2BackendModeChange(false);
    if (document.body.classList.contains('mode-simple')) {
        document.getElementById('llm-base-url').value = SIMPLE_MODE_LLM_BASE_URL;
        document.getElementById('llm-model').value = SIMPLE_MODE_LLM_TEMPLATE_NAME;
        document.getElementById('openai-compat-extra-body-json').value = SIMPLE_MODE_LLM_EXTRA_BODY_JSON;
    } else {
        document.getElementById('llm-base-url').value = config.translation.llm_base_url || '';
        document.getElementById('llm-model').value = config.translation.llm_model || '';
        document.getElementById('openai-compat-extra-body-json').value = config.translation.openai_compat_extra_body_json || '';
    }
    document.getElementById('llm-translation-formality').value =
        sanitizeLLMTranslationFormality(config.translation.llm_translation_formality);
    document.getElementById('llm-translation-style').value =
        sanitizeLLMTranslationStyle(config.translation.llm_translation_style);
    document.getElementById('vrchat-scene-context').checked = config.translation.vrchat_scene_context !== false;
    setLLMParallelFastestModeSelect(
        resolveLLMParallelFastestModeFromStoredTranslation(config.translation),
    );
    const templateBeforeServerApply = getSelectedLLMTemplateName();
    ensureSelectedLLMTemplate(config.translation);
    // 服务器配置切到了另一个 LLM 模板时，按新模板重新回填（含 Key 输入框），
    // 否则输入框里残留的旧模板 Key 会在随后的保存中被写进新模板的槽位。
    if (llmSecretInputsHydrated && getSelectedLLMTemplateName() !== templateBeforeServerApply) {
        populateLLMTemplateForm(getSelectedLLMTemplateName());
    }
    document.getElementById('show-partial-results').checked = config.translation.show_partial_results ?? false;
    document.getElementById('enable-furigana').checked = config.translation.enable_furigana ?? false;
    document.getElementById('enable-pinyin').checked = config.translation.enable_pinyin ?? false;
    document.getElementById('enable-arabic-reshaper').checked = config.translation.enable_arabic_reshaper ?? true;
    document.getElementById('remove-trailing-period').checked = config.translation.remove_trailing_period ?? false;
    document.getElementById('text-fancy-style').value = config.translation.text_fancy_style || 'none';
    document.getElementById('enable-reverse-translation').checked = config.translation.enable_reverse_translation ?? false;
    const showTag = document.getElementById('show-original-and-lang-tag');
    if (showTag) {
        showTag.checked = config.translation.show_original_and_lang_tag ?? true;
    }

    document.getElementById('enable-mic-control').checked = config.mic_control.enable_mic_control;
    document.getElementById('mute-delay').value = (config.mic_control.mute_delay_seconds ?? 0.2) * 1000;
    document.getElementById('enable-double-mute-clear').checked = config.mic_control.enable_double_mute_clear ?? true;
    const micSelect = document.getElementById('mic-device');
    if (micSelect && config.mic_control) {
        setMicDeviceValue(savedMicDeviceValue(config.mic_control));
    }

    document.getElementById('asr-backend').value = sanitizeAsrBackendValue(config.asr.preferred_backend);
    document.getElementById('enable-hot-words').checked = config.asr.enable_hot_words;
    applyVadConfig(resolveVadConfig(config));
    const useInternational = config.asr.use_international_endpoint ?? false;
    document.getElementById('use-international-endpoint').checked = useInternational;
    localStorage.setItem('use_international_endpoint', useInternational.toString());
    updateAsrOptionsForInternational(useInternational);

    document.getElementById('language-detector').value = config.language_detector.type;
    applySourceLanguageInputFromStored(config.translation.source_language);
    applyAutoLanguageDetectorIfNeeded();
    document.getElementById('panel-width').value = (config.panel && config.panel.width) || 600;
    getNormalizedPanelWidth();
    applyPanelSpeechIdleSettings(config.panel || {});
    const bypassOscEl = document.getElementById('bypass-osc-udp-port-check');
    if (bypassOscEl && config.osc) {
        bypassOscEl.checked = config.osc.bypass_udp_port_check ?? false;
    }
    const oscCompatEl = document.getElementById('osc-compat-mode');
    if (oscCompatEl && config.osc) {
        oscCompatEl.checked = config.osc.compat_mode ?? false;
    }
    const oscCompatPortEl = document.getElementById('osc-compat-listen-port');
    if (oscCompatPortEl && config.osc) {
        const clp = config.osc.compat_listen_port;
        const p =
            clp == null || clp === ''
                ? 9001
                : Math.max(1, Math.min(65535, parseInt(clp, 10) || 9001));
        oscCompatPortEl.value = String(p);
    }
    const oscSendErrorsEl = document.getElementById('osc-send-error-messages');
    if (oscSendErrorsEl && config.osc) {
        oscSendErrorsEl.checked = config.osc.send_error_messages ?? false;
    }
    const oscPortApply = document.getElementById('osc-send-target-port');
    if (oscPortApply && config.osc) {
        const stp = config.osc.send_target_port;
        const p =
            stp == null || stp === ''
                ? 9000
                : Math.max(1, Math.min(65535, parseInt(stp, 10) || 9000));
        oscPortApply.value = String(p);
    }
    if (isLocalInferenceUiEnabled()) {
        applyLocalInferenceConfig(config.local_inference || {});
    }

    if (config.smart_target_language) {
        const stl = config.smart_target_language;
        if (document.getElementById('smart-target-primary-enabled')) {
            document.getElementById('smart-target-primary-enabled').checked = stl.primary_enabled ?? true;
        }
        if (document.getElementById('smart-target-secondary-enabled')) {
            document.getElementById('smart-target-secondary-enabled').checked = stl.secondary_enabled ?? false;
        }
        if (document.getElementById('smart-target-strategy')) {
            document.getElementById('smart-target-strategy').value = stl.strategy || 'auto';
        }
        if (document.getElementById('smart-target-window-size')) {
            document.getElementById('smart-target-window-size').value = stl.window_size ?? 5;
        }
        if (document.getElementById('smart-target-exclude-self')) {
            document.getElementById('smart-target-exclude-self').checked = stl.exclude_self_language ?? true;
        }
        if (document.getElementById('smart-target-min-samples')) {
            document.getElementById('smart-target-min-samples').value = stl.min_samples ?? 3;
        }
        updateSmartTargetVisibility();
    }
}

/**
 * 打开大面板时与后端对账。
 *
 * 1. 后端 boot_ms ≠ 本地记录 → 后端重启过 → 把大面板本地配置推到后端（用户上次存的就是最终态）
 * 2. 同一运行期 → 比较 config_applied_at_ms 与 touch_main_ms，谁大听谁
 */
async function reconcileMainConfigWithServerAtStartup() {
    try {
        const response = await fetch(`${API_BASE}/config`);
        if (!response.ok) return;
        const serverCfg = await response.json();

        const serverBootMs = Number(serverCfg.backend_boot_ms) || 0;
        const lastSeenBootMs = getLastSeenBootMs();
        const serverAppliedMs = Number(serverCfg.config_applied_at_ms) || 0;
        const clientMs = getMainConfigTouchMs();

        if (serverBootMs !== lastSeenBootMs) {
            // 后端（重新）启动过 → 大面板本地配置推到后端
            setLastSeenBootMs(serverBootMs);
            const ok = await saveConfig(true);
            console.log(ok
                ? '对账：后端新启动，已将本地配置推送到服务器'
                : '对账：后端新启动，本地配置推送失败');
            return;
        }

        // 同一运行期：谁的时间戳更大，听谁的
        if (serverAppliedMs > clientMs) {
            applyServerConfigPayload(serverCfg);
            saveConfigToLocalStorage();
            setMainConfigTouchMs(serverAppliedMs);
            refreshUiAfterServerConfigApply();
            console.log('对账：服务器配置较新，已拉取到本地');
        } else if (clientMs > serverAppliedMs) {
            await saveConfig(true);
            console.log('对账：本地配置较新，已推送到服务器');
        }
        // 相等 → 已同步，无需操作
    } catch (e) {
        console.warn('对账失败:', e);
    }
}

/**
 * 首次打开（localStorage 无配置）时从服务器拉取全量配置。
 */
async function loadConfigFromServer() {
    try {
        const response = await fetch(`${API_BASE}/config`);
        const cfg = await response.json();
        applyServerConfigPayload(cfg);
        saveConfigToLocalStorage();

        const appliedMs = Number(cfg.config_applied_at_ms) || 0;
        if (appliedMs > 0) setMainConfigTouchMs(appliedMs);
        const bootMs = Number(cfg.backend_boot_ms) || 0;
        if (bootMs > 0) setLastSeenBootMs(bootMs);

        refreshUiAfterServerConfigApply();
        console.log('已从服务器加载配置（首次打开）');
    } catch (error) {
        console.error('加载服务器配置失败:', error);
    }
}

// 保存配置到 localStorage
function saveConfigToLocalStorage() {
    try {
        applyAsrBackendLocks();

        // 确定实际的 API 类型（LLM + 流式开关 -> openrouter_streaming；混合模式保持独立值）
        let actualApiType = document.getElementById('translation-api-type').value;
        const isStreamingChecked = !!document.getElementById('openrouter-streaming-mode')?.checked;

        if (actualApiType === 'openrouter' || actualApiType === 'openrouter_streaming') {
            modelStreamingPreferences.openrouter = isStreamingChecked;
        } else if (actualApiType === 'hymt2') {
            modelStreamingPreferences.hymt2 = isStreamingChecked;
        }

        if (actualApiType === 'openrouter_streaming_deepl_hybrid') {
            // 保持 hybrid
        } else if (actualApiType === 'openrouter' && isStreamingChecked) {
            actualApiType = 'openrouter_streaming';
        }

        const isStreamingTranslation = actualApiType === 'openrouter_streaming_deepl_hybrid'
            ? true
            : (actualApiType === 'hymt2'
                ? (modelStreamingPreferences.hymt2 ?? true)
                : ((actualApiType === 'openrouter' || actualApiType === 'openrouter_streaming') ? (modelStreamingPreferences.openrouter ?? true) : false));

        const isSimpleMode = document.body.classList.contains('mode-simple');
        const simpleLLMFields = isSimpleMode ? syncSimpleModeLLMTemplateFields() : null;
        const llmTemplate = isSimpleMode ? simpleLLMFields.template : getSelectedLLMTemplateName();
        const llmBaseUrl = isSimpleMode ? simpleLLMFields.baseUrl : document.getElementById('llm-base-url').value.trim();
        const llmModel = isSimpleMode ? simpleLLMFields.model : document.getElementById('llm-model').value.trim();
        const openaiExtraBodyJson = isSimpleMode
            ? simpleLLMFields.extraBodyJson
            : document.getElementById('openai-compat-extra-body-json').value.trim();

        const config = {
            translation: {
                enable_translation: document.getElementById('enable-translation').checked,
                target_language: document.getElementById('target-language').value,
                secondary_target_language: document.getElementById('secondary-target-language').value || null,
                fallback_language: document.getElementById('fallback-language').value || null,
                api_type: actualApiType,
                translate_partial_results: isStreamingTranslation,
                llm_streaming: modelStreamingPreferences.openrouter ?? true,
                hymt2_streaming: modelStreamingPreferences.hymt2 ?? true,
                llm_template: llmTemplate,
                llm_base_url: llmBaseUrl,
                llm_model: llmModel,
                llm_translation_formality: sanitizeLLMTranslationFormality(
                    document.getElementById('llm-translation-formality').value
                ),
                llm_translation_style: sanitizeLLMTranslationStyle(
                    document.getElementById('llm-translation-style').value
                ),
                openai_compat_extra_body_json: openaiExtraBodyJson,
                vrchat_scene_context: document.getElementById('vrchat-scene-context').checked,
                llm_parallel_fastest_mode: getLLMParallelFastestModeSelect(),
                hymt2_backend: (document.getElementById('local-inference-backend')?.value || 'local') === 'remote' ? 'api' : 'local',
                hymt2_local_device: getDeviceSelectValue('hymt2-local-device'),
                hymt2_websocket_url: (document.getElementById('local-inference-server-url')?.value || '').trim(),
                source_language: getSourceLanguageEffective(),
                show_partial_results: document.getElementById('show-partial-results').checked,
                enable_furigana: document.getElementById('enable-furigana').checked,
                enable_pinyin: document.getElementById('enable-pinyin').checked,
                enable_arabic_reshaper: document.getElementById('enable-arabic-reshaper').checked,
                remove_trailing_period: document.getElementById('remove-trailing-period').checked,
                text_fancy_style: document.getElementById('text-fancy-style').value || 'none',
                enable_reverse_translation: document.getElementById('enable-reverse-translation').checked,
                show_original_and_lang_tag: document.getElementById('show-original-and-lang-tag')
                    ? document.getElementById('show-original-and-lang-tag').checked
                    : true,
            },
            mic_control: {
                enable_mic_control: document.getElementById('enable-mic-control').checked,
                mute_delay_seconds: parseFloat(document.getElementById('mute-delay').value || '200') / 1000,
                enable_double_mute_clear: document.getElementById('enable-double-mute-clear').checked,
                mic_device_id: (() => {
                    const v = document.getElementById('mic-device') ? document.getElementById('mic-device').value : '';
                    return v === '' ? null : v;
                })(),
            },
            asr: {
                preferred_backend: sanitizeAsrBackendValue(document.getElementById('asr-backend').value),
                enable_hot_words: document.getElementById('enable-hot-words').checked,
                use_international_endpoint: document.getElementById('use-international-endpoint').checked,
            },
            vad: getVadConfigFromForm(),
            language_detector: {
                type: document.getElementById('language-detector').value,
            },
            panel: {
                width: getNormalizedPanelWidth(),
                ...getPanelSpeechIdleSettingsFromForm(),
            },
            osc: {
                send_target_port: getOscSendTargetPortFromForm(),
                compat_mode: isOscCompatModeEnabled(),
                compat_listen_port: getOscCompatListenPortFromForm(),
                bypass_udp_port_check:
                    document.getElementById('bypass-osc-udp-port-check')?.checked === true,
                send_error_messages:
                    document.getElementById('osc-send-error-messages')?.checked === true,
            },
            smart_target_language: {
                primary_enabled: document.getElementById('smart-target-primary-enabled')?.checked ?? true,
                secondary_enabled: document.getElementById('smart-target-secondary-enabled')?.checked ?? false,
                strategy: document.getElementById('smart-target-strategy')?.value || 'auto',
                window_size: parseInt(document.getElementById('smart-target-window-size')?.value || '5'),
                exclude_self_language: document.getElementById('smart-target-exclude-self')?.checked ?? true,
                min_samples: parseInt(document.getElementById('smart-target-min-samples')?.value || '3'),
            },
            local_inference: isLocalInferenceUiEnabled() ? getLocalInferenceConfigFromForm() : null,
        };

        localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(config));
        localStorage.setItem(CONFIG_STORAGE_KEY + '_timestamp', Date.now().toString());

    } catch (error) {
        console.error('保存配置失败:', error);
    }
}

// 加载配置（兼容旧代码）
async function loadConfig() {
    loadConfigFromLocalStorage();
}

// 切换翻译选项的显示/隐藏
function toggleTranslationOptions() {
    const enableTranslation = document.getElementById('enable-translation').checked;
    const translationOptions = document.getElementById('translation-options');

    if (enableTranslation) {
        translationOptions.classList.remove('hidden');
    } else {
        translationOptions.classList.add('hidden');
    }
}

// 假名和拼音选项始终显示，无需根据语言切换
function updateFuriganaVisibility() {
    // 假名和拼音选项始终可见，不再根据目标语言隐藏
}

// 处理翻译API变更
let previousTranslationApi = null;

/** 一键：启用翻译、LLM API、流式翻译模式，并走与下拉框变更相同的更新与保存逻辑。 */
function switchToLLMStreamingTranslation() {
    const enableTrans = document.getElementById('enable-translation');
    if (enableTrans && !enableTrans.checked) {
        enableTrans.checked = true;
        toggleTranslationOptions();
    }

    const select = document.getElementById('translation-api-type');
    const streaming = document.getElementById('openrouter-streaming-mode');
    if (!select || !streaming) return;

    select.value = 'openrouter';
    modelStreamingPreferences.openrouter = true;
    streaming.checked = true;
    select.dispatchEvent(new Event('change', { bubbles: true }));
}

function handleTranslationApiChange(event) {
    const newApi = event.target.value;
    const warningElement = document.getElementById('translation-api-warning');

    updateOpenRouterStreamingUi();
    const expandLlmPanel = (newApi === 'openrouter' || newApi === 'openrouter_streaming_deepl_hybrid')
        && !isLLMConnectionFieldsComplete();
    updateLLMSettingsVisibility(newApi, expandLlmPanel);
    updateSensitiveWordsHint(newApi);
    updateHymt2SettingsVisibility(newApi);
    updateLLMStreamingPromoState();
    applyAsrBackendLocks();

    // 清除警告消息
    warningElement.style.display = 'none';

    // 记录当前选择作为下次的"之前选项"
    previousTranslationApi = newApi;

    // 触发配置保存
    onSettingChange();
}

// 初始化时记录当前的翻译API
document.addEventListener('DOMContentLoaded', function () {
    setTimeout(() => {
        const apiSelect = document.getElementById('translation-api-type');
        previousTranslationApi = apiSelect.value;

        updateOpenRouterStreamingUi();
        updateLLMSettingsVisibility(apiSelect.value);
        updateSensitiveWordsHint(apiSelect.value);
        updateHymt2SettingsVisibility(apiSelect.value);
        updateLLMStreamingPromoState();
        syncLLMTemplateKeySourceHintFromInputs();
    }, 100);
});

// 当设置改变时自动保存（延迟保存，避免频繁请求）
function onSettingChange(changedElement = null) {
    touchMainPanelUserEditedAt();
    applyAsrBackendLocks();
    applyAutoLanguageDetectorIfNeeded();
    updateDashscopeKeyFieldState();
    updateLLMStreamingPromoState();

    // 清除之前的定时器
    if (autoSaveTimer) {
        clearTimeout(autoSaveTimer);
    }

    // 200ms后自动保存（更快响应，静默保存）
    autoSaveTimer = setTimeout(async () => {
        // 先保存到本地浏览器
        saveConfigToLocalStorage();

        // 再保存到服务器
        const saveSucceeded = await saveConfig(true); // true表示是自动保存，不重启服务
        if (!saveSucceeded) {
            return;
        }

        // 如果服务正在运行，仅在必要时（如 ASR 后端等）重启；否则只保存并通知后端热加载配置
        const statusResponse = await fetch(`${API_BASE}/status`);
        const status = await statusResponse.json();
        if (status.running) {
            try {
                // 优先使用传入的变更元素；否则退回到当前活动元素
                const el = changedElement || document.activeElement;

                // 检查元素是否有 data-restart-required 属性
                const needRestart = el && el.getAttribute('data-restart-required') === 'true';

                if (needRestart) {
                    // 仅在确实修改了需要重启的项时重启服务
                    await restartService();
                } else {
                    // 不需要重启：后端（同进程）会收到配置变更并在下一次翻译时热加载
                    console.log('配置已保存；无需重启服务，已通知后端热加载。');
                }
            } catch (e) {
                console.error('处理自动重启逻辑失败:', e);
            }
        }
    }, 200);
}

// 保存配置
async function saveConfig(autoSave = false) {
    const t = window.i18n ? window.i18n.t : (key) => key;

    try {
        applyAsrBackendLocks();

        // 确定实际的 API 类型（LLM + 流式开关 -> openrouter_streaming；混合模式保持独立值）
        let actualApiType = document.getElementById('translation-api-type').value;
        const isStreamingChecked = !!document.getElementById('openrouter-streaming-mode')?.checked;

        if (actualApiType === 'openrouter' || actualApiType === 'openrouter_streaming') {
            modelStreamingPreferences.openrouter = isStreamingChecked;
        } else if (actualApiType === 'hymt2') {
            modelStreamingPreferences.hymt2 = isStreamingChecked;
        }

        if (actualApiType === 'openrouter_streaming_deepl_hybrid') {
            // 保持 hybrid
        } else if (actualApiType === 'openrouter' && isStreamingChecked) {
            actualApiType = 'openrouter_streaming';
        }

        const isStreamingTranslation = actualApiType === 'openrouter_streaming_deepl_hybrid'
            ? true
            : (actualApiType === 'hymt2'
                ? (modelStreamingPreferences.hymt2 ?? true)
                : ((actualApiType === 'openrouter' || actualApiType === 'openrouter_streaming') ? (modelStreamingPreferences.openrouter ?? true) : false));

        const isSimpleMode = document.body.classList.contains('mode-simple');
        const simpleLLMFields = isSimpleMode ? syncSimpleModeLLMTemplateFields() : null;
        const llmTemplate = isSimpleMode ? simpleLLMFields.template : getSelectedLLMTemplateName();
        const llmBaseUrl = isSimpleMode ? simpleLLMFields.baseUrl : document.getElementById('llm-base-url').value.trim();
        const llmModel = isSimpleMode ? simpleLLMFields.model : document.getElementById('llm-model').value.trim();
        const openaiExtraBodyJson = isSimpleMode
            ? simpleLLMFields.extraBodyJson
            : document.getElementById('openai-compat-extra-body-json').value.trim();

        const config = {
            translation: {
                enable_translation: document.getElementById('enable-translation').checked,
                target_language: document.getElementById('target-language').value,
                secondary_target_language: document.getElementById('secondary-target-language').value || null,
                fallback_language: document.getElementById('fallback-language').value || null,
                api_type: actualApiType,
                translate_partial_results: isStreamingTranslation,
                llm_streaming: modelStreamingPreferences.openrouter ?? true,
                hymt2_streaming: modelStreamingPreferences.hymt2 ?? true,
                llm_template: llmTemplate,
                llm_base_url: llmBaseUrl,
                llm_model: llmModel,
                llm_translation_formality: sanitizeLLMTranslationFormality(
                    document.getElementById('llm-translation-formality').value
                ),
                llm_translation_style: sanitizeLLMTranslationStyle(
                    document.getElementById('llm-translation-style').value
                ),
                openai_compat_extra_body_json: openaiExtraBodyJson,
                vrchat_scene_context: document.getElementById('vrchat-scene-context').checked,
                llm_parallel_fastest_mode: getLLMParallelFastestModeSelect(),
                hymt2_backend: (document.getElementById('local-inference-backend')?.value || 'local') === 'remote' ? 'api' : 'local',
                hymt2_local_device: getDeviceSelectValue('hymt2-local-device'),
                hymt2_websocket_url: (document.getElementById('local-inference-server-url')?.value || '').trim(),
                source_language: getSourceLanguageEffective(),
                show_partial_results: document.getElementById('show-partial-results').checked,
                enable_furigana: document.getElementById('enable-furigana').checked,
                enable_pinyin: document.getElementById('enable-pinyin').checked,
                enable_arabic_reshaper: document.getElementById('enable-arabic-reshaper').checked,
                remove_trailing_period: document.getElementById('remove-trailing-period').checked,
                text_fancy_style: document.getElementById('text-fancy-style').value || 'none',
                enable_reverse_translation: document.getElementById('enable-reverse-translation').checked,
                show_original_and_lang_tag: document.getElementById('show-original-and-lang-tag')
                    ? document.getElementById('show-original-and-lang-tag').checked
                    : true,
            },
            mic_control: {
                enable_mic_control: document.getElementById('enable-mic-control').checked,
                mute_delay_seconds: parseFloat(document.getElementById('mute-delay').value || '200') / 1000,
                enable_double_mute_clear: document.getElementById('enable-double-mute-clear').checked,
                mic_device_id: (() => {
                    const v = document.getElementById('mic-device') ? document.getElementById('mic-device').value : '';
                    return v === '' ? null : v;
                })(),
            },
            asr: {
                preferred_backend: sanitizeAsrBackendValue(document.getElementById('asr-backend').value),
                enable_hot_words: document.getElementById('enable-hot-words').checked,
                use_international_endpoint: document.getElementById('use-international-endpoint').checked,
            },
            vad: getVadConfigFromForm(),
            language_detector: {
                type: document.getElementById('language-detector').value,
            },
            smart_target_language: {
                primary_enabled: document.getElementById('smart-target-primary-enabled')?.checked ?? true,
                secondary_enabled: document.getElementById('smart-target-secondary-enabled')?.checked ?? false,
                strategy: document.getElementById('smart-target-strategy')?.value || 'auto',
                window_size: parseInt(document.getElementById('smart-target-window-size')?.value || '5'),
                exclude_self_language: document.getElementById('smart-target-exclude-self')?.checked ?? true,
                min_samples: parseInt(document.getElementById('smart-target-min-samples')?.value || '3'),
            },
            panel: {
                width: getNormalizedPanelWidth(),
                ...getPanelSpeechIdleSettingsFromForm(),
            },
            osc: {
                send_target_port: getOscSendTargetPortFromForm(),
                compat_mode: isOscCompatModeEnabled(),
                compat_listen_port: getOscCompatListenPortFromForm(),
                bypass_udp_port_check:
                    document.getElementById('bypass-osc-udp-port-check')?.checked === true,
                send_error_messages:
                    document.getElementById('osc-send-error-messages')?.checked === true,
            },
            local_inference: isLocalInferenceUiEnabled() ? getLocalInferenceConfigFromForm() : null,
            api_keys: {
                dashscope: document.getElementById('dashscope-api-key')?.value.trim() || '',
                deepl: document.getElementById('deepl-api-key')?.value.trim() || '',
                llm: getEffectiveLLMApiKeyForCurrentMode(),
                doubao: document.getElementById('doubao-api-key')?.value.trim() || '',
                soniox: document.getElementById('soniox-api-key')?.value.trim() || '',
            }
        };

        const response = await fetch(`${API_BASE}/config`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(config),
        });

        const result = await response.json();

        if (result.success) {
            if (result.config_applied_at_ms != null && result.config_applied_at_ms !== undefined) {
                setMainConfigTouchMs(result.config_applied_at_ms);
            }
            if (!autoSave) {
                showMessage(t('msg.configSaved'), 'success');
            }
            return true;
        } else {
            const localizedMsg = localizeBackendMessage(result.message_id, result.message);
            showMessage(t('msg.saveConfigFailed') + ': ' + localizedMsg, 'error');
            return false;
        }
    } catch (error) {
        console.error('保存配置失败:', error);
        if (!autoSave) {
            showMessage(t('msg.saveConfigFailed'), 'error');
        }
        return false;
    }
}

// 更新服务状态
function getServiceLifecycle(status) {
    return status?.lifecycle || (status?.running ? 'running' : 'stopped');
}

function setElementI18nText(element, key, t) {
    if (!element) return;
    element.setAttribute('data-i18n', key);
    element.textContent = t(key);
}

function renderServiceLifecycle(status, t) {
    const lifecycle = getServiceLifecycle(status);
    const statusText = document.getElementById('status-text');
    const statusDot = document.getElementById('status-dot');
    const startBtn = document.getElementById('start-btn');
    const stopBtn = document.getElementById('stop-btn');

    document.body.dataset.serviceLifecycle = lifecycle;
    statusDot.classList.remove('running', 'starting', 'stopping');

    if (lifecycle === 'running') {
        statusText.textContent = t('status.running');
        statusDot.classList.add('running');
        startBtn.disabled = true;
        setElementI18nText(startBtn, 'btn.startService', t);
        stopBtn.disabled = false;
        setElementI18nText(stopBtn, 'btn.stopService', t);
        return;
    }

    if (lifecycle === 'starting') {
        statusText.textContent = t('status.starting');
        statusDot.classList.add('starting');
        startBtn.disabled = true;
        setElementI18nText(startBtn, 'btn.starting', t);
        stopBtn.disabled = true;
        setElementI18nText(stopBtn, 'btn.stopService', t);
        return;
    }

    if (lifecycle === 'stopping') {
        statusText.textContent = t('status.stopping');
        statusDot.classList.add('stopping');
        startBtn.disabled = true;
        setElementI18nText(startBtn, 'btn.startService', t);
        stopBtn.disabled = true;
        setElementI18nText(stopBtn, 'btn.stopping', t);
        return;
    }

    statusText.textContent = t('status.notRunning');
    startBtn.disabled = false;
    setElementI18nText(startBtn, 'btn.startService', t);
    stopBtn.disabled = true;
    setElementI18nText(stopBtn, 'btn.stopService', t);
}

async function updateStatus() {
    try {
        const response = await fetch(`${API_BASE}/status`);
        const status = await response.json();

        const t = window.i18n ? window.i18n.t : (key) => key;
        renderServiceLifecycle(status, t);
        showServiceLastError(status, t);

        // 后端时间戳比大面板记录更新 → 有人（小面板等）在别处改了配置 → 拉到大面板
        const serverTs = Number(status.config_applied_at_ms) || 0;
        const mainTs = getMainConfigTouchMs();
        if (serverTs > mainTs && status.target_language) {
            const targetLangInput = document.getElementById('target-language');
            if (targetLangInput && targetLangInput.value !== status.target_language) {
                targetLangInput.value = status.target_language;
                renderLanguageComboMenus();
                saveConfigToLocalStorage();
            }
            setMainConfigTouchMs(serverTs);
        }
        return true;
    } catch (error) {
        console.error('更新状态失败:', error);
        return false;
    }
}

// 后端最近的错误（服务崩溃、识别服务连不上/被断开、翻译 API 报错等）。每条错误只弹一次，
// 用 后端启动时间:错误id 记在 localStorage 里，刷新页面不会重复弹旧错误。
const ERRORS_SEEN_STORAGE_KEY = 'service_errors_seen';
const ERRORS_SEEN_MAX = 50;
let errorsSeenFallback = [];

// 出错的是哪个 API Key：和 API Keys 配置里的名字对应；LLM 接 DeepSeek 时直接叫 DeepSeek API Key
function getErrorKeyLabel(error, t) {
    if (error.key === 'llm' && error.key_detail) {
        if (String(error.key_detail).toLowerCase().includes('deepseek')) {
            return t('label.deepseekKey');
        }
        return `${t('error.key.llm')} (${error.key_detail})`;
    }
    const keyName = error.key ? t(`error.key.${error.key}`) : '';
    if (keyName && keyName !== `error.key.${error.key}`) {
        return keyName;
    }
    return t('error.key.generic');
}

function buildServiceErrorText(error, t) {
    const titleKey = error.source === 'translation' ? 'msg.translationErrorTitle' : 'msg.serviceErrorTitle';
    const lines = [t(titleKey)];
    if (error.hint) {
        const hintKey = `error.hint.${error.hint}`;
        let hintText = t(hintKey, { key: getErrorKeyLabel(error, t) });
        if (hintText && hintText !== hintKey) {
            if (error.hint === 'invalidApiKey' && error.key === 'dashscope') {
                hintText = `${hintText}${t('error.hint.dashscopeRegion')}`;
            }
            lines.push(hintText);
        }
    }
    lines.push(t('msg.serviceErrorDetail', { detail: error.message || '' }));
    return lines.join('\n');
}

function loadSeenErrorKeys() {
    try {
        const parsed = JSON.parse(localStorage.getItem(ERRORS_SEEN_STORAGE_KEY) || '[]');
        return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
        return errorsSeenFallback;
    }
}

function saveSeenErrorKeys(keys) {
    const trimmed = keys.slice(-ERRORS_SEEN_MAX);
    errorsSeenFallback = trimmed;
    try {
        localStorage.setItem(ERRORS_SEEN_STORAGE_KEY, JSON.stringify(trimmed));
    } catch (_) {
        // localStorage 不可用时只在本页内存里记
    }
}

function getServiceErrorMergeKey(error) {
    if (error && error.fingerprint) {
        return String(error.fingerprint);
    }
    const sourceGroup = error?.source === 'translation' ? 'translation' : 'service';
    const keyPart = error?.key
        ? `${error.key}${error.key_detail ? `:${error.key_detail}` : ''}`
        : '';
    if (error?.hint) {
        return `${sourceGroup}|${keyPart}|hint:${error.hint}`;
    }
    return `${sourceGroup}|${keyPart}|msg:${normalizeToastSignatureText(error?.message || '')}`;
}

function showServiceLastError(status, t) {
    const errors = Array.isArray(status?.recent_errors)
        ? status.recent_errors
        : (status?.last_error ? [status.last_error] : []);
    if (!errors.length) return;

    const seen = loadSeenErrorKeys();
    const seenSet = new Set(seen);
    let changed = false;
    for (const error of errors) {
        if (!error || !error.id) continue;
        const seenKey = `${status.backend_boot_ms || 0}:${error.id}`;
        const mergeKey = getServiceErrorMergeKey(error);
        const text = buildServiceErrorText(error, t);
        const count = Math.max(1, Number(error.count) || 1);

        if (seenSet.has(seenKey)) {
            const existing = findToastMessage('error', mergeKey);
            if (existing) {
                const prevForKey = existing._errorKeyCounts?.get(seenKey) || 0;
                if (count > prevForKey) {
                    showMessage(text, 'error', { mergeKey, errorKey: seenKey, count });
                }
            }
            continue;
        }
        seenSet.add(seenKey);
        seen.push(seenKey);
        changed = true;
        showMessage(text, 'error', { mergeKey, errorKey: seenKey, count });
    }
    if (changed) {
        saveSeenErrorKeys(seen);
    }
}

/** 根据 /api/udp-port-check 或带 udp_port_conflicts 的响应构建 UDP 端口冲突提示（无冲突则返回空字符串）。 */
function buildUdpPortConflictWarning(payload, t) {
    if (!payload || !Array.isArray(payload.udp_port_conflicts) || !payload.udp_port_conflicts.length) {
        return '';
    }
    const oscPort = payload.osc_udp_port ?? 9000;
    const programs = payload.udp_port_conflicts.map((p) => `${p.name} (PID ${p.pid})`).join(', ');
    return t('msg.udpPortConflictWarning', { port: oscPort, programs });
}

function buildVrchatOscNotListeningWarning(payload, t) {
    if (!payload || payload.vrchat_osc_listening === true) {
        return '';
    }
    const messageId = payload.vrchat_osc_warning_message_id;
    if (!messageId && !payload.vrchat_osc_warning_message) {
        return '';
    }
    const oscPort = payload.osc_udp_port ?? 9000;
    // 后端会区分“游戏没开”“游戏开着但没开 OSC”“OSC 端口对不上”三种情况
    const key = messageId || 'msg.vrchatOscNotListeningWarning';
    const localized = t(key, {
        port: oscPort,
        actualPort: payload.vrchat_osc_actual_port ?? '',
    });
    if (localized && localized !== key) {
        return localized;
    }
    return payload.vrchat_osc_warning_message || '';
}

async function fetchOscUdpPortCheck() {
    const res = await fetch(`${API_BASE}/udp-port-check`);
    if (!res.ok) {
        throw new Error(`udp-port-check HTTP ${res.status}`);
    }
    return res.json();
}

// 启动服务
async function startService() {
    const startBtn = document.getElementById('start-btn');
    const t = window.i18n ? window.i18n.t : (key) => key;

    applyAsrBackendLocks();

    startBtn.disabled = true;
    startBtn.textContent = t('btn.starting');
    pendingWarningMessage = null;

    const bypassOscUdp = shouldSkipOscUdpPortCheck();
    if (!bypassOscUdp) {
        try {
            const udpPayload = await fetchOscUdpPortCheck();
            const conflictWarning = buildUdpPortConflictWarning(udpPayload, t);
            const vrchatOscWarning = buildVrchatOscNotListeningWarning(udpPayload, t);
            if (conflictWarning) {
                showMessage('⚠️ ' + conflictWarning, 'warning');
            }
            if (vrchatOscWarning) {
                showMessage('⚠️ ' + vrchatOscWarning, 'warning');
            }
        } catch (e) {
            console.warn('OSC UDP port check failed:', e);
        }
    }

    try {
        const asrBackend = document.getElementById('asr-backend').value;
        const dashscopeKey = document.getElementById('dashscope-api-key').value.trim();
        const doubaoKey = document.getElementById('doubao-api-key').value.trim();
        const sonioxKey = document.getElementById('soniox-api-key').value.trim();
        const deeplKey = document.getElementById('deepl-api-key').value.trim();
        const llmKey = getEffectiveLLMApiKeyForCurrentMode();
        const llmBaseUrl = document.getElementById('llm-base-url').value.trim();
        const llmModel = document.getElementById('llm-model').value.trim();
        const hasLLMKey = document.body.classList.contains('mode-simple')
            ? !!llmKey
            : (runtimeCredentialStatus.llm.api_key_set || !!llmKey);

        const enableTranslation = document.getElementById('enable-translation').checked;
        const translationApiSelect = document.getElementById('translation-api-type');
        let translationApiType = translationApiSelect.value;

        const requiresDashscopeKey = currentConfigRequiresDashscopeKey();

        if (asrBackend === 'local') {
            if (!isLocalInferenceUiEnabled()) {
                showMessage('❌ ' + t('msg.localInferenceDisabledInBuild'), 'error');
                startBtn.disabled = false;
                startBtn.textContent = t('btn.startService');
                return;
            }
            const localResponse = await fetch(`${API_BASE}/local-inference/status`);
            const localPayload = await localResponse.json();
            const localEngine = document.getElementById('local-inference-engine')?.value || 'sensevoice';
            const engineStatus = localPayload?.engines?.[localEngine];
            if (!engineStatus || !engineStatus.ready) {
                if (!engineStatus) {
                    showMessage('❌ ' + t('msg.localInferenceNotReady'), 'error');
                } else if (engineStatus.model_cached && Array.isArray(engineStatus.runtime_issues) && engineStatus.runtime_issues.length) {
                    showMessage(
                        '❌ ' + t('msg.localInferenceNeedPythonDeps', { deps: engineStatus.runtime_issues.join(', ') }),
                        'error',
                    );
                } else if (engineStatus.model_cached === false) {
                    showMessage('❌ ' + t('msg.localInferenceNotReady'), 'error');
                } else {
                    showMessage('❌ ' + t('msg.localInferenceNeedSilero'), 'error');
                }
                ensureCollapsibleExpanded('local-inference-settings');
                startBtn.disabled = false;
                startBtn.textContent = t('btn.startService');
                return;
            }
        }

        if (requiresDashscopeKey && !dashscopeKey) {
            const messageKey = document.body.classList.contains('mode-simple')
                ? 'msg.simpleDashscopeKeyMissing'
                : 'msg.dashscopeRequired';
            showMessage('❌ ' + t(messageKey), 'error');
            startBtn.disabled = false;
            startBtn.textContent = t('btn.startService');

            // 展开API Keys配置区域，提示用户输入
            const apiKeysSection = document.getElementById('api-keys');
            if (apiKeysSection.classList.contains('collapsed')) {
                toggleCollapsible('api-keys');
            }

            // 高亮并震动 API Key 输入框
            highlightInput('dashscope-api-key');

            return;
        }

        if (asrBackend === 'doubao_file' && !doubaoKey) {
            showMessage('❌ ' + t('msg.doubaoKeyRequired'), 'error');
            startBtn.disabled = false;
            startBtn.textContent = t('btn.startService');

            const apiKeysSection = document.getElementById('api-keys');
            if (apiKeysSection.classList.contains('collapsed')) {
                toggleCollapsible('api-keys');
            }
            highlightInput('doubao-api-key');

            return;
        }

        if (asrBackend === 'soniox' && !sonioxKey) {
            showMessage('❌ ' + t('msg.sonioxKeyRequired'), 'error');
            startBtn.disabled = false;
            startBtn.textContent = t('btn.startService');
            highlightInput('soniox-api-key');

            return;
        }

        if (requiresDashscopeKey) {
            const checkDashscopeResponse = await fetch(`${API_BASE}/check-api-key`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ api_key: dashscopeKey }),
            });

            const checkDashscopeResult = await checkDashscopeResponse.json();

            if (!checkDashscopeResult.valid) {
                const localizedMsg = localizeBackendMessage(checkDashscopeResult.message_id, checkDashscopeResult.message);
                showMessage('❌ ' + t('msg.dashscopeValidationFailed') + localizedMsg, 'error');
                startBtn.disabled = false;
                startBtn.textContent = t('btn.startService');
                highlightInput('dashscope-api-key');
                return;
            }
        }

        if (enableTranslation) {
            if (translationApiType === 'openrouter' || translationApiType === 'openrouter_streaming_deepl_hybrid') {
                const missingFields = [];
                const missingLabels = [];

                if (!llmBaseUrl) {
                    missingFields.push('llm-base-url');
                    missingLabels.push(t('label.llmBaseUrl'));
                }
                if (!llmModel) {
                    missingFields.push('llm-model');
                    missingLabels.push(t('label.llmModel'));
                }
                if (!hasLLMKey) {
                    missingFields.push('llm-api-key');
                    missingLabels.push(document.body.classList.contains('mode-simple')
                        ? t('label.deepseekKey')
                        : t('label.llmKey'));
                }

                if (missingFields.length > 0) {
                    const message = (
                        document.body.classList.contains('mode-simple')
                        && missingFields[0] === 'llm-api-key'
                    )
                        ? t('msg.simpleDeepseekKeyMissing')
                        : t('msg.llmFieldRequired', { field: missingLabels[0] });
                    showMessage('❌ ' + message, 'error');
                    startBtn.disabled = false;
                    startBtn.textContent = t('btn.startService');
                    expandLLMSettingsPanel(missingFields);
                    return;
                }
            }

            if (enableTranslation && translationApiType === 'hymt2') {
                const inferenceBackend = document.getElementById('local-inference-backend')?.value || 'local';
                if (inferenceBackend === 'remote') {
                    const inferenceUrl = (document.getElementById('local-inference-server-url')?.value || '').trim();
                    if (!inferenceUrl) {
                        showMessage('❌ ' + t('msg.localInferenceServerUrlRequired'), 'error');
                        startBtn.disabled = false;
                        startBtn.textContent = t('btn.startService');
                        focusLocalModelsCard();
                        highlightInput('local-inference-server-url');
                        return;
                    }
                }
            }

            const requiresDeeplKey = translationApiType === 'deepl' && !deeplKey;
            const requiresHybridLLMKey = translationApiType === 'openrouter_streaming_deepl_hybrid' && !hasLLMKey;
            const requiresHybridDeeplKey = translationApiType === 'openrouter_streaming_deepl_hybrid' && !deeplKey;

            if (requiresDeeplKey || requiresHybridLLMKey || requiresHybridDeeplKey) {
                translationApiType = 'google_dictionary';
                translationApiSelect.value = translationApiType;
                translationApiSelect.dispatchEvent(new Event('change'));
                saveConfigToLocalStorage();
                pendingWarningMessage = t('msg.autoSwitchToGoogle');
                showMessage('⚠️ ' + pendingWarningMessage, 'warning');
            }
        }

        const configSaved = await saveConfig(true);
        if (!configSaved) {
            console.error('同步配置失败');
            showMessage('❌ ' + t('msg.syncConfigFailed'), 'error');
            startBtn.disabled = false;
            startBtn.textContent = t('btn.startService');
            return;
        }
        console.log('✓ 配置已同步到服务器');

        const apiKeys = {
            dashscope: dashscopeKey,
            deepl: deeplKey,
            llm: llmKey,
            doubao: doubaoKey,
            soniox: sonioxKey,
        };

        const response = await fetch(`${API_BASE}/service/start`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                api_keys: apiKeys,
                bypass_osc_udp_port_check:
                    document.getElementById('bypass-osc-udp-port-check')?.checked === true,
            }),
        });

        const result = await response.json();

        if (result.success) {
            const acceleratorWarning = localizeBackendMessage(
                result.accelerator_warning_message_id,
                result.accelerator_warning_message,
            );
            const udpConflictWarning = buildUdpPortConflictWarning(result, t);
            const vrchatOscWarning = buildVrchatOscNotListeningWarning(result, t);
            const hasPendingWarning = !!pendingWarningMessage;
            if (hasPendingWarning) {
                showMessage('⚠️ ' + pendingWarningMessage, 'warning');
            }
            showMessage('✅ ' + t('msg.serviceStarting'), 'success');
            if (udpConflictWarning) {
                showMessage('⚠️ ' + udpConflictWarning, 'warning');
            }
            if (vrchatOscWarning) {
                showMessage('⚠️ ' + vrchatOscWarning, 'warning');
            }
            if (acceleratorWarning) {
                showMessage('⚠️ ' + acceleratorWarning, 'warning');
            }
            pendingWarningMessage = null;
            await updateStatus();
            setTimeout(updateStatus, 500);
        } else {
            const localizedMsg = localizeBackendMessage(result.message_id, result.message);
            showMessage('❌ ' + t('msg.serviceStartFailed') + localizedMsg, 'error');
            startBtn.disabled = false;
        }
    } catch (error) {
        console.error('启动服务失败:', error);
        showMessage('❌ ' + t('msg.startServiceFailed'), 'error');
        startBtn.disabled = false;
    } finally {
        pendingWarningMessage = null;
    }
}

// 停止服务
async function stopService() {
    const stopBtn = document.getElementById('stop-btn');
    const t = window.i18n ? window.i18n.t : (key) => key;

    stopBtn.disabled = true;
    stopBtn.textContent = t('btn.stopping');

    try {
        const response = await fetch(`${API_BASE}/service/stop`, {
            method: 'POST',
        });

        const result = await response.json();

        if (result.success) {
            const stopMessageKey = getServiceLifecycle(result) === 'stopped'
                ? 'msg.serviceStopSuccess'
                : 'msg.serviceStopping';
            showMessage(t(stopMessageKey), 'success');
            await updateStatus();
            setTimeout(updateStatus, 500);
        } else {
            const localizedMsg = localizeBackendMessage(result.message_id, result.message);
            showMessage(t('msg.serviceStopFailed') + localizedMsg, 'error');
            stopBtn.disabled = false;
        }
    } catch (error) {
        console.error('停止服务失败:', error);
        showMessage(t('msg.stopServiceFailed'), 'error');
        stopBtn.disabled = false;
    }
}

// 重启服务
async function restartService() {
    const tr = window.i18n ? window.i18n.t : (key) => key;
    try {
        const bypassOscRestart = shouldSkipOscUdpPortCheck();
        if (!bypassOscRestart) {
            try {
                const udpPayload = await fetchOscUdpPortCheck();
                const conflictWarning = buildUdpPortConflictWarning(udpPayload, tr);
                const vrchatOscWarning = buildVrchatOscNotListeningWarning(udpPayload, tr);
                if (conflictWarning) {
                    showMessage('⚠️ ' + conflictWarning, 'warning');
                }
                if (vrchatOscWarning) {
                    showMessage('⚠️ ' + vrchatOscWarning, 'warning');
                }
            } catch (e) {
                console.warn('OSC UDP port check failed:', e);
            }
        }

        const response = await fetch(`${API_BASE}/service/restart`, {
            method: 'POST',
        });

        const result = await response.json();

        if (result.success) {
            console.log('服务已重启');
            const udpConflictWarning = buildUdpPortConflictWarning(result, tr);
            const vrchatOscWarning = buildVrchatOscNotListeningWarning(result, tr);
            showMessage('✅ ' + tr('msg.serviceRestarted'), 'success');
            if (udpConflictWarning) {
                showMessage('⚠️ ' + udpConflictWarning, 'warning');
            }
            if (vrchatOscWarning) {
                showMessage('⚠️ ' + vrchatOscWarning, 'warning');
            }
            setTimeout(updateStatus, 500);
            return true;
        } else {
            const localizedMsg = localizeBackendMessage(result.message_id, result.message);
            showMessage('❌ ' + localizedMsg, 'error');
            return false;
        }
    } catch (error) {
        console.error('重启服务失败:', error);
        showMessage('❌ ' + tr('msg.restartFailed'), 'error');
        return false;
    }
}

const RESET_MANAGED_STORAGE_KEYS = new Set([
    CONFIG_STORAGE_KEY,
    CONFIG_STORAGE_KEY + '_timestamp',
    CONFIG_TOUCH_MAIN_MS_KEY,
    LAST_SEEN_BOOT_MS_KEY,
    VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY,
    PANEL_FLOATING_MODE_STORAGE_KEY,
    LLM_SELECTED_TEMPLATE_STORAGE_KEY,
    QUICK_LANG_STORAGE_KEY,
    QUICK_LANG_BAR_ENABLED_KEY,
]);

function isResetManagedStorageKey(key) {
    return RESET_MANAGED_STORAGE_KEYS.has(key)
        || key.startsWith(LLM_TEMPLATE_KEY_STORAGE_PREFIX)
        || key.startsWith(LLM_TEMPLATE_BASEURL_STORAGE_PREFIX)
        || key.startsWith(LLM_TEMPLATE_MODEL_STORAGE_PREFIX)
        || key.startsWith(LLM_TEMPLATE_EXTRABODY_STORAGE_PREFIX)
        || key.startsWith(LLM_TEMPLATE_PARALLEL_STORAGE_PREFIX);
}

function snapshotResetManagedStorage() {
    const snapshot = new Map();
    for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i);
        if (key && isResetManagedStorageKey(key)) {
            snapshot.set(key, localStorage.getItem(key));
        }
    }
    return snapshot;
}

function restoreResetManagedStorage(snapshot) {
    const currentKeys = [];
    for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i);
        if (key && isResetManagedStorageKey(key)) {
            currentKeys.push(key);
        }
    }
    currentKeys.forEach((key) => localStorage.removeItem(key));
    snapshot.forEach((value, key) => localStorage.setItem(key, value));

    loadConfigFromLocalStorage();
    loadPanelFloatingModeSetting();
    loadQuickLanguageSettings();
    updateVrcxBridgeControlsVisibility();
}

// 恢复默认设置
async function resetToDefaults() {
    const t = window.i18n ? window.i18n.t : (key) => key;

    if (!confirm(t('msg.confirmReset'))) {
        return;
    }

    // 把当前表单完整保存为回滚点；重置只有在后端确认保存后才提交本地状态。
    persistCurrentLLMTemplateState();
    saveConfigToLocalStorage();
    const storageSnapshot = snapshotResetManagedStorage();

    try {
        const defaultsResponse = await fetch(`${API_BASE}/config/defaults`);
        if (!defaultsResponse.ok) {
            throw new Error(`defaults HTTP ${defaultsResponse.status}`);
        }
        const defaults = await defaultsResponse.json();
        applyServerConfigPayload(defaults);
        resetPanelFloatingModeSetting();
        resetQuickLanguageSettings();
        localStorage.setItem(VRCX_BRIDGE_BUTTON_VISIBLE_STORAGE_KEY, 'false');
        updateVrcxBridgeControlsVisibility();

        // 根据翻译开关显示/隐藏翻译选项
        toggleTranslationOptions();

        // 按模板类型重置参数（custom 全保留 / openrouter 保留 key+模型 / 其余仅保留 key），
        // 再用当前选中的（默认）模板刷新表单，使界面与存储一致
        resetStoredLLMTemplateParametersToDefaults();
        populateLLMTemplateForm(getSelectedLLMTemplateName());

        const saveSucceeded = await saveConfig(true);
        if (!saveSucceeded) {
            throw new Error('default configuration was rejected by backend');
        }

        // 后端保存成功后才提交浏览器持久化状态。
        saveConfigToLocalStorage();
        showMessage('✅ ' + t('msg.defaultsRestored'), 'success');
    } catch (error) {
        restoreResetManagedStorage(storageSnapshot);
        console.error('恢复默认设置失败:', error);
        showMessage(t('msg.restoreDefaultsFailed'), 'error');
        return;
    }

    // 配置已经成功保存；后续状态检查或重启失败不会回滚配置。
    try {
        const statusResponse = await fetch(`${API_BASE}/status`);
        if (!statusResponse.ok) {
            throw new Error(`status HTTP ${statusResponse.status}`);
        }
        const status = await statusResponse.json();
        if (status.running) {
            await restartService();
        }
    } catch (error) {
        console.error('默认设置已保存，但识别服务状态检查或重启失败:', error);
        showMessage('❌ ' + t('msg.restartFailed'), 'error');
    }
}

const TOAST_VOLATILE_PATTERNS = [
    [/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/gi, '<id>'],
    [/(['"]?(?:x[-_])?(?:request|req|trace|log|session|task|call|event|generation|ray)[-_ ]?id['"]?\s*[:=]\s*['"]?)[A-Za-z0-9._-]+/gi, '$1<id>'],
    [/(['"]?(?:x[-_]ratelimit[-_]reset|timestamp)['"]?\s*[:=]\s*['"]?)[0-9T:.\-Z+]+/gi, '$1<ts>'],
    [/\b(?:req|gen|chatcmpl|cmpl|resp|trace|call)[_-][A-Za-z0-9_-]{6,}\b/gi, '<id>'],
    [/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b/g, '<ts>'],
    [/\b0x[0-9a-f]{6,}\b/gi, '<addr>'],
    [/\b(?=[0-9a-f]{16,}\b)(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]+\b/gi, '<id>'],
    [/\b\d{13,}\b/g, '<id>'],
    [/\b\d+\.\d+\s*(?:ms|sec|secs|seconds|s)\b/gi, '<duration>'],
];

function normalizeToastSignatureText(text) {
    let normalized = String(text ?? '');
    for (const [pattern, replacement] of TOAST_VOLATILE_PATTERNS) {
        normalized = normalized.replace(pattern, replacement);
    }
    return normalized.replace(/\s+/g, ' ').trim();
}

function buildToastSignature(type, text, mergeKey) {
    const key = mergeKey ? String(mergeKey) : normalizeToastSignatureText(text);
    return `${type}\u0000${key}`;
}

function findToastMessage(type, mergeKey, text = '') {
    const toastArea = document.getElementById('toast-area');
    if (!toastArea) return null;
    const signature = buildToastSignature(type, text, mergeKey);
    return Array.from(toastArea.querySelectorAll('.message')).find(
        (el) => el.dataset?.signature === signature,
    ) || null;
}

function getToastRepeatCount(messageEl) {
    let total = Number(messageEl?._directCount) || 0;
    if (messageEl?._errorKeyCounts instanceof Map) {
        for (const value of messageEl._errorKeyCounts.values()) {
            total += Number(value) || 0;
        }
    }
    return total;
}

function updateToastCountBadge(messageEl, trackCount) {
    const countEl = messageEl?._countEl || messageEl?.querySelector?.('.message-count');
    if (!countEl) return;
    const total = getToastRepeatCount(messageEl);
    if (trackCount && total > 1) {
        countEl.textContent = `×${total}`;
        countEl.hidden = false;
    } else {
        countEl.textContent = '';
        countEl.hidden = true;
    }
}

function dismissToastMessage(messageEl) {
    if (!messageEl) return;
    if (messageEl._replaceFlashTimer != null) {
        clearTimeout(messageEl._replaceFlashTimer);
        messageEl._replaceFlashTimer = null;
    }
    if (messageEl._hideTimer != null) {
        clearTimeout(messageEl._hideTimer);
        messageEl._hideTimer = null;
    }
    delete messageEl.dataset.signature;
    messageEl._directCount = 0;
    messageEl._errorKeyCounts = null;
    messageEl.className = 'message';
    setTimeout(() => {
        if (messageEl.parentNode) {
            messageEl.parentNode.removeChild(messageEl);
        }
    }, 320);
}

function flashToastMessage(messageEl) {
    if (!messageEl) return;
    if (messageEl._replaceFlashTimer != null) {
        clearTimeout(messageEl._replaceFlashTimer);
        messageEl._replaceFlashTimer = null;
    }
    messageEl.classList.remove('message-replace-flash');
    void messageEl.offsetWidth;
    messageEl.classList.add('message-replace-flash');
    messageEl._replaceFlashTimer = setTimeout(() => {
        messageEl.classList.remove('message-replace-flash');
        messageEl._replaceFlashTimer = null;
    }, 520);
}

function scheduleToastAutoHide(messageEl, type) {
    if (!messageEl) return;
    if (messageEl._hideTimer != null) {
        clearTimeout(messageEl._hideTimer);
        messageEl._hideTimer = null;
    }
    if (type === 'success') {
        messageEl._hideTimer = setTimeout(() => {
            dismissToastMessage(messageEl);
        }, 10000);
    }
}

// 显示消息：不同消息可同时展示；相同消息合并到已有 toast（error 同时累计次数），避免重复刷屏。
// success 自动消失；warning/error 保留到用户关闭。
function showMessage(text, type, options = {}) {
    const toastArea = document.getElementById('toast-area');
    if (!toastArea) return null;

    const mergeKey = options?.mergeKey || '';
    const errorKey = options?.errorKey ? String(options.errorKey) : '';
    const incomingCount = Math.max(1, Number(options?.count) || 1);
    const trackCount = options?.trackCount !== undefined
        ? Boolean(options.trackCount)
        : type === 'error';

    const signature = buildToastSignature(type, text, mergeKey);
    const existing = Array.from(toastArea.querySelectorAll('.message')).find(
        (el) => el.dataset?.signature === signature,
    );
    if (existing) {
        const textEl = existing._textEl || existing.querySelector?.('.message-text');
        const textChanged = Boolean(textEl && textEl.textContent !== text);
        let countChanged = false;
        if (errorKey) {
            if (!(existing._errorKeyCounts instanceof Map)) {
                existing._errorKeyCounts = new Map();
            }
            const prevForKey = existing._errorKeyCounts.get(errorKey) || 0;
            if (incomingCount > prevForKey) {
                existing._errorKeyCounts.set(errorKey, incomingCount);
                countChanged = true;
            }
            if (!countChanged && !textChanged) {
                return existing;
            }
        } else {
            existing._directCount = (Number(existing._directCount) || 0) + incomingCount;
            countChanged = true;
        }
        if (textEl) {
            textEl.textContent = text;
        }
        updateToastCountBadge(existing, trackCount);
        flashToastMessage(existing);
        scheduleToastAutoHide(existing, type);
        return existing;
    }

    const messageEl = document.createElement('div');
    messageEl.className = 'message';
    messageEl.dataset.signature = signature;
    messageEl._directCount = 0;
    messageEl._errorKeyCounts = new Map();
    if (errorKey) {
        messageEl._errorKeyCounts.set(errorKey, incomingCount);
    } else {
        messageEl._directCount = incomingCount;
    }

    const messageTextEl = document.createElement('span');
    messageTextEl.className = 'message-text';
    messageTextEl.textContent = text;
    messageEl._textEl = messageTextEl;
    messageEl.appendChild(messageTextEl);

    const countEl = document.createElement('span');
    countEl.className = 'message-count';
    countEl.hidden = true;
    messageEl._countEl = countEl;
    messageEl.appendChild(countEl);
    updateToastCountBadge(messageEl, trackCount);

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'message-close';
    closeBtn.setAttribute('aria-label', 'Close');
    closeBtn.innerHTML = '&times;';
    messageEl.appendChild(closeBtn);

    toastArea.appendChild(messageEl);
    messageEl.className = 'message ' + type;
    flashToastMessage(messageEl);
    scheduleToastAutoHide(messageEl, type);
    return messageEl;
}

// 显示本地化消息（使用消息ID）
function showLocalizedMessage(messageId, type, params = {}) {
    const text = window.i18n ? window.i18n.t(messageId, params) : messageId;
    showMessage(text, type);
}

// 本地化后端消息
// 后端返回 message_id（消息ID）和 message（默认消息）
// 前端根据 message_id 获取本地化文本，如果没有则使用默认消息
function localizeBackendMessage(messageId, defaultMessage) {
    if (!messageId) {
        return defaultMessage || '';
    }
    const t = window.i18n ? window.i18n.t : (key) => key;
    const localized = t(messageId);
    // 如果翻译结果和 key 相同，说明没有找到翻译，使用默认消息
    return localized !== messageId ? localized : (defaultMessage || messageId);
}

function updateCollapsibleIcon(icon, collapsed) {
    if (!icon) return;
    icon.classList.toggle('collapsed', collapsed);
    icon.textContent = collapsed ? '▶' : '▼';
}

const COLLAPSIBLE_FOCUSABLE_SELECTOR = [
    'a[href]',
    'area[href]',
    'button',
    'input',
    'select',
    'textarea',
    'iframe',
    'object',
    'embed',
    '[contenteditable]:not([contenteditable="false"])',
    '[tabindex]',
].join(',');

function getCollapsibleHeader(content) {
    if (!content) return null;

    const header = content.previousElementSibling;
    if (header && header.classList.contains('collapsible-header')) {
        return header;
    }

    return null;
}

function setCollapsedTabStop(element, disabled) {
    if (!element) {
        return;
    }

    if (disabled) {
        if (element.dataset.collapseOriginalTabindex === undefined) {
            element.dataset.collapseOriginalTabindex = element.hasAttribute('tabindex')
                ? element.getAttribute('tabindex')
                : '';
        }
        element.setAttribute('tabindex', '-1');
        element.dataset.collapseTabDisabled = 'true';
        return;
    }

    if (element.dataset.collapseTabDisabled !== 'true') {
        return;
    }

    const originalTabindex = element.dataset.collapseOriginalTabindex || '';
    if (originalTabindex) {
        element.setAttribute('tabindex', originalTabindex);
    } else {
        element.removeAttribute('tabindex');
    }

    delete element.dataset.collapseOriginalTabindex;
    delete element.dataset.collapseTabDisabled;
}

function syncCollapsedDescendantTabStops() {
    document.querySelectorAll(COLLAPSIBLE_FOCUSABLE_SELECTOR).forEach((element) => {
        setCollapsedTabStop(element, !!element.closest('.collapsible-content.collapsed'));
    });
}

function syncCollapsibleAccessibility(content) {
    if (!content) return;

    const collapsed = content.classList.contains('collapsed');
    const header = getCollapsibleHeader(content);
    if (header) {
        header.setAttribute('role', 'button');
        header.setAttribute('tabindex', '0');
        if (content.id) {
            header.setAttribute('aria-controls', content.id);
        }
        header.setAttribute('aria-expanded', collapsed ? 'false' : 'true');

        if (header.dataset.collapsibleKeyboardBound !== 'true') {
            header.addEventListener('keydown', (event) => {
                if (event.key !== 'Enter' && event.key !== ' ') {
                    return;
                }

                event.preventDefault();
                if (content.id) {
                    toggleCollapsible(content.id);
                }
            });
            header.dataset.collapsibleKeyboardBound = 'true';
        }
    }

    const shouldMoveFocusToHeader = collapsed && content.contains(document.activeElement) && header;

    content.setAttribute('aria-hidden', collapsed ? 'true' : 'false');
    if ('inert' in content) {
        content.inert = collapsed;
    }

    if (shouldMoveFocusToHeader) {
        header.focus({ preventScroll: true });
    }

    syncCollapsedDescendantTabStops();
}

function syncCollapsibleContainerState(content) {
    if (!content) return;

    const container = content.parentElement;
    if (!container) return;

    container.classList.add('collapsible-container');

    container.classList.toggle(
        'collapsible-container-collapsed',
        content.classList.contains('collapsed'),
    );
}

function initializeCollapsibleStates() {
    document.querySelectorAll('.collapsible-content').forEach((content) => {
        bindCollapsibleTransitionCleanup(content);
        syncCollapsibleContainerState(content);
        syncCollapsibleAccessibility(content);

        if (!content.id) return;
        const icon = document.getElementById(`${content.id}-icon`);
        updateCollapsibleIcon(icon, content.classList.contains('collapsed'));
    });
}

function bindCollapsibleTransitionCleanup(content) {
    if (!content || content.dataset.collapseTransitionBound === 'true') {
        return;
    }

    content.addEventListener('transitionend', (event) => {
        if (event.propertyName !== 'max-height') {
            return;
        }

        if (content.classList.contains('collapsed')) {
            content.style.maxHeight = '0px';
            content.style.overflow = 'hidden';
            return;
        }

        content.style.maxHeight = 'none';
        content.style.overflow = 'visible';
    });

    content.dataset.collapseTransitionBound = 'true';
}

// 折叠/展开面板
function toggleCollapsible(id) {
    const content = document.getElementById(id);
    const icon = document.getElementById(id + '-icon');
    if (!content) return;

    bindCollapsibleTransitionCleanup(content);

    if (content.classList.contains('collapsed')) {
        content.style.overflow = 'hidden';
        content.classList.remove('collapsed');
        updateCollapsibleIcon(icon, false);
        syncCollapsibleContainerState(content);
        syncCollapsibleAccessibility(content);

        content.style.maxHeight = '0px';
        void content.offsetHeight;

        content.style.maxHeight = `${content.scrollHeight}px`;
        return;
    }

    content.style.overflow = 'hidden';
    content.style.maxHeight = `${content.scrollHeight}px`;
    void content.offsetHeight;

    content.classList.add('collapsed');
    updateCollapsibleIcon(icon, true);
    syncCollapsibleContainerState(content);
    syncCollapsibleAccessibility(content);
    content.style.maxHeight = '0px';
}

// 打开状态小面板
async function openSceneDebugWindow() {
    try {
        const response = await fetch(`${API_BASE}/open-scene-debug`, { method: 'POST' });
        const result = await response.json();
        if (!result.success) {
            showMessage((t('msg.sceneDebugFailed') || '无法打开场景调试窗: ') + result.error, 'error');
        }
    } catch (error) {
        showMessage((t('msg.sceneDebugFailed') || '无法打开场景调试窗: ') + error, 'error');
    }
}

async function openMiniPanel() {
    const t = window.i18n ? window.i18n.t : (key) => key;

    try {
        // 先将当前配置同步到后端
        const configSaved = await saveConfig(true);
        if (!configSaved) {
            showMessage('❌ ' + t('msg.syncConfigFailed'), 'error');
            return;
        }

        // 收集 API Keys 一并发送给后端，写入进程内运行配置
        const apiKeys = {
            dashscope: document.getElementById('dashscope-api-key').value.trim(),
            deepl: document.getElementById('deepl-api-key').value.trim(),
            llm: getEffectiveLLMApiKeyForCurrentMode(),
            doubao: document.getElementById('doubao-api-key').value.trim(),
            soniox: document.getElementById('soniox-api-key').value.trim(),
        };
        const floatingMode = document.getElementById('panel-floating-mode')?.checked ?? false;
        const quickLanguageSettings = getQuickLanguageSettingsForPanel();

        const response = await fetch('/api/open-panel', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                api_keys: apiKeys,
                floating_mode: floatingMode,
                quick_language_settings: quickLanguageSettings,
            }),
        });
        const result = await response.json();

        if (result.success) {
            showMessage(t('msg.panelOpened') || '小面板已打开', 'success');
        } else {
            showMessage((t('msg.panelFailed') || '无法打开小面板: ') + result.error, 'error');
        }
    } catch (error) {
        showMessage('请求失败: ' + error, 'error');
    }
}

async function updateIpcStatus() {
    try {
        const response = await fetch(`${API_BASE}/ipc_status`);
        const status = await response.json();
        
        const textSpan = document.getElementById('ipc-status-text');
        const dot = document.getElementById('ipc-status-dot');
        const container = document.getElementById('ipc-status-indicator');
        const smartSection = document.getElementById('smart-target-language-section');
        
        if (!textSpan || !dot || !container) return;
        
        const t = window.i18n ? window.i18n.t : (key) => key;
        if (status.connected) {
            container.style.display = 'flex';
            if (status.mode === 'delegate') {
                textSpan.textContent = t('status.ipcConnectedDelegate');
            } else {
                textSpan.textContent = t('status.ipcConnected');
            }
            dot.style.backgroundColor = '#4caf50';
            if (smartSection) {
                smartSection.style.display = 'block';
                
                fetch(`${API_BASE}/smart-target-status`)
                    .then(r => r.json())
                    .then(status => {
                        const recentEl = document.getElementById('smart-target-recent-langs');
                        if (!recentEl) return;
                        if (status.recent_languages && status.recent_languages.length > 0) {
                            recentEl.innerHTML = status.recent_languages.map(lang => 
                                `<span style="background: #e8f0fe; color: #1a73e8; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 500;">${lang}</span>`
                            ).join('');
                        } else {
                            const hintText = (typeof t === 'function') ? (t('hint.noRecentLanguages') || '暂无数据') : '暂无数据';
                            recentEl.innerHTML = `<span style="color: #888; font-size: 12px;">${hintText}</span>`;
                        }
                    })
                    .catch(() => {});
            }
        } else {
            container.style.display = 'none';
            if (smartSection) {
                smartSection.style.display = 'none';
            }
        }
    } catch (error) {
        console.error('更新 IPC 状态失败:', error);
    }
}

function updateSmartTargetVisibility() {
    const primaryEnabled = document.getElementById('smart-target-primary-enabled')?.checked ?? true;
    const secondaryEnabled = document.getElementById('smart-target-secondary-enabled')?.checked ?? false;
    const details = document.getElementById('smart-target-settings');
    const advanced = document.getElementById('smart-target-advanced-settings');
    const badge = document.getElementById('smart-target-activated-badge');

    if (details) {
        details.style.display = '';
    }
    if (badge) {
        badge.hidden = !(primaryEnabled || secondaryEnabled);
    }
    if (details && !details.classList.contains('collapsed') && details.style.maxHeight !== 'none') {
        details.style.maxHeight = `${details.scrollHeight}px`;
    }
}

document.addEventListener('change', (e) => {
    if (e.target.id === 'smart-target-primary-enabled' || e.target.id === 'smart-target-secondary-enabled') {
        updateSmartTargetVisibility();
    }
});
