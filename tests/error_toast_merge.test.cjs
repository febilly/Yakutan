const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function makeElement(tagName) {
    const classSet = new Set();
    const el = {
        tagName: tagName.toUpperCase(),
        children: [],
        dataset: {},
        hidden: false,
        textContent: '',
        innerHTML: '',
        attributes: {},
        parentNode: null,
        offsetWidth: 100,
        get className() {
            return Array.from(classSet).join(' ');
        },
        set className(value) {
            classSet.clear();
            for (const token of String(value || '').split(/\s+/).filter(Boolean)) {
                classSet.add(token);
            }
        },
        classList: {
            add: (...tokens) => tokens.forEach((t) => classSet.add(t)),
            remove: (...tokens) => tokens.forEach((t) => classSet.delete(t)),
            contains: (token) => classSet.has(token),
        },
        setAttribute(name, value) {
            this.attributes[name] = value;
        },
        appendChild(child) {
            child.parentNode = this;
            this.children.push(child);
            return child;
        },
        removeChild(child) {
            const idx = this.children.indexOf(child);
            if (idx >= 0) {
                this.children.splice(idx, 1);
                child.parentNode = null;
            }
            return child;
        },
        querySelectorAll(selector) {
            if (selector === '.message') {
                return this.children.filter((child) => child.classList.contains('message'));
            }
            return [];
        },
        querySelector(selector) {
            const cls = selector.startsWith('.') ? selector.slice(1) : selector;
            return this.children.find((child) => child.classList.contains(cls)) || null;
        },
    };
    return el;
}

function harness() {
    const source = fs.readFileSync(path.join(__dirname, '../ui/static/js/main.js'), 'utf8');
    const errStart = source.indexOf('const ERRORS_SEEN_STORAGE_KEY =');
    const errEnd = source.indexOf('\n/** 根据 /api/udp-port-check', errStart);
    const toastStart = source.indexOf('const TOAST_VOLATILE_PATTERNS =');
    const toastEnd = source.indexOf('\n// 显示本地化消息', toastStart);
    assert.ok(errStart > 0 && errEnd > errStart, 'service error block not found');
    assert.ok(toastStart > 0 && toastEnd > toastStart, 'toast block not found');

    const toastArea = makeElement('div');
    const storage = new Map();
    const timers = [];
    const context = {
        document: {
            getElementById: (id) => (id === 'toast-area' ? toastArea : null),
            createElement: (tag) => makeElement(tag),
        },
        localStorage: {
            getItem: (k) => (storage.has(k) ? storage.get(k) : null),
            setItem: (k, v) => storage.set(k, String(v)),
        },
        setTimeout: (fn, ms) => {
            const id = timers.length + 1;
            timers.push({ id, fn, ms, cleared: false });
            return id;
        },
        clearTimeout: (id) => {
            const item = timers.find((t) => t.id === id);
            if (item) item.cleared = true;
        },
    };
    vm.createContext(context);
    vm.runInContext(
        source.slice(errStart, errEnd) + '\n' + source.slice(toastStart, toastEnd),
        context,
    );
    const t = (key, params = {}) => {
        if (key === 'msg.serviceErrorDetail') return `detail:${params.detail}`;
        return key;
    };
    return { context, toastArea, timers, t };
}

test('direct duplicate error messages merge into one toast with count badge', () => {
    const { context, toastArea } = harness();
    context.showMessage('请求失败: Error 500 (request_id: req_11111111)', 'error');
    context.showMessage('请求失败: Error 500 (request_id: req_22222222)', 'error');
    context.showMessage('请求失败: Error 500 (request_id: req_33333333)', 'error');

    const toasts = toastArea.querySelectorAll('.message');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0]._textEl.textContent, '请求失败: Error 500 (request_id: req_33333333)');
    assert.equal(toasts[0]._countEl.hidden, false);
    assert.equal(toasts[0]._countEl.textContent, '×3');
});

test('warnings merge without showing a noisy count badge', () => {
    const { context, toastArea } = harness();
    context.showMessage('⚠️ VRChat OSC 未监听', 'warning');
    context.showMessage('⚠️ VRChat OSC 未监听', 'warning');

    const toasts = toastArea.querySelectorAll('.message');
    assert.equal(toasts.length, 1);
    assert.equal(toasts[0]._countEl.hidden, true);
});

test('service errors update count in-place for same id and merge across window rollover', () => {
    const { context, toastArea, t } = harness();
    const fp = 'translation|llm:openrouter.ai|hint:network';

    // First poll: id=1, count=1
    context.showServiceLastError({
        backend_boot_ms: 100,
        recent_errors: [{ id: 1, source: 'translation', hint: 'network', message: 'timeout 1', count: 1, fingerprint: fp }],
    }, t);
    assert.equal(toastArea.querySelectorAll('.message').length, 1);
    assert.equal(toastArea.querySelectorAll('.message')[0]._countEl.hidden, true);

    // Second poll: same id=1, count increased to 4
    context.showServiceLastError({
        backend_boot_ms: 100,
        recent_errors: [{ id: 1, source: 'translation', hint: 'network', message: 'timeout 4', count: 4, fingerprint: fp }],
    }, t);
    let toasts = toastArea.querySelectorAll('.message');
    assert.equal(toasts.length, 1);
    assert.match(toasts[0]._textEl.textContent, /timeout 4/);
    assert.equal(toasts[0]._countEl.hidden, false);
    assert.equal(toasts[0]._countEl.textContent, '×4');

    // Third poll after dedupe window expires: new id=2 with same fingerprint
    context.showServiceLastError({
        backend_boot_ms: 100,
        recent_errors: [{ id: 2, source: 'translation', hint: 'network', message: 'timeout 5', count: 2, fingerprint: fp }],
    }, t);
    toasts = toastArea.querySelectorAll('.message');
    assert.equal(toasts.length, 1);
    assert.match(toasts[0]._textEl.textContent, /timeout 5/);
    assert.equal(toasts[0]._countEl.textContent, '×6');
});

test('dismissed service error toast stays closed for same id and reappears cleanly for new id', () => {
    const { context, toastArea, t } = harness();
    const fp = 'service|dashscope|hint:invalidApiKey';

    context.showServiceLastError({
        backend_boot_ms: 200,
        recent_errors: [{ id: 1, source: 'recognizer', hint: 'invalidApiKey', key: 'dashscope', message: '401', count: 1, fingerprint: fp }],
    }, t);
    assert.equal(toastArea.querySelectorAll('.message').length, 1);

    // User closes toast
    context.dismissToastMessage(toastArea.querySelectorAll('.message')[0]);

    // Poll with same id=1 but higher count must NOT reopen dismissed toast
    context.showServiceLastError({
        backend_boot_ms: 200,
        recent_errors: [{ id: 1, source: 'recognizer', hint: 'invalidApiKey', key: 'dashscope', message: '401', count: 5, fingerprint: fp }],
    }, t);
    assert.equal(
        toastArea.querySelectorAll('.message').filter((el) => el.dataset.signature).length,
        0,
    );

    // Later new id=2 (>60s later) notifies again as a fresh single toast
    context.showServiceLastError({
        backend_boot_ms: 200,
        recent_errors: [{ id: 2, source: 'recognizer', hint: 'invalidApiKey', key: 'dashscope', message: '401', count: 1, fingerprint: fp }],
    }, t);
    const active = toastArea.querySelectorAll('.message').filter((el) => el.dataset.signature);
    assert.equal(active.length, 1);
    assert.equal(active[0]._countEl.hidden, true);
});

test('distinct errors stay separate toasts', () => {
    const { context, toastArea, t } = harness();
    context.showServiceLastError({
        backend_boot_ms: 300,
        recent_errors: [
            { id: 1, source: 'recognizer', hint: 'invalidApiKey', key: 'dashscope', message: '401', count: 1, fingerprint: 'service|dashscope|hint:invalidApiKey' },
            { id: 2, source: 'translation', hint: 'accountUnavailable', key: 'deepl', message: 'quota', count: 2, fingerprint: 'translation|deepl|hint:accountUnavailable' },
        ],
    }, t);
    const toasts = toastArea.querySelectorAll('.message');
    assert.equal(toasts.length, 2);
    assert.equal(toasts[0]._countEl.hidden, true);
    assert.equal(toasts[1]._countEl.textContent, '×2');
});
