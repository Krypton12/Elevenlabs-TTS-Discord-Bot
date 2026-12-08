/**
 * @name DiscordDMVoice
 * @author Krypton
 * @description Forwards DM / group DM messages to the local ElevenLabs TTS bridge (main.py --mode local) so they are read aloud in calls.
 * @version 1.0.0
 */

"use strict";

const DEFAULT_SETTINGS = { enabled: true, bridgeUrl: "http://127.0.0.1:8765" };
const DM_TYPES = { 1: "dm", 3: "group_dm" }; // Discord ChannelTypes.DM / GROUP_DM
const REQUEST_TIMEOUT_MS = 4000;
const SEEN_LIMIT = 500;
const OFFLINE_LOG_INTERVAL_MS = 60_000;

module.exports = class DiscordDMVoice {
  constructor(meta) {
    this.meta = meta;
    this.api = new BdApi(meta.name);
    this.settings = { ...DEFAULT_SETTINGS };
    this.modules = null;
    this.seen = new Set(); // message ids already forwarded (dedupe)
    this.lastOfflineLog = 0;
    this.onMessageCreate = this.onMessageCreate.bind(this);
  }

  // ------------------------------------------------------------------ lifecycle
  start() {
    this.settings = { ...DEFAULT_SETTINGS, ...(this.api.Data.load("settings") || {}) };
    this.modules = this.findModules();
    if (!this.modules) {
      this.api.UI.showToast(`${this.meta.name}: Discord modules not found, see console`, {
        type: "error",
      });
      return;
    }
    this.modules.FluxDispatcher.subscribe("MESSAGE_CREATE", this.onMessageCreate);
    this.log("info", "Started, bridge:", this.settings.bridgeUrl);
  }

  stop() {
    this.modules?.FluxDispatcher.unsubscribe("MESSAGE_CREATE", this.onMessageCreate);
    this.modules = null;
    this.seen.clear();
  }

  findModules() {
    const { Webpack } = this.api;
    const lookups = {
      FluxDispatcher: () =>
        Webpack.getByKeys("dispatch", "subscribe", "unsubscribe", "isDispatching") ||
        Webpack.getModule((m) => m?.subscribe && m?.dispatch && m?._subscriptions),
      ChannelStore: () => Webpack.getStore("ChannelStore"),
      UserStore: () => Webpack.getStore("UserStore"),
    };
    const found = {};
    const missing = [];
    for (const [name, lookup] of Object.entries(lookups)) {
      try {
        found[name] = lookup();
      } catch (err) {
        this.log("error", `Lookup for ${name} threw:`, err);
      }
      if (!found[name]) missing.push(name);
    }
    if (missing.length) {
      this.log(
        "error",
        `Could not find Discord module(s): ${missing.join(", ")}. ` +
          "A Discord update probably changed them; the plugin needs updating."
      );
      return null;
    }
    return found;
  }

  // ------------------------------------------------------------------- messages
  onMessageCreate(event) {
    try {
      if (!this.settings.enabled) return;
      const { message, channelId, optimistic, isPushNotification } = event || {};
      // Optimistic = our own not-yet-sent message; push notifications aren't live events.
      if (!message || optimistic || isPushNotification) return;
      if (!message.id || this.seen.has(message.id)) return;
      if (!message.content || !message.author) return;

      const { ChannelStore, UserStore } = this.modules;
      const channel = ChannelStore.getChannel(channelId ?? message.channel_id);
      const channelType = channel && DM_TYPES[channel.type];
      if (!channelType) return;

      const me = UserStore.getCurrentUser();
      if (!me || message.author.id === me.id) return;

      this.remember(message.id);
      const names = {};
      for (const u of message.mentions || []) {
        if (u?.id) names[u.id] = u.global_name || u.globalName || u.username;
      }
      this.post("/speak", {
        user_id: String(message.author.id),
        username: message.author.global_name || message.author.username || "",
        content: message.content,
        channel_type: channelType,
        names,
      });
    } catch (err) {
      this.log("error", "Failed to handle MESSAGE_CREATE:", err);
    }
  }

  remember(id) {
    this.seen.add(id);
    if (this.seen.size > SEEN_LIMIT) {
      this.seen.delete(this.seen.values().next().value); // oldest (insertion order)
    }
  }

  // ------------------------------------------------------------------- network
  bridgeUrl(path) {
    return this.settings.bridgeUrl.replace(/\/+$/, "") + path;
  }

  /** Fire-and-forget POST; never throws, never blocks the UI. */
  post(path, body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    fetch(this.bridgeUrl(path), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    })
      .catch(() => {
        // Bridge not running: log at most once a minute, no toasts.
        const now = Date.now();
        if (now - this.lastOfflineLog > OFFLINE_LOG_INTERVAL_MS) {
          this.lastOfflineLog = now;
          this.log("warn", `Bridge not reachable at ${this.settings.bridgeUrl}`);
        }
      })
      .finally(() => clearTimeout(timer));
  }

  async checkHealth() {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const res = await fetch(this.bridgeUrl("/health"), { signal: controller.signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const n = Array.isArray(data.targets) ? data.targets.length : 0;
      this.api.UI.showToast(`Bridge OK: ${n} target user(s)`, { type: "success" });
    } catch (err) {
      this.api.UI.showToast(`Bridge not reachable: ${err.message || err}`, { type: "error" });
    } finally {
      clearTimeout(timer);
    }
  }

  // ------------------------------------------------------------------ settings
  saveSettings() {
    this.api.Data.save("settings", this.settings);
  }

  getSettingsPanel() {
    const panel = document.createElement("div");
    panel.style.cssText =
      "display:flex;flex-direction:column;gap:12px;padding:8px;color:var(--text-normal)";

    const toggleRow = document.createElement("label");
    toggleRow.style.cssText = "display:flex;align-items:center;gap:8px;cursor:pointer";
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.checked = this.settings.enabled;
    toggle.addEventListener("change", () => {
      this.settings.enabled = toggle.checked;
      this.saveSettings();
    });
    toggleRow.append(toggle, "Read incoming DMs aloud");

    const urlLabel = document.createElement("label");
    urlLabel.textContent = "Bridge URL";
    urlLabel.style.cssText = "display:flex;flex-direction:column;gap:4px";
    const url = document.createElement("input");
    url.type = "text";
    url.value = this.settings.bridgeUrl;
    url.placeholder = DEFAULT_SETTINGS.bridgeUrl;
    url.style.cssText =
      "padding:6px;border-radius:4px;border:1px solid var(--background-modifier-accent);" +
      "background:var(--input-background, var(--background-secondary));color:var(--text-normal)";
    url.addEventListener("change", () => {
      this.settings.bridgeUrl = url.value.trim() || DEFAULT_SETTINGS.bridgeUrl;
      url.value = this.settings.bridgeUrl;
      this.saveSettings();
    });
    urlLabel.append(url);

    const test = document.createElement("button");
    test.textContent = "Test connection";
    test.style.cssText =
      "align-self:flex-start;padding:6px 12px;border:0;border-radius:4px;cursor:pointer;" +
      "background:var(--brand-500, #5865f2);color:#fff";
    test.addEventListener("click", () => this.checkHealth());

    panel.append(toggleRow, urlLabel, test);
    return panel;
  }

  log(level, ...args) {
    console[level](`%c[${this.meta.name}]`, "color:#5865f2;font-weight:bold", ...args);
  }
};
