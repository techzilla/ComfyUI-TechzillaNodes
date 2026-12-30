import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const endpoint = "/techzilla/session";
const css = `
.tz-session { display:flex; flex-direction:column; gap:12px; padding:14px; color:var(--fg-color,inherit); font:inherit; }
.tz-session h3,.tz-session h4,.tz-session p { margin:0; }
.tz-session h3 { font-size:17px; font-weight:650; }
.tz-session h4 { font-size:13px; font-weight:650; }
.tz-session .tz-muted { opacity:.72; font-size:12px; line-height:1.4; }
.tz-session .tz-row { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.tz-session button,.tz-session select,.tz-session input { font:inherit; color:inherit; background:var(--comfy-input-bg,#333); border:1px solid var(--border-color,#666); border-radius:5px; padding:7px 9px; min-width:0; }
.tz-session button { cursor:pointer; }
.tz-session button:hover:enabled { filter:brightness(1.15); }
.tz-session button:disabled { cursor:default; opacity:.45; }
.tz-session select,.tz-session input { flex:1; width:100%; }
.tz-session .tz-strong { font-weight:650; border-color:var(--primary-color,#4f9e77); }
.tz-session .tz-take { display:flex; flex-direction:column; gap:7px; padding:10px; border:1px solid var(--border-color,#666); border-radius:6px; }
.tz-session .tz-active { border-color:var(--primary-color,#4f9e77); }
.tz-session video { width:100%; max-height:310px; background:#111; border-radius:6px; }
.tz-session .tz-error { color:#f18e8e; overflow-wrap:anywhere; }
.tz-session .tz-danger { color:#f18e8e; border-color:#b65b5b; }
`;

function element(tag, text = "", cls = "") {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}

async function request(path, body) {
    const response = await api.fetchApi(endpoint + path, body === undefined ? undefined : {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!response.ok) {
        const message = await response.json().catch(() => ({}));
        throw new Error(message.error || response.statusText);
    }
    return response.json();
}

function makePanel(container) {
    const root = element("section", "", "tz-session");
    const style = element("style", css);
    container.replaceChildren(style, root);
    let state = { active: null, sessions: [] };
    let busy = false;
    let error = "";
    let preview = null;
    let alive = true;
    let refreshPending = false;
    let requestVersion = 0;

    function button(text, action, disabled = false, strong = false) {
        const node = element("button", text, strong ? "tz-strong" : "");
        node.type = "button";
        node.disabled = disabled || busy;
        node.addEventListener("click", action);
        return node;
    }

    async function load() {
        if (!alive) return;
        if (busy) { refreshPending = true; return; }
        const version = ++requestVersion;
        try {
            const updated = await request("/state");
            if (!alive || version !== requestVersion) return;
            state = updated;
            error = updated.warning || "";
        } catch (e) {
            if (!alive || version !== requestVersion) return;
            error = e.message;
        }
        if (alive) render();
    }

    async function mutate(data) {
        if (busy) return;
        busy = true;
        requestVersion++;
        error = "";
        render();
        try {
            state = await request("/action", data);
            error = state.warning || "";
            preview = null;
        } catch (e) { error = e.message; }
        finally {
            busy = false;
            if (alive) render();
            if (refreshPending) { refreshPending = false; void load(); }
        }
    }

    function deleteSession(session) {
        if (!window.confirm(`Permanently delete "${session.name}"?\n\nAll segments, alternate takes, undo history and previews will be removed. Exported videos will be kept. This cannot be undone.`)) return;
        // Release the preview's file before requesting deletion, especially on Windows.
        const player = root.querySelector("video");
        if (player) {
            player.pause();
            player.removeAttribute("src");
            player.load();
        }
        preview = null;
        void mutate({ action: "delete", session_id: session.id, revision: session.revision });
    }

    function showPreview(takeId, timeline = false) {
        if (!state.active) return;
        preview = {
            url: api.apiURL(`${endpoint}/preview/${state.active.id}/${takeId}?timeline=${timeline ? 1 : 0}`),
            title: timeline ? "Accumulated video" : "Take preview",
        };
        render();
    }

    function row(...children) {
        const node = element("div", "", "tz-row");
        node.append(...children);
        return node;
    }

    function render() {
        if (!alive) return;
        const session = state.active;
        const oldVideo = root.querySelector("video");
        const oldUrl = oldVideo?.getAttribute("src");
        root.replaceChildren();
        root.append(element("h3", "Video sessions"));
        const sessionList = element("select");
        const placeholder = element("option", "Select an existing session");
        placeholder.value = "";
        sessionList.append(placeholder);
        for (const item of state.sessions) {
            const option = element("option", `${item.name} · ${(item.frame_count / 24).toFixed(1)}s`);
            option.value = item.id;
            sessionList.append(option);
        }
        sessionList.value = session?.id || "";
        sessionList.disabled = busy;
        sessionList.addEventListener("change", () => {
            if (sessionList.value) void mutate({ action: "open", session_id: sessionList.value });
        });
        root.append(sessionList);
        const name = element("input");
        name.placeholder = "New session name (optional)";
        name.maxLength = 120;
        name.disabled = busy;
        root.append(row(name, button("New session", () => mutate({ action: "new", name: name.value }), false, true)));
        if (error) root.append(element("p", error, "tz-error"));
        if (!session) {
            root.append(element("p", "No active session. Create one here, or queue a workflow with Video Session Context.", "tz-muted"));
            root.append(button("Refresh", load));
            return;
        }
        root.append(element("h4", session.name));
        root.append(element("p", `${session.timeline.length} segments · ${session.duration.toFixed(2)}s · 24 FPS`, "tz-muted"));
        root.append(row(
            button("Undo", () => mutate({ action: "undo" }), !session.head),
            button("Redo", () => mutate({ action: "redo" }), !session.redo.length),
            button("Preview timeline", () => showPreview(session.head, true), !session.head),
            button("Refresh", load),
        ));
        const deleteButton = button("Delete session", () => deleteSession(session));
        deleteButton.classList.add("tz-danger");
        root.append(deleteButton);
        if (preview) {
            root.append(element("h4", preview.title));
            // Preserve the player across status refreshes when its source did not change.
            const video = oldVideo && oldUrl === preview.url ? oldVideo : element("video");
            video.controls = true;
            video.playsInline = true;
            video.preload = "metadata";
            if (oldUrl !== preview.url) video.src = preview.url;
            root.append(video);
        }
        root.append(element("h4", "Segment history"));
        if (!Object.keys(session.takes).length) {
            root.append(element("p", "Queue the generation workflow to append the first segment.", "tz-muted"));
            return;
        }
        root.append(element("p", "Use a take to make it the active timeline endpoint. Other branches are retained.", "tz-muted"));
        const activeIds = new Set(session.timeline);
        const ordered = Object.values(session.takes).sort((a, b) => a.created_at - b.created_at);
        const takeIndex = new Map(ordered.map((take, index) => [take.id, index + 1]));
        for (const take of ordered) {
            const card = element("div", "", "tz-take" + (activeIds.has(take.id) ? " tz-active" : ""));
            const status = take.id === session.head ? " · Active endpoint" : activeIds.has(take.id) ? " · Accepted" : " · Alternative";
            card.append(element("h4", `Take ${takeIndex.get(take.id)}${status}`));
            const parent = take.parent ? `after take ${takeIndex.get(take.parent)}` : "from start";
            card.append(element("p", `${(take.frames / session.fps).toFixed(2)}s · ${parent}`, "tz-muted"));
            if (take.metadata?.notes) card.append(element("p", take.metadata.notes, "tz-muted"));
            card.append(row(
                button("Preview", () => showPreview(take.id)),
                button("Use this take", () => mutate({ action: "use_take", take_id: take.id }), take.id === session.head),
            ));
            root.append(card);
        }
    }

    const changed = () => void load();
    api.addEventListener("techzilla.session.changed", changed);
    api.addEventListener("execution_success", changed);
    void load();
    return () => {
        alive = false;
        api.removeEventListener("techzilla.session.changed", changed);
        api.removeEventListener("execution_success", changed);
        root.querySelector("video")?.pause();
    };
}

let destroyPanel;
app.registerExtension({
    name: "TechzillaNodes.VideoSessions",
    async setup() {
        if (!app.extensionManager?.registerSidebarTab) return;
        app.extensionManager.registerSidebarTab({
            id: "techzilla-video-sessions",
            icon: "pi pi-video",
            title: "Video Sessions",
            tooltip: "Techzilla video sessions",
            type: "custom",
            render: (container) => {
                destroyPanel?.();
                destroyPanel = makePanel(container);
            },
            destroy: () => {
                destroyPanel?.();
                destroyPanel = null;
            },
        });
    },
});
