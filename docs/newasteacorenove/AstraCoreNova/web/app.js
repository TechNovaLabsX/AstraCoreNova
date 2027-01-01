const STORAGE_KEY = "astracorenova-mini-conversations-v1";
let conversations = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
let currentId = null;
let activeController = null;

const elements = {
  history: document.getElementById("history"),
  messages: document.getElementById("messages"),
  prompt: document.getElementById("prompt"),
  send: document.getElementById("send"),
  stop: document.getElementById("stop"),
  newChat: document.getElementById("newChat"),
  deleteChat: document.getElementById("deleteChat"),
  title: document.getElementById("chatTitle"),
  temperature: document.getElementById("temperature"),
  temperatureValue: document.getElementById("temperatureValue"),
  maxTokens: document.getElementById("maxTokens"),
  notice: document.getElementById("notice"),
  sidebar: document.getElementById("sidebar"),
  menu: document.getElementById("menuButton"),
  modelSelect: document.getElementById("modelSelect"),
  attach: document.getElementById("attach"),
  fileInput: document.getElementById("fileInput"),
  webSearch: document.getElementById("webSearch"),
};

function save() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
}

function makeConversation() {
  return { id: crypto.randomUUID(), title: "New conversation", messages: [], updatedAt: Date.now() };
}

function currentConversation() {
  return conversations.find((chat) => chat.id === currentId) || null;
}

function ensureConversation() {
  if (!currentConversation()) {
    if (conversations.length) currentId = conversations[0].id;
    else {
      const chat = makeConversation();
      conversations.push(chat);
      currentId = chat.id;
      save();
    }
  }
}

function renderHistory() {
  elements.history.replaceChildren();
  conversations
    .slice()
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .forEach((chat) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = `history-item${chat.id === currentId ? " active" : ""}`;
      const title = document.createElement("span");
      title.textContent = chat.title;
      item.append(title);
      item.addEventListener("click", () => {
        currentId = chat.id;
        elements.sidebar.classList.remove("open");
        render();
      });
      item.addEventListener("dblclick", () => renameConversation(chat));
      elements.history.append(item);
    });
}

function renameConversation(chat) {
  const name = prompt("Rename conversation", chat.title);
  if (name && name.trim()) {
    chat.title = name.trim().slice(0, 80);
    chat.updatedAt = Date.now();
    save();
    render();
  }
}

function renderMessages() {
  const chat = currentConversation();
  elements.messages.replaceChildren();
  if (!chat || chat.messages.length === 0) {
    elements.messages.innerHTML = `
      <div class="welcome" id="welcome">
        <div class="welcome-mark">A</div>
        <h1>AstraCoreNova Mini</h1>
        <p>This is a local English language model trained from random initialization. It is a learning-scale model and may produce incorrect or repetitive text.</p>
      </div>`;
    elements.title.textContent = "New conversation";
    return;
  }
  elements.title.textContent = chat.title;
  chat.messages.forEach((message, index) => {
    const row = document.createElement("div");
    row.className = `message ${message.role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = message.content;
    row.append(bubble);
    if (message.role === "assistant") {
      const actions = document.createElement("div");
      actions.className = "actions";
      const copy = document.createElement("button");
      copy.type = "button";
      copy.textContent = "Copy";
      copy.addEventListener("click", () => navigator.clipboard.writeText(message.content));
      const regenerate = document.createElement("button");
      regenerate.type = "button";
      regenerate.textContent = "Regenerate";
      regenerate.addEventListener("click", () => regenerateFrom(index));
      actions.append(copy, regenerate);
      bubble.append(actions);
    }
    elements.messages.append(row);
  });
  elements.messages.scrollTop = elements.messages.scrollHeight;
}

function render() {
  ensureConversation();
  renderHistory();
  renderMessages();
}

async function sendMessage(promptOverride = null, appendUser = true) {
  let text = (promptOverride === null ? elements.prompt.value : promptOverride).trim();
  if (!text || activeController) return;
  elements.notice.textContent = "";
  const chat = currentConversation();
  if (elements.webSearch && elements.webSearch.checked) {
    try {
      const searchResponse = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: text, limit: 3 }),
      });
      if (searchResponse.ok) {
        const search = await searchResponse.json();
        if (search.results && search.results.length) {
          text = `Use only these retrieved sources. Do not invent facts or citations.\n\n` +
            search.results.map((item, index) =>
              `[${index + 1}] ${item.title}\n${item.url}\n${item.snippet}`
            ).join("\n\n") +
            `\n\nQuestion: ${text}`;
        }
      }
    } catch (_) {
      elements.notice.textContent = "Web search was unavailable. Continuing offline.";
    }
  }
  if (appendUser) {
    chat.messages.push({ role: "user", content: text });
    if (chat.title === "New conversation") chat.title = text.slice(0, 36);
  }
  chat.updatedAt = Date.now();
  chat.messages.push({ role: "assistant", content: "" });
  elements.prompt.value = "";
  elements.prompt.style.height = "auto";
  save();
  renderMessages();

  activeController = new AbortController();
  elements.send.hidden = true;
  elements.stop.hidden = false;
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: text,
        temperature: Number(elements.temperature.value),
        max_tokens: Number(elements.maxTokens.value),
      }),
      signal: activeController.signal,
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.error || "Generation failed");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const event of events) {
        for (const line of event.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const data = line.slice(6);
          if (data === "[DONE]") break;
          const payload = JSON.parse(data);
          if (payload.error) throw new Error(payload.error);
          chat.messages[chat.messages.length - 1].content += payload.token || "";
          renderMessages();
        }
      }
    }
  } catch (error) {
    if (error.name !== "AbortError") {
      elements.notice.textContent = error.message;
    }
  } finally {
    activeController = null;
    chat.updatedAt = Date.now();
    save();
    render();
    elements.send.hidden = false;
    elements.stop.hidden = true;
  }
}

function regenerateFrom(assistantIndex) {
  const chat = currentConversation();
  if (!chat || assistantIndex < 1) return;
  const userMessage = chat.messages[assistantIndex - 1];
  if (!userMessage || userMessage.role !== "user") return;
  chat.messages.splice(assistantIndex);
  save();
  sendMessage(userMessage.content, false);
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    document.getElementById("modelStatus").textContent =
      data.status === "ready" ? "Ready" : data.status === "not_trained" ? "Not trained" : "Error";
    document.getElementById("modelMeta").textContent =
      data.parameter_count ? `${Number(data.parameter_count).toLocaleString()} parameters - ${data.version}` : data.message;
    document.querySelector(".status-dot").className =
      `status-dot${data.status === "ready" ? " ready" : data.status === "error" ? " error" : ""}`;
  } catch (error) {
    document.getElementById("modelStatus").textContent = "Error";
    document.getElementById("modelMeta").textContent = "Local server unavailable";
  }
}

elements.newChat.addEventListener("click", () => {
  const chat = makeConversation();
  conversations.push(chat);
  currentId = chat.id;
  save();
  render();
});
elements.deleteChat.addEventListener("click", () => {
  conversations = conversations.filter((chat) => chat.id !== currentId);
  currentId = null;
  save();
  ensureConversation();
  render();
});
elements.send.addEventListener("click", sendMessage);
elements.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});
elements.prompt.addEventListener("input", () => {
  elements.prompt.style.height = "auto";
  elements.prompt.style.height = `${Math.min(elements.prompt.scrollHeight, 180)}px`;
});
elements.temperature.addEventListener("input", () => {
  elements.temperatureValue.value = Number(elements.temperature.value).toFixed(2);
});
elements.stop.addEventListener("click", async () => {
  if (activeController) activeController.abort();
  try {
    await fetch("/api/cancel", { method: "POST" });
  } catch (_) {
    // The browser abort is sufficient if the local server is unavailable.
  }
});
elements.menu.addEventListener("click", () => elements.sidebar.classList.toggle("open"));
window.addEventListener("resize", () => {
  if (window.innerWidth > 820) elements.sidebar.classList.remove("open");
});
if (elements.attach) {
  elements.attach.addEventListener("click", () => elements.fileInput.click());
  elements.fileInput.addEventListener("change", async () => {
    const file = elements.fileInput.files[0];
    if (!file) return;
    if (file.size > 1024 * 1024) {
      elements.notice.textContent = "Attachment exceeds the 1 MB local file limit.";
      return;
    }
    const text = await file.text();
    elements.prompt.value = `Use this local document when answering:\n${text.slice(0, 12000)}\n\nQuestion: `;
    elements.prompt.focus();
  });
}
document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.prompt.value = button.dataset.prompt;
    elements.prompt.focus();
  });
});
const searchChats = document.getElementById("searchChats");
if (searchChats) {
  searchChats.addEventListener("click", () => {
    const query = prompt("Search saved chats");
    if (!query) return;
    const match = conversations.find((chat) =>
      chat.title.toLowerCase().includes(query.toLowerCase()) ||
      chat.messages.some((message) => message.content.toLowerCase().includes(query.toLowerCase()))
    );
    if (match) {
      currentId = match.id;
      render();
    } else {
      elements.notice.textContent = "No matching saved conversation.";
    }
  });
}

ensureConversation();
render();
refreshStatus();
