const $ = (id) => document.getElementById(id);
let session = null,
  busy = false,
  modelsReady = false;
function status(text) {
  $("status").textContent = text;
}
$("question").addEventListener("keydown", (e) => {
  const input = e.currentTarget;
  if (
    e.key !== "Tab" ||
    e.shiftKey ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    e.isComposing ||
    busy ||
    input.value !== "" ||
    !input.placeholder
  )
    return;
  e.preventDefault();
  input.value = input.placeholder;
  input.setSelectionRange(input.value.length, input.value.length);
  input.dispatchEvent(new Event("input", { bubbles: true }));
  status("示例问题已填入，可修改后提交");
});
$("model").onchange = () => {
  localStorage.setItem("evidencedesk-model", $("model").value);
  status("下一次提问将使用" + $("model").selectedOptions[0].textContent + "，保留当前会话");
};
function setBusy(value) {
  busy = value;
  for (const id of ["new", "restore", "send", "doc", "mode", "model", "plan-mode", "approve", "compact"])
    $(id).disabled = value;
  $("compact").disabled = value || !session || !modelsReady;
  $("model").disabled = value || !modelsReady;
  $("plan-mode").disabled = value || $("mode").value === "fixed";
}
async function api(path, options = {}) {
  const r = await fetch(path, { ...options, headers: { "Content-Type": "application/json" } });
  if (!r.ok) {
    let d = await r.json();
    throw Error(typeof d.detail === "string" ? d.detail : "请求参数不正确");
  }
  return r;
}
function message(role, text, turn = null) {
  const a = document.createElement("article");
  const h = document.createElement("strong");
  h.textContent = role === "user" ? "你" : "抠图者";
  const p = document.createElement("div");
  p.className = "answer";
  if (role === "assistant") renderAnswer(p, text, turn);
  else p.textContent = text;
  a.append(h, p);
  $("history").append(a);
}
function renderAnswer(target, text, turn = null) {
  const pattern = /(\*\*[^*\n]+\*\*|\[\[[^\]\n]+\]\])/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    target.append(document.createTextNode(text.slice(last, match.index)));
    const token = match[0];
    if (token.startsWith("**")) {
      const strong = document.createElement("strong");
      renderAnswer(strong, token.slice(2, -2), turn);
      target.append(strong);
    } else {
      const id = token.slice(2, -2),
        sourceSession = session;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "cite";
      button.textContent = "查看依据";
      button.onclick = () => openCitation(id, sourceSession, turn);
      target.append(button);
    }
    last = match.index + token.length;
  }
  target.append(document.createTextNode(text.slice(last)));
}
function turnQuery(turn) {
  return turn == null ? "" : "?turn=" + encodeURIComponent(turn);
}
async function openCitation(id, sourceSession, turn) {
  if (busy) {
    status("研究仍在运行，请完成后再查看来源。");
    return;
  }
  try {
    let detail = [...document.querySelectorAll("#sources details")].find(
      (d) =>
        d.dataset.chunkId === id &&
        d.dataset.sessionId === sourceSession &&
        d.dataset.turn === String(turn),
    );
    if (!detail) {
      if (!sourceSession) throw Error("请先恢复该回答所属的会话。");
      const citation = await (
        await api(`/api/sessions/${sourceSession}/citations/${encodeURIComponent(id)}${turnQuery(turn)}`)
      ).json();
      if (busy) return;
      showSources([citation], sourceSession, turn);
      detail = $("sources").querySelector("details");
    }
    detail.open = true;
    detail.scrollIntoView({ behavior: "smooth", block: "center" });
    status("已显示该引用对应的原文来源。");
  } catch (e) {
    status(e.message);
  }
}
async function create() {
  const d = await (
    await api("/api/sessions", {
      method: "POST",
      body: JSON.stringify({
        doc_id: $("doc").value || null,
        mode: $("mode").value,
        plan_mode: $("mode").value === "agent" && $("plan-mode").checked,
      }),
    })
  ).json();
  session = d.session_id;
  localStorage.setItem("evidencedesk-session", session);
  $("history").replaceChildren();
  $("sources").replaceChildren();
  showRuntime(d.runtime);
  status("会话已创建，可以开始提问");
}
$("compact").onclick = async () => {
  if (busy || !session || !modelsReady) return;
  setBusy(true);
  status("正在压缩较早对话，请稍候…");
  try {
    const r = await (
      await api(`/api/sessions/${session}/compact`, {
        method: "POST",
        body: JSON.stringify({ model: $("model").value }),
      })
    ).json();
    if (r.status === "compacted")
      status(
        `压缩完成：估算对话 Token ${r.before_tokens} → ${r.after_tokens}。已保留原始快照，可继续提问。`,
      );
    else if (r.status === "unchanged")
      status(
        r.reason === "not_smaller" ? "摘要没有减少上下文，已保留原对话。" : "当前较早对话较少，无需压缩。",
      );
    else status("压缩失败，已保留原对话" + (r.reason ? " · " + r.reason : ""));
    $("trace").textContent = (r.trace || [])
      .map((e) => `${Number(e.seconds || 0).toFixed(1)}s · ${e.event}`)
      .join("\n");
    $("usage").textContent =
      `压缩模型 ${r.model_name} · 请求 ${r.usage?.model_calls ?? 0} 次 · 预算记账 Token ${r.usage?.accounted_tokens ?? 0}`;
  } catch (e) {
    status(e.message);
  } finally {
    setBusy(false);
  }
};
$("new").onclick = async () => {
  setBusy(true);
  try {
    await create();
  } catch (e) {
    status(e.message);
  } finally {
    setBusy(false);
  }
};
$("restore").onclick = async () => {
  setBusy(true);
  try {
    const id = localStorage.getItem("evidencedesk-session");
    if (!id) throw Error("没有可恢复的会话");
    const d = await (await api("/api/sessions/" + id)).json();
    session = id;
    $("doc").value = d.doc_id || "";
    $("mode").value = d.mode;
    $("history").replaceChildren();
    d.messages.forEach((m) => message(m.role, m.content, m.turn));
    showSources(d.citations || [], session, d.turn);
    showRuntime(d.runtime);
    status(
      d.citation_status === "invalid_citations"
        ? "会话已恢复；回答含无效或截断引用，已显示其中有效来源。"
        : "会话已恢复，继续提问即可",
    );
  } catch (e) {
    status(e.message);
  } finally {
    setBusy(false);
  }
};
$("doc").onchange = $("mode").onchange = () => {
  session = null;
  $("compact").disabled = true;
  $("approve").hidden = true;
  $("tasks").replaceChildren();
  if ($("mode").value === "fixed") $("plan-mode").checked = false;
  $("plan-mode").disabled = $("mode").value === "fixed";
  status("范围已改变，下一次提问将新建会话");
};
$("plan-mode").onchange = async () => {
  const enabled = $("plan-mode").checked;
  if (!session) {
    status(enabled ? "新会话将先调查并提出计划" : "新会话将直接研究");
    return;
  }
  setBusy(true);
  try {
    const r = await (
      await api(`/api/sessions/${session}/plan`, { method: "POST", body: JSON.stringify({ enabled }) })
    ).json();
    showRuntime(r);
    status(enabled ? "已进入计划模式，可以修订研究步骤" : "计划模式已关闭，可以继续执行");
  } catch (e) {
    $("plan-mode").checked = !enabled;
    status(e.message);
  } finally {
    setBusy(false);
  }
};
function showRuntime(runtime = {}) {
  $("plan-mode").checked = !!runtime.plan_mode;
  $("approve").hidden = !runtime.plan_mode;
  $("tasks").replaceChildren();
  for (const task of runtime.tasks || []) {
    const li = document.createElement("li");
    li.textContent = `[${task.status}] ${task.content}`;
    $("tasks").append(li);
  }
}
$("approve").onclick = async () => {
  if (!session || busy) return;
  setBusy(true);
  let approved = false;
  try {
    const r = await (
      await api(`/api/sessions/${session}/plan`, {
        method: "POST",
        body: JSON.stringify({ enabled: false }),
      })
    ).json();
    showRuntime(r);
    $("question").value = "请按上述计划继续研究，更新任务进度，并用实际读过的原文支持结论。";
    approved = true;
  } catch (e) {
    status(e.message);
  } finally {
    setBusy(false);
  }
  if (approved) $("form").requestSubmit();
};
function showSources(citations, sourceSession = session, turn = null) {
  $("sources").replaceChildren();
  for (const c of citations) {
    const details = document.createElement("details");
    details.dataset.chunkId = c.chunk_id;
    details.dataset.sessionId = sourceSession;
    details.dataset.turn = String(turn);
    const summary = document.createElement("summary");
    summary.textContent = `${c.title} · ${c.source_label || c.section}`;
    const loc = document.createElement("small");
    loc.textContent =
      c.kind === "visual"
        ? `论文 ${c.doc_id} / PDF第${c.page}页 / 原始图表`
        : `论文 ${c.doc_id} / 段落 ${(c.paragraph_ids || []).join(", ")}${c.page ? " / 页 " + c.page : ""}`;
    const media = document.createElement("div"),
      text = document.createElement("pre");
    text.textContent = c.text;
    text.hidden = true;
    const toggle = document.createElement("button");
    toggle.type = "button";
    const isPDF = typeof c.source === "string" && c.source.toLowerCase().endsWith(".pdf");
    const textLabel =
      c.kind === "visual"
        ? "视觉模型解读（非论文原文）"
        : isPDF
          ? "论文原文（PDF提取，非模型总结）"
          : "文档原文（非模型总结）";
    toggle.textContent = "展开" + textLabel;
    toggle.onclick = () => {
      text.hidden = !text.hidden;
      toggle.textContent = (text.hidden ? "展开" : "收起") + textLabel;
    };
    const addImage = (url, label) => {
      const link = document.createElement("a");
      link.href = url;
      link.target = "_blank";
      link.rel = "noopener";
      link.title = "点击图片，在新标签页放大查看";
      const img = document.createElement("img");
      img.src = url;
      img.alt = label;
      img.loading = "lazy";
      img.style.maxWidth = "100%";
      img.style.display = "block";
      img.onerror = () => {
        link.remove();
        status("原始图片不可用或来源已变更，请重新读取。");
      };
      link.append(img);
      media.append(link);
    };
    details.append(summary, loc, media);
    if (c.kind === "visual") {
      details.open = true;
      addImage(
        `/api/sessions/${encodeURIComponent(sourceSession)}/figures/${encodeURIComponent(c.chunk_id)}`,
        `${c.title} · PDF第${c.page}页原图`,
      );
      const note = document.createElement("small");
      note.textContent =
        "上方为论文原图，可点击放大；下方模型解读可能有误。" + (c.uncertainties || []).join("；");
      details.append(note);
    } else if (c.page && isPDF) {
      const preview = document.createElement("button");
      preview.type = "button";
      preview.textContent = "查看原始 PDF 第" + c.page + "页";
      preview.onclick = () => {
        preview.disabled = true;
        addImage(
          `/api/sessions/${encodeURIComponent(sourceSession)}/citations/${encodeURIComponent(c.chunk_id)}/page${turnQuery(turn)}`,
          `${c.title} · 原始PDF第${c.page}页`,
        );
      };
      media.append(preview);
    }
    details.append(toggle, text);
    $("sources").append(details);
  }
  if (!citations.length) $("sources").textContent = "本轮没有可展示的有效引用。";
}
function receive(kind, d) {
  if (kind === "trace") {
    if (d.event === "todo_updated") showRuntime({ plan_mode: d.plan_mode, tasks: d.tasks });
    $("trace").textContent +=
      `${Number(d.seconds || 0).toFixed(1)}s · ${d.event}${d.tool ? " · " + d.tool : ""}\n`;
    $("trace").scrollTop = $("trace").scrollHeight;
  }
  if (kind === "result") {
    message("assistant", d.answer || "本次未生成回答", d.turn);
    status(
      "运行状态：" +
        (d.status === "ok"
          ? "已完成"
          : d.stop_reason === "retrieval_failed"
            ? "检索失败，请检查论文索引和检索服务"
            : d.status) +
        (d.stop_reason ? " · " + d.stop_reason : "") +
        (d.status === "invalid_citations" ? " · 回答含无效或截断引用，已显示其中有效来源。" : ""),
    );
    showSources(d.citations || [], session, d.turn);
    showRuntime(d.runtime);
    const u = d.usage || {};
    $("usage").textContent =
      `模型 ${d.model_name || "默认"} · 调用 ${u.model_calls ?? "未知"} 次 · Token ${u.accounted_tokens ?? "未知"} · 耗时 ${Number(d.trace?.findLast((e) => e.event === "run_end")?.seconds || 0).toFixed(1)} 秒 · 费用 ${u.estimated_cost == null ? "未知" : u.estimated_cost}`;
  }
}
$("form").onsubmit = async (e) => {
  e.preventDefault();
  if (busy) return;
  if (!modelsReady) {
    status("请等待论文和模型加载，或刷新页面重试");
    return;
  }
  const q = $("question").value.trim();
  if (!q) return;
  setBusy(true);
  try {
    if (!session) await create();
    message("user", q);
    $("question").value = "";
    $("trace").textContent = "";
    status("正在搜索与阅读…");
    const r = await api(`/api/sessions/${session}/ask`, {
      method: "POST",
      body: JSON.stringify({ question: q, model: $("model").value }),
    });
    const reader = r.body.getReader(),
      decoder = new TextDecoder();
    let buffer = "",
      finished = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        const kind = block
          .split("\n")
          .find((l) => l.startsWith("event: "))
          ?.slice(7);
        const data = block
          .split("\n")
          .find((l) => l.startsWith("data: "))
          ?.slice(6);
        if (kind && data) {
          receive(kind, JSON.parse(data));
          if (kind === "result") finished = true;
        }
      }
    }
    if (!finished) throw Error("连接中断；任务可能仍在运行，稍后恢复会话查看。");
  } catch (e) {
    status(e.message);
  } finally {
    setBusy(false);
  }
};
(async () => {
  try {
    const models = await (await api("/api/models")).json();
    const l = models.limits;
    if (l)
      $("budget").textContent =
        `单题最多 ${l.max_seconds / 60} 分钟、${l.max_calls} 次模型请求、累计 ${l.max_total_tokens / 1000}k Token，最多输出 ${l.max_output_tokens} Token。新建会话后切换研究范围；关闭页面后已开始的任务仍会在预算内完成并保存。`;
    $("model").replaceChildren();
    for (const m of models.models) {
      const o = document.createElement("option");
      o.value = m.id;
      o.textContent = m.id === "default" ? "默认（" + m.name + "）" : m.name;
      $("model").append(o);
    }
    const saved = localStorage.getItem("evidencedesk-model");
    $("model").value = models.models.some((m) => m.id === saved) ? saved : "default";
    const d = await (await api("/api/documents")).json();
    for (const doc of d.documents) {
      const o = document.createElement("option");
      o.value = doc.doc_id;
      o.textContent = doc.title + " · " + doc.doc_id;
      $("doc").append(o);
    }
    modelsReady = true;
    setBusy(busy);
    status(`已加载 ${d.documents.length} 篇论文`);
  } catch (e) {
    setBusy(true);
    status("加载失败：" + e.message);
  }
})();

let memoryBoundIds = [],
  memoryBoundName = "";
async function loadMemory() {
  try {
    const d = await (await api("/api/memory")).json();
    $("memory-list").replaceChildren();
    $("memory-save").disabled = $("memory-delete").disabled = !d.enabled;
    $("memory-status").textContent = d.enabled
      ? "显式保存的偏好可在新会话加载；研究笔记按需召回。"
      : "当前实例未启用长期记忆。";
    for (const n of d.notes) {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = n.name + " · v" + n.revision + (n.stale ? " · 来源已过期" : "");
      b.onclick = () => {
        $("memory-name").value = n.name;
        $("memory-text").value = n.text;
        $("memory-bind").checked = false;
        memoryBoundIds = Object.keys(n.sources || {}).filter((k) => !k.startsWith("pdf:"));
        memoryBoundName = n.name;
        $("memory-status").textContent = memoryBoundIds.length
          ? "关联论文：" + memoryBoundIds.join(", ") + "。修改时保留关联，可显式取消。"
          : "此笔记未关联论文。";
      };
      $("memory-list").append(b);
    }
  } catch (e) {
    $("memory-status").textContent = e.message;
  }
}
$("memory-save").onclick = async () => {
  try {
    const ids = $("memory-bind").checked
      ? [$("doc").value]
      : $("memory-name").value.trim() === memoryBoundName
        ? memoryBoundIds
        : [];
    if (ids.some((x) => !x)) throw Error("请先选择关联论文，或取消绑定。");
    await api("/api/memory", {
      method: "POST",
      body: JSON.stringify({
        name: $("memory-name").value.trim(),
        text: $("memory-text").value,
        source_doc_ids: ids,
      }),
    });
    await loadMemory();
    $("memory-status").textContent = "已保存，将在后续提问或新会话使用。";
  } catch (e) {
    $("memory-status").textContent = e.message;
  }
};
$("memory-unbind").onclick = () => {
  memoryBoundIds = [];
  memoryBoundName = $("memory-name").value.trim();
  $("memory-bind").checked = false;
  $("memory-status").textContent = "保存后将取消论文关联。";
};
$("memory-delete").onclick = async () => {
  try {
    await api("/api/memory", {
      method: "DELETE",
      body: JSON.stringify({ name: $("memory-name").value.trim() }),
    });
    $("memory-text").value = "";
    await loadMemory();
    $("memory-status").textContent = "笔记已删除；已有聊天记录保留。";
  } catch (e) {
    $("memory-status").textContent = e.message;
  }
};
loadMemory();
