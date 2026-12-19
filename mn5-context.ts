// Pi extension for MN5. Keep full tool results in the session and UI.
function mn5(ctx) {
  return ctx.model?.provider === "mn5" && ctx.model.id === "nemochonk-nano";
}

// Character budgets, not tokenizer estimates. Give the newest batch priority.
// Keep the head (commands, headers) and tail (diagnostics, read offsets).
export function compactTools(messages) {
  let recent = 96000;
  let older = 192000;
  const result = messages.slice();
  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i];
    if (msg.role !== "toolResult" || !["bash", "read"].includes(msg.toolName)) continue;
    const content = msg.content.slice();
    for (let j = content.length - 1; j >= 0; j--) {
      const block = content[j];
      if (block.type !== "text") continue;
      const text = block.text;
      if (text.length <= recent) {
        recent -= text.length;
        continue;
      }
      // Even after the budget runs out, keep short diagnostics and offsets.
      const limit = Math.max(384, recent, Math.min(12000, older));
      older = Math.max(0, older - (Math.min(limit, text.length) - recent));
      recent = 0;
      if (text.length <= limit) continue;
      const marker = "\n[MN5 shortened " + text.length + " chars. Request a smaller range if needed.]\n";
      const size = Math.max(0, limit - marker.length);
      const head = Math.ceil(size / 2);
      const tail = size - head;
      content[j] = { ...block, text: text.slice(0, head).replace(/[\uD800-\uDBFF]$/, "") +
        marker + text.slice(text.length - tail).replace(/^[\uDC00-\uDFFF]/, "") };
    }
    result[i] = { ...msg, content };
  }
  return result;
}

export default function install(pi) {
  pi.on("context", (event, ctx) => {
    if (mn5(ctx)) return { messages: compactTools(event.messages) };
  });

  let interrupted = false;
  let resumed = false;
  pi.on("message_start", ({ message }) => {
    if (message.role === "user") resumed = false;
    interrupted = false;
  });
  pi.on("agent_end", ({ messages }, ctx) => {
    const last = messages.at(-1);
    interrupted = mn5(ctx) && !resumed && last?.role === "assistant" &&
      last.provider === ctx.model.provider && last.model === ctx.model.id &&
      last.stopReason === "length" && !last.content.some(b => b.type === "toolCall");
  });
  pi.on("agent_settled", () => { interrupted = false; });
  pi.on("session_compact", (event, ctx) => {
    const retry = interrupted;
    interrupted = false;
    // Pi drains the follow-up queue after automatic compaction. Overflow
    // recovery already has its own retry. Never start a new idle run.
    if (!retry || event.reason !== "threshold" || event.willRetry !== false ||
        !mn5(ctx) || ctx.isIdle() || ctx.hasPendingMessages()) return;
    resumed = true;
    pi.sendMessage({
      customType: "mn5-continue",
      display: false,
      content: "Your response was cut off by the context limit. Continue the existing task from the interruption. Do not repeat completed actions.",
    }, { deliverAs: "followUp" });
  });
}
